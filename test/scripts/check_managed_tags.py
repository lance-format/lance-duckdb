"""Read service-owned and physical tags through a managed REST attachment."""

import argparse
import json
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from check_directory_time_travel import binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp).resolve() / "t.lance"
        shutil.copytree(Path(__file__).resolve().parents[1] / "data/branch_tag_fixture.lance", table)
        # The physical main_tag points to main v1. The service uses that name on
        # dev v3. dev_tag stays physical. main and dev have different rows at v3.
        service = {"main_tag": ("dev", 3), "release": (None, 3), "a,b": (None, 3)}
        dev_v3 = min((table / "tree/dev/_versions").glob("*.manifest"))
        registered_dev = Path(tmp) / "registered-dev-v3.manifest"
        dev_v3.rename(registered_dev)
        dev_v3.write_bytes(b"incomplete physical manifest")
        current_schema = False
        publish_uri = True
        reject_version = None
        pending_dev = False
        denied = ""
        bad_page = ""
        requests = []

        def manifest(branch, version):
            root = table / "tree" / branch if branch else table
            path = root / "_versions" / f"{2**64 - 1 - version:020d}.manifest"
            if (branch, version) == ("dev", 3):
                if pending_dev:
                    return {"version": version, "manifest_path": str(path).lstrip("/") + "-upload"}
                path = registered_dev
            return {"version": version, "manifest_path": str(path).lstrip("/"), "manifest_size": path.stat().st_size}

        def respond(path, query, body):
            if path.endswith("/namespace/default/list"):
                return 200, {"namespaces": []}
            if path.endswith("/namespace/default/table/list"):
                return 200, {"tables": ["t"]}
            if "/default$t/" not in path:
                return 404, {"code": 4, "error": "table not found"}
            op = path.split("/default$t/", 1)[1]
            requests.append((op, body))
            if op == "describe":
                if body.get("load_detailed_metadata") and not current_schema:
                    return 403, {"code": 15, "error": "live schema access denied"}
                if not publish_uri:
                    return 200, {"managed_versioning": True}
                response = {"location": "relative-table-location", "managed_versioning": True}
                if body.get("with_table_uri"):
                    response["table_uri"] = table.as_uri()
                return 200, response
            if op == "tags/list":
                page = query.get("page_token", [""])[0]
                if page == "more" and bad_page == "deny":
                    return 403, {"code": 15, "error": "page access denied"}
                names = list(service)[1:] if page else list(service)[:1]
                tags = {
                    name: {"branch": service[name][0], "version": service[name][1], "manifestSize": 0} for name in names
                }
                return 200, {"tags": tags, "page_token": "more" if not page or bad_page == "cycle" else ""}
            if op == "tags/version":
                name = body["tag"]
                if name == denied:
                    return 403, {"code": 15, "error": "tag access denied"}
                if name not in service:
                    return 404, {"code": 8, "error": "no such tag"}
                branch, version = service[name]
                return 200, {"branch": branch, "version": version}
            if op == "version/describe":
                version = body["version"]
                if version not in (1, 2, 3) or (body.get("branch"), version) == reject_version:
                    return 404, {"code": 11, "error": "version is not registered"}
                return 200, {"version": manifest(body.get("branch"), version)}
            if op == "version/list":
                return 200, {"versions": [manifest(None, 3)]}
            return 501, {"code": 18, "error": "unsupported operation"}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def request(self):
                url = urlsplit(self.path)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
                code, response = respond(unquote(url.path), parse_qs(url.query), body)
                payload = json.dumps(response).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = request

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with binding_connections(args.library) as (sql, _, _):

                    def expect_error(query, message):
                        try:
                            sql(query)
                        except RuntimeError as err:
                            if message not in str(err):
                                raise
                        else:
                            raise AssertionError(f"{query} succeeded, expected {message!r}")

                    for alias in ("ns", "other"):
                        sql(
                            f"ATTACH 'default' AS {alias} (TYPE LANCE, DEFAULT_TABLE 't', "
                            f"ENDPOINT 'http://127.0.0.1:{server.server_port}')"
                        )
                    listing = "SELECT count(*) FROM lance_tags('ns.main.t')"
                    publish_uri = False
                    assert sql(listing, 1) == [3]
                    publish_uri = True
                    assert sql(listing, 1) == [4]
                    assert sql("SELECT count(*) FROM lance_tags('ns')", 1) == [4]
                    assert sql(
                        "SELECT count(*) FROM lance_tags('ns.t') WHERE (tag = 'dev_tag') = "
                        "(created_at IS NOT NULL AND updated_at IS NOT NULL)",
                        1,
                    ) == [4]
                    sql("USE ns.main")
                    sql("CREATE TEMPORARY TABLE t(id BIGINT)")
                    requests.clear()
                    expect_error("SELECT * FROM lance_tags('t')", "Failed to open Lance dataset")
                    assert not any(op.startswith("tags/") for op, _ in requests)
                    sql("DROP TABLE temp.main.t")
                    assert sql("SELECT count(*) FROM lance_tags('t') WHERE tag = 'main_tag' AND branch = 'dev'", 1) == [
                        1
                    ]
                    ref = "AT (VERSION => 'tag:main_tag')"
                    requests.clear()
                    assert sql(
                        f"SELECT (SELECT sum(id) FROM ns.main.t {ref}), " f"(SELECT sum(id) FROM other.main.t {ref})", 2
                    ) == [99, 99]
                    assert [body["branch"] for op, body in requests if op == "version/describe"] == ["dev"]
                    sql(f"PREPARE chosen AS SELECT sum(id) FROM ns.main.t {ref}")
                    assert sql("EXECUTE chosen", 1) == [99]
                    service["main_tag"] = (None, 1)
                    assert sql("EXECUTE chosen", 1) == [1]
                    denied = "main_tag"
                    expect_error("EXECUTE chosen", "tag access denied")
                    denied = ""
                    service["main_tag"] = (None, 7)
                    expect_error("EXECUTE chosen", "version is not registered")
                    service["main_tag"] = ("dev", 3)
                    assert sql("SELECT sum(id) FROM ns.main.t AT (VERSION => 'tag:dev_tag')", 1) == [99]
                    denied = "dev_tag"
                    expect_error("SELECT sum(id) FROM ns.main.t AT (VERSION => 'tag:dev_tag')", "tag access denied")
                    denied = ""
                    reject_version = ("dev", 3)
                    assert sql("SELECT count(*) FROM lance_tags('ns.t') WHERE tag = 'dev_tag'", 1) == [0]
                    expect_error("SELECT * FROM ns.main.t AT (VERSION => 'tag:dev_tag')", "version is not registered")
                    reject_version = None
                    pending_dev = True
                    assert sql("SELECT count(*) FROM lance_tags('ns.t') WHERE tag = 'dev_tag'", 1) == [0]
                    expect_error("EXECUTE chosen", "pending manifest")
                    pending_dev = False
                    bad_page = "deny"
                    expect_error(listing, "page access denied")
                    bad_page = "cycle"
                    expect_error(listing, "page token")
                    bad_page = ""
                    current_schema = True
                    requests.clear()
                    assert sql("SELECT max(version) FROM lance_versions('ns.t')", 1) == [3]
                    assert not any(op.startswith("tags/") for op, _ in requests)
                    assert sql("SELECT tags = ['a,b','release'] FROM lance_versions('ns.t') WHERE version=3", 1) == [1]
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
