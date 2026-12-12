"""Read and mutate service-owned tags through a managed REST attachment."""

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
        service = {"release": (None, 3), "a,b": (None, 3)}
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
        writes = False
        deny_list = False
        deny_write = False
        case_sensitive = False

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
                if deny_list:
                    return 403, {"code": 15, "error": "listing denied"}
                return 200, {"tables": ["t", "unmanaged", "Ambiguous", "ambiguous"] if writes else ["t"]}
            identifier, sep, op = path.removeprefix("/v1/table/default$").partition("/")
            if not sep or identifier not in (("t", "unmanaged", "Ambiguous", "ambiguous") if writes else ("t",)):
                return 404, {"code": 4, "error": "table not found"}
            requests.append((op, body))
            if op == "describe":
                if writes:
                    if body.get("load_detailed_metadata") or body.get("vend_credentials"):
                        return 403, {"code": 15, "error": "catalog access only"}
                    return 200, {"managed_versioning": identifier != "unmanaged"}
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
                if writes:
                    return 200, {"version": {"version": version, "manifest_path": f"catalog-only/{version}.manifest"}}
                return 200, {"version": manifest(body.get("branch"), version)}
            if op == "version/list":
                return 200, {"versions": [manifest(None, 3)]}
            if op in ("tags/create", "tags/delete"):
                if deny_write:
                    return 403, {"code": 15, "error": "mutation denied"}
                if body["id"] != ["default", "t"]:
                    return 400, {"code": 13, "error": "incorrect table identifier"}
                name = body["tag"]
                # Directory-backed services inherit the storage system's tag-name collation.
                if case_sensitive:
                    found = name if name in service else None
                else:
                    found = next((t for t in service if t.casefold() == name.casefold()), None)
                if op == "tags/create":
                    if found is not None:
                        return 409, {"code": 9, "error": "tag already exists"}
                    service[name] = (body.get("branch"), body["version"])
                else:
                    if found is None:
                        return 404, {"code": 8, "error": "no such tag"}
                    del service[found]
                return 200, {}
            return 501, {"code": 18, "error": "unsupported operation"}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def request(self):
                url = urlsplit(self.path)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
                if writes and self.headers.get_all("Authorization") != ["Bearer tag-writer"]:
                    code, response = 403, {"code": 15, "error": "incorrect request identity"}
                else:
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

            def expect_error(query, message):
                try:
                    sql(query)
                except RuntimeError as err:
                    if message not in str(err):
                        raise
                else:
                    raise AssertionError(f"{query} succeeded, expected {message!r}")

            try:
                with binding_connections(args.library) as (sql, _, _):
                    for alias in ("ns", "other"):
                        sql(
                            f"ATTACH 'default' AS {alias} (TYPE LANCE, DEFAULT_TABLE 't', "
                            f"ENDPOINT 'http://127.0.0.1:{server.server_port}')"
                        )
                    # A namespace tag shadows the storage tag until the namespace tag is dropped.
                    physical = table / "_refs/tags/main_tag.json"
                    original = physical.read_bytes()
                    tagged = "SELECT id FROM ns.main.t AT (VERSION => 'tag:main_tag')"
                    assert sql(tagged, 1) == [1]
                    sql("ALTER TABLE ns.main.t CREATE TAG 'main_tag' AT VERSION 2")
                    assert sql(tagged, 1) == [2]
                    assert physical.read_bytes() == original
                    sql("ALTER TABLE ns.main.t DROP TAG 'main_tag'")
                    assert sql(tagged, 1) == [1]
                    assert physical.read_bytes() == original

                    # Main and dev have different rows at v3. dev_tag stays physical.
                    service["main_tag"] = ("dev", 3)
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
                writes = True
                with binding_connections(args.library) as (sql, reader, _):
                    endpoint = f"http://127.0.0.1:{server.server_port}"
                    auth = f"TYPE LANCE, ENDPOINT '{endpoint}', BEARER_TOKEN 'tag-writer'"
                    sql(f"ATTACH 'default' AS ns ({auth})")
                    create = "ALTER TABLE ns.t CREATE TAG 'Release-Case' AT VERSION 1"
                    drop = "ALTER TABLE ns.t DROP TAG 'Release-Case'"
                    physical = table / "_refs/tags/dev_tag.json"
                    original = physical.read_bytes()
                    requests.clear()
                    sql(create)
                    assert service["Release-Case"] == (None, 1)
                    assert sum(op == "tags/create" for op, _ in requests) == 1
                    assert sql("SELECT version FROM lance_tags('ns.t') WHERE tag='Release-Case'", 1, reader) == [1]
                    expect_error(create.replace("VERSION 1", "VERSION 2"), "already exists")
                    expect_error(create.replace("Release-Case", "release-case"), "already exists")
                    assert service["Release-Case"] == (None, 1)
                    deny_write = True
                    expect_error(drop, "mutation denied")
                    expect_error(create.replace("Release-Case", "Denied"), "mutation denied")
                    deny_write = False
                    assert "Release-Case" in service and "Denied" not in service
                    requests.clear()
                    for statement, message in (
                        (drop.replace("Release-Case", "release-case"), "does not exist with this spelling"),
                        (drop.replace("Release-Case", "dev_tag"), "does not exist with this spelling"),
                        (create.replace("VERSION 1", "VERSION 99"), "no final registration for version 99"),
                        (create.replace("ns.t", "ns.unmanaged"), "managed REST"),
                        (create.replace("ns.t", "ns.Ambiguous"), "Ambiguous Lance namespace table names"),
                    ):
                        expect_error(statement, message)
                    deny_list = True
                    expect_error(drop, "listing denied")
                    deny_list = False
                    bad_page = "deny"
                    expect_error(drop, "page access denied")
                    bad_page = ""
                    sql("BEGIN")
                    expect_error(drop, "autocommit")
                    sql("ROLLBACK")
                    sql("BEGIN TRANSACTION READ ONLY")
                    expect_error(drop, "read-only")
                    sql("ROLLBACK")
                    for prefix in ("EXPLAIN ", "PREPARE held AS "):
                        expect_error(prefix + drop, "Parser Error")
                    assert not any(op in ("tags/create", "tags/delete") for op, _ in requests), requests
                    assert "Release-Case" in service and physical.read_bytes() == original
                    sql(drop)
                    assert "Release-Case" not in service and physical.read_bytes() == original
                    assert sql("SELECT count(*) FROM lance_tags('ns.t') WHERE tag='Release-Case'", 1, reader) == [0]
                    assert sum(op == "tags/delete" for op, _ in requests) == 1
                    case_sensitive = True
                    sql(create)
                    sql(create.replace("Release-Case", "release-case").replace("VERSION 1", "VERSION 2"))
                    service = {"Release-Case": service["Release-Case"], **service}
                    sql(drop.replace("Release-Case", "release-case"))
                    assert service["Release-Case"] == (None, 1) and "release-case" not in service
                    sql(drop)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
