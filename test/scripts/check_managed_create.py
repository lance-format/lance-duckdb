"""Exercise SQL writes against a REST namespace with an independent version registry."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duckdb", type=Path, default=Path("build/release/duckdb"))
    parser.add_argument("--extension", type=Path, default=Path("build/release/extension/lance/lance.duckdb_extension"))
    args = parser.parse_args()
    load = f"LOAD '{args.extension.resolve()}'; "

    def sql(statement, expected=None, error=None):
        result = subprocess.run(
            [args.duckdb, "-unsigned", "-no-agent", "-noheader", "-list", "-c", load + statement],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if error is not None:
            if result.returncode and error in result.stderr:
                return
            raise AssertionError(f"{statement}\nexpected error {error!r}, got {result.stdout}\n{result.stderr}")
        if result.returncode or expected is not None and result.stdout.strip() != expected:
            raise AssertionError(f"{statement}\nexit {result.returncode}: {result.stdout}\n{result.stderr}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        winner = root / "external.lance"
        sql(f"COPY (SELECT 99::BIGINT AS id) TO '{winner}' (FORMAT lance)")
        records = {}
        calls = Counter()

        def respond(path, query, body):
            if path == "/v1/namespace/db/table/list":
                return 200, {"tables": list(records)}
            match = re.fullmatch(r"/v1/table/db\$([^/]+)/(.+)", path)
            if not match:
                return 501, {"code": 18, "error": "Unexpected endpoint"}
            name, op = match.groups()
            calls[name, op] += 1
            dest = root / f"{name}.lance"
            if op == "declare" and name not in records:
                records[name] = {}
                return 200, {"location": str(dest), "managed_versioning": name != "unmanaged"}
            if name not in records:
                return 404, {"code": 4, "error": "Table not found"}
            if op == "describe":
                return 200, {"location": str(dest), "managed_versioning": name != "unmanaged"}
            if op == "version/list":
                # Inject the winner after CTAS staged its fragments, before it publishes.
                if name == "raced" and not records[name] and any((dest / "data").glob("*.lance")):
                    shutil.copytree(winner, dest, dirs_exist_ok=True)
                    path = next((dest / "_versions").glob("*.manifest"))
                    records[name][1] = {"version": 1, "manifest_path": str(path).lstrip("/")}
                versions = sorted(records[name], reverse=query.get("descending") == ["true"])
                limit = int(query["limit"][0]) if "limit" in query else None
                return 200, {"versions": [records[name][version] for version in versions[:limit]]}
            if op == "version/describe":
                version = body["version"]
                if name == "wrong_record" and 2 in records[name]:
                    return 200, {"version": records[name][2]}
                if version in records[name]:
                    return 200, {"version": records[name][version]}
                return 404, {"code": 11, "error": "Version not registered"}
            if op == "version/create":
                version = body["version"]
                if version in records[name]:
                    return 409, {"code": 14, "error": "Version already exists"}
                staged = Path("/") / body["manifest_path"].lstrip("/")
                filename = f"{2**64 - 1 - version:020d}" if body.get("naming_scheme") == "V2" else str(version)
                canonical = dest / "_versions" / f"{filename}.manifest"
                staged.replace(canonical)
                if name == "unregistered":
                    return 403, {"code": 15, "error": "Registration rejected"}
                if name == "orphan_conflict":
                    return 409, {"code": 14, "error": "Version already exists"}
                record = {"version": version, "manifest_path": str(canonical).lstrip("/")}
                if name == "wrong_record":
                    records[name][2] = dict(record, version=2)
                    return 409, {"code": 14, "error": "Version already exists"}
                if name == "missing_registered_path":
                    records[name][1] = dict(record, manifest_path=str(root / "missing.manifest").lstrip("/"))
                    return 409, {"code": 14, "error": "Version already exists"}
                if name == "wrong_size_conflict":
                    records[name][1] = dict(record, manifest_size=canonical.stat().st_size + 1)
                    return 409, {"code": 14, "error": "Version already exists"}
                if name == "wrong_size_ack":
                    records[name][1] = dict(record, manifest_size=-1)
                    return 200, {"version": records[name][1]}
                if name == "own_conflict":
                    registered = root / "catalog" / canonical.name
                    registered.parent.mkdir()
                    canonical.rename(registered)
                    records[name][version] = dict(
                        record, manifest_path=str(registered).lstrip("/"), manifest_size=registered.stat().st_size
                    )
                    return 409, {"code": 14, "error": "Version already exists"}
                records[name][version] = record
                # A successful status with a truncated payload leaves the client uncertain.
                return 200, {} if name == "lost_ack" else {"version": record}
            return 501, {"code": 18, "error": f"Unexpected operation {op}"}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def request(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.headers.get("x-api-key") == "table-creator":
                    url = urlsplit(self.path)
                    status, response = respond(unquote(url.path), parse_qs(url.query), json.loads(raw or "{}"))
                else:
                    status, response = 403, {"code": 15, "error": "Missing credential"}
                encoded = json.dumps(response).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            do_GET = do_POST = request

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            attach = f"ATTACH 'db' AS ns (TYPE LANCE, ENDPOINT 'http://127.0.0.1:{server.server_port}', API_KEY 'table-creator'); "
            direct = attach + "SET lance_namespace_query_table=false; "
            try:
                sql(attach + "CREATE TABLE ns.empty_table (id BIGINT DEFAULT 42)")
                assert list(records["empty_table"]) == [1], "CREATE returned success without registered v1"
                sql(attach + "SELECT count(*) FROM ns.empty_table AT (VERSION => 1)", "0")
                sql(direct + "SELECT count(*) FROM ns.empty_table", "0")
                sql(
                    attach + 'SELECT column_name, column_type, "default" FROM (DESCRIBE ns.empty_table)', "id|BIGINT|42"
                )
                sql(attach + "CREATE TABLE ns.populated AS SELECT i AS id FROM range(10000) r(i)")
                sql(attach + "SELECT count(*), sum(id) FROM ns.populated AT (VERSION => 1)", "10000|49995000")
                sql(direct + "SELECT count(*), sum(id) FROM ns.populated", "10000|49995000")
                sql(
                    attach + "CREATE TABLE ns.lost_ack AS SELECT 7 AS id", error="did not acknowledge the first version"
                )
                sql(attach + "SELECT id FROM ns.lost_ack AT (VERSION => 1)", "7")
                sql(attach + "CREATE TABLE ns.own_conflict AS SELECT 10 AS id")
                sql(attach + "SELECT id FROM ns.own_conflict AT (VERSION => 1)", "10")
                sql(attach + "CREATE TABLE ns.unregistered AS SELECT 8 AS id", error="namespace create_table_version")
                assert not records["unregistered"]
                sql(attach + "CREATE TABLE ns.orphan_conflict AS SELECT 11 AS id", error="commit")
                assert not records["orphan_conflict"]
                sql(attach + "CREATE TABLE ns.wrong_record AS SELECT 12 AS id", error="commit")
                assert list(records["wrong_record"]) == [2]
                conflict = (
                    "dataset creation reported a conflict but the manifest could not be read back for verification"
                )
                sql(attach + "CREATE TABLE ns.missing_registered_path AS SELECT 13 AS id", error=conflict)
                sql(attach + "CREATE TABLE ns.wrong_size_conflict AS SELECT 14 AS id", error=conflict)
                sql(attach + "CREATE TABLE ns.wrong_size_ack AS SELECT 15 AS id", error="did not acknowledge")
                sql(attach + "CREATE TABLE ns.raced AS SELECT 8::BIGINT AS id", error="Lance")
                sql(attach + "SELECT id FROM ns.raced AT (VERSION => 1)", "99")
                sql(
                    attach
                    + "CREATE TABLE ns.failed AS SELECT CASE WHEN i=8192 THEN error('bad row') ELSE i END AS id FROM range(9000) r(i)",
                    error="bad row",
                )
                assert not records["failed"] and calls["failed", "version/create"] == 0
                sql(attach + "CREATE TABLE ns.unmanaged AS SELECT 9 AS id")
                sql(attach + "SELECT id FROM ns.unmanaged AT (VERSION => 1)", "9")
                sql(direct + "INSERT INTO ns.unmanaged VALUES (10)")
                sql(direct + "SELECT count(*), sum(id) FROM ns.unmanaged", "2|19")
                assert not records["unmanaged"] and calls["unmanaged", "version/create"] == 0
                for name in records:
                    assert calls[name, "declare"] == 1 and calls[name, "drop"] == 0, (name, calls)
                for name in ("empty_table", "populated", "lost_ack", "own_conflict", "raced"):
                    assert list(records[name]) == [1], (name, records[name])
                for name in ("empty_table", "populated", "lost_ack", "own_conflict", "unregistered", "orphan_conflict"):
                    assert calls[name, "version/create"] == 1, (name, calls)

                sql(direct + "INSERT INTO ns.empty_table SELECT 7::BIGINT WHERE false")
                assert list(records["empty_table"]) == [1], "Empty INSERT published a version"
                sql(direct + "INSERT INTO ns.empty_table VALUES (7)")
                sql(direct + "SELECT count(*), min(id) FROM ns.empty_table", "1|7")
                sql(direct + "SELECT id FROM ns.empty_table AT (VERSION => 2)", "7")
                assert sorted(records["empty_table"]) == [1, 2], records["empty_table"]
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
