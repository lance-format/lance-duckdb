"""Check branch schema isolation and the managed version publication boundary."""

import argparse
import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from check_directory_time_travel import binding_connections


def check_cleanup_first(library, root):
    # Arm the existing cleanup hold before dispatching either thread. The
    # destructive cleanup waits for two reservations at distinct locations.
    with binding_connections(library) as (sql, cleaner, _):
        path = root / "local.lance/tree/dev"
        sql(f"ATTACH '{root}' AS dir (TYPE LANCE)")
        sql("CREATE TABLE dir.unrelated AS SELECT 1 AS id")
        os.environ["LANCE_FENCE_CLEANUP_HOLD"] = "local.lance:2"
        try:
            sql(f"VACUUM LANCE '{path}' WITH (dry_run=true)")
            with ThreadPoolExecutor(max_workers=1) as pool:
                cleanup = pool.submit(
                    sql,
                    f"VACUUM LANCE '{path}' WITH (delete_unverified=true, older_than_seconds=3153600000)",
                    0,
                    cleaner,
                )
                blocked = False
                try:
                    sql("ALTER TABLE dir.local ON BRANCH 'dev' ADD COLUMN risky INTEGER DEFAULT 17")
                except RuntimeError as exc:
                    if "delete_unverified cleanup is running" not in str(exc):
                        raise
                    blocked = True
                finally:
                    sql("INSERT INTO dir.unrelated VALUES (2)")
                cleanup.result()
                assert blocked, "branch writer admitted during cleanup of its data directory"
        finally:
            del os.environ["LANCE_FENCE_CLEANUP_HOLD"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        table = root / "t.lance"
        fixture = Path(__file__).resolve().parents[1] / "data/branch_tag_fixture.lance"
        shutil.copytree(fixture, table)
        shutil.copytree(fixture, root / "local.lance")
        check_cleanup_first(args.library, root)
        versions = {None: 3, "dev": 3}
        writes = []
        reject = False
        managed = True

        def manifest(branch, version):
            base = table / "tree" / branch if branch else table
            return base / "_versions" / f"{2**64 - 1 - version:020d}.manifest"

        def record(branch, version):
            path = manifest(branch, version)
            return {"version": version, "manifest_path": str(path).lstrip("/"), "manifest_size": path.stat().st_size}

        def respond(path, query, body):
            if path.endswith("/namespace/db/table/list"):
                return 200, {"tables": ["t"]}
            if "/db$t/" not in path:
                return 404, {"code": 4, "error": "table not found"}
            op = path.split("/db$t/", 1)[1]
            if op == "describe":
                return 200, {"managed_versioning": managed, "location": str(table)}
            branch = body.get("branch")
            version = body.get("version")
            if op == "version/list":
                branch = query.get("branch", [None])[0]
                head = versions.get(branch)
                return 200, {"versions": [record(branch, head)] if head else []}
            if op == "version/describe":
                if version > versions.get(branch, 0):
                    return 404, {"code": 11, "error": "version not registered"}
                return 200, {"version": record(branch, version)}
            if op == "version/create":
                writes.append((branch, version))
                if reject or branch != "dev" or version != versions["dev"] + 1:
                    return 403, {"code": 15, "error": "publication rejected"}
                staged = Path("/") / body["manifest_path"]
                staged.replace(manifest(branch, version))
                versions[branch] = version
                return 200, {"version": record(branch, version)}
            return 501, {"code": 18, "error": f"unexpected operation {op}"}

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
                with binding_connections(args.library) as (sql, reader, _):

                    sql(f"ATTACH '{root}' AS dir (TYPE LANCE)")
                    sql(f"ATTACH 'db' AS ns (TYPE LANCE, ENDPOINT 'http://127.0.0.1:{server.server_port}')")
                    sql("SET lance_namespace_query_table=false")

                    def fails(statement, message):
                        try:
                            sql(statement)
                        except RuntimeError as err:
                            if message not in str(err):
                                raise
                        else:
                            raise AssertionError(statement)

                    for name in ("dir.main.local", "ns.main.t"):
                        branch = f"{name} AT (VERSION => 'branch:dev')"
                        alter = f"ALTER TABLE {name} ON BRANCH 'dev' ADD COLUMN"
                        assert sql(f"SELECT id FROM {branch}", 1) == [99]
                        fails(f"ALTER TABLE {name} ON BRANCH 'DEV' ADD COLUMN bad INT", "Failed to open Lance branch")
                        fails(f"{alter} bad TIMETZ DEFAULT '02:30:00+04'::TIMETZ", "cannot preserve type")
                        fails(f"{alter} bad STRUCT(t TIMETZ[])", "cannot preserve type")
                        fails(f"{alter} bad VARCHAR COLLATE nocase DEFAULT 'Hello'", "does not support COLLATE")
                        fails(f"{alter} bad INT USING COMPRESSION UNCOMPRESSED", "USING COMPRESSION")
                        fails(f"{alter} bad INTEGER DEFAULT 'oops'", "Could not convert")
                        fails(f"{alter} IF NOT EXISTS bad DOUBLE DEFAULT random()", "requires a constant default")
                        sql("SET arrow_lossless_conversion = true")
                        fails(f"{alter} bad TIMETZ[2]", "cannot preserve Arrow extension metadata")
                        fails(f"{alter} bad STRUCT(x BOOLEAN[2])", "cannot preserve Arrow extension metadata")
                        sql("RESET arrow_lossless_conversion")
                        sql(f"{alter} score INTEGER DEFAULT 41.8")
                        assert sql(f"SELECT id, score FROM {branch}", 2, reader) == [99, 42]
                        assert sql(f"SELECT id FROM {name}", 1) == [3]
                        fails(f"SELECT score FROM {name}", "score")
                        fails(f"SELECT score FROM {name} AT (VERSION => 'branch:dev:3')", "score")
                        fails(f"{alter} SCORE INTEGER", "already exists")
                        sql(f"{alter} IF NOT EXISTS score INTEGER")
                    sql("ALTER TABLE dir.main.local ON BRANCH 'dev' ADD COLUMN extra BIGINT")
                    assert sql("SELECT count(extra) FROM dir.main.local AT (VERSION => 'branch:dev')", 1) == [0]
                    sql(
                        "ALTER TABLE dir.main.local ON BRANCH 'dev' ADD COLUMN IF NOT EXISTS ratio DOUBLE DEFAULT (1/2)"
                    )
                    assert sql("SELECT ratio = 0.5 FROM dir.main.local AT (VERSION => 'branch:dev')", 1) == [1]
                    sql("""ALTER TABLE dir.main.local ON BRANCH 'dev' ADD COLUMN "42" INTEGER DEFAULT 99""")
                    sql("ALTER TABLE dir.main.local ON BRANCH 'dev' ADD COLUMN exact INTEGER DEFAULT 42")
                    assert sql("""SELECT "42", exact FROM dir.main.local AT (VERSION => 'branch:dev')""", 2) == [99, 42]
                    sql("SET arrow_lossless_conversion = true")
                    sql("ALTER TABLE dir.main.local ON BRANCH 'dev' ADD COLUMN tz TIMETZ DEFAULT '02:30:00+04'::TIMETZ")
                    assert sql(
                        "SELECT typeof(tz) = 'TIME WITH TIME ZONE', tz::VARCHAR LIKE '%+04%' "
                        "FROM dir.main.local AT (VERSION => 'branch:dev')",
                        2,
                        reader,
                    ) == [1, 1]
                    sql("RESET arrow_lossless_conversion")
                    assert writes == [("dev", 4)], writes
                    assert b"duckdb_default_expr" in manifest("dev", 4).read_bytes()
                    reject = True
                    fails(f"{alter} rejected INTEGER", "Failed to add column")
                    assert writes == [("dev", 4), ("dev", 5)], writes
                    assert not manifest("dev", 5).exists()
                    assert sql(f"SELECT id, score FROM {branch}", 2) == [99, 42]
                    # Native conflict resolution permits Merge over UpdateConfig.
                    # Do not rebase a managed schema change onto an unregistered v5.
                    sql(f"ALTER TABLE '{table}/tree/dev' SET AUTO_CLEANUP WITH (interval=1000, older_than='45d')")
                    assert manifest("dev", 5).exists()
                    reject = False
                    fails(f"{alter} leaked INTEGER", "Failed to add column")
                    assert writes == [("dev", 4), ("dev", 5)], writes
                    assert not manifest("dev", 6).exists()
                    # A readable physical v4 cannot override a catalog pinned to v3.
                    versions["dev"] = 3
                    fails(f"SELECT score FROM {branch}", "score")
                    versions["dev"] = 4
                    # Lance also checks the physical branch identity when loading a
                    # registered manifest. Never fall back to another branch.
                    (table / "_refs/branches/dev.json").unlink()
                    fails(f"SELECT id FROM {branch}", "branch dev does not exist")
                    fails(f"{alter} orphan INTEGER", "Lance branch")
                    managed = False
                    fails(f"{alter} unmanaged INTEGER", "require managed versioning")
                    assert len(writes) == 2 and not manifest(None, 4).exists()
            finally:
                server.shutdown()
                thread.join()
    print("Branch ADD COLUMN isolation and REST publication passed")


if __name__ == "__main__":
    main()
