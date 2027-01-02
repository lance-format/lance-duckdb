"""Overlapping DELETEs on one REST table across a connection-secret change.

The fixture describes table `t` at a local dataset. Adding an unrelated
connection-scoped LANCE secret changes the namespace cache key between the two
DELETEs, but not the table they write. The second DELETE must be rejected at
statement time, and after ROLLBACK both the rows and the dataset version must
be unchanged. A disjoint control must still commit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA = {
    "fields": [
        {"name": "id", "nullable": True, "type": {"type": "int64"}},
        {"name": "v", "nullable": True, "type": {"type": "int64"}},
    ]
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duckdb", type=Path, default=REPO_ROOT / "build" / "release" / "duckdb")
    parser.add_argument(
        "--extension",
        type=Path,
        default=REPO_ROOT / "build" / "release" / "extension" / "lance" / "lance.duckdb_extension",
    )
    args = parser.parse_args()

    def duckdb(sql: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(args.duckdb), "-unsigned", "-no-agent", "-noheader", "-list"],
            input=sql,
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=120,
            env={"NO_COLOR": "1", "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )

    with tempfile.TemporaryDirectory(prefix="lance-delete-overlap-rest-") as tmp:
        dataset = str(Path(tmp) / "a.lance")
        requests: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                pass

            def handle_request(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                path = unquote(urlparse(self.path).path)
                requests.append(path)
                status = 200
                if path.endswith("/table/list"):
                    response: object = {"tables": ["t"]}
                elif path.endswith("/list") and "/namespace/" in path:
                    response = {"namespaces": []}
                elif path.endswith("/describe") and "/table/" in path:
                    response = {"location": dataset, "schema": SCHEMA}
                else:
                    status = 404
                    response = {"message": "Unhandled fixture route", "path": path}
                payload = json.dumps(response).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = handle_request
            do_POST = handle_request

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        output: list[dict] = []
        try:
            prefix = (
                f".bail off\nLOAD '{args.extension}'; "
                f"ATTACH 'default' AS ns "
                f"(TYPE LANCE, ENDPOINT 'http://127.0.0.1:{server.server_port}');\n"
            )
            cases = [
                {
                    "name": "overlap_after_secret_change",
                    "sql": (
                        "CREATE SECRET overlap_secret (TYPE LANCE, PROVIDER config, "
                        "SCOPE 'unused://', REGION 'us-east-1');\n"
                        "BEGIN TRANSACTION;\n"
                        "DELETE FROM ns.main.t WHERE id = 1;\n"
                        "DROP SECRET overlap_secret;\n"
                        "CREATE SECRET overlap_secret2 (TYPE LANCE, PROVIDER config, "
                        "SCOPE 'unused://', REGION 'us-east-2');\n"
                        "DELETE FROM ns.main.t WHERE id IN (1, 2);\n"
                        "ROLLBACK;\n"
                    ),
                    "reject": True,
                },
                {
                    "name": "disjoint_after_secret_change",
                    "sql": (
                        "CREATE SECRET overlap_secret (TYPE LANCE, PROVIDER config, "
                        "SCOPE 'unused://', REGION 'us-east-1');\n"
                        "BEGIN TRANSACTION;\n"
                        "DELETE FROM ns.main.t WHERE id = 3;\n"
                        "DROP SECRET overlap_secret;\n"
                        "CREATE SECRET overlap_secret2 (TYPE LANCE, PROVIDER config, "
                        "SCOPE 'unused://', REGION 'us-east-2');\n"
                        "DELETE FROM ns.main.t WHERE id = 4;\n"
                        "COMMIT;\n"
                    ),
                    "reject": False,
                },
            ]
            for case in cases:
                shutil.rmtree(dataset, ignore_errors=True)
                setup = duckdb(
                    f"LOAD '{args.extension}'; "
                    f"COPY (SELECT i::BIGINT AS id, i::BIGINT AS v FROM range(10) r(i)) "
                    f"TO '{dataset}' (FORMAT lance);"
                )
                before = duckdb(f"LOAD '{args.extension}'; " f"SELECT count(*) FROM lance_versions('{dataset}');")
                result = duckdb(prefix + case["sql"])
                after = duckdb(
                    f"LOAD '{args.extension}'; "
                    f"SELECT count(*) FROM lance_versions('{dataset}'); "
                    f"SELECT string_agg(id::VARCHAR || ':' || v::VARCHAR, ',' ORDER BY id) "
                    f"FROM '{dataset}';"
                )
                lines = after.stdout.strip().splitlines()
                versions, rows = lines[0], lines[1] if len(lines) > 1 else ""
                rejected = "an earlier DELETE of the transaction already deletes" in result.stderr
                expected_rows = (
                    "0:0,1:1,2:2,3:3,4:4,5:5,6:6,7:7,8:8,9:9" if case["reject"] else "0:0,1:1,2:2,5:5,6:6,7:7,8:8,9:9"
                )
                expected_versions = "1"
                if not case["reject"]:
                    expected_versions = "3"
                passed = (
                    setup.returncode == 0
                    and before.returncode == 0
                    and after.returncode == 0
                    and rejected == case["reject"]
                    and "ROLLBACK" not in result.stderr
                    and rows == expected_rows
                    and versions == expected_versions
                )
                output.append(
                    {
                        "name": case["name"],
                        "passed": passed,
                        "rejected": rejected,
                        "rows": rows,
                        "versions": versions,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                    }
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    print(json.dumps(output, indent=2))
    if not all(case["passed"] for case in output):
        raise SystemExit(1)
    print("REST overlapping DELETE checks passed")


if __name__ == "__main__":
    main()
