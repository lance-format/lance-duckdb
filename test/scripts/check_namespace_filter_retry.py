#!/usr/bin/env python3
"""A refused namespace query_table request must not be retried without its filter."""

import argparse
import json
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from check_directory_time_travel import binding_connections

SCAN = "SELECT id FROM ns.main.items WHERE id = 3"
SEARCH = "SELECT id FROM lance_vector_search('ns.main.items', 'vec', " "[0,0,0,0], use_index=false, k=2) WHERE id = 3"
REFUSALS = [
    (429, 21, "slow down", {"Retry-After": "2"}),
    (403, 15, "permission denied", {}),
    (401, 16, "unauthenticated", {}),
    (503, 17, "service unavailable", {}),
    (404, 4, "table not found", {}),
]


def expect_error(sql, statement, *messages):
    try:
        sql(statement)
    except RuntimeError as error:
        text = str(error)
        for message in messages:
            assert message in text, text
        return text
    raise AssertionError(f"{statement} succeeded, expected {messages}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    library = parser.parse_args().library
    with tempfile.TemporaryDirectory() as tmp, binding_connections(library) as (sql, _, _):
        dataset = Path(tmp).resolve() / "items.lance"
        source = Path(__file__).resolve().parents[2] / "test/data/search_test_data.lance"
        shutil.copytree(source, dataset)
        source_sql = str(source).replace("'", "''")
        dataset_sql = str(dataset).replace("'", "''")
        # Version 3 contains the vector and text indices. Version 4 exists only in storage.
        sql(
            f"COPY (SELECT * REPLACE (99 AS id) FROM '{source_sql}' WHERE id=1) "
            f"TO '{dataset_sql}' (FORMAT lance, mode 'overwrite')"
        )
        assert sql(f"SELECT id FROM '{dataset_sql}'", 1) == [99]
        manifest = dataset / "_versions/3.manifest"
        version = {
            "version": 3,
            "manifest_path": str(manifest).lstrip("/"),
            "manifest_size": manifest.stat().st_size,
        }
        state = {"mode": None, "status": 200, "code": 0, "message": "", "headers": {}, "queries": []}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                path = urlsplit(self.path).path
                status, headers = 200, {}
                if path.endswith("/table/list"):
                    response = {"tables": ["items"]}
                elif path.endswith("/namespace/default/list"):
                    response = {"namespaces": []}
                elif path.endswith("/version/list") or path.endswith("/version/describe"):
                    response = {"versions": [version]} if path.endswith("/list") else {"version": version}
                elif path.endswith("/describe"):
                    response = {"location": str(dataset), "managed_versioning": True}
                elif path.endswith("/query"):
                    request = json.loads(body)
                    state["queries"].append(request)
                    if state["mode"] == "refuse":
                        status, headers = state["status"], state["headers"]
                        response = {"code": state["code"], "error": state["message"]}
                    elif state["mode"] == "contrast":
                        if request.get("filter"):
                            status, response = 400, {"code": 13, "error": "unsupported filter"}
                        else:
                            status, response = 500, {"code": 18, "error": "unfiltered attempt"}
                    else:
                        status, response = 404, {"code": 404, "error": "unexpected /query"}
                else:
                    status, response = 404, {"code": 404, "error": "Unknown fixture route", "message": path}
                payload = json.dumps(response).encode()
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                sql(f"ATTACH 'default' AS ns (TYPE lance, ENDPOINT 'http://127.0.0.1:{server.server_port}')")
                for status, code, message, headers in REFUSALS:
                    state.update(
                        mode="refuse",
                        status=status,
                        code=code,
                        message=message,
                        headers=headers,
                        queries=[],
                    )
                    text = expect_error(sql, SCAN, message, "code=72")
                    assert len(state["queries"]) == 1, (message, state["queries"], text)
                    assert state["queries"][0].get("filter"), state["queries"]
                    if headers:
                        assert "retry after 2s" in text, text
                    # The next statement on the same connection still works.
                    sql("SET lance_namespace_query_table=false")
                    assert sql(SCAN, 1) == [3], message
                    sql("RESET lance_namespace_query_table")

                # A genuine unsupported filter keeps the DuckDB-side fallback.
                state.update(mode="contrast", queries=[])
                text = expect_error(sql, SCAN, "unfiltered attempt", "code=54")
                assert len(state["queries"]) == 2, (state["queries"], text)
                assert state["queries"][0].get("filter"), state["queries"]
                assert not state["queries"][1].get("filter"), state["queries"]

                # KNN and FTS share the same stream-creation policy.
                state.update(
                    mode="refuse",
                    status=429,
                    code=21,
                    message="slow down",
                    headers={"Retry-After": "2"},
                    queries=[],
                )
                text = expect_error(sql, SEARCH, "slow down", "code=72")
                assert len(state["queries"]) == 1, (state["queries"], text)
                assert state["queries"][0].get("filter"), state["queries"]
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
