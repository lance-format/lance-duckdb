"""Exercise search routing on a managed, metadata-only REST namespace."""

import argparse
import json
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from check_directory_time_travel import binding_connections


def expect_error(sql, statement, message):
    try:
        sql(statement)
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"{statement} succeeded, expected {message}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, binding_connections(args.library) as (sql, _, _):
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
        version = {"version": 3, "manifest_path": str(manifest).lstrip("/"), "manifest_size": manifest.stat().st_size}
        queries = []
        deny_version = False

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                path = urlsplit(self.path).path
                status = 200
                if path.endswith("/table/list"):
                    response = {"tables": ["items"]}
                elif path.endswith("/namespace/default/list"):
                    response = {"namespaces": []}
                elif path.endswith("/version/list") or path.endswith("/version/describe"):
                    if deny_version:
                        status, response = 403, {"code": 403, "error": "registered version denied"}
                    else:
                        response = {"versions": [version]} if path.endswith("/list") else {"version": version}
                elif path.endswith("/describe"):
                    response = {"location": str(dataset), "managed_versioning": True}
                elif path.endswith("/query"):
                    queries.append(json.loads(body))
                    status, response = 403, {"code": 403, "error": "query endpoint disabled"}
                else:
                    status, response = 404, {"code": 404, "error": "Unknown fixture route", "message": path}
                payload = json.dumps(response).encode()
                self.send_response(status)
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
                knn = "lance_vector_search('ns.main.items', 'vec', [0,0,0,0], use_index=false"
                fts = "lance_fts('ns.main.items', 'text', 'puppy'"
                expect_error(
                    sql,
                    f"SELECT id FROM {fts} || chr(0) || 'cat', filter='text = ''a' || chr(0) || 'b''')",
                    "query endpoint disabled",
                )
                assert queries[0]["full_text_query"]["string_query"]["query"] == "puppy\0cat", queries
                assert queries[0]["filter"] == "text = 'a\0b'", queries
                queries.clear()
                expect_error(
                    sql, f"SELECT id FROM {knn}, filter='id = 1' || chr(0) || ' AND false')", "query endpoint disabled"
                )
                assert queries[0]["filter"] == "id = 1\0 AND false", queries
                for search, metric in ((knn, "_distance=9"), (fts, "_score>0")):
                    query = (
                        f"SELECT id, _rowid, {metric} FROM {search}, "
                        "k=1, prefilter=true, filter='label >= 2') WHERE id=3"
                    )
                    sql("PREPARE hits AS " + query)
                    queries.clear()
                    expect_error(sql, "EXECUTE hits", "query endpoint disabled")
                    assert len(queries) == 1 and "label" in queries[0]["filter"], queries
                    sql("SET lance_namespace_query_table=false")
                    queries.clear()
                    assert sql("EXECUTE hits", 3) == [3, 2, 1]
                    assert sql(
                        f"SELECT count(*) FROM {search}, k=1, prefilter=true, filter='label < 3') WHERE id=3", 1
                    ) == [0]
                    # The highest-ranked hit is id 1. A postfilter removes it after top-k.
                    assert sql(f"SELECT count(*) FROM {search}, k=1, filter='label >= 3')", 1) == [0]
                    expect_error(
                        sql, f"SELECT id FROM {search}, filter='missing_search_field = 1')", "missing_search_field"
                    )
                    deny_version = True
                    expect_error(sql, "EXECUTE hits", "registered version denied")
                    deny_version = False
                    assert not queries, queries
                    sql("RESET lance_namespace_query_table")
                    expect_error(sql, "EXECUTE hits", "query endpoint disabled")
                    assert len(queries) == 1, queries
                    sql("DEALLOCATE hits")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
