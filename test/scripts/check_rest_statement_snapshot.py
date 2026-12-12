"""Publish a managed version between head selections or scans of a self-join."""

import argparse
import base64
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from check_directory_time_travel import binding_connections


# Complete Arrow IPC streams for pa.table({"id": [value]}) without a PyArrow
# dependency in CI. To regenerate for each value, write the table with
# pa.ipc.new_stream(sink, table.schema) and encode the buffer using
# base64.b64encode(zlib.compress(sink.getvalue().to_pybytes(), 9)).
ARROW = {
    1: "eNp1TkkKw0AM00ynyRB8yCGEHPqUHvqYXvqDPqG/diXj0FCIwIuMLcvd/Q1ghjDBMOCKzo4ojRxknbll5pix"
    "xM3C2YAxtubUKFX1lrtCZbye0jHGGDpafDDxvX9STzCs6cBCFZeGLTzsmMgt3MjjPb0X/FBxjn7oy98dDly+VL9JARB3",
    2: "eNp1jksOwjAMRCchtFHlRRdV1QVHYcFh2HADjsCtzYzligqpT/Ivsifj7v4GMENMMAy4orMjpXEGp87cMvOZscTN"
    "wrcBY2zNqVGq6i13RWW8ntIxxhg6Wnww8Xv/pJ4wrOnAQhWXhi087EycLdzI4z29F/yoOKcf+vJ3d7yVL9UvSREQeA==",
}
SCHEMA = {"fields": [{"name": "id", "nullable": True, "type": {"type": "int64"}}]}
BLOB_FIELD = {
    "name": "payload",
    "nullable": True,
    "metadata": {"ARROW:extension:name": "lance.blob.v2"},
    "type": {
        "type": "struct",
        "fields": [
            {"name": "data", "nullable": True, "type": {"type": "large_binary"}},
            {"name": "uri", "nullable": True, "type": {"type": "utf8"}},
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    library = parser.parse_args().library
    head = 1
    publish_after = "query"
    reject = False
    old_schema = True
    queries = []
    lists = []
    lock = threading.Lock()
    tables = {"items", "other", "unmanaged", "drift"}

    def handle(path, body, headers):
        nonlocal head
        if headers.get_all("Authorization") != ["Bearer reader"] or headers.get_all("X-Api-Key") != ["reader-key"]:
            return 403, {"code": 15, "error": "unexpected request identity"}
        if path.endswith("/table/list"):
            return 200, {"tables": sorted(tables)}
        if path == "/v1/namespace/a/list":
            return 200, {"namespaces": []}
        delimiter = "." if path.startswith("/v1/table/a.") else "$"
        for table in tables:
            prefix = f"/v1/table/a{delimiter}{table}/"
            if not path.startswith(prefix):
                continue
            op = path.removeprefix(prefix)
            latest = head if table in ("items", "drift") else 1
            if headers.get("X-Tenant") == "other":
                latest = 1
            if table == "items" and op == publish_after:
                head = 2
            if op == "describe":
                # Schema and rows are served remotely, with no table location.
                response = {"schema": SCHEMA, "managed_versioning": table != "unmanaged"}
                if table == "other":
                    response["schema"] = {"fields": [*SCHEMA["fields"], BLOB_FIELD]}
                if table == "drift" and old_schema and "version" not in body:
                    response["schema"] = {"fields": [dict(SCHEMA["fields"][0], name="previous_id")]}
                if table == "other" or "version" in body:
                    response["version"] = body.get("version", latest)
                return 200, response
            if op == "version/list" and table in ("items", "drift"):
                lists.append(table)
                return 200, {"versions": [{"version": latest, "manifest_path": f"unused/{latest}.manifest"}]}
            if op == "query":
                version = body.get("version")
                queries.append((table, version))
                if table == "items" and reject and version is not None:
                    return 403, {"code": 15, "error": "versioned query denied"}
                if table == "unmanaged" and version is not None:
                    return 400, {"code": 13, "error": "version unsupported"}
                served = latest if version is None else version
                if body.get("id") != ["a", table] or served not in range(1, latest + 1):
                    return 400, {"code": 13, "error": "invalid table or version"}
                return 200, zlib.decompress(base64.b64decode(ARROW[served]))
        return 400, {"code": 13, "error": f"unexpected fixture route {path}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with lock:
                status, response = handle(unquote(urlsplit(self.path).path), json.loads(body or "{}"), self.headers)
            arrow = isinstance(response, bytes)
            data = response if arrow else json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/vnd.apache.arrow.stream" if arrow else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = request

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, binding_connections(library) as (sql, _, __):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            sql(f"ATTACH 'a' AS ns (TYPE LANCE, ENDPOINT '{endpoint}', BEARER_TOKEN 'reader', API_KEY 'reader-key')")
            sql("SET threads=1")

            def check_join(statement):
                nonlocal head
                head = 1
                for version in (1, 2):
                    queries.clear()
                    lists.clear()
                    result = sql(statement, 2)
                    assert result == [version, version], (result, queries, lists)
                    assert queries == [("items", version)] * 2, queries
                    assert lists == ["items"], lists

            sql("PREPARE joined AS SELECT a.id, b.id FROM ns.items a CROSS JOIN ns.items b")
            sql("BEGIN")
            check_join("EXECUTE joined")
            sql("COMMIT")

            # Both bindings can select a head before either scan starts.
            publish_after = "version/list"
            sql(
                f"ATTACH 'a' AS dotted (TYPE LANCE, ENDPOINT '{endpoint}', DELIMITER '.', "
                "BEARER_TOKEN 'reader', API_KEY 'reader-key')"
            )
            for first, second in (("ns", "dotted"), ("dotted", "ns")):
                check_join(f"SELECT a.id, b.id FROM {first}.items a CROSS JOIN {second}.items b")

            sql(
                f"ATTACH 'a' AS tenant (TYPE LANCE, ENDPOINT '{endpoint}', "
                "BEARER_TOKEN 'reader', API_KEY 'reader-key', HEADER 'X-Tenant=other')"
            )
            lists.clear()
            assert sql("SELECT a.id, b.id FROM ns.items a CROSS JOIN tenant.items b", 2) == [2, 1]
            assert lists == ["items", "items"], lists

            queries.clear()
            lists.clear()
            # The second table reports its version directly in DescribeTable.
            assert sql("SELECT a.id, b.id FROM ns.items a CROSS JOIN ns.other b", 2) == [2, 1]
            assert sorted(queries) == [("items", 2), ("other", 1)], queries
            assert lists == ["items"], lists
            assert sql(
                "SELECT count(*) FROM (DESCRIBE ns.other) " "WHERE column_name='payload' AND column_type='BLOB'", 1
            ) == [1]

            queries.clear()
            try:
                sql("SELECT previous_id FROM ns.drift")
            except RuntimeError as err:
                assert "schema changed" in str(err), str(err)
            else:
                raise AssertionError("scanned a registered version with a stale schema")
            assert not queries, queries
            old_schema = False
            assert sql("SELECT id FROM ns.drift", 1) == [2]
            assert queries == [("drift", 2)], queries

            sql(
                f"ATTACH 'a' AS ns_override (TYPE LANCE, ENDPOINT '{endpoint}', "
                "BEARER_TOKEN 'overridden', API_KEY 'overridden-key', "
                "HEADER 'Authorization=Bearer reader;X-Api-Key=reader-key')"
            )
            for first, second in (("ns_override", "ns"), ("ns", "ns_override")):
                lists.clear()
                queries.clear()
                assert sql(f"SELECT a.id, b.id FROM {first}.items a CROSS JOIN {second}.items b", 2) == [2, 2]
                assert lists == ["items"] and queries == [("items", 2)] * 2, (lists, queries)

            reject = True
            queries.clear()
            try:
                sql("EXECUTE joined")
            except RuntimeError as err:
                assert "versioned query denied" in str(err), str(err)
            else:
                raise AssertionError("versioned QueryTable denial returned success")
            assert queries and all(request == ("items", 2) for request in queries), queries
            queries.clear()
            assert sql("SELECT id FROM ns.unmanaged", 1) == [1]
            assert queries == [("unmanaged", None)], queries
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
