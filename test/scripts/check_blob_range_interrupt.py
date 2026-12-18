"""Interrupt a range read while the external object is still pending."""

import argparse
import ctypes as c
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from check_directory_time_travel import binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    library = parser.parse_args().library
    interrupt = c.CDLL(str(library.resolve())).duckdb_interrupt
    interrupt.argtypes, interrupt.restype = [c.c_void_p], None
    requested, release = threading.Event(), threading.Event()

    class Object(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Range") != "bytes=2-6":
                self.send_error(400)
                return
            self.send_response(206)
            self.send_header("Content-Range", "bytes 2-6/16")
            self.send_header("Content-Length", "5")
            self.end_headers()
            requested.set()
            release.wait()
            try:
                self.wfile.write(b"23456")
            except (BrokenPipeError, ConnectionResetError):
                pass

    with binding_connections(library) as (sql, reader, _), tempfile.TemporaryDirectory() as tmp:
        with HTTPServer(("127.0.0.1", 0), Object) as server, ThreadPoolExecutor(2) as pool:
            pool.submit(server.serve_forever)
            try:
                root = str(Path(tmp).resolve()).replace("'", "''")
                sql(
                    f"""CREATE SECRET source IN connection (
                        TYPE LANCE, PROVIDER config, SCOPE 's3://media/', ACCESS_KEY_ID 'local',
                        SECRET_ACCESS_KEY 'local', REGION 'us-east-1', ENDPOINT 'http://127.0.0.1:{server.server_port}',
                        VIRTUAL_HOSTED_STYLE_REQUEST false, ALLOW_HTTP true);
                    ATTACH '{root}' AS ns (TYPE LANCE);
                    CREATE TABLE ns.main.media (payload BLOB);
                    INSERT INTO ns.main.media VALUES (lance_blob_ref('s3://media/a.bin', 0, 16))""",
                    client=reader,
                )
                query = """SELECT hex(data) = '3233343536' FROM lance_read_blob_ranges(
                    'ns.main.media', 'payload', 2, 'row_address',
                    (SELECT 1 AS request_id, 0 AS row_value, 2 AS offset, 5 AS length))"""
                release.set()
                assert sql(query, 1, reader) == [1]
                for timeout, message in [(0, "Interrupted!"), (1000, "Query exceeded maximum execution time")]:
                    sql(f"SET max_execution_time = {timeout}", client=reader)
                    requested.clear()
                    release.clear()
                    pending = pool.submit(sql, query, 1, reader)
                    try:
                        assert requested.wait(10), "range GET never arrived"
                        if not timeout:
                            interrupt(reader)
                        assert sql("SELECT 42", 1) == [42]
                        err = pending.exception(timeout=10)
                        assert isinstance(err, RuntimeError), err
                        assert f"INTERRUPT Error: {message}" in str(err), err
                    finally:
                        release.set()
                    sql("RESET max_execution_time", client=reader)
                    assert sql(query, 1, reader) == [1]
            finally:
                release.set()
                server.shutdown()


if __name__ == "__main__":
    main()
