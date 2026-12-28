"""Hold both hybrid search index reads pending until DuckDB interrupts them."""

import argparse
import ctypes as c
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from check_directory_time_travel import binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    library = parser.parse_args().library
    interrupt = c.CDLL(str(library.resolve())).duckdb_interrupt
    interrupt.argtypes, interrupt.restype = [c.c_void_p], None
    release = threading.Event()

    class Object(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            key = unquote(urlsplit(self.path).path)
            if key not in objects:
                self.send_error(404)
                return
            if "/_indices/" in key:
                reads[key.split("/_indices/")[1].split("/")[0]].set()
                release.wait()
            data = objects[key]
            requested = self.headers.get("Range")
            if requested:
                start, end = re.fullmatch(r"bytes=(\d*)-(\d*)", requested).groups()
                if not start:
                    start, end = max(0, len(data) - int(end)), len(data) - 1
                end = min(int(end), len(data) - 1) if end else len(data) - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                data = data[int(start) : end + 1]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Last-Modified", self.date_time_string())
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    with binding_connections(library) as (sql, reader, _), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = str(root / "docs.lance").replace("'", "''")
        sql(
            f"""COPY (SELECT i AS id, [i,0]::FLOAT[2] AS vec, 'orchid' AS body
                    FROM range(128) t(i)) TO '{path}' (FORMAT lance);
                CREATE INDEX vectors ON '{path}' (vec) USING IVF_FLAT WITH (num_partitions=1);
                CREATE INDEX words ON '{path}' (body) USING INVERTED"""
        )
        objects = {"/data/" + f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}
        reads = {d.name: threading.Event() for d in (root / "docs.lance/_indices").iterdir() if d.is_dir()}
        assert len(reads) == 2
        with ThreadingHTTPServer(("127.0.0.1", 0), Object) as server, ThreadPoolExecutor(2) as pool:
            pool.submit(server.serve_forever)
            try:
                sql(
                    f"""CREATE SECRET (TYPE LANCE, PROVIDER config, SCOPE 's3://data/',
                        ACCESS_KEY_ID 'test', SECRET_ACCESS_KEY 'test', REGION 'us-east-1',
                        ENDPOINT 'http://127.0.0.1:{server.server_port}',
                        VIRTUAL_HOSTED_STYLE_REQUEST false, ALLOW_HTTP true)"""
                )
                query = """SELECT count(*) FROM lance_hybrid_search('s3://data/docs.lance',
                    'vec', [0,0]::FLOAT[2], 'body', 'orchid', k=2, version=3) WHERE id>=0"""
                pending = pool.submit(sql, "EXPLAIN ANALYZE " + query, 0, reader)
                try:
                    for event in reads.values():
                        assert event.wait(10), (
                            pending.exception() if pending.done() else "candidate scans did not overlap"
                        )
                    interrupt(reader)
                    err = pending.exception(timeout=10)
                    assert isinstance(err, RuntimeError) and "INTERRUPT Error: Interrupted!" in str(err), err
                finally:
                    release.set()
                    pending.exception(timeout=10)
                assert sql(query, 1, reader) == [2]
            finally:
                server.shutdown()


if __name__ == "__main__":
    main()
