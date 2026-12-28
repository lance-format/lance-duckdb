#!/usr/bin/env python3
"""Hold a scan, exec, take or search read pending until DuckDB interrupts it."""

import argparse
import ctypes as c
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from check_directory_time_travel import Result, binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    library = parser.parse_args().library
    lib = c.CDLL(str(library.resolve()))
    ptr = c.c_void_p

    def bind(name, result, *args):
        function = getattr(lib, "duckdb_" + name)
        function.restype, function.argtypes = result, args
        return function

    interrupt = bind("interrupt", None, ptr)
    query = bind("query", c.c_int, ptr, c.c_char_p, c.POINTER(Result))
    error = bind("result_error", c.c_char_p, c.POINTER(Result))
    # These two take duckdb_result by value, unlike duckdb_query/duckdb_result_error.
    chunk_count = bind("result_chunk_count", c.c_int64, Result)
    get_chunk = bind("result_get_chunk", ptr, Result, c.c_int64)
    chunk_size = bind("data_chunk_get_size", c.c_uint64, ptr)
    get_vector = bind("data_chunk_get_vector", ptr, ptr, c.c_uint64)
    vector_data = bind("vector_get_data", ptr, ptr)
    destroy_chunk = bind("destroy_data_chunk", None, c.POINTER(ptr))
    destroy = bind("destroy_result", None, c.POINTER(Result))

    class DuckString(c.Structure):
        _fields_ = [("length", c.c_uint32), ("prefix", c.c_char * 4), ("ptr", c.c_void_p)]

    armed, hit, release = threading.Event(), threading.Event(), threading.Event()

    class Object(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            url = urlsplit(self.path)
            key = unquote(url.path)
            query = parse_qs(url.query)
            if query.get("list-type") == ["2"]:
                prefix = query.get("prefix", [""])[0]
                entries = sorted(k for k in objects if k.startswith("/data/" + prefix))
                contents = "".join(
                    "<Contents><Key>{}</Key><LastModified>2026-01-01T00:00:00.000Z</LastModified>"
                    '<ETag>"etag"</ETag><Size>{}</Size><StorageClass>STANDARD</StorageClass></Contents>'.format(
                        escape(k[len("/data/") :]), len(objects[k])
                    )
                    for k in entries
                )
                body = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    "<Name>data</Name><Prefix>{}</Prefix><KeyCount>{}</KeyCount>"
                    "<MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>{}"
                    "</ListBucketResult>"
                ).format(escape(prefix), len(entries), contents)
                data = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                return
            if key not in objects:
                self.send_error(404)
                return
            if armed.is_set() and (".lance/data/" in key or "/_indices/" in key):
                hit.set()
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

    def explain(statement, client):
        result = Result()
        try:
            if query(client, statement.encode(), c.byref(result)):
                raise RuntimeError(error(c.byref(result)).decode())
            parts = []
            for index in range(chunk_count(result)):
                chunk = ptr(get_chunk(result, index))
                try:
                    strings = c.cast(vector_data(get_vector(chunk, 1)), c.POINTER(DuckString))
                    for row in range(chunk_size(chunk)):
                        value = strings[row]
                        raw = c.addressof(value) + 4 if value.length <= 12 else value.ptr
                        parts.append(c.string_at(raw, value.length).decode())
                finally:
                    destroy_chunk(c.byref(chunk))
            return "\n".join(parts)
        finally:
            destroy(c.byref(result))

    with binding_connections(library) as (sql, reader, _), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("scan", "exec", "sample", "fts"):
            path = str(root / f"{name}.lance").replace("'", "''")
            sql(
                f"""COPY (SELECT i AS id, i % 16 AS g, [i,0]::FLOAT[2] AS vec,
                            'orchid' AS body FROM range(4096) t(i))
                    TO '{path}' (FORMAT lance)"""
            )
        fts_path = str(root / "fts.lance").replace("'", "''")
        sql(f"CREATE INDEX words ON '{fts_path}' (body) USING INVERTED")
        objects = {"/data/" + f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}
        with ThreadingHTTPServer(("127.0.0.1", 0), Object) as server, ThreadPoolExecutor(2) as pool:
            pool.submit(server.serve_forever)
            try:
                sql(
                    f"""CREATE SECRET (TYPE LANCE, PROVIDER config, SCOPE 's3://data/',
                        ACCESS_KEY_ID 'test', SECRET_ACCESS_KEY 'test', REGION 'us-east-1',
                        ENDPOINT 'http://127.0.0.1:{server.server_port}',
                        VIRTUAL_HOSTED_STYLE_REQUEST false, ALLOW_HTTP true)"""
                )
                cases = [
                    ("scan", "SELECT count(DISTINCT id) FROM 's3://data/scan.lance'", 4096, None),
                    (
                        "exec",
                        "SELECT sum(s)::BIGINT FROM (SELECT g, sum(id) AS s FROM 's3://data/exec.lance' GROUP BY g)",
                        8386560,
                        "Lance Exec IR Bytes",
                    ),
                    (
                        "sample",
                        "SELECT count(DISTINCT id) FROM 's3://data/sample.lance' TABLESAMPLE SYSTEM (100 PERCENT)",
                        4096,
                        '"Lance Sampling Pushdown": "true"',
                    ),
                    (
                        "fts",
                        "SELECT count(*) FROM lance_fts('s3://data/fts.lance','body','orchid',k=10)",
                        10,
                        None,
                    ),
                ]
                for name, statement, expected, marker in cases:
                    if marker:
                        plan = explain("EXPLAIN (FORMAT JSON) " + statement, reader)
                        assert marker in plan, (name, plan)
                    # Warm bind-time metadata before the gate closes.
                    assert sql(statement, 1, reader) == [expected], name
                    armed.set()
                    hit.clear()
                    release.clear()
                    pending = pool.submit(sql, statement, 1, reader)
                    try:
                        assert hit.wait(10), pending.exception() if pending.done() else f"{name}: no data read arrived"
                        interrupt(reader)
                        err = pending.exception(timeout=10)
                        assert isinstance(err, RuntimeError) and "INTERRUPT Error: Interrupted!" in str(err), err
                    finally:
                        armed.clear()
                        release.set()
                        pending.exception(timeout=10)
                    assert sql(statement, 1, reader) == [expected], name

                # max_execution_time reaches the same hook without an explicit interrupt.
                statement = "SELECT count(DISTINCT id) FROM 's3://data/scan.lance'"
                sql("SET max_execution_time = 1000", client=reader)
                armed.set()
                hit.clear()
                release.clear()
                pending = pool.submit(sql, statement, 1, reader)
                try:
                    assert hit.wait(10), "deadline: no data read arrived"
                    err = pending.exception(timeout=10)
                    assert isinstance(err, RuntimeError) and "Query exceeded maximum execution time" in str(err), err
                finally:
                    armed.clear()
                    release.set()
                    pending.exception(timeout=10)
                    sql("RESET max_execution_time", client=reader)
                assert sql(statement, 1, reader) == [4096]
            finally:
                armed.clear()
                release.set()
                server.shutdown()


if __name__ == "__main__":
    main()
