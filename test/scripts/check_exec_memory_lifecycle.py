"""Check pushed aggregate reservations across streaming-result lifetimes.

Lance computes partial aggregates and DuckDB's aggregate combines them, so
Lance's reservations live while DuckDB consumes its input, before the first
result row exists. A watcher on its own connection samples them while the
consumer reads that input: it interrupts the query on a positive sample, and
every other mode checks that Lance held a reservation during the input and none
at the first row, then closes the result its own way. Threads that use a handle
are joined before the handle is torn down, also on failure."""

from __future__ import annotations

import argparse
import ctypes as c
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# Teardown can run on a Rust worker; retain callbacks even if an assertion fails.
_callbacks = []
# 3,000,000 groups of two adjacent rows.
ROWS = 6_000_000
JOIN_TIMEOUT = 60


class Result(c.Structure):
    # duckdb_result from the pinned duckdb.h; do not inspect these fields.
    _fields_ = [
        ("columns", c.c_uint64),
        ("rows", c.c_uint64),
        ("changed", c.c_uint64),
        ("column_data", c.c_void_p),
        ("error", c.c_void_p),
        ("internal", c.c_void_p),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--database-close", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    lib = c.CDLL(str(args.library.resolve()))
    ptr = c.c_void_p

    def bind(name, returns, *arguments):
        function = getattr(lib, "duckdb_" + name)
        function.restype, function.argtypes = returns, arguments
        return function

    open_db = bind("open", c.c_int, c.c_char_p, c.POINTER(ptr))
    connect = bind("connect", c.c_int, ptr, c.POINTER(ptr))
    close = bind("close", None, c.POINTER(ptr))
    disconnect = bind("disconnect", None, c.POINTER(ptr))
    query = bind("query", c.c_int, ptr, c.c_char_p, c.POINTER(Result))
    destroy = bind("destroy_result", None, c.POINTER(Result))
    error = bind("result_error", c.c_char_p, c.POINTER(Result))
    error_type = bind("result_error_type", c.c_int, c.POINTER(Result))
    value = bind("value_int64", c.c_int64, c.POINTER(Result), c.c_uint64, c.c_uint64)
    prepare = bind("prepare", c.c_int, ptr, c.c_char_p, c.POINTER(ptr))
    prepare_error = bind("prepare_error", c.c_char_p, ptr)
    destroy_prepare = bind("destroy_prepare", None, c.POINTER(ptr))
    stream = bind("execute_prepared_streaming", c.c_int, ptr, c.POINTER(Result))
    is_streaming = bind("result_is_streaming", c.c_bool, Result)
    fetch = bind("fetch_chunk", ptr, Result)
    chunk_size = bind("data_chunk_get_size", c.c_uint64, ptr)
    destroy_chunk = bind("destroy_data_chunk", None, c.POINTER(ptr))
    interrupt = bind("interrupt", None, ptr)

    def watch_database_close(database):
        closed, calls = threading.Event(), []
        delete_callback = c.CFUNCTYPE(None, ptr)
        replacement_callback = c.CFUNCTYPE(None, ptr, c.c_char_p, ptr)
        add_scan = bind("add_replacement_scan", None, ptr, replacement_callback, ptr, delete_callback)

        @delete_callback
        def deleted(_):
            calls.append(1)
            closed.set()

        @replacement_callback
        def unused(_info, _name, _data):
            pass

        _callbacks.extend((deleted, unused))
        # DBConfig owns replacement-scan data until after the database's session
        # cache and buffer manager have been destroyed.
        add_scan(database, unused, ptr(1), deleted)
        assert not closed.is_set()
        return closed, calls

    def execute(connection, sql, scalar=False):
        result = Result()
        try:
            if query(connection, sql.encode(), c.byref(result)):
                raise RuntimeError(error(c.byref(result)).decode())
            return value(c.byref(result), 0, 0) if scalar else None
        finally:
            destroy(c.byref(result))

    reserved_sql = "SELECT memory_usage_bytes FROM duckdb_memory() WHERE tag='EXTENSION'"

    def join(thread, connection):
        """Join a thread that may be blocked in DuckDB, interrupting it on timeout.
        Handles are only torn down after their users have stopped."""
        thread.join(JOIN_TIMEOUT)
        if thread.is_alive() and connection:
            interrupt(connection)
            thread.join(JOIN_TIMEOUT)
        if thread.is_alive():
            # Tearing down handles a live thread uses would be undefined behaviour.
            print(f"{thread.name} did not stop; aborting without teardown", file=sys.stderr)
            os._exit(2)

    class Watcher:
        """Samples Lance's reservations on its own connection while a query runs.

        `active` marks the consumer's input phase. While it is set, the first
        positive sample is recorded and, when `on_live` is given, handed to it
        immediately; `after` is the sample taken right after `on_live` returns.
        A positive `after` shows the reservation outlived the action, so the
        action took effect while Lance held it."""

        def __init__(self, on_live=None):
            self.connection, self.stop, self.active = ptr(), threading.Event(), threading.Event()
            self.on_live, self.live, self.after = on_live, 0, 0
            self.error = None
            assert connect(db, c.byref(self.connection)) == 0
            self.thread = threading.Thread(target=self.run, name="watcher")
            self.thread.start()

        def run(self):
            try:
                while not self.stop.is_set():
                    active = self.active.is_set()
                    sample = execute(self.connection, reserved_sql, scalar=True)
                    if not (active and self.active.is_set()):
                        continue
                    if sample > 0 and not self.live:
                        self.live = sample
                        if self.on_live:
                            self.on_live()
                            self.after = execute(self.connection, reserved_sql, scalar=True)
            except BaseException as e:  # surfaced by finish()
                self.error = e

        def finish(self):
            self.stop.set()
            join(self.thread, self.connection)
            disconnect(c.byref(self.connection))
            if self.error:
                raise self.error
            return self.live

    db, observer = ptr(), ptr()
    assert open_db(None, c.byref(db)) == 0
    try:
        assert connect(db, c.byref(observer)) == 0
        execute(observer, "LOAD lance; SET threads=4; SET memory_limit='1GB'; SET temp_directory=''")

        def reserved():
            return execute(observer, reserved_sql, scalar=True)

        def wait_released():
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if reserved() == 0:
                    return
                time.sleep(0.01)
            raise AssertionError(f"Lance exec reservations leaked: {reserved()} bytes")

        with tempfile.TemporaryDirectory(prefix="lance-exec-memory-") as temp:
            dataset = (Path(temp) / "groups.lance").as_posix().replace("'", "''")
            # Adjacent repeated keys: every partial batch reduces its rows by half,
            # so Lance's partial aggregation keeps holding groups at high
            # cardinality instead of passing rows through.
            execute(
                observer,
                f"COPY (SELECT (i // 2)::BIGINT AS g, (i % 100)::DOUBLE AS v FROM range({ROWS}) r(i)) "
                f"TO '{dataset}' (FORMAT lance, max_rows_per_file 200000)",
            )
            assert reserved() == 0
            sql = f"SELECT g, sum(v) FROM '{dataset}' GROUP BY g"
            modes = ("eof", "early_close", "interrupt", "disconnect")
            if args.database_close:
                closed, close_calls = watch_database_close(db)
                modes = ("database_close",)
            for mode in modes:
                connection, prepared, result = ptr(), ptr(), Result()
                watcher = consumer = None
                try:
                    assert connect(db, c.byref(connection)) == 0
                    assert prepare(connection, sql.encode(), c.byref(prepared)) == 0, prepare_error(prepared)
                    if mode == "interrupt":
                        outcome = {}
                        # Interrupt from the watcher on the first positive sample
                        # taken while the consumer reads its input.
                        watcher = Watcher(
                            on_live=lambda: (outcome.setdefault("interrupted", True), interrupt(connection))
                        )

                        def consume():
                            outcome["created"] = stream(prepared, c.byref(result))
                            if outcome["created"] != 0:
                                return
                            # The first fetch consumes the input: Lance's phase.
                            outcome["chunks"] = 0
                            watcher.active.set()
                            try:
                                chunk = ptr(fetch(result))
                            finally:
                                watcher.active.clear()
                            while chunk:
                                outcome["chunks"] += 1
                                destroy_chunk(c.byref(chunk))
                                chunk = ptr(fetch(result))
                            outcome["error"] = error_type(c.byref(result))

                        consumer = threading.Thread(target=consume, name="consumer")
                        consumer.start()
                        join(consumer, connection)
                        held, after = watcher.finish(), watcher.after
                        watcher = None
                        assert outcome.get("created") == 0, error(c.byref(result))
                        assert held > 0 and outcome.get("interrupted"), (
                            "No live Lance exec reservation while the consumer read its input; "
                            "aggregate pushdown was not exercised"
                        )
                        # DUCKDB_ERROR_INTERRUPT from the pinned duckdb.h.
                        assert outcome.get("error") == 29, (outcome, error(c.byref(result)))
                        # Lance still held its reservation after duckdb_interrupt set
                        # the flag, so cancellation began while the input was live
                        # (not after DuckDB's aggregate had drained Lance), and no
                        # row was produced.
                        assert after > 0, "Lance had already released when the interrupt was issued"
                        assert outcome["chunks"] == 0, outcome
                        # Cancellation releases the producer before the caller
                        # destroys its result handle.
                        wait_released()
                        print(f"{mode}: interrupted while {after} bytes were reserved; released before destroy")
                        continue

                    watcher = Watcher()
                    assert stream(prepared, c.byref(result)) == 0, error(c.byref(result))
                    assert is_streaming(result)
                    watcher.active.set()
                    chunk = ptr(fetch(result))
                    watcher.active.clear()
                    held = watcher.finish()
                    watcher = None
                    assert chunk, error(c.byref(result))
                    rows = chunk_size(chunk)
                    destroy_chunk(c.byref(chunk))
                    # Lance held tracked state while DuckDB consumed its input,
                    # and DuckDB's aggregate has drained it by the first row:
                    # no Lance reservation outlives the input into the result.
                    assert held > 0, "No live Lance exec reservation during input; aggregate pushdown was not exercised"
                    at_first_row = reserved()
                    assert at_first_row == 0, f"{at_first_row} bytes still reserved at the first row"
                    if mode == "eof":
                        while True:
                            chunk = ptr(fetch(result))
                            if not chunk:
                                break
                            rows += chunk_size(chunk)
                            destroy_chunk(c.byref(chunk))
                        assert not error(c.byref(result))
                        assert rows == ROWS // 2, rows
                    elif mode == "disconnect":
                        # The result owns the client context it still needs.
                        destroy_prepare(c.byref(prepared))
                        disconnect(c.byref(connection))
                        assert not (prepared or connection)
                    elif mode == "database_close":
                        # ...and through it the database.
                        destroy_prepare(c.byref(prepared))
                        disconnect(c.byref(connection))
                        disconnect(c.byref(observer))
                        close(c.byref(db))
                        assert not (prepared or connection or observer or db)
                        assert not closed.is_set(), "The live result must retain the database"
                finally:
                    # Stop every thread that uses these handles before teardown.
                    if consumer is not None:
                        join(consumer, connection)
                    if watcher is not None:
                        watcher.stop.set()
                        join(watcher.thread, watcher.connection)
                        disconnect(c.byref(watcher.connection))
                    destroy(c.byref(result))
                    destroy_prepare(c.byref(prepared))
                    if connection:
                        disconnect(c.byref(connection))
                if mode == "database_close":
                    assert closed.wait(10), "Database teardown did not complete"
                    assert len(close_calls) == 1, close_calls
                    print(f"{mode}: database closed after a query that held {held} bytes")
                elif mode != "interrupt":
                    wait_released()
                    print(f"{mode}: held {held} bytes during input, none at the first row")
    finally:
        if observer:
            disconnect(c.byref(observer))
        close(c.byref(db))

    if not args.database_close:
        child = subprocess.run(
            [sys.executable, __file__, "--library", str(args.library), "--database-close"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert child.returncode == 0, child.stderr
        assert "panicked" not in child.stderr and "Exception ignored" not in child.stderr, child.stderr
        print(child.stdout, end="")


if __name__ == "__main__":
    main()
