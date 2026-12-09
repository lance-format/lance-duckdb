"""Stored defaults must be published with their column in one Lance version."""

from __future__ import annotations

import argparse
import ctypes as c
import stat
import tempfile
from pathlib import Path


class Result(c.Structure):
    _fields_ = [
        ("columns", c.c_uint64),
        ("rows", c.c_uint64),
        ("changed", c.c_uint64),
        ("data", c.c_void_p),
        ("error", c.c_void_p),
        ("internal", c.c_void_p),
    ]


def connect(library: Path):
    lib = c.CDLL(str(library.resolve()))
    ptr = c.c_void_p

    def bind(name, result, *args):
        function = getattr(lib, "duckdb_" + name)
        function.restype, function.argtypes = result, args
        return function

    database, connection = ptr(), ptr()
    assert bind("open", c.c_int, c.c_char_p, c.POINTER(ptr))(None, c.byref(database)) == 0
    assert bind("connect", c.c_int, ptr, c.POINTER(ptr))(database, c.byref(connection)) == 0
    query = bind("query", c.c_int, ptr, c.c_char_p, c.POINTER(Result))
    error = bind("result_error", c.c_char_p, c.POINTER(Result))
    destroy = bind("destroy_result", None, c.POINTER(Result))

    def sql(statement):
        result = Result()
        try:
            if query(connection, statement.encode(), c.byref(result)):
                raise RuntimeError((error(c.byref(result)) or b"").decode())
        finally:
            destroy(c.byref(result))

    return sql, lambda: (
        bind("disconnect", None, c.POINTER(ptr))(c.byref(connection)),
        bind("close", None, c.POINTER(ptr))(c.byref(database)),
    )


def manifests(dataset: Path) -> list[Path]:
    return sorted((dataset / "_versions").glob("*.manifest"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    sql, close = connect(parser.parse_args().library)
    try:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "ns"
            root.mkdir()
            sql(f"ATTACH '{root}' AS ns (TYPE lance)")
            sql("CREATE TABLE ns.t AS SELECT 11::BIGINT AS id")
            sql("ALTER TABLE ns.t ADD COLUMN weight INTEGER DEFAULT 42")

            # Exact inverse of the recorded split_default observation: no version
            # may carry the new field without its stored default.
            versions = manifests(root / "t.lance")
            assert len(versions) == 2, [path.name for path in versions]
            for path in versions:
                content = path.read_bytes()
                if b"weight" in content:
                    assert b"duckdb_default_expr" in content, path.name
                    assert b"42" in content, path.name

            sql("CREATE TABLE ns.created (id INTEGER, w INTEGER DEFAULT 42)")
            created = manifests(root / "created.lance")
            assert len(created) == 1, [path.name for path in created]
            assert b"duckdb_default_expr" in created[0].read_bytes()
            sql("INSERT INTO ns.created (id) VALUES (1)")

            # A failed native schema change must surface its error and publish
            # nothing; there is no second best-effort commit left to swallow.
            versions_dir = root / "t.lance" / "_versions"
            before = len(manifests(root / "t.lance"))
            mode = versions_dir.stat().st_mode
            versions_dir.chmod(mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
            try:
                try:
                    sql("ALTER TABLE ns.t ADD COLUMN blocked INTEGER DEFAULT 7")
                except RuntimeError as exc:
                    assert "Failed to add column to Lance dataset" in str(exc), str(exc)
                else:
                    raise AssertionError("alter succeeded with an unwritable _versions directory")
            finally:
                versions_dir.chmod(mode)
            assert len(manifests(root / "t.lance")) == before
    finally:
        close()
    print("add column default atomicity: ok")


if __name__ == "__main__":
    main()
