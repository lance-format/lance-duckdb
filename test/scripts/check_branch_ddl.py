"""Reference, index and maintenance DDL must use the selected directory table."""

import argparse
import ctypes as c
import os
import tempfile
from pathlib import Path

from check_directory_time_travel import Result, binding_connections


def query_kv(library, client, statement):
    lib = c.CDLL(str(library.resolve()))
    query = lib.duckdb_query
    query.restype, query.argtypes = c.c_int, (c.c_void_p, c.c_char_p, c.POINTER(Result))
    error = lib.duckdb_result_error
    error.restype, error.argtypes = c.c_char_p, (c.POINTER(Result),)
    row_count = lib.duckdb_row_count
    row_count.restype, row_count.argtypes = c.c_uint64, (c.POINTER(Result),)
    value_varchar = lib.duckdb_value_varchar
    value_varchar.restype, value_varchar.argtypes = c.c_void_p, (c.POINTER(Result), c.c_uint64, c.c_uint64)
    free_mem = lib.duckdb_free
    free_mem.restype, free_mem.argtypes = None, (c.c_void_p,)
    destroy = lib.duckdb_destroy_result
    destroy.restype, destroy.argtypes = None, (c.POINTER(Result),)

    result = Result()
    try:
        if query(client, statement.encode(), c.byref(result)):
            raise RuntimeError(error(c.byref(result)).decode())
        rows = {}
        for row in range(row_count(c.byref(result))):
            k_ptr = value_varchar(c.byref(result), 0, row)
            v_ptr = value_varchar(c.byref(result), 1, row)
            try:
                rows[c.string_at(k_ptr).decode()] = c.string_at(v_ptr).decode()
            finally:
                free_mem(k_ptr)
                free_mem(v_ptr)
        return rows
    finally:
        destroy(c.byref(result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    library = parser.parse_args().library.resolve()
    with binding_connections(library) as (sql, writer, _), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        original = Path.cwd()

        def reject_changes(message):
            for statement in (
                "ALTER TABLE t DROP BRANCH 'victim'",
                "ALTER TABLE t CREATE BRANCH 'mine'",
                "ALTER TABLE t CREATE TAG 'pin' FROM BRANCH 'victim' AT VERSION 1",
                "ALTER TABLE t CREATE TAG 'root_pin' AT VERSION 1",
                'DROP INDEX by_id ON "t"',
                'CREATE INDEX other_idx ON "t" (id) USING BTREE',
                'SHOW INDEXES ON "t"',
                "OPTIMIZE t",
                "VACUUM LANCE t WITH (older_than_seconds = 0)",
                "SHOW MAINTENANCE ON t",
                "SHOW MAINTENANCE ON 't'",
                "ALTER TABLE t SET AUTO_CLEANUP WITH (interval = 1, older_than = '1d')",
                "ALTER TABLE t UNSET AUTO_CLEANUP",
                "ALTER TABLE t OPTIMIZE INDEXES",
                "ALTER INDEX by_id ON t OPTIMIZE",
            ):
                try:
                    sql(statement)
                except RuntimeError as err:
                    assert message in str(err), err
                else:
                    raise AssertionError(statement)

        try:
            for name, marker in (("first", 11), ("second", 91)):
                directory = root / name / "data"
                directory.mkdir(parents=True)
                sql(f"ATTACH '{directory}' AS {name}_ns (TYPE lance)")
                sql(f"CREATE TABLE {name}_ns.main.t AS SELECT {marker} AS id")
                sql(f"ALTER TABLE {name}_ns.main.t CREATE BRANCH 'victim'")
            sql("CREATE INDEX by_id ON second_ns.main.t (id) USING BTREE")
            os.chdir(root / "first")
            sql("ATTACH './data' AS relative_ns (TYPE lance)")
            sql("SET search_path = 'relative_ns.main,second_ns.main'")
            sql("PREPARE prep_show_rel AS SELECT * FROM __lance_show_auto_cleanup('relative_ns.main.t', true)")
            sql("PREPARE prep_compact_rel AS SELECT * FROM __lance_compact_files('relative_ns.main.t', '{}', true)")
            # A different table at the new location and a search-path fallback
            # to second_ns would both redirect the original DDL.
            (root / "empty" / "data").mkdir(parents=True)
            for cwd in ("second", "empty"):
                os.chdir(root / cwd)
                # Both discovery and the actual dataset open use the original
                # directory, even if the working directory changes in between.
                assert sql("SELECT id FROM relative_ns.main.t", 1) == [11]
                reject_changes("attachment changed location")
                for stmt in ("EXECUTE prep_show_rel", "EXECUTE prep_compact_rel"):
                    try:
                        sql(stmt)
                    except RuntimeError as err:
                        assert "attachment changed location" in str(err), err
                    else:
                        raise AssertionError(stmt)
            sql("DEALLOCATE prep_show_rel")
            sql("DEALLOCATE prep_compact_rel")

            if os.name == "posix":
                # A colon in a local directory name does not make it a URI.
                for parent in ("first", "second"):
                    (root / parent / "x:").symlink_to(".", target_is_directory=True)
                os.chdir(root / "first")
                sql("ATTACH './x://data' AS colon_ns (TYPE lance)")
                sql("SET search_path = 'colon_ns.main,second_ns.main'")
                os.chdir(root / "second")
                assert sql("SELECT id FROM colon_ns.main.t", 1) == [11]
                reject_changes("attachment changed location")

            # The first attachment lists t but cannot open it on a cold lookup.
            os.chdir(root / "first")
            sql("ATTACH './data' AS cold (TYPE lance)")
            sql("SET search_path = 'cold.main,second_ns.main'")
            manifest = next(Path("data/t.lance/_versions").glob("*.manifest"))
            original_manifest = manifest.read_bytes()
            try:
                manifest.write_bytes(b"unreadable")
                reject_changes("Failed to open Lance directory table")
            finally:
                manifest.write_bytes(original_manifest)

            # A genuine miss still allows DuckDB to resolve the next table.
            sql(f"ATTACH '{root / 'empty' / 'data'}' AS missing (TYPE lance)")
            sql("SET search_path = 'missing.main,second_ns.main'")
            assert sql("SELECT max(version) FROM lance_versions('second_ns.main.t')", 1) == [2]
            sql('DROP INDEX by_id ON "t"')
            assert sql("SELECT max(version) FROM lance_versions('second_ns.main.t')", 1) == [3]
            sql("ALTER TABLE t CREATE BRANCH 'fallback'")
            assert sql("SELECT id FROM second_ns.t AT (VERSION => 'branch:fallback')", 1) == [91]
            sql("ALTER TABLE t DROP BRANCH 'fallback'")

            for name, marker in (("first", 11), ("second", 91)):
                assert sql(f"SELECT id FROM {name}_ns.main.t AT (VERSION => 'branch:victim')", 1) == [marker]
                assert sql(f"SELECT count(*) FROM lance_branches('{name}_ns.main.t')", 1) == [1]

            # Creating from a known parent must not read an unrelated branch.
            broken = root / "first/data/t.lance/_refs/branches/unrelated.json"
            broken.write_bytes(b"unreadable")
            sql("ALTER TABLE first_ns.t CREATE BRANCH 'child' FROM BRANCH 'victim'")
            sql("ALTER TABLE first_ns.t CREATE TAG 'pin' FROM BRANCH 'victim' AT VERSION 1")
            broken.unlink()
            try:
                sql("ALTER TABLE first_ns.t CREATE TAG 'pin' AT VERSION 1")
            except RuntimeError as err:
                assert "already exists" in str(err) and "may have completed" not in str(err), err
            else:
                raise AssertionError("replaced an existing tag")
            assert sql("SELECT count(*) FROM lance_tags('first_ns.t') WHERE tag = 'pin' AND branch = 'victim'", 1) == [
                1
            ]
            assert sql(
                "SELECT count(*) FROM lance_branches('first_ns.t') WHERE branch = 'child' AND parent_branch = 'victim'",
                1,
            ) == [1]

            # A retained manifest alone cannot authorize a new tag.
            broken.with_name("child.json").unlink()
            try:
                sql("ALTER TABLE first_ns.t CREATE TAG 'orphan' FROM BRANCH 'child' AT VERSION 1")
            except RuntimeError as err:
                assert "does not exist" in str(err) and "may have completed" not in str(err), err
            else:
                raise AssertionError("created a tag on a missing branch")
            assert sql("SELECT count(*) FROM lance_tags('first_ns.t') WHERE tag = 'orphan'", 1) == [0]

            # When both an attached table and a real relative directory share
            # the name 'docs', string lookup picks the table while './docs' and
            # explicit is_table = false select the relative directory, even
            # with plan serialization enabled.
            dual = root / "dual"
            (dual / "ns").mkdir(parents=True)
            os.chdir(dual)
            sql(f"ATTACH '{dual / 'ns'}' AS dual_ns (TYPE lance)")
            sql("CREATE TABLE dual_ns.main.docs AS SELECT 1 AS id")
            sql("COPY (SELECT 2 AS id) TO './docs' (FORMAT lance, mode 'overwrite')")
            sql("USE dual_ns")
            sql("USE dual_ns", client=writer)
            sql("SET debug_verify_serializer = true")
            sql("SET debug_verify_serializer = true", client=writer)
            sql("ALTER TABLE 'docs' SET AUTO_CLEANUP WITH (interval = 11, older_than = '1d')")
            sql("ALTER TABLE './docs' SET AUTO_CLEANUP WITH (interval = 22, older_than = '2d')")
            assert query_kv(library, writer, "SHOW MAINTENANCE ON 'docs'")["interval"] == "11"
            assert query_kv(library, writer, "SHOW MAINTENANCE ON './docs'")["interval"] == "22"
            assert (
                query_kv(library, writer, "SELECT * FROM __lance_show_auto_cleanup('docs', true)")["interval"] == "11"
            )
            assert (
                query_kv(library, writer, "SELECT * FROM __lance_show_auto_cleanup('docs', false)")["interval"] == "22"
            )
            assert sql(
                "SELECT CAST(value AS BIGINT) FROM lance_config('dual_ns.main.docs') WHERE key = 'lance.auto_cleanup.interval'",
                1,
            ) == [11]
            assert sql(
                "SELECT CAST(value AS BIGINT) FROM lance_config('./docs') WHERE key = 'lance.auto_cleanup.interval'",
                1,
            ) == [22]
            sql("RESET debug_verify_serializer")
            sql("RESET debug_verify_serializer", client=writer)
            sql("USE memory")
            sql("USE memory", client=writer)
            sql("DETACH dual_ns")
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
