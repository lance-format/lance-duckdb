"""Branch DDL must use the selected table and parent branch."""

import argparse
import os
import tempfile
from pathlib import Path

from check_directory_time_travel import binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    with binding_connections(parser.parse_args().library) as (sql, _, _), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        original = Path.cwd()

        def reject_changes(message):
            for action in ("DROP BRANCH 'victim'", "CREATE BRANCH 'mine'"):
                try:
                    sql(f"ALTER TABLE t {action}")
                except RuntimeError as err:
                    assert message in str(err), err
                else:
                    raise AssertionError(action)

        try:
            for name, marker in (("first", 11), ("second", 91)):
                directory = root / name / "data"
                directory.mkdir(parents=True)
                sql(f"ATTACH '{directory}' AS {name}_ns (TYPE lance)")
                sql(f"CREATE TABLE {name}_ns.main.t AS SELECT {marker} AS id")
                sql(f"ALTER TABLE {name}_ns.main.t CREATE BRANCH 'victim'")
            os.chdir(root / "first")
            sql("ATTACH './data' AS relative_ns (TYPE lance)")
            sql("SET search_path = 'relative_ns.main,second_ns.main'")
            # A different table at the new location and a search-path fallback
            # to second_ns would both redirect the original ALTER.
            (root / "empty" / "data").mkdir(parents=True)
            for cwd in ("second", "empty"):
                os.chdir(root / cwd)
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
            broken.unlink()
            assert sql(
                "SELECT count(*) FROM lance_branches('first_ns.t') WHERE branch = 'child' AND parent_branch = 'victim'",
                1,
            ) == [1]
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
