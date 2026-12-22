"""Reference and index DDL must use the selected directory table."""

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
            for statement in (
                "ALTER TABLE t DROP BRANCH 'victim'",
                "ALTER TABLE t CREATE BRANCH 'mine'",
                "ALTER TABLE t CREATE TAG 'pin' FROM BRANCH 'victim' AT VERSION 1",
                "ALTER TABLE t CREATE TAG 'root_pin' AT VERSION 1",
                'DROP INDEX by_id ON "t"',
                'CREATE INDEX other_idx ON "t" (id) USING BTREE',
                'SHOW INDEXES ON "t"',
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
            # A different table at the new location and a search-path fallback
            # to second_ns would both redirect the original DDL.
            (root / "empty" / "data").mkdir(parents=True)
            for cwd in ("second", "empty"):
                os.chdir(root / cwd)
                # Both discovery and the actual dataset open use the original
                # directory, even if the working directory changes in between.
                assert sql("SELECT id FROM relative_ns.main.t", 1) == [11]
                reject_changes("attachment changed location")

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
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
