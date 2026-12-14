"""A relative directory attachment must not redirect branch DDL after chdir."""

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
                for action in ("DROP BRANCH 'victim'", "CREATE BRANCH 'mine'"):
                    try:
                        sql(f"ALTER TABLE t {action}")
                    except RuntimeError as err:
                        assert "attachment changed location" in str(err), err
                    else:
                        raise AssertionError(action)
            for name, marker in (("first", 11), ("second", 91)):
                assert sql(f"SELECT id FROM {name}_ns.main.t AT (VERSION => 'branch:victim')", 1) == [marker]
                assert sql(f"SELECT count(*) FROM lance_branches('{name}_ns.main.t')", 1) == [1]
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
