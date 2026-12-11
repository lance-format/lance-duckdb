"""Generate the branch-catalog test fixture.

Produces ``test/data/branch_catalog_fixture.lance``: a dataset whose main branch
has versions 1..2, a ``dev`` branch with four metadata keys (one value
containing a tab and a newline, plus a key and a value containing an embedded
NUL), and a nested ``feature/new-model`` branch with one metadata key. Branch
metadata is set through Lance's full-replacement API so the fixture does not
depend on any SQL mutation syntax.

The sqllogic test at ``test/sql/branch_catalog.test`` reads from this directory.

Usage
-----

::

    uv run --with pylance==15.0.0 --with pyarrow \\
        python test/scripts/gen_branch_catalog_fixture.py

Delete ``test/data/branch_catalog_fixture.lance`` first for a clean run.
"""

from __future__ import annotations

import pathlib
import shutil

import lance
import pyarrow as pa


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "test" / "data" / "branch_catalog_fixture.lance"


def main() -> None:
    if OUT_PATH.exists():
        shutil.rmtree(OUT_PATH)
    path = str(OUT_PATH)

    lance.write_dataset(pa.table({"id": [1]}), path)
    ds = lance.write_dataset(pa.table({"id": [2]}), path, mode="overwrite")
    ds.create_branch("dev")
    ds.create_branch("feature/new-model", ("dev", None))
    ds.branches.replace_metadata(
        "dev",
        {
            "owner": "etl",
            "stage": "dev",
            "note": "line1\tline2\nnext",
            "nul\0key": "before\0after",
        },
    )
    ds.branches.replace_metadata("feature/new-model", {"stage": "replaced"})


if __name__ == "__main__":
    main()
