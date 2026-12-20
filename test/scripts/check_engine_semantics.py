"""Compare visible results with DuckDB. Only exact, recorded discrepancies are diagnostic."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from check_directory_time_travel import binding_connections


# Observed rows missing from and added to the DuckDB reference, with multiplicity.
# A fix can land independently. Remove its entry once it is reported as resolved.
KNOWN = {
    "list scan": ([(9,), (13,), (18,)], []),
    "list groups": ([(9, 1), (13, 1), (18, 1)], [(10, 1), (12, 1), (19, 1)]),
    "list page": ([(9,), (13,)], [(14,), (16,)]),
    "list delete": ([], [(9,), (13,), (18,)]),
    "regex scan": ([(1,), (2,), (3,)], []),
    "regex update": ([(1, "changed"), (2, "changed"), (3, "changed")], [(1, "a"), (2, "b"), (3, "&")]),
    "timestamp text": ([("1969-12-31 23:59:59.123456",)], [("1969-12-31T23:59:59.123456",)]),
    "default values": ([(1, 2, "1970-01-01 00:00:00.124")], [(1, 1, "1970-01-01 00:00:00.123")]),
}


def difference(native, direct):
    expected, actual = Counter(native), Counter(direct)
    return list((expected - actual).elements()), list((actual - expected).elements())


def compare(sql, directory):
    escaped = directory.replace("'", "''")

    def rows(query):
        # Materialize the original query before exporting it. Adding a list
        # aggregate to collect rows could itself change the pushdown decision.
        sql(f"CREATE OR REPLACE TEMP TABLE result_rows AS {query}")
        sql(f"COPY result_rows TO '{escaped}/rows.json' (FORMAT JSON, ARRAY)")
        return [tuple(row.values()) for row in json.loads((Path(directory) / "rows.json").read_text())]

    sql("SET threads=1")
    attach = f"ATTACH '{escaped}/store' AS ns (TYPE lance)"
    sql(attach)
    fixture = Path(__file__).resolve().parents[1] / "data" / "semantics" / "list.tsv"
    path = str(fixture).replace("'", "''")
    sql(
        f"""CREATE TEMP TABLE list_src AS SELECT id, lhs, rhs
        FROM read_csv('{path}', delim='\\t', header=true, nullstr='null', auto_detect=false,
            columns={{'id':'INTEGER','lhs':'INTEGER[]','rhs':'INTEGER[]',
                     'duckdb':'BOOLEAN','arrow':'BOOLEAN','datafusion':'BOOLEAN'}})"""
    )
    sql("CREATE TEMP TABLE text_src AS SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'&'),(4,'c'),(5,NULL)) t(id,s)")
    sql("CREATE TEMP TABLE time_src AS SELECT TIMESTAMP '1969-12-31 23:59:59.123456' AS ts")
    for family in ("list", "text", "time"):
        sql(f"CREATE TABLE ns.main.{family}_data AS FROM {family}_src")
        sql(f"CREATE TEMP TABLE {family}_readback AS FROM ns.main.{family}_data")

    for name, family, query in [
        ("list scan", "list", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id"),
        ("list groups", "list", "SELECT id::BIGINT AS k, count(*) FROM {} WHERE lhs < rhs GROUP BY k ORDER BY k"),
        ("list page", "list", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id LIMIT 2 OFFSET 2"),
        ("regex scan", "text", "SELECT id FROM {} WHERE regexp_matches(s, '[a&&b]') ORDER BY id"),
        ("timestamp text", "time", "SELECT max(ts::VARCHAR) AS formatted FROM {}"),
    ]:
        native = rows(query.format(f"{family}_src"))
        readback = rows(query.format(f"{family}_readback"))
        if readback != native:
            raise AssertionError(f"{name} storage round trip: {native=} {readback=}")
        yield name, native, rows(query.format(f"ns.main.{family}_data"))

    for pairs, strings, defaults in [
        ("list_src", "text_src", "defaults_src"),
        ("ns.main.list_data", "ns.main.text_data", "ns.main.defaults_data"),
    ]:
        sql(f"DELETE FROM {pairs} WHERE lhs < rhs")
        sql(f"UPDATE {strings} SET s='changed' WHERE regexp_matches(s, '[a&&b]')")
        sql(f"CREATE TABLE {defaults} AS SELECT 1 AS id")
        sql(f"ALTER TABLE {defaults} ADD COLUMN v INTEGER DEFAULT 1.5")
        sql(f"ALTER TABLE {defaults} ADD COLUMN t TIMESTAMP_MS DEFAULT TIMESTAMP '1970-01-01 00:00:00.123999'")
        sql(f"INSERT INTO {defaults}(id) VALUES (2)")

    sql("DETACH ns")
    sql(attach)
    for name, family, columns in [
        ("list delete", "list", "id"),
        ("regex update", "text", "id, s"),
        ("default values", "defaults", "id, v, t"),
    ]:
        sql(f"CREATE OR REPLACE TEMP TABLE after_write AS FROM ns.main.{family}_data")
        query = f"SELECT {columns} FROM {{}} ORDER BY id"
        yield name, rows(query.format(f"{family}_src")), rows(query.format("after_write"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail on known discrepancies too")
    args = parser.parse_args()
    seen = set()
    report = ["### Lance compared with DuckDB"]
    failed = False
    with tempfile.TemporaryDirectory() as directory, binding_connections(args.library) as (sql, _, _):
        for name, native, direct in compare(sql, directory):
            if name in seen:
                raise AssertionError(f"duplicate comparison: {name}")
            seen.add(name)
            missing, extra = difference(native, direct)
            # Each multirow query has a unique ascending key in its first column.
            # Even a known missing row must not conceal a change in ordering.
            if direct != sorted(direct, key=lambda row: row[0]):
                raise AssertionError(f"{name} rows out of order: {direct}")
            if native == direct:
                status = "resolved" if name in KNOWN else "match"
            elif KNOWN.get(name) == (missing, extra):
                status = "known"
                failed |= args.strict
            else:
                status = "changed" if name in KNOWN else "new"
                failed = True
            report.append(f"- {name}: {status}")
            if native != direct:
                report.append(
                    f"  - Missing `{missing}` / extra `{extra}`" if missing or extra else "  - Row order differs"
                )
    summary = "\n".join(report)
    print(summary)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as output:
            print(summary, file=output)
    if not seen or KNOWN.keys() - seen:
        raise AssertionError(f"missing comparisons: {KNOWN.keys() - seen}")
    if failed:
        raise SystemExit("Lance results differ from DuckDB. See the comparison report above.")


if __name__ == "__main__":
    main()
