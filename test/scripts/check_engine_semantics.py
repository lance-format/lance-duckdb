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


# Use the same family names and row IDs as the Rust kernel reports.
INPUTS = {
    "cast": "bits::UBIGINT::BIT::DOUBLE AS x",
    "narrow": "bits::UBIGINT::BIT::DOUBLE AS x",
    "parse": "s AS x",
    "float": "lhs::UBIGINT::BIT::DOUBLE AS lhs, rhs::UBIGINT::BIT::DOUBLE AS rhs",
    "list": "lhs::INTEGER[] AS lhs, rhs::INTEGER[] AS rhs",
}

# The last field is an observation, not a requirement. A change of strategy
# is worth reviewing even when the extension still returns the correct rows.
GROUP_CAST = "SELECT id::BIGINT AS k, max(TRY_CAST(x AS %s)) AS v, count(*) FROM {} GROUP BY k ORDER BY k"
READS = [
    ("cast", "groups", GROUP_CAST % "BIGINT", "scan"),
    ("narrow", "groups", GROUP_CAST % "TINYINT", "scan"),
    ("parse", "groups", GROUP_CAST % "BIGINT", "scan"),
    ("float", "scan", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id", "filter"),
    ("list", "scan", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id", "filter"),
    ("list", "groups", "SELECT id::BIGINT AS k, count(*) FROM {} WHERE lhs < rhs GROUP BY k ORDER BY k", "exec"),
    ("list", "page", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id LIMIT 2 OFFSET 2", "filter"),
    ("regex", "scan", "SELECT id FROM {} WHERE regexp_matches(s, '[a&&b]') ORDER BY id", "filter"),
    ("timestamp", "text", "SELECT max(ts::VARCHAR) AS formatted FROM {}", "exec"),
]


def scan_path(profile):
    nodes = list(profile["operator"])
    scans = []
    while nodes:
        node = nodes.pop()
        nodes.extend(node.get("children", []))
        info = node.get("extra_info", {})
        if "Lance Path" in info:
            scans.append(info)
    # All profiled queries use exactly one table. Missing metrics must not
    # look like successful evaluation in DuckDB.
    if len(scans) != 1:
        raise AssertionError(f"expected one Lance scan, got {len(scans)}")
    info = scans[0]
    if int(info.get("Lance Exec IR Bytes", 0)):
        return "exec"
    if int(info["Lance Filter Pushdown Fallbacks"]):
        return "fallback"
    return "filter" if int(info["Lance Filter IR Bytes"]) else "scan"


def compare(sql, directory):
    escaped = directory.replace("'", "''")
    profile = Path(directory) / "profile.json"

    def rows(query, trace=False):
        # Capture the plan of this execution. Wrapping the query in a list
        # aggregate to collect rows could itself change the pushdown decision.
        if trace:
            profile.unlink(missing_ok=True)
            sql("PRAGMA enable_profiling='json'")
            sql(f"SET profiling_output='{escaped}/profile.json'")
        sql(f"CREATE OR REPLACE TEMP TABLE result_rows AS {query}")
        if trace:
            sql("PRAGMA disable_profiling")
        sql(f"COPY result_rows TO '{escaped}/rows.json' (FORMAT JSON, ARRAY)")
        return [tuple(row.values()) for row in json.loads((Path(directory) / "rows.json").read_text())]

    sql("SET threads=1")
    sql("SET profiling_coverage='ALL'")
    attach = f"ATTACH '{escaped}/store' AS ns (TYPE lance)"
    sql(attach)
    fixtures = Path(__file__).resolve().parents[1] / "data" / "semantics"
    if {p.stem for p in fixtures.glob("*.tsv")} != set(INPUTS):
        raise AssertionError("every shared fixture needs an extension input")
    for family, projection in INPUTS.items():
        path = str(fixtures / f"{family}.tsv").replace("'", "''")
        sql(
            f"""CREATE TEMP TABLE {family}_src AS SELECT id::INTEGER AS id, {projection}
                FROM read_csv('{path}', delim='\\t', header=true, quote='', nullstr='null', all_varchar=true)"""
        )
    sql("CREATE TEMP TABLE regex_src AS SELECT * FROM (VALUES (1,'a'),(2,'b'),(3,'&'),(4,'c'),(5,NULL)) t(id,s)")
    sql("CREATE TEMP TABLE timestamp_src AS SELECT TIMESTAMP '1969-12-31 23:59:59.123456' AS ts")
    for family in (*INPUTS, "regex", "timestamp"):
        sql(f"CREATE TABLE ns.main.{family}_data AS FROM {family}_src")
        sql(f"CREATE TEMP TABLE {family}_readback AS FROM ns.main.{family}_data")

    for family, operation, query, previous in READS:
        name = f"{family} {operation}"
        native = rows(query.format(f"{family}_src"))
        readback = rows(query.format(f"{family}_readback"))
        if readback != native:
            raise AssertionError(f"{name} storage round trip: {native=} {readback=}")
        direct = rows(query.format(f"ns.main.{family}_data"), trace=True)
        path = scan_path(json.loads(profile.read_text()))
        yield name, native, direct, path if path == previous else f"{previous} -> {path}"

    for pairs, strings, defaults in [
        ("list_src", "regex_src", "defaults_src"),
        ("ns.main.list_data", "ns.main.regex_data", "ns.main.defaults_data"),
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
        ("regex update", "regex", "id, s"),
        ("default values", "defaults", "id, v, t"),
    ]:
        sql(f"CREATE OR REPLACE TEMP TABLE after_write AS FROM ns.main.{family}_data")
        query = f"SELECT {columns} FROM {{}} ORDER BY id"
        yield name, rows(query.format(f"{family}_src")), rows(query.format("after_write")), "reattach"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail on known discrepancies too")
    args = parser.parse_args()
    seen = set()
    report = ["### Lance compared with DuckDB"]
    failed = False
    with tempfile.TemporaryDirectory() as directory, binding_connections(args.library) as (sql, _, _):
        for name, native, direct, path in compare(sql, directory):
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
            report.append(f"- {name}: {status} ({path})")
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
