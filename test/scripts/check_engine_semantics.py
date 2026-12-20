"""Compare visible results with DuckDB. Only exact, recorded discrepancies are diagnostic."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from check_directory_time_travel import binding_connections


# Observed rows missing from and added to the DuckDB reference, with multiplicity.
# Retire resolved entries with the fix so a recurrence fails the next run.
KNOWN = {
    "float groups": ([], [(8, 1)]),
    "list scan": ([(9,), (13,), (18,)], []),
    "list groups": ([(9, 1), (13, 1), (18, 1)], [(10, 1), (12, 1), (19, 1)]),
    "list negated": ([(10,), (12,), (19,)], []),
    "list join": ([(9,), (9,)], []),
    "list page": ([(9,), (13,)], [(14,), (16,)]),
    "list delete": ([], [(9,), (13,), (18,)]),
    "regex scan": ([(1,), (2,), (3,)], []),
    "regex update": ([(1, "changed"), (2, "changed"), (3, "changed")], [(1, "a"), (2, "b"), (3, "&")]),
    "timestamp text": ([("1969-12-31 23:59:59.123456",)], [("1969-12-31T23:59:59.123456",)]),
    "default values": ([(1, 2, "1970-01-01 00:00:00.124")], [(1, 1, "1970-01-01 00:00:00.123")]),
}


# Use the same family names and row IDs as the Rust kernel reports.
INPUTS = {
    "cast": "bits::UBIGINT::BIT::DOUBLE AS x",
    "narrow": "bits::UBIGINT::BIT::DOUBLE AS x",
    "parse": "s AS x",
    "float": "lhs::UBIGINT::BIT::DOUBLE AS lhs, rhs::UBIGINT::BIT::DOUBLE AS rhs",
    "list": "lhs::INTEGER[] AS lhs, rhs::INTEGER[] AS rhs",
}


# Path observations make plan changes visible without prescribing a particular fix.
def reads():
    for family, target, predicate in [
        ("cast", "BIGINT", "= -2"),
        ("narrow", "TINYINT", "IS NULL"),
        ("parse", "BIGINT", "IS NULL"),
    ]:
        expr = f"TRY_CAST(x AS {target})"
        yield family, "groups", f"SELECT id::BIGINT AS k, max({expr}) AS v, count(*) FROM {{}} GROUP BY k ORDER BY k", "scan"
        yield family, "scan", f"SELECT id FROM {{}} WHERE {expr} {predicate} ORDER BY id", "scan"
    for family in ("float", "list"):
        yield family, "scan", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id", "filter + residual"
        yield family, "groups", "SELECT id::BIGINT AS k, count(*) FROM {} WHERE lhs < rhs GROUP BY k ORDER BY k", "exec"
    yield "list", "negated", "SELECT id FROM {} WHERE NOT (lhs < rhs) ORDER BY id", "filter + residual"
    yield "list", "page", "SELECT id FROM {} WHERE lhs < rhs ORDER BY id LIMIT 2 OFFSET 2", "filter + residual"
    join = "SELECT id FROM {} JOIN (VALUES (9),(9),(14),(14),(10)) t(k) ON id=k WHERE lhs < rhs ORDER BY id"
    yield "list", "join", join, "filter + residual"
    yield "regex", "scan", "SELECT id FROM {} WHERE regexp_matches(s, '[a&&b]') ORDER BY id", "filter"
    yield "timestamp", "text", "SELECT max(ts::VARCHAR) AS formatted FROM {}", "exec"


def scan_path(profile):
    nodes = list(profile["operator"])
    scans = []
    residual = False
    while nodes:
        node = nodes.pop()
        nodes.extend(node.get("children", []))
        residual |= node.get("type") == "FILTER"
        info = node.get("extra_info", {})
        if "Lance Path" in info:
            scans.append(info)
    # All profiled queries use exactly one table. Missing metrics must not
    # look like successful evaluation in DuckDB.
    if len(scans) != 1:
        raise AssertionError(f"expected one Lance scan, got {len(scans)}")
    info = scans[0]
    if int(info.get("Lance Exec IR Bytes", 0)):
        path = "exec"
    elif int(info["Lance Filter Pushdown Fallbacks"]):
        path = "fallback"
    else:
        path = "filter" if int(info["Lance Filter IR Bytes"]) else "scan"
    if residual:
        path += " + residual"
    if info.get("Lance Limit Offset Pushdown") == "true":
        path += " + limit"
    return path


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

    for family, operation, query, previous in reads():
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


def report(results, strict=False):
    seen = set()
    lines = ["### Lance compared with DuckDB", "", "| Query | Status | Execution |", "| --- | --- | --- |"]
    details = []
    failed = []
    for name, native, direct, path in results:
        if name in seen:
            raise AssertionError(f"duplicate comparison: {name}")
        seen.add(name)
        expected, actual = Counter(native), Counter(direct)
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        # The first column orders every multirow result, including duplicate join keys.
        if direct != sorted(direct, key=lambda row: row[0]):
            status = "out of order"
        elif native == direct:
            status = "resolved" if name in KNOWN else "match"
        elif KNOWN.get(name) == (missing, extra):
            status = "known"
        else:
            status = "changed" if name in KNOWN else "new"
        lines.append(f"| {name} | {status} | {path} |")
        if status == "resolved":
            details.append(f"- {name} matches DuckDB. Remove its `KNOWN` entry and keep the query.")
        elif native != direct:
            details.append(f"- {name} missing `{missing}`, extra `{extra}`")
        if status != "match" and (status != "known" or strict):
            failed.append(name)

    # A correct case can silently drop out just as easily as a known failure.
    required = {f"{family} {op}" for family in INPUTS for op in ("scan", "groups")}
    missing_checks = (required | KNOWN.keys()) - seen
    if missing_checks:
        raise AssertionError(f"missing comparisons: {sorted(missing_checks)}")
    summary = "\n".join([*lines, "", *details])
    print(summary)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as output:
            print(summary, file=output)
    if failed:
        raise SystemExit(f"Review the DuckDB comparison for {', '.join(failed)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail on known discrepancies too")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory, binding_connections(args.library) as (sql, _, _):
        report(compare(sql, directory), args.strict)


if __name__ == "__main__":
    main()
