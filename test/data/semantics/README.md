# Cross-engine SQL compatibility

Keep DuckDB query results stable as the extension changes how it uses
Arrow, DataFusion and Lance. The same fixture name and row ID connect
the **Rust checks** and **Test** job summaries.

For example, row 8 in `float.tsv` compares two NaNs with different payloads.
DuckDB says the first is not less than the second. Arrow and DataFusion
return true. Check both `float scan` and `float groups` before changing
pushdown. The scan can return the right rows while the aggregate includes
an extra group.

## Run locally

Use the pinned DuckDB and a matching extension build from the repository root.

```sh
./build/release/test/unittest --test-dir "$PWD" '*engine_semantics*'
cargo test --locked --lib engine_semantics -- --show-output
python3 test/scripts/check_engine_semantics.py --library build/release/src/libduckdb.so
```

## What must agree

| Fixture | Native DuckDB operation | What to check through Lance |
| --- | --- | --- |
| cast.tsv | TRY_CAST(DOUBLE AS BIGINT) | Rounding around halfway values, a filter on −2, grouped results and overflow |
| narrow.tsv | TRY_CAST(DOUBLE AS TINYINT) | Rounding at the 8-bit limits, rows selected by IS NULL and grouped results |
| parse.tsv | TRY_CAST(VARCHAR AS BIGINT) | Whitespace, exponents, bases, overflow, IS NULL and grouped results |
| float.tsv | DOUBLE < DOUBLE | Signed zeros, NaN signs and payloads in scans and grouped filters |
| list.tsv | INTEGER[] < INTEGER[] | Outer and inner nulls, equal prefixes, groups, negation, pagination, duplicate join keys and DELETE |

SQLLogicTest checks the recorded `duckdb` field against native SQL. It also
checks round trips, including double bit patterns, and exercises direct
queries. List equality stays in a DuckDB FILTER with zero Lance filter IR
bytes. The positive pushdown controls use integer ID equality and grouping
by a widened integer key.

The [comparison script](../../scripts/check_engine_semantics.py) runs each
read on a native table, an unfiltered Lance read materialized in DuckDB
and a direct scan. Grouping by ID exposes values that a single MAX or
COUNT could hide. The script also checks regex matching, timestamp
formatting, and the contents of tables after DELETE, UPDATE and ADD COLUMN.
It detaches and reattaches the namespace before checking writes.

## Reading the reports

The Rust job runs Arrow kernels and DataFusion independently of Lance.
It lists IDs that differ from DuckDB. If an observation differs from the
recorded `arrow` or `datafusion` field, it reports `new` (previously matched),
`resolved` (now matches) or `changed` (still differs). These are diagnostic.
A downstream difference can be harmless when DuckDB evaluates the expression.

The Test job profiles the same execution that produces each direct result.
`scan` means no filter or aggregate IR was observed, `filter` indicates
Filter IR, `exec` indicates Exec IR and `fallback` indicates a reported
runtime filter fallback. The suffixes `residual` and `limit` identify a
DuckDB FILTER node and reported LIMIT/OFFSET pushdown. These signals describe
the plan as a whole. They cannot prove which individual subexpressions ran
in Lance. An arrow shows a change from the observed plan. Inspect the change
even if the result still matches. Writes report `reattach` instead of a plan.

## Reviewing changes

| Change | Action |
| --- | --- |
| Pinned DuckDB changes | Verify failing reference values in native SQL before updating the `duckdb` column. Rerun both other checks. |
| Arrow or DataFusion changes | Review the listed IDs and their extension queries. Update only verified engine observations. Matching examples alone cannot justify expanding pushdown. |
| Lance or the extension changes | Compare rows and paths. Preserve the raw observations unless those engines changed too. Review deliberate plan changes in `reads()`. |
| An extension discrepancy disappears | Delete its `KNOWN` entry in the same PR. Keep the query and fixture so a recurrence fails CI. |

`KNOWN` records only the missing and extra rows for a particular query,
including duplicate counts. Native DuckDB supplies the reference on each run.
Only an exact known difference passes by default. Use `--strict` to fail
on those differences too. New or changed differences, incorrect ordering,
missing checks, execution errors and readback mismatches fail CI. A resolved
entry also fails until removed. Review partial fixes against the remaining
row differences before narrowing an entry.

## Adding a case

Append consecutive IDs and update the SQL and Rust counts. Use unquoted
tab-separated fields and lowercase `null` for SQL NULL. Both `[null]` and
`[]` are present lists. Encode doubles using `x::DOUBLE::BIT::UBIGINT` and
recover them using `bits::UBIGINT::BIT::DOUBLE`.

For a new TSV, add a matching `test/sql/engine_semantics_<name>.test`, a Rust
report with the same name, and an input projection plus scan and grouped
queries in the comparison script. Start with strict agreement. Include the
smallest input that distinguishes the two behaviors.
