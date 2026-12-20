# Engine semantics

Run these checks from the repository root with the pinned DuckDB and a matching
Lance release build.

```sh
./build/release/test/unittest --test-dir "$PWD" '*engine_semantics*'
cargo test --locked --lib engine_semantics -- --show-output
python3 test/scripts/check_engine_semantics.py --library build/release/src/libduckdb.so
```

## Shared inputs

| File | Operation | Examples |
| --- | --- | --- |
| cast.tsv | TRY_CAST(DOUBLE AS BIGINT) | Halfway values and their neighbors, signed zero, BIGINT limits |
| narrow.tsv | TRY_CAST(DOUBLE AS TINYINT) | Rounding at the limits of an 8-bit signed integer |
| parse.tsv | TRY_CAST(VARCHAR AS BIGINT) | Whitespace, exponents, bases and overflow |
| float.tsv | DOUBLE < DOUBLE | Different NaN signs and payloads, signed zero, infinities |
| list.tsv | INTEGER[] < INTEGER[] | Outer and inner nulls, equal prefixes and different lengths |

The SQL tests validate the `duckdb` column on native DuckDB, then check
storage round trips and extension queries. For casts, one group per ID keeps
a successful MAX from hiding a wrong value in another row. For list ordering,
the direct scan is checked separately below.

The Rust tests run Arrow kernels and DataFusion on the same columns without
Lance. The `arrow` and `datafusion` fields record observations. Their differences
from DuckDB inform pushdown decisions. A raw engine difference alone cannot
tell us whether an extension query is wrong.

The Rust summary compares each engine with its previous observation and reports
`new` (previously matched), `resolved` (now matches) and `changed` (still differs).
Drift is diagnostic. Missing samples, invalid inputs, execution errors and
wrong DuckDB references fail their respective checks. After an upgrade, verify
the reference first, then replay changed cases before updating observations.

## Extension differences

The Test job runs `test/scripts/check_engine_semantics.py` against the built
extension. Read queries compare native tables, unfiltered Lance reads materialized
in DuckDB, and direct scans. Writes run against separate native and Lance tables.
The check detaches and reattaches the Lance namespace before reading all rows.

The following observations at lance-duckdb `6c4f9ae` with DuckDB `a4c9c37`
are tracked in the script's `KNOWN` table. Native DuckDB supplies the reference
on every run.

| Operation | Observed differences |
| --- | --- |
| Integer list ordering | The scan misses IDs 9, 13 and 18. Grouping also selects 10, 12 and 19. Pagination returns different IDs. DELETE leaves three matching rows. |
| Regular expression `[a&&b]` | The scan and UPDATE miss the strings a, b and &. |
| TIMESTAMP to VARCHAR | A pushed MAX returns a T between date and time instead of a space. |
| ADD COLUMN with a default | The old row and the newly inserted row differ in integer rounding and millisecond precision. |

CI reports a known difference only for the recorded missing and extra rows,
including multiplicity. New or changed differences, incorrect order, readback
mismatches and execution errors fail the check. Append `--strict` to fail on
known differences as well.

When a fix makes the results agree, the check reports `resolved`. Remove the
entry in the fix PR to prevent a recurrence from being treated as known. Keep
the query. A partial fix changes the reported rows and needs review.

## Adding cases

Append consecutive IDs and update the counts in the SQL and Rust tests.
Use unquoted tab-separated fields. Lowercase `null` denotes SQL NULL.
`[null]` and `[]` are present lists. For doubles use unsigned IEEE 754 bits.
Encode a DuckDB value with `x::DOUBLE::BIT::UBIGINT` and recover it with
`bits::UBIGINT::BIT::DOUBLE`. A new TSV needs a matching
`test/sql/engine_semantics_<name>.test` and a Rust report with that name.
