# Engine semantics

These cases isolate two operations used in pushdown decisions. `cast.tsv`
stores the unsigned IEEE 754 bits of each `DOUBLE` input to
`TRY_CAST(... AS BIGINT)`. To inspect case 4 in DuckDB, run
`SELECT 13833706975393952563::UBIGINT::BIT::DOUBLE` to recover `-1.7`.
To encode a value, use `x::DOUBLE::BIT::UBIGINT`.

`list.tsv` compares `INTEGER[]` columns with `<`.
Use lowercase `null` for SQL NULL. A list containing a null element
(`[null]`) and an empty list (`[]`) are both present values.

Run both checks from the repository root with a matching release build.

```sh
./build/release/test/unittest --test-dir "$PWD" '*engine_semantics*'
cargo test --locked --lib engine_semantics -- --show-output
```

Run the SQL tests first to check the `duckdb` column against the pinned
DuckDB. A mismatch fails CI. After a DuckDB upgrade, replay each failing
case in native DuckDB and review the new behavior before updating the
reference. The Rust tests alone cannot detect a change in DuckDB.

The Rust job compares each Arrow kernel and DataFusion in-memory result
with its recorded `arrow` or `datafusion` value. Its summary classifies
changes relative to the current `duckdb` column.

- `new` means the previous result matched and the current result differs.
- `resolved` means the current result now matches.
- `changed` means the result changed but still differs.

These changes alone do not fail CI. Replay each case before updating its
observation. Review affected pushdowns and verify the extension end to end
before enabling a newly matching operation. Invalid fixtures and execution
errors fail their respective checks.

Append new cases with the next integer ID and update the coverage checks in
both suites. Keep fields unquoted and tab-separated, with one case per line.
