# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

### Added

- Attached Lance tables support DuckDB's `AT` clause: `AT (VERSION => n)` reads Lance version `n`, and `AT (TIMESTAMP => ts)` reads the newest version committed at or before `ts`. Previously both failed with `Catalog type does not support time travel`.
- `array_has_any` / `array_has_all` (and their `list_has_any` / `list_has_all` aliases) on `LIST` columns are now pushed down to Lance, where a `LABEL_LIST` index turns them into an index query instead of a scan.
- `lance_versions(...)` and `lance_tags(...)` list the versions and tags of a dataset path or an attached table.
- `lance_fts` and `lance_hybrid_search` now push scalar-function predicates (containment, `starts_with`, `LIKE`, `regexp_matches`) to Lance as a prefilter. Previously only simple comparisons reached Lance from those two functions, and `prefilter := true` silently ignored everything else.
- Searches over namespace-backed tables now prefilter on a pushed `WHERE` clause. `lance_vector_search` and `lance_fts` previously rejected `prefilter := true` on such tables unless the caller passed an explicit `filter := '<string>'` argument, because a pushed predicate could not reach the namespace request. A pushed predicate is now unparsed into that request, and combines with an explicit `filter` argument when both are present.

- Table scans expose `_rowaddr`, `_row_created_at_version` and `_row_last_updated_at_version` as virtual columns, so an incremental reader can select the rows written after a known dataset version. The version columns need stable row ids. They are available on dataset paths, not yet on names bound through `ATTACH`.

### Fixed

- A join whose build side is a filtered Lance scan again applies its runtime join filter to the probe-side Lance scan. The extension raised a filtered scan's estimated cardinality back to the dataset's row count, so DuckDB did not wait for the build before starting the probe-side scan, and an aggregate there grouped every key: a 1,307-row filtered side joined to per-provider counts over 12M rows built 5.2M groups instead of 35k.
- Pushed aggregates (`GROUP BY` over a Lance dataset) no longer fail with an out-of-memory error when their groups exceed `memory_limit`. Lance now returns partial aggregates per scan partition, handing groups over early under memory pressure, and DuckDB's aggregate combines them and spills to `temp_directory` like any aggregate. Lance's part also runs one partition per DuckDB thread instead of one per CPU core. `ORDER BY` over a pushed aggregate now runs in DuckDB, which can spill and use top-N for `ORDER BY ... LIMIT`. An aggregate whose input a join filters at runtime stays in DuckDB, so that the join's filter applies. Lance's grouped partial state is limited to 1/16 of `memory_limit`, leaving room for DuckDB's aggregate.

- List child fields written by `COPY`, `INSERT`, `CREATE TABLE`, CTAS and `ALTER TABLE` are now named `item` (Arrow's convention) instead of DuckDB's `l`. Lance persists the name, and DataFusion's array-function coercion casts any column that disagrees, which hid list columns from Lance's scalar-index planner. Appends to datasets written before this change keep their existing field names.
- Path-target `OPTIMIZE`, `VACUUM LANCE`, index optimization and `AUTO_CLEANUP` changes now reject `BEGIN TRANSACTION READ ONLY` before publishing a version. A dataset path has no attached database, so DuckDB's read-only check never saw these writes. Dry-run previews still work; use autocommit or a writable transaction for the write.

### Changed

- `SET`/`UNSET AUTO_CLEANUP` now require autocommit. Lance commits the cleanup policy immediately and that commit can run cleanup under the new policy, so `ROLLBACK` cannot undo it. Commit the transaction before changing the policy.
- `COPY`, `CREATE TABLE`, and CTAS now default new or replaced datasets to Lance data storage version `2.2`.

## [0.5.1] - 2026-02-10

### Added

- Added automation to detect new Lance releases and trigger dependency bump PRs (`ci/check_lance_release.py` and `lance-release-timer` workflow).

### Changed

- Upgraded Lance Rust dependencies to stable `v2.0.0` and aligned Cargo resolution to crates.io stable releases only.
- Updated release automation to track stable tags only.

### Fixed

- Fixed Lance `ATTACH` table discovery after `SHOW TABLES` when recreating datasets with the same table name.
- Fixed C++ move-return build errors in scan/storage paths.
- Fixed Codex dependency bump workflow git safety handling (no force-push).

## [0.5.0] - 2026-01-27

### Added

- Support custom HTTP headers when attaching a REST namespace via `ATTACH ... (TYPE LANCE, HEADER 'k=v;...')`.
- Exec pushdown for aggregate queries, including global aggregates and `GROUP BY` (with CAST support).
- Added a REST namespace connection guide (`docs/rest.md`).

### Changed

- Build and CI now target DuckDB `v1.4.4`.

### Fixed

- Fixed `rows_scanned` reporting for Lance point lookups in DuckDB profiling output.

## [0.4.1] - 2026-01-04

### Added

- `lance_vector_search` now supports the `nprobs` and `refine_factor` parameters.

### Fixed

- Fixed vector search to accept query vectors as DuckDB ARRAY types (e.g. `FLOAT[dim]`, `DOUBLE[dim]`) in addition to LIST types.
- Fixed `COPY ... (FORMAT lance)` to normalize LIST vector columns so they can be used with vector search and indexing.

## [0.4.0] - 2025-12-29

### Added

- Transactional `DELETE` support (honors `BEGIN`/`COMMIT`/`ROLLBACK`).
- Support `UPDATE` without a `WHERE` clause to update all rows.
- Predicate pushdown for string functions: `starts_with`, `ends_with`, `contains`.
- Support `CREATE INDEX ... ON ns.main.tbl(col) USING BTREE` on attached namespaces.

### Changed

- **Breaking:** Object store credential/configuration now uses `CREATE SECRET (TYPE LANCE, ...)` (instead of `TYPE S3`).
- Aligned directory and REST namespace behavior.

### Fixed

- `UPDATE ... SET col = DEFAULT` now works correctly.

## [0.3.0] - 2025-12-28

### Added

- `COPY ... TO ... (FORMAT lance, ...)` writer for creating and appending Lance datasets.
- Directory and REST namespaces via `ATTACH ... (TYPE LANCE, ...)`.
- DDL support for attached namespaces: `CREATE TABLE`, `CTAS`, `DROP TABLE`, `ALTER TABLE` (schema evolution and comments).
- DML support for attached namespaces: `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE TABLE`.
- Index DDL on dataset URIs: `CREATE INDEX`, `SHOW INDEXES`, `DROP INDEX` (vector, scalar, and full-text).
- Additional scan pushdown and planning improvements: `LIMIT`/`OFFSET`, `TABLESAMPLE SYSTEM`, `LIKE`, `regexp_matches`,
  `IS (NOT) DISTINCT FROM`, and expanded type coverage (including timestamp/decimal/struct filters).
- DuckDB `rowid` / Lance `_rowid` support for scans, enabling point-lookup and rowid-based optimizations.
- Basic scan statistics for improved planning.

### Changed

- Scan and maintenance helper table functions are internal-only; the user-facing surface is replacement scan, namespaces,
  search functions, and the `lance` copy format.
- Improved parallelism for writing datasets.
- Refined test coverage and organization for sqllogictests.

## [0.2.0] - 2025-12-25

### Added

- Filter and projection pushdown for scans on Lance datasets.
- S3 authentication via DuckDB Secrets for `s3://...` dataset paths.
- `EXPLAIN (FORMAT JSON)` diagnostics for Lance scans (bind-time and runtime plan details).
- `lance_vector_search(path, vector_column, vector, ...)` table function.
- `lance_fts(path, text_column, query, ...)` table function.
- `lance_hybrid_search(path, vector_column, vector, text_column, query, ...)` table function.

### Changed

- Optimized `SELECT COUNT(*)` on Lance datasets.
- Improved error propagation across the Rust FFI boundary.
- Upgraded the Lance dependency to `v1.0.0` (including Hugging Face backend support).

## [0.1.0] - 2025-12-22

### Added

- DuckDB extension `lance` for scanning Lance datasets.
- `lance_scan(path)` table function.
- Replacement scan to enable `SELECT ... FROM 'path/to/dataset.lance'`.
- Rust FFI bridge backed by the Lance Rust crate and Arrow C Data Interface.
- Fragment-level parallelism for scanning.

### Changed

- Build and CI target DuckDB `v1.4.3`.
