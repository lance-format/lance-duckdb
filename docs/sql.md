# SQL Reference

This document lists the SQL surface currently supported by the `lance` DuckDB extension, with short examples.

## Loading

```sql
INSTALL lance;
LOAD lance;
```

For local development builds, start the matching DuckDB binary with `-unsigned`
(e.g. `./build/release/duckdb -unsigned`) and load the extension artifact directly:

```sql
LOAD 'build/release/extension/lance/lance.duckdb_extension';
```

## Scan

Query a dataset by selecting from its URI directly:

```sql
SELECT *
FROM 'path/to/dataset.lance'
LIMIT 10;
```

Float16 columns are exposed as `FLOAT`, including values nested in arrays, lists,
and structs. To avoid silently changing their on-disk types, `INSERT` rejects
tables with coerced columns, and `UPDATE` and `MERGE` reject statements that
write one; `DELETE`, and `UPDATE` or `MERGE` of other columns, leave them
unchanged. For a scalar float16 column,
`ALTER TABLE ... ALTER COLUMN ... TYPE FLOAT` explicitly migrates it to float32
and makes it writable.

`INSERT`, `UPDATE`, `MERGE`, and `COPY ... (mode 'append')` write values as the
Arrow types the table stores, so tables written by other Lance writers (for
example with `large_string`, dictionary, `date64`, or millisecond timestamp
columns) accept DuckDB values. A value the stored type cannot hold exactly,
such as a fractional second in a seconds column, an `INTERVAL` with days in a
`duration` column, or more distinct strings in a batch than a dictionary's key
type can index, fails the statement instead of being truncated or stored as
NULL.

### Row address and row lineage

A scan exposes Lance's row address and row lineage as virtual columns. They are not part of `SELECT *`
and are read only when named:

- `_rowid`: the row id. With stable row ids it survives updates and compaction; without them it is the
  physical row address.
- `_rowaddr` (UBIGINT): the physical row address, `(fragment id << 32) | row offset`. It changes when
  compaction or an update moves a row.
- `_row_created_at_version` and `_row_last_updated_at_version` (UBIGINT): the dataset version that
  inserted the row and the version that last wrote it. They need a dataset created with
  `enable_stable_row_ids`; on any other dataset reading them is an error, because Lance cannot tell
  when a row changed.

```sql
SELECT id, _row_last_updated_at_version
FROM '/data/events.lance'
WHERE _row_last_updated_at_version > 12;
```

Predicates on these columns are evaluated by DuckDB after the scan; they are not pushed to Lance. They
are available when scanning a dataset path (including the `<name>.lance` directory of a table in an
attached directory namespace) as well as on attached namespace tables (`rowid` remains available as
the signed 64-bit DuckDB equivalent). On tables read through a REST namespace `query_table`
endpoint, `_rowid` is available while the row address and lineage columns (`_rowaddr`,
`_row_created_at_version`, `_row_last_updated_at_version`) are not.

### Aggregate memory

A pushed aggregate runs in two phases. Lance aggregates the rows of each scan
partition, and DuckDB's own aggregate combines those partial results per group
(it appears as a `HASH_GROUP_BY` above the Lance exec scan in `EXPLAIN`).
DuckDB's aggregate holds the groups, so they stay within `memory_limit` and
spill to `temp_directory` as in any DuckDB aggregate, following
`max_temp_directory_size`.

Lance's phase does not spill. Its state is charged to DuckDB's shared
`memory_limit` budget and limited by the connection's `operator_memory_limit`
at execution time, including prepared statements; reservations appear under
`EXTENSION` in `duckdb_memory()`. Its grouped state may use at most 1/16 of
`memory_limit` (the share DuckDB guarantees each operator), leaving the rest
to DuckDB's aggregate; when a reservation is refused, Lance hands the groups it
holds to DuckDB early. When most rows form their own group it stops grouping
and passes rows through. State Lance cannot hand back early, such as an
ungrouped `MIN` holding one large value, is limited by `operator_memory_limit`
alone. It runs one partition per DuckDB thread.

An aggregate whose input a join filters at runtime (DuckDB's join filter
pushdown) is not pushed: DuckDB runs it with the filter applied.

Scan batches and Lance caches are outside this accounting, so these settings
are not a limit on total process memory.

## JSON columns

Lance JSON extension fields scan as JSON text with SQL type `VARCHAR`, including
JSON fields nested in structs or lists. SQL predicates and aggregates use that
text representation. Search predicates on JSON columns require
`prefilter := false` when they cannot be pushed to Lance; they then filter the
top-k results.

The same `VARCHAR` text representation is used for writes: `INSERT`, `UPDATE`,
`MERGE UPDATE`, `MERGE INSERT` and `DELETE` all support tables with JSON
columns. Text assigned to a JSON column must be valid JSON; Lance encodes it as
JSONB. SQL `NULL` reads back as `NULL`, while the text `'null'` is the JSON
null value. Invalid text (including bytes cast to `VARCHAR`) fails Lance's JSON
encoding check and leaves the dataset unchanged. JSON columns can be renamed or
dropped, but `ALTER COLUMN ... TYPE` rejects a JSON source.

`COPY` creates datasets with its input Arrow types. To create native JSON, use
DuckDB `JSON` input values with `arrow_lossless_conversion = true`. Appending
`VARCHAR` text to an existing JSON field encodes it as JSON under the same
validation. Overwrite mode can replace the dataset schema.

## Blob columns and write inputs

SQL `BLOB` columns read and write real bytes. In addition, a write can carry
an explicit external-reference or managed-ingest description through the
`LANCE_BLOB_INPUT` value type:

```sql
SELECT typeof(lance_blob_ref('file:///data/a.jpg'));
-- LANCE_BLOB_INPUT
```

For partial reads without materializing whole values, see
[Blob range reads](#blob-range-reads).

### Encoding defaults

- New top-level `BLOB` fields in datasets written with an effective file
  version `>= 2.2` are stored as Lance Blob v2. Lance chooses inline, packed,
  or dedicated storage; the SQL surface does not expose layout knobs.
  `ALTER TABLE ... ADD COLUMN` applies the same default: a new top-level BLOB
  column becomes Blob v2 at file version `>= 2.2` and stays plain binary
  below it. Non-BLOB binary-typed columns such as `BIT` are never re-encoded.
- `ALTER TABLE ... ADD COLUMN ... DEFAULT` back-fills every existing row. BLOB
  defaults accept constant-foldable bytes and `NULL`; URI inputs are a
  DML value contract and are rejected as stored defaults, and non-foldable
  expressions such as column references or volatile functions fail with an
  explicit error. The stored `duckdb_default_expr` metadata is attached to the
  Arrow field before the native schema change, so the new column and its default
  appear in one publication; `CREATE TABLE ... DEFAULT` does the same in the
  initial writer commit. No version exposes the column without its default and
  a metadata-write failure cannot leave a schema change half persisted.
- Datasets written with an older file version keep their existing binary
  encoding.
- Existing plain binary and legacy Blob columns keep their encoding. They
  still accept ordinary bytes, but a URI input is rejected instead of
  silently migrating the column.
- URI inputs are only supported for top-level `BLOB` columns. Nested
  `LANCE_BLOB_INPUT` values (inside `STRUCT`, `LIST`, or `MAP`) are rejected;
  ordinary nested `BLOB` values keep their existing behavior.

### Constructors

```sql
lance_blob_ref(uri)
lance_blob_ref(uri, offset, length)

lance_blob_ingest(uri)
lance_blob_ingest(uri, offset, length)
```

- `uri` is `VARCHAR` and must be absolute with a scheme, for example
  `file:///path/object.bin` or `s3://bucket/key`. Relative paths are
  rejected; they are never resolved against the process working directory.
- Without `offset`/`length`, the whole object is referenced. With a range,
  `offset` is a zero-based `BIGINT >= 0` and `length` is a `BIGINT > 0`.
  Both range arguments must be non-NULL and the range must not overflow.
- A NULL URI produces a NULL blob. NULL is distinct from an empty BLOB; an
  empty object can be ingested or referenced as a whole object.
- Constructors only build and validate the value. They perform no HEAD, GET,
  or ingest I/O; I/O happens only when a row reaches the writer.

### Reference vs. ingest

| Variant | Source I/O at write time | Ownership after commit |
| --- | --- | --- |
| `lance_blob_ref` | None | The external owner keeps the object. Later reads follow the URI; deleting or changing the source affects those reads. |
| `lance_blob_ingest` | Reads the selected object or range | Lance manages the stored bytes. The source object can be deleted after a successful commit. |

Source storage is resolved per source URI through DuckDB secrets, separately
from the target dataset. Creating a reference does not validate that the
external object exists; reference reads and ingest writes report missing
objects or invalid ranges as errors.

### INSERT, COPY, and CTAS

Ordinary `BLOB` values and both URI constructors share one value contract.
Each top-level value keeps its own mode, including values selected by `CASE`.

```sql
ATTACH 'path/to/namespace' AS ns (TYPE LANCE);

INSERT INTO ns.main.media (id, payload)
VALUES (1, 'plain bytes'::BLOB),
       (2, lance_blob_ref('s3://source/a.jpg')),
       (3, lance_blob_ingest('s3://source/b.jpg', 1024, 4096)),
       (4, NULL);

COPY (
  SELECT id, lance_blob_ingest(uri) AS payload
  FROM incoming_media
) TO 'path/to/media.lance' (FORMAT lance);

CREATE TABLE ns.main.media_copy AS
SELECT id,
       CASE WHEN keep_reference THEN lance_blob_ref(uri)
            ELSE lance_blob_ingest(uri) END AS payload
FROM incoming_media;
```

`UPDATE` and `MERGE` accept the same values:

```sql
UPDATE ns.main.media
SET payload = lance_blob_ingest('s3://source/replacement.jpg')
WHERE id = 1;

MERGE INTO ns.main.media AS target
USING incoming_media AS source ON target.id = source.id
WHEN MATCHED THEN
  UPDATE SET payload = lance_blob_ingest(source.uri)
WHEN NOT MATCHED THEN
  INSERT (id, payload) VALUES (source.id, lance_blob_ref(source.uri));
```

Ingest is materialized with a per-batch budget derived from DuckDB's
`memory_limit` (`memory_limit / 8`, shared by all blob columns and all ingest
rows of one batch). Writes split the input into consecutive batches of complete
rows that fit the budget. If the ingest sources in a single row exceed it, the
statement fails. Use `lance_blob_ref` for large external objects or raise
`memory_limit`. The budget bounds one batch conversion, not the total query
or process RSS: buffered batches and downstream operators can hold additional
memory.

`INSERT`, `UPDATE`, `DELETE`, and `MERGE` support `RETURNING`. Returned BLOB
columns contain the row's bytes. Unreferenced external payloads are not read
solely to construct the returned row. Reading a returned reference uses the
connection's source access policy and scoped Lance secrets.

## Blob range reads

`lance_read_blob_ranges` reads byte ranges inside top-level blob values without
materializing whole blobs in SQL:

```sql
SELECT request_id, version, row_address, data
FROM lance_read_blob_ranges(
  'path/to/dataset.lance',
  'payload',
  7,               -- dataset version, NULL selects the latest version
  'row_address',   -- or 'row_id'
  (
    SELECT request_id, row_value, offset, length
    FROM requests
  )
);
```

Positional arguments:

- `dataset` (VARCHAR): An attached table name such as `'ns.main.media'`,
  a dataset root path or an object store URI. An attached table uses the same
  namespace, credentials and version resolution as a scan. Use an explicit
  relative path such as `'./media.lance'` if its name also identifies a table.
- `column` (VARCHAR): A top-level blob column.
- `version`: A positive integer pins a dataset version. Paths, object store
  URIs and directory-attached tables also accept `'tag:release'`,
  `'branch:dev'` or `'branch:dev:3'`. Use the same reference as the search
  that supplies the row IDs in this statement. A new statement resolves the
  reference again. To reuse physical addresses later, keep both the branch
  and the version number. `NULL` selects the latest version and requires
  `row_id` on a dataset with stable row IDs.
- `selector` (VARCHAR): One selector kind for the whole call. `row_address`
  addresses the physical `row_address` value reported by a previous call at the
  same version. `row_id` addresses the dataset row id exposed as `_rowid`:
  stable row ids when the dataset has them enabled, the physical row address
  otherwise.
- `requests` (TABLE): A relation with one row per request. It must provide
  `request_id` (any type; echoed back), `row_value`, `offset`, and `length`
  (integer types). Extra columns are ignored.

The function returns one row per request:

- `request_index` (UBIGINT): A processing ordinal unique within one call, in
  no guaranteed relation order. The request relation has no intrinsic order
  and independent pipelines (for example `UNION ALL` branches) may process
  requests in any order, so use `request_id` to correlate results and `ORDER
  BY` to choose display order. Repeated executions are not promised to
  assign the same ordinals.
- `request_id`: The caller's `request_id`, unchanged. Duplicate ids stay
  duplicated.
- `row_address` (UBIGINT): Physical row address of the selected blob at the
  pinned version.
- `data` (BLOB): The requested bytes.
- `version` (UBIGINT): The version number on the selected branch.

`offset` and `length` are relative to the logical blob value, and ranges of
blobs that reference an external source are translated by Lance. A NULL blob
returns NULL `data`; a zero-length range on a non-NULL blob returns an empty
BLOB. Out-of-bounds ranges, offset/length overflow, missing rows, missing
physical fragments and source I/O failures raise errors instead of returning
NULL or truncated bytes.

Lance serves the requested ranges directly and may combine nearby requests
into fewer physical reads; the extension never reads a whole blob and slices
it afterwards. Requests are processed in windows sized by DuckDB's current
`memory_limit` (window budget = `memory_limit / 8`), bounding each native read
call: a single range larger than the budget fails with an explicit error, so
raise `memory_limit` or split the range. The budget bounds a single call, not
the whole query - concurrent request pipelines and downstream SQL operators
can still hold more materialized bytes in total. The function does not accept
nested blob columns.

## Search

For native vector and full-text searches, `EXPLAIN` shows the plan at bind
time. In `EXPLAIN ANALYZE`, `Lance Plan` shows the operators that produced the
stream, including their reported row counts and timings. A downstream
`LIMIT` can stop consumption early. Operator counts reflect work done up
to that point and can exceed the number of rows returned. Searches delegated
to a namespace service have no local plan.

### Vector search: `lance_vector_search`

```sql
-- Search a vector column, returning distances in `_distance` (smaller is closer)
SELECT id, label, _distance
FROM lance_vector_search(
  'path/to/dataset.lance',
  'vec',
  [0.1, 0.2, 0.3, 0.4]::FLOAT[4],
  k = 5,
  use_index = true,
  nprobs = 4,
  refine_factor = 2,
  prefilter = true
)
ORDER BY _distance ASC;
```

Signature: `lance_vector_search(uri, vector_column, query_vector, ...)`

Positional arguments:
- `uri` (VARCHAR): Dataset root path, object store URI (e.g. `s3://...`), or an attached Lance table name.
- `vector_column` (VARCHAR): Vector column name.
- `query_vector`: Non-empty query vector. `FLOAT[dim]` / `DOUBLE[dim]` are preferred; `FLOAT[]` / `DOUBLE[]` are also accepted and cast to float32. To pass a `UTINYINT[]` or `UTINYINT[dim]` query, use a dataset path, an object store URI, or an attached table with a numeric `version` or a supported named reference. Binary vector columns use Hamming distance. On floating-point columns, UINT8 follows the ordinary numeric cast to float32.

For a multi-vector column such as `FLOAT[dim][]`, pass a nested query such as `[[1, 0], [0, 1]]::FLOAT[][]`. Use a dataset path, an object store URI, or a directory-attached table with an explicit numeric, tag or branch `version`. Each inner vector represents one query token and must have the column's dimension. The search returns one row per matching document. For exact cosine MaxSim, set `distance_type = 'cosine'` and `use_index = false`. The distance sums each query token's smallest cosine distance to any token in the document. With `use_index = true`, Lance selects an eligible index. If `distance_type` is omitted, an indexed query uses the index metric and an exact search uses its native default.

Named parameters:
- `version` (optional): A positive integer in the `BIGINT` range selects the same snapshot as `AT (VERSION => n)` on an attached table. Numeric REST searches require direct access to that snapshot regardless of `lance_namespace_query_table`. Paths, object store URIs and directory-attached names also accept case-sensitive references such as `'tag:release'`, `'branch:dev'` or `'branch:dev:3'`. The snapshot supplies the index, output columns, row IDs and distances. Omit `version` to search the current table. A new statement resolves a named reference again.
- `k` (BIGINT, default `10`): Number of results to return. Must be > 0.
- `use_index` (BOOLEAN, default `true`): If `true`, allow ANN index usage when available.
- `nprobs` (BIGINT, optional): Number of IVF partitions to probe when using a vector index. Must be > 0. Only affects IVF-based vector indices.
- `refine_factor` (BIGINT, optional): Over-fetch factor for re-ranking using original vectors. Must be > 0. A value of `1` still enables re-ranking.
- `ef` (BIGINT, optional): Search-time candidate list size for HNSW sub-indexes (for example `IVF_HNSW_SQ`). Must be > 0 and at least `k * refine_factor`, otherwise Lance fails the query with `ef must be greater than or equal to k`. The Lance default is `1.5 * k * refine_factor`, which can give poor recall on large partitions; raise it (for example `ef = 200`) to trade latency for recall. Ignored by index types without an HNSW graph.
- `distance_type` (VARCHAR, optional): Distance metric of `_distance`: `l2` (or `euclidean`), `cosine`, `dot`, or `hamming`, case-insensitive. If unset, a search that uses a vector index ranks by the index's metric, while an exact search (`use_index = false`, or no index) uses Lance's default for the column type (`l2` for floating-point vectors, `hamming` for binary vectors). Set it to the index's `metric_type` to compare ANN results with exact ones. Lance does not use an index built with a different metric; it runs an exact search instead.
- `prefilter` (BOOLEAN, default `false`): If `true`, filters are applied before top-k selection.
- `explain_verbose` (BOOLEAN, default `false`): Emit a more verbose Lance plan in `EXPLAIN` output.
- `filter` (VARCHAR, optional): Filter expression for an attached Lance table. An explicit `filter` and pushed `WHERE` predicates combine with `AND`.

Output:
- Dataset columns plus `_distance` (smaller is closer).
- `_rowid`, a virtual column as in a table scan: the row id of each hit, equal to the `_rowid` a
  scan of the same dataset version returns (or `rowid` as the signed 64-bit DuckDB equivalent;
  the physical row address unless the dataset enables stable row ids). Select or filter it
  by name; `SELECT *` leaves it out, so alias it to keep it in written results, for example
  `SELECT *, _rowid AS hit_rowid`. An explicit `version` returns row IDs from the selected snapshot.
  Inside a `DELETE`, an unversioned search of the attached target table reads
  the version the `DELETE` scans, so
  `DELETE FROM ns.main.t WHERE rowid IN (SELECT _rowid FROM lance_fts('ns.main.t', ...))` deletes
  the hits. This does not hold inside `UPDATE` or `MERGE` yet.

Filter semantics:
- If `prefilter=false`, filter pushdown is best-effort. If pushdown fails, the query is retried without pushed filters and DuckDB applies filters for correctness.
- If `prefilter=true`, prefilterable filters must be pushed down, otherwise the query fails with an error.
- `WHERE` predicates push down for both dataset paths and attached namespace tables. Delegated searches send pushed predicates to `query_table`. Direct searches apply them to the selected Lance dataset.

#### Measure indexed recall

Use exact search as the baseline when tuning an index. Run the example below in
an empty directory after loading the Lance extension. It builds an `IVF_FLAT`
index that uses `l2`, the same distance metric that exact search uses for these
floating-point vectors.

```sql
COPY (
  WITH points AS (
    SELECT i AS id, i // 256 AS cluster, 10 + (i % 256) / 256.0 AS r
    FROM range(1024) AS rows(i)
  )
  SELECT id, [if(cluster < 2, r, -r), if(cluster % 2 = 0, r, -r)]::FLOAT[2] AS vec
  FROM points
) TO 'recall-demo.lance' (FORMAT lance);

CREATE INDEX recall_demo_idx ON 'recall-demo.lance' (vec)
USING IVF_FLAT WITH (num_partitions = 4, metric_type = 'l2');

WITH exact AS (
  SELECT id FROM lance_vector_search(
    'recall-demo.lance', 'vec', [0.0007, -0.0003]::FLOAT[2],
    k = 20, use_index = false
  )
), approximate AS (
  SELECT id FROM lance_vector_search(
    'recall-demo.lance', 'vec', [0.0007, -0.0003]::FLOAT[2],
    k = 20, nprobs = 2
  )
)
SELECT count(*)::DOUBLE / (SELECT count(*) FROM exact) AS recall_at_20
FROM exact
JOIN approximate USING (id);
```

`recall_at_20` is the fraction of the exact top 20 returned by the indexed
search. For example, 15 shared IDs give a recall of 0.75. Try different
`nprobs` values with the same query and compare recall and latency before
choosing a setting for your workload.

#### Stable row IDs after compaction

With Lance 14.0.3, a search on a dataset path, URI or versioned directory table can return fewer than `k` live
rows when the dataset uses stable row IDs and retains an `IVF_FLAT` index
across deletion and compaction. This can happen even when enough live rows
qualify. On the same dataset, `lance_hybrid_search` can fail while assembling
the result batch.

Set `use_index = false` to scan the vectors exactly in either function. Set
`distance_type` to the index's metric to preserve the ranking metric. The
exact scan reads the candidate vectors and can cost more than an index lookup.
In hybrid search, this option applies only to the vector branch. If text
matches still trigger the batch error, rebuild the full-text index retained
through compaction using its original settings, then retry the exact search.
Rebuilding an index creates a new version. A replay of the earlier version still uses its original indices.

### Full-text search: `lance_fts`

```sql
-- Search a text column, returning BM25-like scores in `_score` (larger is better)
SELECT id, text, _score
FROM lance_fts('path/to/dataset.lance', 'text', 'puppy', k = 10, prefilter = true)
ORDER BY _score DESC;
```

Signatures:
- `lance_fts(uri, text_column, query, ...)`: matches any term of `query` against `text_column`.
- `lance_fts(uri, query, ...)`: `query` is a structured query (see below).

Positional arguments:
- `uri` (VARCHAR): Dataset root path, object store URI (e.g. `s3://...`), or an attached Lance table name.
- `text_column` (VARCHAR): Text column name.
- `query` (VARCHAR): Query string, or a structured query in the two-argument form.

Named parameters:
- `version` (optional): Uses the same numeric versions and named references as `lance_vector_search`. Both FTS signatures compute `_score` using the selected snapshot's text columns, index and term statistics. Omit `version` to search the current table.
- `k` (BIGINT, default `10`): Number of results to return. Must be > 0.
- `prefilter` (BOOLEAN, default `false`): If `true`, filters are applied before top-k selection.
- `filter` (VARCHAR, optional): Filter expression for an attached Lance table.

Output:
- Dataset columns plus `_score` (larger is better).
- `_rowid`, a virtual column, as for `lance_vector_search`.

Filter semantics:
- If `prefilter=false`, filter pushdown is best-effort. If pushdown fails, the query is retried without pushed filters and DuckDB applies filters for correctness.
- If `prefilter=true`, prefilterable filters must be pushed down, otherwise the query fails with an error.
- A pushed `WHERE` predicate and an explicit `filter` combine with `AND` for attached tables. Versioned directory searches apply the filter to the selected snapshot.

Structured queries:

```sql
-- Exact phrase; the INVERTED index must be built WITH (with_position = true)
SELECT id, text, _score
FROM lance_fts('path/to/dataset.lance', '{"phrase": {"column": "text", "terms": "lazy dog"}}');

-- Every term, allowing one edit per term
SELECT id, text, _score
FROM lance_fts('path/to/dataset.lance',
  '{"match": {"column": "text", "terms": "lazy dgo", "operator": "And", "fuzziness": 1}}');
```

- A structured query is a Lance `FtsQuery` in its JSON form, the format of LanceDB's `fts` table function: `match` (`terms`, `operator` `"And"` or `"Or"`, `fuzziness`, `max_expansions`, `prefix_length`, `boost`), `phrase` (`terms`, `slop`), `multi_match` (`match_queries`), `boolean` (`should`, `must`, `must_not`), `boost` (`positive`, `negative`, `negative_boost`) and `combined_fields`. Defaults are Lance's; Lance currently treats an omitted `fuzziness` as `0` (exact terms), so set a positive `fuzziness` to match misspellings.
- Fuzzy terms are expanded from the INVERTED index, so rows appended after the index was built match them only once the index covers those rows (`ALTER INDEX ... OPTIMIZE`).
- A query without `column` searches every column with an INVERTED index.
- Invalid JSON, an unknown column, or a phrase query on an index without positions fails the query.
- When an unversioned search uses the namespace `query_table` API, its `structured_query` cannot express `combined_fields`, `document_granularity`, or a `match` without `fuzziness`. Set `fuzziness` (`0` for exact terms) on those match queries. Versioned directory searches accept the same structured queries as dataset paths.

### Hybrid search: `lance_hybrid_search`

```sql
-- Combine vector and text scores, returning `_hybrid_score` (larger is better)
SELECT id, _hybrid_score, _distance, _score
FROM lance_hybrid_search(
  'path/to/dataset.lance',
  'vec',
  [0.1, 0.2, 0.3, 0.4]::FLOAT[4],
  'text',
  'puppy',
  k = 10,
  prefilter = false,
  alpha = 0.5,
  oversample_factor = 4
)
ORDER BY _hybrid_score DESC;
```

Signatures:
- `lance_hybrid_search(uri, vector_column, query_vector, text_column, query, ...)`
- `lance_hybrid_search(uri, vector_column, query_vector, query, ...)`: `query` is a structured query, as for `lance_fts`.

Positional arguments:
- `uri` (VARCHAR): Dataset root path, object store URI (e.g. `s3://...`), or an attached Lance table name.
- `vector_column` (VARCHAR): Vector column name.
- `query_vector`: Non-empty query vector. `FLOAT[dim]` / `DOUBLE[dim]` are preferred; `FLOAT[]` / `DOUBLE[]` are also accepted and cast to float32. To pass a `UTINYINT[]` or `UTINYINT[dim]` query, use a dataset path, an object store URI, or an attached table with a numeric `version` or a supported named reference. Binary vector columns use Hamming distance. On floating-point columns, UINT8 follows the ordinary numeric cast to float32.
- For a multi-vector column such as `FLOAT[dim][]`, either signature accepts a nested query such as `[[1, 0], [0, 1]]::FLOAT[][]`. Each query token must have the column's dimension. For exact cosine MaxSim, set `distance_type = 'cosine'` and `use_index = false`. With an eligible cosine index, omitting the metric uses that index's cosine distances. Fusion uses the resulting document distance in `_distance`.
- `text_column` (VARCHAR): Text column name.
- `query` (VARCHAR): Query string, or a structured query in the four-argument form.

Named parameters:
- `version` (optional): Uses the same numeric versions and named references as `lance_vector_search`. Vector and text retrieval, fusion and output rows all use the selected snapshot. Omit `version` to search the current table.
- `k` (BIGINT, default `10`): Number of results to return. Must be > 0.
- `nprobs` (BIGINT, optional): Number of IVF partitions to probe when using a vector index. Must be > 0. Only affects IVF-based vector indices.
- `refine_factor` (BIGINT, optional): Refine factor for the vector branch. Must be > 0.
- `ef` (BIGINT, optional): HNSW search-time candidate list size for the vector branch. Must be > 0 and at least `k * oversample_factor` (times `refine_factor` if set), otherwise Lance fails the query with `ef must be greater than or equal to k`.
- `distance_type` (VARCHAR, optional): Distance metric of the vector branch, as for `lance_vector_search`.
- `prefilter` (BOOLEAN, default `false`): If `true`, filters are applied before top-k selection.
- `use_index` (BOOLEAN, default `true`): If `true`, allow ANN index usage for the vector branch when available. If `false`, the vector branch runs exact KNN. See [stable row IDs after compaction](#stable-row-ids-after-compaction).
- `alpha` (FLOAT, default `0.5`): Vector/text mixing weight. Larger values weigh vector similarity more heavily.
- `oversample_factor` (INTEGER, default `4`): Oversample factor for candidate generation. If provided, must be > 0.

Output:
- Dataset columns plus `_hybrid_score` (larger is better), `_distance`, and `_score`.
- `_rowid`, a virtual column, as for `lance_vector_search`.
- Among the candidates, rows that tie on `_hybrid_score` at the `k` boundary are ranked by `_rowid` (smaller first). Ties in the vector or text score at the `k * oversample_factor` candidate cut are decided by Lance.

`EXPLAIN` shows the native vector and full-text candidate plans with the
predicates available at bind time. Use `EXPLAIN ANALYZE` to see the filters
DuckDB supplied at execution and each operator's runtime metrics. Both plans
cover candidate selection before score fusion and the final row fetch.

Filter semantics:
- With `prefilter=false` (the default), DuckDB applies `WHERE` to the final fused top-k. The result can contain fewer than `k` rows.
- With `prefilter=true`, predicates pushed into the search filter both candidate streams before fusion. A required predicate that cannot be pushed down raises an error. Both modes support dataset paths and attached table names.

### Filter pushdown notes

These notes apply when predicate pushdown is enabled. Hybrid search enables it with `prefilter=true`.

- Supported scalar comparisons (`=`, `>`, numeric `IN`, ...) and string predicates (`starts_with`, `LIKE`, `regexp_matches`) push down into Lance.
- DuckDB evaluates list and array comparisons such as `lhs = rhs`. Requiring such a comparison with `prefilter=true` raises an error. With `prefilter=false`, DuckDB filters only the top-k rows, so it can miss qualifying rows farther away. For exact vector search over matching rows, first run `CREATE TABLE ns.main.eligible AS SELECT id, vec FROM ns.main.items WHERE lhs = rhs` in an attached Lance namespace. Search `ns.main.eligible` with `use_index=false`. Refresh this copy when the source changes.
- `ILIKE`, `lower`/`upper`, and regular expressions that use `\d`, `\w`, `\s` or `\b` are evaluated by DuckDB, because Lance applies Unicode rules to case mapping and to these classes, so its results would differ from DuckDB's. With `prefilter=true` they raise an error; apply them after the search with `prefilter := false`.
- If DuckDB still represents a predicate as `regexp_matches` or `regexp_full_match` after optimization, the extension skips pushdown when the pattern contains `&&`, `--`, or `~~` anywhere, even outside character classes. Rust regex treats these sequences as set operators inside character classes, while DuckDB's RE2 does not. A search that requires this predicate with `prefilter=true` fails. Filtering after top-k selection can miss qualifying rows outside the top k.
- Containment predicates over list columns — `array_has_any` and `array_has_all` — push down. With `prefilter=true` and a `LABEL_LIST` index on the list column, Lance answers them from the index; without one, Lance evaluates them with a scan. The index is used for `VARCHAR[]` and `BIGINT[]` element types; narrower integer widths still push and prefilter, but scan.
- `IS NULL` / `IS NOT NULL` on list columns push down. No scalar index answers them.
- Containment forms that cannot push — empty or non-constant needles, needles containing `NULL`, `array_has` / `array_contains`, and the `&&` / `@>` / `<@` aliases — are evaluated by DuckDB after the search.
- Datasets whose list columns have a child field named `l` (written by earlier builds of this extension) push and prefilter correctly, but the `LABEL_LIST` index is not used. A metadata-only rename fixes this without rewriting data: `ALTER TABLE ns.main.t RENAME COLUMN "tags.l" TO item;`
- `IN` lists and `OR` of equalities on one column prefilter like any other pushed predicate. A join or `IN (SELECT ...)` is applied after the search, whatever `prefilter` is.

## Namespaces

Namespaces let you treat a directory (or a remote namespace service) as a database catalog and access datasets as tables.

### Directory namespace

SQL identifiers follow DuckDB's case-insensitive matching while dataset names
retain their physical spelling. `CREATE OR REPLACE`, CTAS, and `DROP TABLE` use
the resolved dataset name. Discovery reports an ambiguity error if physical
names such as `Foo.lance` and `foo.lance` have the same DuckDB identifier.
Rename one dataset outside DuckDB to resolve that ambiguity.

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

-- A dataset stored at path/to/dir/my_table.lance becomes ns.main.my_table
SELECT count(*) FROM ns.main.my_table;
SHOW TABLES FROM ns.main;

DETACH ns;
```

### REST namespace

```sql
ATTACH 'namespace_id' AS ns (TYPE LANCE, ENDPOINT 'http://127.0.0.1:2333');

SHOW TABLES FROM ns.main;
SELECT count(*) FROM ns.main.some_table;

DETACH ns;
```

Scans of REST namespace tables use the Lance Namespace `query_table` API.
Projection, supported filters, and `LIMIT`/`OFFSET` pairs are pushed into the
request; unsupported filters and standalone `OFFSET` operations remain in
DuckDB. Directory namespace scans continue to read the Lance dataset directly.
Set `lance_namespace_query_table = false` to read the underlying dataset
directly for REST namespace scans and unversioned `lance_vector_search` and
`lance_fts` calls. This supports namespace servers that only serve metadata.
The namespace still resolves the table. Direct reads use namespace-vended
storage options or a matching DuckDB secret when available.

### Time travel

Attached tables accept DuckDB's `AT` clause to read an earlier version of the
dataset. `AT (VERSION => n)` reads Lance version `n`. `AT (TIMESTAMP => ts)`
reads the newest version committed at or before `ts`, and fails if the first
version is newer. The scan, projection, filter, and aggregate pushdown, and the
column list all come from that version, so a later `ALTER TABLE` does not
change the result.

```sql
SELECT * FROM ns.main.my_table AT (VERSION => 3);
SELECT * FROM ns.main.my_table AT (VERSION => 'tag:release');
SELECT * FROM ns.main.my_table AT (VERSION => 'branch:dev');
SELECT * FROM ns.main.my_table AT (VERSION => 'branch:dev:3');
SELECT count(*) FROM ns.main.my_table AT (TIMESTAMP => TIMESTAMP '2026-01-01 00:00:00');

-- Restore rows that were deleted since version 3
INSERT INTO ns.main.my_table
SELECT * FROM ns.main.my_table AT (VERSION => 3) WHERE id = 42;
```

Time travel is read-only: DuckDB does not accept `AT` on the target of
`INSERT`, `UPDATE`, `DELETE`, or `MERGE`. Use the literal prefix `tag:`
followed by the exact tag name to read its snapshot on the branch it names.
For example, `'tag:2'` selects the tag named `2` and `'2'` selects version 2.
A statement resolves each tag once per table. A subsequent execution observes
tag updates or deletion. On managed REST tables, the namespace resolves the
tag's branch and version. DuckDB opens the manifest registered for that
snapshot, so reading the data requires access to its storage.

Use `branch:<name>` to read the latest snapshot of a named branch. References to
the same branch head on the same table share one snapshot within a statement.
The next execution sees any intervening branch commits.
Directory attachments of the same table through different paths, including a
directory symlink, share that snapshot when they use the same storage options
and the same branch or tag selector. Each distinct selector is resolved on
first use. Ordinary and timestamp reads through different attachment paths
can observe a different update.

DuckDB matches directory table names case-insensitively. Once an attachment
resolves a physical table name for an ordinary read or a named selector, it
keeps that spelling while the table exists. A fresh lookup reports ambiguity
if two physical names differ only by case. A numeric version lookup alone
does not establish a preferred spelling for future statements.

Use `branch:<name>:<version>` to read a specific version on a named branch
without creating a tag. For example, `branch:dev:3` reads version 3 on `dev`,
which can contain different rows and columns from version 3 on `main`.
Use the exact Lance branch name and a positive decimal version without leading
zeros. An unknown branch or version raises an error. This selector applies only
to the table reference in the query.

With Lance 14.0.3, a fresh directory attachment opens the current `main`
snapshot to resolve a tag or branch. If `main` uses a reader feature the
extension does not support, the named lookup can fail even when its target is
readable. Use `AT (VERSION => n)` if you know the retained, readable version
on `main`. For a target on another branch, use a reader that supports the
features on `main`.

Keep the physical dataset at its original path until historical queries finish.
Replacing the directory in place with a different dataset at the same version
number can make a running query use the replacement's index and return rows
that fail its filter. To publish a replacement while reads are active, use a
distinct path and retain the original dataset.

## Write datasets

### `COPY ... TO ... (FORMAT lance, ...)`

Write a new dataset (or overwrite an existing one):

```sql
COPY (
  SELECT 1::BIGINT AS id, 'a'::VARCHAR AS s
  UNION ALL
  SELECT 2::BIGINT AS id, 'b'::VARCHAR AS s
) TO 'path/to/out.lance' (FORMAT lance, mode 'overwrite');
```

Append to an existing dataset:

```sql
COPY (SELECT 3::BIGINT AS id, 'c'::VARCHAR AS s)
TO 'path/to/out.lance' (FORMAT lance, mode 'append');
```

Create an empty dataset (schema only):

```sql
COPY (
  SELECT 1::BIGINT AS id, 'x'::VARCHAR AS s
  LIMIT 0
) TO 'path/to/empty.lance' (FORMAT lance, mode 'overwrite', write_empty_file true);
```

Notes:
- `mode` accepts `create` (the default), `overwrite`, or `append`.
  `create` fails if the dataset already exists.
- `data_storage_version` defaults to `2.2` when `COPY` creates or overwrites a dataset. Appends preserve the existing storage version.
- `enable_stable_row_ids` (BOOLEAN) creates the dataset with stable row ids, so `_rowid` stays the same
  across compaction; without them `_rowid` is the physical row address and changes when rows move. The
  setting takes effect when the dataset is created. Appending to or overwriting a dataset with a
  different setting is an error, and omitting the option keeps the dataset's setting.
- `write_empty_file` defaults to `true` and controls whether an empty dataset is materialized when the input produces zero rows.
- When creating or overwriting a dataset, the writer can infer a fixed-size
  vector from a floating-point list. Once a dimension is inferred, a different
  list length raises an error. Use `FLOAT[N]` or `DOUBLE[N]` to declare the
  dimension explicitly.
  When appending to an existing `FLOAT[]` or `DOUBLE[]` column, lists can
  have different lengths, including zero.

### `CREATE TABLE` / `CTAS` in an attached namespace

When a directory is attached as a namespace, `CREATE TABLE` and `CREATE TABLE AS SELECT` write datasets into the namespace root.

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

-- Schema-only (creates an empty dataset)
CREATE OR REPLACE TABLE ns.main.my_empty (id BIGINT, s VARCHAR);

-- CTAS (writes query results)
CREATE OR REPLACE TABLE ns.main.my_dataset AS
  SELECT 1::BIGINT AS id, 'a'::VARCHAR AS s
  UNION ALL
  SELECT 2::BIGINT AS id, 'b'::VARCHAR AS s;

SELECT count(*) FROM ns.main.my_dataset;
DETACH ns;
```

`CREATE TABLE` and CTAS default to data storage version `2.2`. Override it with
`WITH (data_storage_version = '<version>')` when another version is required.

Directory and REST Lance tables do not support generated column definitions.
Use CTAS to store the result of a computed expression as an ordinary column.

`WITH (enable_stable_row_ids = true)` creates the table with stable row ids, as for `COPY`, including for
tables created through a REST namespace. In a directory namespace, `CREATE OR REPLACE TABLE` keeps the
existing table's setting and fails when the option asks for another one; in a REST namespace it drops and
recreates the table, so the option (default off) applies to the new table. `CREATE TABLE` and CTAS reject
any other `WITH` option.

```sql
CREATE TABLE ns.main.my_stable WITH (enable_stable_row_ids = true) AS
  SELECT 1::BIGINT AS id, 'a'::VARCHAR AS s;
```

## DML on attached tables

These statements apply to tables inside an attached namespace (e.g. `ns.main.my_table`).

### `INSERT`

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

INSERT INTO ns.main.my_table VALUES (3::BIGINT, 'c'::VARCHAR);
INSERT INTO ns.main.my_table SELECT 4::BIGINT AS id, 'd'::VARCHAR AS s;

DETACH ns;
```

### `UPDATE`

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

UPDATE ns.main.my_table SET s = 'bb' WHERE id = 2;
UPDATE ns.main.my_table SET s = 'x'; -- update all rows
UPDATE ns.main.my_table SET s = DEFAULT WHERE id = 2;

DETACH ns;
```

An `UPDATE` commits against the table version its scan read. `COMMIT` fails with a retryable
conflict when another writer, or an earlier statement of the same transaction, updated or deleted
rows of a fragment it updates; changes to other fragments do not conflict. See
[Transactions](#transactions) for what one transaction may contain.

A rewrite of a Lance fragment takes one new value per affected row, so `UPDATE ... FROM` assigns
each target row once. When several source rows match the same target row, Lance applies one of the
matches and counts, and returns, that target row once; which match is applied is not guaranteed.

### `DELETE`

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

DELETE FROM ns.main.my_table WHERE id <= 2;
DELETE FROM ns.main.my_table WHERE id IN (SELECT id FROM staging);
DELETE FROM ns.main.my_table USING staging s WHERE my_table.id = s.id;
DELETE FROM ns.main.my_table; -- delete all rows

DETACH ns;
```

DELETEs of different rows both commit in concurrent connections, even when the rows share a
fragment. `COMMIT` still fails with a retryable conflict when another writer deleted one of the same
rows or rewrote one of the fragments (`UPDATE`, `MERGE`, compaction). See
[Transactions](#transactions) for what one transaction may contain.

### `RETURNING`

`INSERT` and `UPDATE` return the new row values, including evaluated defaults
and assignments; `DELETE` returns the old values. Expressions, aliases, and
`RETURNING *` use DuckDB's normal binding rules. `UPDATE ... FROM` and
`DELETE ... USING` return each affected target row once even when several
source rows match it.

```sql
INSERT INTO ns.main.my_table VALUES (5, 'e') RETURNING id, s;
UPDATE ns.main.my_table SET s = upper(s) WHERE id = 5 RETURNING *;
DELETE FROM ns.main.my_table WHERE id = 5 RETURNING id, s;
```

For `DELETE ... RETURNING`, ordinary columns and DuckDB's signed `rowid` are
supported, including aliases and expressions. References to the unsigned Lance
virtual columns (`_rowid`, `_rowaddr`, `_row_created_at_version`, and
`_row_last_updated_at_version`) are rejected during binding, before deletion.
This also applies when a macro expansion or lambda capture references one of
these columns. A physical column named `rowid` follows normal DuckDB shadowing
rules. The unsigned virtual columns remain available in table scans and DELETE
predicates. `RETURNING *` expands ordinary columns.

Returned rows have no guaranteed order. They describe the statement's affected
rows; inside an explicit transaction they do not imply that `COMMIT` has
succeeded. The existing [transaction restrictions](#transactions) still apply.

A single `INSERT`, `UPDATE`, or `DELETE` CTE can feed a `SELECT`. A statement
containing a modifying CTE and a Lance write cannot combine multiple writes,
including other DML operations, `CREATE TABLE AS`, `COPY TO`, or query-backed
`CREATE TYPE`. These combinations fail before execution; ordinary CTAS and COPY
with read-only inputs still work.

### `MERGE INTO`

`MERGE` is supported on Lance tables, including:
- `WHEN MATCHED` with `UPDATE` / `DELETE` / `DO NOTHING` / `ERROR`
- `WHEN NOT MATCHED` (`BY TARGET`) with `INSERT` / `DO NOTHING`
- `WHEN NOT MATCHED BY SOURCE` with `UPDATE` / `DELETE` / `DO NOTHING`
- `RETURNING` (including DuckDB's `merge_action` virtual column)

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

MERGE INTO ns.main.my_table AS t
USING (
  SELECT 2::BIGINT AS id, 'bb'::VARCHAR AS s
  UNION ALL
  SELECT 3::BIGINT AS id, 'c'::VARCHAR AS s
) AS src
ON t.id = src.id
WHEN MATCHED THEN UPDATE SET s = src.s
WHEN NOT MATCHED THEN INSERT (id, s) VALUES (src.id, src.s);

MERGE INTO ns.main.my_table AS t
USING (SELECT 3::BIGINT AS id) AS src
ON t.id = src.id
WHEN MATCHED THEN DELETE
RETURNING merge_action, id, s;

DETACH ns;
```

Notes:
- Mutating the same target row more than once in a single `MERGE` raises a constraint error.
- `MERGE` uses a single Lance transaction per statement, committed against the table version its
  scan read, with the same conflicts as `UPDATE`.

### `TRUNCATE TABLE`

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

TRUNCATE TABLE ns.main.my_table;

DETACH ns;
```

### Transactions

Run `CREATE TABLE`, `CREATE TABLE AS` and `DROP TABLE` on attached Lance tables
in autocommit mode. These operations change the namespace immediately and
cannot be rolled back.

Every `INSERT`, `UPDATE`, `DELETE` and `MERGE` on an attached Lance table builds its own Lance
transaction against the table version its scan read. `COMMIT` publishes them one at a time, each
as its own Lance commit. Lance has no commit that spans several statements or several datasets, and
a statement cannot read the uncommitted writes of an earlier statement of the same transaction.

Two such commits on the same table conflict unless they are appends or deletes of different rows.
To keep `COMMIT` from failing half-way, with the earlier statements already published, or from
silently dropping a change, a `DELETE`, `UPDATE` or `MERGE` that cannot follow the table's earlier
write in the transaction fails with a `Not implemented Error`. The statement is not executed;
`ROLLBACK` discards the transaction's earlier writes.

| DML statements on one table in one transaction | Supported |
|---|---|
| `INSERT` after earlier DML | yes |
| `DELETE` after `DELETE` | yes, if they delete different rows; a shared row still fails `COMMIT` with a retryable conflict |
| `UPDATE` or `MERGE` after earlier DML | no |
| `DELETE` after `INSERT`, `UPDATE` or `MERGE` | no |
| `DELETE FROM t` without a filter, or any `DELETE` after it | no |

Limits that remain:
- Reads inside the transaction see the table as of the start of each statement, not the
  transaction's own earlier writes. `INSERT ... SELECT` from the table being written does not see
  the transaction's earlier `INSERT`.
- A transaction that writes several Lance tables commits them one after another. If a later commit
  fails (for example because of a concurrent writer), the earlier tables stay committed.

## DDL on attached tables

### `DROP TABLE`

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

DROP TABLE ns.main.my_table;
DROP TABLE IF EXISTS ns.main.my_table;

DETACH ns;
```

Notes:
- Directory namespaces reject unsafe dataset names that attempt path traversal.

### `ALTER TABLE`

`ALTER TABLE ... OPTIMIZE INDEXES` is described in the Maintenance SQL section.

Schema evolution:

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

ALTER TABLE ns.main.my_table
  ADD COLUMN age_plus_one BIGINT;
UPDATE ns.main.my_table SET age_plus_one = age + 1;

ALTER TABLE ns.main.my_table RENAME COLUMN score TO score2;
ALTER TABLE ns.main.my_table ALTER COLUMN age TYPE BIGINT;
ALTER TABLE ns.main.my_table ALTER COLUMN embedding TYPE FLOAT[128];
ALTER TABLE ns.main.my_table DROP COLUMN score2;
ALTER TABLE ns.main.my_table ALTER COLUMN age SET NOT NULL;
ALTER TABLE ns.main.my_table ALTER COLUMN age DROP NOT NULL;

DETACH ns;
```

When renaming a top-level column or changing its type, nullability, or comment,
use the name shown by `DESCRIBE`. DuckDB matches these names case-insensitively
and adds suffixes when external field names collide. A rename preserves the
requested spelling of the new name.

Stored defaults must pass DuckDB's default binder; they cannot reference other
columns or use DataFusion-only functions. Use literal or cast-literal defaults
with the current DuckDB target. DuckDB normally expands nonliteral defaults
and inline `NOT NULL` or `UNIQUE` constraints into multiple steps. An
`ADD COLUMN IF NOT EXISTS` without inline constraints skips this expansion,
so a supported expression such as `DEFAULT (4 + 2)` can be applied directly.
Lance rejects an addition before publishing the column if another step follows
in the same statement. This also applies to a plain addition followed by
another command inside `IMPORT DATABASE`. To add a non-nullable column with
a literal default, issue `ADD COLUMN ... DEFAULT ...` and then
`ALTER COLUMN ... SET NOT NULL` as separate statements. Each commits separately.

Table and column comments:

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

COMMENT ON TABLE ns.main.my_table IS 'table comment';
COMMENT ON COLUMN ns.main.my_table.age_plus_one IS 'col comment';

DETACH ns;
```

Notes:
- `ALTER COLUMN ... SET NOT NULL` and `DROP NOT NULL` update Lance nullability metadata.
  `SET NOT NULL` rejects a column containing NULL values; subsequent writes enforce the constraint.

### Table configuration

Read and update dataset-level configuration entries stored in Lance `manifest.config`:

```sql
ATTACH 'path/to/dir' AS ns (TYPE LANCE);

-- Set or overwrite one or more configuration keys in a single commit.
ALTER TABLE ns.main.my_table SET (
  'lance.compaction.target_rows_per_fragment' = 1048576,
  'lance.auto_cleanup.interval' = 20
);

-- Inspect all configured entries (sorted by key).
SELECT key, value FROM lance_config('ns.main.my_table');
SELECT key, value FROM lance_config('path/to/dataset.lance');

-- Remove specific keys without affecting other entries.
ALTER TABLE ns.main.my_table RESET (
  'lance.compaction.target_rows_per_fragment'
);

DETACH ns;
```

Notes:
- `ALTER TABLE ... SET (...)` and `ALTER TABLE ... RESET (...)` operate on attached Lance tables and require autocommit.
- Both statements apply all specified keys in a single atomic Lance commit with merge/delete semantics: keys not listed in the statement remain unchanged.
- Option values in `SET (...)` must be constant expressions and are stored as `VARCHAR`. `NULL` values are rejected; use `RESET (...)` to remove a key.
- `SET (...)` and `RESET (...)` pass raw key-value pairs directly to Lance, where values are stored as strings and validation follows Lance's timing. For example, in Lance 15.0.0 a malformed raw `lance.auto_cleanup.interval` value can commit and fail later when the cleanup hook runs (see [lance-format/lance#11739](https://github.com/lance-format/lance/issues/11739)); use [`SET/UNSET AUTO_CLEANUP`](#auto-cleanup-configuration) for validated auto-cleanup settings.
- `lance_config` is read-only, accepts either a dataset path string literal or an attached Lance table name, and returns `(key VARCHAR, value VARCHAR)` sorted lexicographically by `key`.

## Index DDL

Index DDL accepts a dataset path or an attached table name. On an attached
table, an explicit transaction can create one BTREE or INVERTED index or
drop one index. The writing connection sees the pending change in
`SHOW INDEXES`. Searches and other connections use committed indexes until
`COMMIT` publishes the new version. `ROLLBACK` discards the change.
Unpublished index files may remain until Lance cleans them up.
Run other writes in a separate transaction. Index DDL on a path takes effect
immediately.

Use double quotes around a table name that contains a dot. For example,
`CREATE INDEX by_id ON ns.main."sales.q1" (id) USING BTREE`,
`SHOW INDEXES ON ns.main."sales.q1"` and
`DROP INDEX by_id ON ns.main."sales.q1"` all target the table named
`sales.q1` in the attached `ns` catalog. If a directory table matches but
cannot be opened, these statements fail instead of selecting another table
with the same name later in the search path. For a relative directory,
keep the working directory fixed while using these statements.

### `CREATE INDEX`

Vector ANN index:

```sql
CREATE INDEX vec_idx ON 'path/to/dataset.lance' (vec)
USING IVF_FLAT WITH (num_partitions=1, metric_type='l2');
```

Scalar index:

```sql
CREATE INDEX label_idx ON 'path/to/dataset.lance' (label)
USING BTREE;
```

Full-text index:

```sql
CREATE INDEX text_idx ON 'path/to/dataset.lance' (text)
USING INVERTED;
```

`CREATE INDEX IF NOT EXISTS` skips creation when the dataset already owns an
index with that name. It writes no dataset version and does not replace the
existing index, even with `WITH (replace=true)`. Without the clause, a duplicate
name is an error.

```sql
CREATE INDEX IF NOT EXISTS vec_idx ON 'path/to/dataset.lance' (vec)
USING IVF_FLAT WITH (num_partitions=1, metric_type='l2');
```

Notes:
- `CREATE INDEX` currently supports a single column.
- Option names in `WITH (...)` are case-insensitive, and each option may be given once.
- Vector indices accept these options; any other option, or a value of the wrong type, is an error:
  - every type: `metric_type` (`l2` by default, `euclidean`, `cosine`, `dot`, `hamming`),
    `num_partitions` (default 256), `version` (`v3`; `legacy` only for `IVF_PQ`)
  - `IVF_PQ`, `IVF_HNSW_PQ`: `num_bits` (default 8), `num_sub_vectors` (16), `max_iterations` (50)
  - `IVF_SQ`, `IVF_HNSW_SQ`: `num_bits` (default 8), `sample_rate` (256)
  - `IVF_RQ`: `num_bits` (default 8)
  - `IVF_HNSW_*`: `hnsw_m`, `hnsw_ef_construction`, `hnsw_max_level`, `hnsw_prefetch_distance`
    (Lance's defaults). To disable prefetching, give the full option set as `params` JSON with
    `"hnsw_prefetch_distance": null`.
- Scalar and full-text index options are passed to Lance with lower-cased names. Lance validates
  their values and ignores names it does not recognize.
- `params = '<json object>'` supplies the complete option set, with names as written, and cannot
  be combined with other options except `replace` and `train`.
- For optional vector parameters, JSON `null` means omission, except that
  `hnsw_prefetch_distance: null` disables prefetching.
- Vector indices require a fixed-size vector column. If a dataset was written with
  `FLOAT[]` / `DOUBLE[]`, first cast it with `ALTER TABLE ... ALTER COLUMN ... TYPE FLOAT[N]`
  (or `DOUBLE[N]`) and then create the index.

### `SHOW INDEXES`

```sql
SHOW INDEXES ON 'path/to/dataset.lance';
SHOW INDEXES ON ns.main.docs WITH COVERAGE;
```

`WITH COVERAGE` appends five `UBIGINT` columns after `details`. Plain
`SHOW INDEXES` keeps its five columns. Both forms also accept `FROM` in place of `ON`.

| Column | Meaning |
| --- | --- |
| `segment_count` | Number of segments visible for the logical index |
| `covered_fragment_count` | Current fragments covered by at least one segment |
| `current_fragment_count` | Fragments in the selected dataset snapshot |
| `missing_fragment_count` | Current fragments outside the index |
| `stale_fragment_count` | Fragment IDs in the index that are absent from the snapshot |

Lance accounts for fragment reuse before reporting coverage. Overlapping
segments count a fragment once. All four fragment counts are `NULL` for system
indexes such as `__lance_frag_reuse` and whenever Lance has no coverage
summary. This includes staged builds and legacy indexes listed without a
native description during a pending drop. Their segment counts are still
available. A committed, untrained BTree has zero covered fragments.

After an append, a positive `missing_fragment_count` can help identify indexes
to catch up with `ALTER INDEX ... OPTIMIZE`. If all fragments are covered,
`segment_count` can still grow. Use it to decide how many segments to
consolidate with `mode = 'merge'`. The existing `rows_indexed` is an estimate.

### `CALL lance_prewarm_index`

```sql
CALL lance_prewarm_index('s3://bucket/docs.lance', 'vec_idx');
```

Pass two strings, the dataset path or URI and the case-sensitive index name.
For an attached table, use its underlying dataset path. The call targets only
the current committed snapshot, resolved at execution. It returns one row
with `success BOOLEAN` set to `true` when Lance finishes prewarming. A missing
index raises a catalog error.

Lance applies the default prewarm for the index type. For example, full-text
prewarming caches posting lists. A phrase query may still fetch positions.
Connections to the same DuckDB database share the cache for local searches.
Entries can be evicted. Namespace-delegated searches use the service's cache.
Prewarming preserves the dataset version.

### `DROP INDEX`

```sql
DROP INDEX vec_idx ON 'path/to/dataset.lance';
```

`DROP INDEX IF EXISTS` skips a missing name without writing a dataset version;
other failures are still errors. Without the clause, a missing name is an error.

```sql
DROP INDEX IF EXISTS vec_idx ON 'path/to/dataset.lance';
```

Both clauses accept a dataset path or an attached Lance table name and work the
same inside an explicit transaction: a no-op stages no pending write.

### `ALTER INDEX ... OPTIMIZE`

```sql
ALTER INDEX vec_idx
ON 'path/to/dataset.lance'
OPTIMIZE WITH (mode = 'append');
```

Use `ALTER TABLE ... OPTIMIZE INDEXES` for every index; see the Maintenance SQL section for the modes.

## Maintenance SQL

Maintenance statements accept either:
- A dataset path string literal (for example `'path/to/dataset.lance'`)
- An attached Lance table name (for example `ns.main.my_table`)

For maintenance statements, if normal name resolution finds an attached Lance
table, a string such as `'maint.main.t'` or `'docs'` selects that table;
otherwise it falls back to opening a dataset path. Use an explicit path such as
`'./docs'` or `'./docs.lance'` to target a relative directory even when an
attached Lance table shares the name. This differs from index DDL
(`SHOW INDEXES ON '...'`), where string literals always open a dataset path. An
unreadable directory table earlier in the search path stops maintenance instead
of redirecting to another table.

In a read-only transaction, you can use `SHOW MAINTENANCE` and preview
`OPTIMIZE` or `VACUUM LANCE` with `dry_run = true` on a table name or dataset
path.
Running cleanup or changing the cleanup policy requires autocommit.
Compacting files or optimizing indexes requires a writable transaction.

### `OPTIMIZE`

```sql
OPTIMIZE 'path/to/dataset.lance' WITH (
  target_rows_per_fragment = 1048576,
  max_rows_per_group = 1024,
  max_bytes_per_file = 0,
  min_bytes_per_file = 1048576,
  materialize_deletions = true,
  materialize_deletions_threshold = 0.1,
  num_threads = 0,
  batch_size = 0,
  io_buffer_size = 1048576,
  defer_index_remap = false,
  index_remap_mode = 'direct',
  compaction_mode = 'try_binary_copy',
  binary_copy_read_batch_bytes = 16777216,
  max_source_fragments = 100,
  max_source_rows = 1000000,
  max_source_bytes = 1073741824,
  source_budget_mode = 'soft',
  excluded_fragment_ids = [3, 7],
  max_overlays_per_fragment = 10,
  data_storage_version = '2.2',
  max_data_files_per_fragment = 1,
  scope = 'all',
  data_cache_bytes = 8388608
);
```

Options are forwarded to Lance's compaction planner. The enum values are:
- `index_remap_mode`: `compact` or `direct`.
- `compaction_mode`: `reencode`, `try_binary_copy`, or `force_binary_copy`.
- `source_budget_mode`: `hard` or `soft`.
- `scope`: `all`, `rewrite_fragments`, or `repack_columns`.

`excluded_fragment_ids` is a numeric list. `data_storage_version` accepts Lance
version selectors such as `2.0`, `2.1`, `2.2`, `stable`, and `next`. The
selector sets the format of files written by this run. Other files keep their
format, and future writes keep the dataset's default. See the
[Lance 15 format options](https://github.com/lance-format/lance/blob/v15.0.0/rust/lance-table-runtime/src/optimize/planning.rs#L307-L324).
`io_buffer_size` controls compaction I/O buffering, while `data_cache_bytes`
controls the output writer's column-data cache. `binary_copy_read_batch_bytes`
sets the read batch size used by binary copy.

For compatibility, zero means "use the Lance default" for
`target_rows_per_fragment`, `max_rows_per_group`, `max_bytes_per_file`,
`num_threads`, and `batch_size`. This conversion does not apply to newer
options: Lance rejects zero source budgets, `min_bytes_per_file = 0`, and
`max_data_files_per_fragment = 0`. For `max_overlays_per_fragment`, omission
keeps the Lance default, zero selects every fragment with an overlay, and
explicit `NULL` disables the overlay-count trigger.

The `max_source_fragments`, `max_source_rows`, and `max_source_bytes` options
bound the source tasks admitted by one OPTIMIZE call; they do not split an
indivisible task. Hard mode rejects an over-budget first task. Soft mode admits
that task so the call can make progress, then stops if it exceeds a budget.
Source bytes include data and overlay files, but not separate Blob v2 payload
files.

Lance considers a fragment for column repacking when its live data-file count
exceeds `max_data_files_per_fragment`. The threshold is unset by default, which
disables repacking. Set it to at least 1 when using `scope = 'repack_columns'`.
See the [Lance 15 repack criteria](https://github.com/lance-format/lance/blob/v15.0.0/rust/lance-table-runtime/src/optimize/planning.rs#L282-L306).

The scope determines which operations Lance commits.

| Scope | Work | Lance transaction sequence |
|---|---|---|
| `rewrite_fragments` | Rewrite selected fragments and materialize deletions | `ReserveFragments`, then `Rewrite` |
| `repack_columns` | Repack data files without rewriting fragment identities or deletion files | `DataReplacement` |
| `all` | Rewrite first, then repack the remaining fragments | `ReserveFragments`, `Rewrite`, then `DataReplacement` |

With `scope = 'all'`, Lance commits the rewrite first and the repack separately.
After an error or cancellation, the rewrite may already be visible. Reopen the
latest snapshot and rerun `OPTIMIZE` so Lance plans the remaining work against
that snapshot. See the [Lance 15 commit order and retry contract](https://github.com/lance-format/lance/blob/v15.0.0/rust/lance-table-runtime/src/optimize/commit.rs#L124-L135).

Returns:
- `Operation` (`compact`)
- `Target`
- `MetricsJSON` (compaction metrics or a preview)

To see whether the first task fits a maintenance window, preview the plan:

```sql
OPTIMIZE ns.main.docs WITH (max_source_fragments = 8, dry_run = true);
```

The preview writes no files and reserves no version. A subsequent `OPTIMIZE`
plans again against the table it opens. The preview's `MetricsJSON` includes
`dry_run`, `read_version`, `source_budget`, `tasks` and `tasks_truncated`.

- Compare `source_budget.candidate_tasks` with `selected_tasks`. A nonzero
  candidate count with zero selected tasks means the first task did not fit.
  Check `limiting_budgets` and `next_task_source_*` for the first deferred task.
  Soft mode can admit an oversized first task.
- `selected_source_rows`, `selected_source_fragments` and `selected_source_bytes`
  cover all admitted tasks. Bytes are null without a byte limit or when unknown.
- Each selected task shows its `kind` (`rewrite_fragments` or `repack_columns`),
  `fragment_count` and input `fragment_ids`. The preview lists at most 1,000
  tasks and 1,000 IDs in total. `tasks_truncated` indicates omitted tasks or IDs.

### `VACUUM LANCE`

Running cleanup requires autocommit for both table names and dataset paths.
Lance deletes files immediately, so `ROLLBACK` cannot restore removed versions.
If you previously ran cleanup alongside pending writes, use `dry_run = true`
to preview it in the transaction, commit the writes, then run cleanup as a
separate statement. Review the preview again after committing if the writes
change which versions you want to keep.

When `versions`, `older_than_seconds` and `retain_n_versions` are omitted, cleanup retains
versions from the last 14 days. This also applies when only the safety flags are
supplied. Set `older_than_seconds = 0` to use the current time as the cutoff, or
set `retain_n_versions` alone to keep the most recent versions by count. When both
selectors are supplied, a version must fall outside both retention windows to be
eligible for removal. Lance always keeps the current version. If a tagged version
would expire, cleanup fails by default. Set `error_if_tagged_old_versions = false`
to preserve that version and continue cleaning up the others.

Use `versions = [1, 3]` to select specific historical versions. Lance intersects
the list with any explicit age and count limits and protects branch dependencies.
An empty list is an error. Lance can also reclaim unreferenced files under its
normal orphan-file rules. Use `dry_run = true` to preview a cleanup:

```sql
VACUUM LANCE 'path/to/dataset.lance' WITH (versions = [1, 3], dry_run = true);
```

The preview returns `dry_run`, `read_version`, `stats`, `candidate_files`,
`candidate_file_limit`, `candidate_files_truncated`, `referenced_branches` and
`warnings` in `MetricsJSON`. Statistics cover all candidates. Lance includes
up to 1,000 file details. The preview describes the snapshot identified by
`read_version`. A later cleanup builds its plan from the dataset state at
execution time. See [Lance 15.0.0 cleanup preview and execution](https://github.com/lance-format/lance/blob/v15.0.0/rust/lance/src/dataset/cleanup.rs#L780-L815).

`delete_rate_limit` bounds deleted paths per second, including paths in a bulk
request. `delete_concurrency` bounds concurrent delete operations. Both take
positive integers and apply across cascaded branches.

```sql
VACUUM LANCE 'path/to/dataset.lance' WITH (
  older_than_seconds = 1209600,
  delete_unverified = false,
  error_if_tagged_old_versions = true,
  retain_n_versions = 3
);
```

Returns:
- `Operation` (`cleanup`)
- `Target`
- `MetricsJSON` for an executed cleanup includes `bytes_removed`, `old_versions`,
  `failed_deletes`, `data_files_removed`, `transaction_files_removed`,
  `index_files_removed` and `deletion_files_removed`.

Notes:
- Cleanup is best-effort: a file that cannot be deleted is counted in `failed_deletes` and left in place for a later run instead of failing the statement.
- Cleanup with `delete_unverified = true` removes unreferenced data and index
  files regardless of age, including files from uncommitted writes. Within one
  DuckDB instance, only one such cleanup can run at a time. While cleanup is
  running, a Lance write can start only if both targets resolve to different
  local datasets, even when cleanup specifies its target by path. Local paths,
  `file://` URLs, `..` components, and symlinks that resolve to the same dataset
  still conflict. Cleanup by path fails if any Lance write is active. Cleanup
  by catalog table can start alongside active writes only if each write is
  bound to a catalog table whose local dataset is known to differ from the
  cleanup target. An active `COPY ... (FORMAT lance)` therefore blocks
  table-bound cleanup even when it writes to a different local dataset.
  Object-store URLs and REST namespace tables have unknown dataset identities
  for these checks. Cleanup targeting either rejects all Lance writes in the
  instance. An active write to either, including REST `CREATE OR REPLACE TABLE`,
  prevents destructive cleanup anywhere in the instance. These restrictions
  cover writes in progress and writes awaiting `COMMIT`, including DML,
  `CREATE TABLE` and CTAS, index changes, maintenance writes, and schema changes
  that rewrite data. A conflict aborts the transaction that encounters it, so a
  following `COMMIT` rolls back that transaction. A read-only preview with
  `dry_run = true` is allowed while writes are pending. Coordinate separately
  with Lance writers outside the DuckDB instance.

### `ALTER INDEX ... OPTIMIZE` and `ALTER TABLE ... OPTIMIZE INDEXES`

```sql
ALTER INDEX vec_idx
ON 'path/to/dataset.lance'
OPTIMIZE WITH (
  mode = 'merge',
  num_indices_to_merge = 4
);
```

```sql
ALTER TABLE 'path/to/dataset.lance' OPTIMIZE INDEXES [WITH (...)];
```

`ALTER INDEX ... OPTIMIZE` requires the named index to exist. An existing index with no new rows can complete successfully.

`ALTER TABLE ... OPTIMIZE INDEXES` optimizes every index of the table in one statement and accepts the same options (`index_name` is `null` in the metrics; a table without indices is a no-op). Lance may skip an index it cannot rewrite (for example one of an unknown type or a newer segment version) and only logs a warning that this extension does not surface; the metrics do not list skipped indices, so check `SHOW INDEXES` when it matters.

Supported `mode` values:
- `append` (default for `ALTER INDEX`): index new rows as one more segment; IVF partitions are never rebalanced
- `auto` (default for `ALTER TABLE ... OPTIMIZE INDEXES`): Lance's default merge count. A vector index appends a segment (always, if its segments use different IVF models), or merges all segments when a partition splits or joins, and with no new rows it may rebalance one segment or do nothing; scalar indices (BTree, Bitmap, NGram, INVERTED and the others) replace their newest segment with a merge of it and the new rows instead of adding one; with stable row ids, older segments that cover fragments with deletions are rewritten too
- `merge` (`num_indices_to_merge` defaults to 1; `enable_partition_rebalancing = true` also splits or joins partitions inside the merged segments)
- `retrain`: retrain vector indices over all rows (Lance supports it for v3 vector indices only; scalar indices only merge their newest segment, as under `auto`); rejects `num_indices_to_merge`

`enable_partition_rebalancing` is only valid with `mode = 'merge'`, and `retrain` must not conflict with an explicit `mode`. Option names in `WITH (...)` are case-insensitive across all maintenance statements. Under `auto` a vector index gains one segment per run unless a partition splits or joins. A scheduled job that must keep the segment count flat should use `mode = 'merge', num_indices_to_merge = 1, enable_partition_rebalancing = true`; a larger `num_indices_to_merge` consolidates segments that have already accumulated.

Returns:
- `Operation` (`optimize_index`)
- `Target`
- `MetricsJSON`

### Auto cleanup configuration

```sql
ALTER TABLE 'path/to/dataset.lance'
SET AUTO_CLEANUP WITH (interval = 1, older_than = '1h', retain_versions = 3,
                       delete_rate_limit = 1000, delete_concurrency = 4);

ALTER TABLE 'path/to/dataset.lance' UNSET AUTO_CLEANUP;

SHOW MAINTENANCE ON 'path/to/dataset.lance';
```

`SHOW MAINTENANCE` returns key/value rows including:
- `enabled`
- `interval` (if configured)
- `older_than` (if configured)
- `retain_versions` (if configured)
- `delete_rate_limit` and `delete_concurrency` (if configured)

`SET AUTO_CLEANUP` and `UNSET AUTO_CLEANUP` require autocommit for table names
and dataset paths. Lance commits the policy immediately and that commit can
already run cleanup under the new policy, so `ROLLBACK` restores neither.

`SET AUTO_CLEANUP` replaces these settings together. Omitted optional settings
revert to Lance's defaults. `UNSET AUTO_CLEANUP` removes these settings together.
For a table using Lance's native retention rules, `SHOW MAINTENANCE` displays
its `policy_interval`. Change that policy in Lance. SQL rejects `SET` and
`UNSET` on these tables and preserves the policy's delete limits.

## Versions and tags

Every committed write creates a new dataset version. `lance_versions`, `lance_tags` and `lance_branches` are read-only and accept a dataset path string literal or an attached Lance table name.

```sql
-- List versions and the tags that point at them.
SELECT version, "timestamp", tags FROM lance_versions('path/to/dataset.lance');

-- Find retained snapshots on dev, including versions without tags.
SELECT version, timestamp_ns, tags
FROM lance_versions('ns.main.my_table', branch := 'dev')
ORDER BY version DESC;

-- List tags.
SELECT tag, version, branch, created_at, updated_at FROM lance_tags('ns.main.my_table');

-- List branches and their custom metadata.
SELECT branch, parent_branch, parent_version, created_at, manifest_size, metadata
FROM lance_branches('path/to/dataset.lance');
```

- `lance_versions` returns `version` (`BIGINT`), `timestamp` (`TIMESTAMP WITH TIME ZONE`) and `tags` (`VARCHAR[]`).
- For a path, URI or Directory table, pass the branch name to `lance_versions` (for example, `branch := 'feature/model'`). Without this argument, the function lists the branch opened by the target. The dataset root opens `main` and a direct path such as `dataset.lance/tree/dev` opens `dev`. REST tables do not support the `branch` argument.
- History and tags are live metadata reads. Coordinate concurrent writes, branch replacement and cleanup if you need a consistent listing across both.
- Select the virtual column `timestamp_ns` by name to read the commit time reported by Lance at nanosecond precision (`TIMESTAMPTZ_NS`). It is `NULL` when DuckDB cannot represent the instant as a finite nanosecond timestamp. A timestamp carries no branch identity. On a table attached at the dataset root, `AT (TIMESTAMP => ...)` searches `main` even if the timestamp came from `dev`.
- Version numbers are local to a branch. Read version 3 on `dev` with `AT (VERSION => 'branch:dev:3')`. An explicit version also identifies a specific snapshot when commit times coincide or run out of order.
- `lance_tags` returns `tag`, `version`, `branch` (`NULL` for the main branch), `created_at` and `updated_at`.
- `lance_branches` returns `branch`, `parent_branch` (`NULL` when the parent is the main branch), `parent_version` (`BIGINT`), `created_at` (`TIMESTAMP WITH TIME ZONE`), `manifest_size` (`BIGINT`) and `metadata` (`MAP(VARCHAR, VARCHAR)`). Branches are ordered by name and metadata keys are ordered within each map; the main branch itself is not listed. `lance_tags.branch` uses the same spelling and joins on this column. A branch is identified by its lineage rather than a head version, so read its current data with `AT (VERSION => 'branch:dev')` on an attached table. `parent_version` is the version on the parent branch from which this branch was created, not the branch's latest version.
- `lance_branches` lists branch refs from the dataset's storage. A REST-catalog-only branch is not visible through this function.
- Tags are shared by every branch of a dataset. `lance_versions` lists only the tags on the opened branch.

On managed REST tables, `lance_tags`, the `tags` column of `lance_versions`,
and `AT (VERSION => 'tag:release')` use the namespace's tag names and
targets. A catalog tag takes precedence over a physical tag with the same
name. Its creation and update times are `NULL` because the service does
not supply them. A historical tag read uses the tag lookup and listing
endpoints to verify the target and the exact spelling. Physical tags are also
visible when their refs can be read,
the namespace confirms the name is absent, and the target branch and
version are registered. Namespace permission errors propagate to the query.
Dataset paths, directory attachments and unmanaged REST tables read physical
tags directly.

### Create and drop branches

Use a writable directory attachment in autocommit mode. REST attachments
do not support branch DDL. For a relative directory, keep the working
directory fixed so the attachment still resolves to the same location.

```sql
ALTER TABLE ns.main.my_table CREATE BRANCH 'dev' AT VERSION 7;
ALTER TABLE ns.main.my_table CREATE BRANCH 'experiment' FROM BRANCH 'dev';
SELECT * FROM ns.main.my_table AT (VERSION => 'branch:experiment');
SELECT * FROM lance_branches('ns.main.my_table');
ALTER TABLE ns.main.my_table DROP BRANCH 'experiment';
ALTER TABLE ns.main.my_table DROP BRANCH 'dev';
```

Omit `FROM BRANCH` to fork from main. Omit `AT VERSION` to fork from the
source head at execution. Use exact branch names and positive versions.
Creating a branch requires a new name. Neither operation changes the main
version or selects a branch for later statements.

Dropping a branch can remove its entire history. Lance rejects deletion of
a branch with dependent branches or tags. Coordinate changes with cleanup,
table replacement and other clients. Finish reads and writes before dropping
or reusing a name, including case variants on case-insensitive filesystems.
If creation fails, a reservation can remain. If cleanup fails during deletion,
the ref may already be gone. Inspect the namespace before retrying.

### Create and drop tags

On a writable directory attachment, use `ALTER TABLE` to tag a committed
version or drop a tag. Both statements require autocommit.

```sql
ALTER TABLE ns.main.my_table CREATE TAG 'Release-2' AT VERSION 7;
SELECT * FROM ns.main.my_table AT (VERSION => 'tag:Release-2');
ALTER TABLE ns.main.my_table DROP TAG 'Release-2';

-- Pin a retained version on dev, even if main has the same version number.
ALTER TABLE ns.main.my_table CREATE TAG 'candidate' FROM BRANCH 'dev' AT VERSION 3;
SELECT * FROM ns.main.my_table AT (VERSION => 'tag:candidate');
ALTER TABLE ns.main.my_table DROP TAG 'candidate';
```

Use the exact branch name and a version from
`lance_versions('ns.main.my_table', branch := 'dev')`. Without `FROM BRANCH`,
the version refers to the attached table's main branch. A tag stays on that
version as the branch advances. Drop its tags before dropping a branch.
If the result of a tag change is uncertain, check the name, branch and
version in `lance_tags` before retrying.
Coordinate tag creation with other clients deleting or recreating the branch.

Creating a tag requires a new name and an existing positive version. New tag
names may contain ASCII letters, digits, underscores, hyphens and dots, subject
to Lance's naming rules. Dropping a tag takes its exact name and leaves the
version in place, subject to ordinary cleanup. Neither statement advances the
table version. When another client or attachment uses the same storage,
coordinate table replacement and operations that delete or re-create the same
tag (including case variants on case-insensitive filesystems). REST attachments
do not support these two write statements.

Run `CREATE TAG` and any cleanup that could remove its target version at
different times, even when both connections use the same attachment. This
includes automatic cleanup after ordinary writes. Cleanup reads the tag list
once and can delete a version whose tag was created after that read.
