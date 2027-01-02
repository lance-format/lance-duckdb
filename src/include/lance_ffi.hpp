#pragma once

#include "duckdb/common/arrow/arrow.hpp"

#include <cstddef>
#include <cstdint>

extern "C" {
typedef struct LanceSessionStats {
  uint64_t size_bytes;
  uint64_t approx_num_items;
} LanceSessionStats;

typedef struct LanceDebugCounters {
  uint64_t dataset_open_count;
  uint64_t namespace_describe_count;
  uint64_t commit_count;
} LanceDebugCounters;

// The exec plan takes ownership of `pool`, including on creation failure.
// Callbacks are thread-safe and must not throw. release runs after the last
// DataFusion reservation is dropped, which can outlive the plan and its
// streams.
typedef struct LanceMemoryPoolCallbacks {
  void *pool;
  void (*grow)(void *pool, size_t bytes);
  void (*shrink)(void *pool, size_t bytes);
  // 0: admitted, 1: out of memory, 2: other error. Failure leaves the
  // reservation unchanged and writes a NUL-terminated message into error
  // (capacity > 0). can_spill: the consumer handles a refusal by releasing
  // memory (DataFusion's partial aggregation emits its groups early).
  int32_t (*try_grow)(void *pool, size_t bytes, uint8_t can_spill, char *error,
                      size_t capacity);
  size_t (*reserved)(void *pool);
  size_t (*memory_limit)(void *pool);
  void (*release)(void *pool);
} LanceMemoryPoolCallbacks;

typedef struct LanceExecContext {
  uint32_t threads;
  LanceMemoryPoolCallbacks memory_pool;
} LanceExecContext;

typedef struct LanceStringList {
  const char **items;
  size_t count;
  const size_t *lengths;
} LanceStringList;

// lance_create_source_session takes ownership of the resolver even on
// failure. Each resolve_source call is followed by release_source on the
// same thread, including empty results and errors. destroy runs once after
// the last use. Callbacks must not throw or overwrite the FFI error slot.
typedef struct LanceSourceResolverCallbacks {
  void *resolver;
  int32_t (*resolve_source)(void *resolver, const char *uri,
                            const char ***out_keys, const char ***out_values,
                            size_t *out_count, const char **out_error);
  void (*release_source)(void *resolver);
  void (*destroy)(void *resolver);
} LanceSourceResolverCallbacks;

void *lance_create_session(uint64_t index_cache_size_bytes,
                           uint64_t metadata_cache_size_bytes);
void *
lance_create_source_session(void *parent_session,
                            const LanceSourceResolverCallbacks *callbacks);
void lance_close_session(void *session);
int32_t lance_session_get_stats(void *session, LanceSessionStats *out_stats);
int32_t lance_debug_get_counters(LanceDebugCounters *out_counters);
void lance_debug_reset_counters();

void *lance_open_dataset(const char *path);
void *lance_open_dataset_with_session(const char *path, void *session);
void *lance_open_dataset_with_storage_options(const char *path,
                                              const char **option_keys,
                                              const char **option_values,
                                              size_t options_len);
void *lance_open_dataset_with_storage_options_and_session(
    const char *path, const char **option_keys, const char **option_values,
    size_t options_len, void *session);
void *lance_open_dataset_with_storage_options_and_version(
    const char *path, const char **option_keys, const char **option_values,
    size_t options_len, void *session, uint8_t has_version, uint64_t version);
int32_t lance_dataset_version(void *dataset, uint64_t *out_version);
// 0: found, 1: every version is newer than the timestamp, -1: error.
int32_t lance_dataset_version_at_timestamp(void *dataset,
                                           int64_t timestamp_micros,
                                           uint16_t submicro_nanos,
                                           bool directory,
                                           uint64_t *out_version);
int32_t lance_dataset_checkout_version(void *dataset, uint64_t version,
                                       void **out_dataset);
int32_t lance_dataset_checkout_named_ref(void *dataset, const char *reference,
                                         void **out_dataset);
int32_t lance_dataset_uses_stable_row_ids(void *dataset,
                                          uint8_t *out_uses_stable_row_ids);
const char *lance_directory_snapshot_root(const char *root, bool resolve_links);
const char *lance_snapshot_identity(const char *locator,
                                    const char **option_keys,
                                    const char **option_values,
                                    size_t options_len);
int32_t lance_dir_namespace_list_tables(const char *root,
                                        const char **option_keys,
                                        const char **option_values,
                                        size_t options_len,
                                        LanceStringList *out_tables);
int32_t lance_dir_namespace_drop_table(const char *root, const char *table_name,
                                       const char **option_keys,
                                       const char **option_values,
                                       size_t options_len);
struct LanceBranchChange {
  const char *name;
  bool create;
  const char *from_branch;
  int64_t from_version;
};
int32_t lance_dir_namespace_mutate_branch(const char *root,
                                          const char *table_name,
                                          const char **option_keys,
                                          const char **option_values,
                                          size_t options_len,
                                          const LanceBranchChange *change);
void *lance_open_dataset_in_dir_namespace(
    const char *root, const char *table_name, const char **option_keys,
    const char **option_values, size_t options_len, const char **out_table_uri);
// Directory dataset versions start at one. Zero selects the latest manifest.
void *lance_open_dataset_in_dir_namespace_with_session(
    const char *root, const char *table_name, const char **option_keys,
    const char **option_values, size_t options_len, void *session,
    uint64_t version, const char **out_table_uri);
int32_t lance_namespace_list_tables(const char *endpoint,
                                    const char *namespace_id,
                                    const char *bearer_token,
                                    const char *api_key, const char *delimiter,
                                    const char *headers_tsv,
                                    LanceStringList *out_tables);
int32_t
lance_namespace_list_namespaces(const char *endpoint, const char *namespace_id,
                                const char *bearer_token, const char *api_key,
                                const char *delimiter, const char *headers_tsv,
                                LanceStringList *out_namespaces);
int32_t
lance_namespace_create_namespace(const char *endpoint, const char *namespace_id,
                                 const char *bearer_token, const char *api_key,
                                 const char *delimiter, const char *headers_tsv,
                                 bool if_not_exists);
int32_t
lance_namespace_drop_namespace(const char *endpoint, const char *namespace_id,
                               const char *bearer_token, const char *api_key,
                               const char *delimiter, const char *headers_tsv,
                               bool if_exists, bool cascade);
int32_t lance_json_arrow_schema_to_c(const char *json_schema,
                                     ArrowSchema *out_schema);
int32_t lance_namespace_describe_table_with_schema(
    const char *endpoint, const char *table_id, const char *bearer_token,
    const char *api_key, const char *delimiter, const char *headers_tsv,
    const char **out_schema_json);
int32_t lance_namespace_describe_table(
    const char *endpoint, const char *table_id, const char *bearer_token,
    const char *api_key, const char *delimiter, const char *headers_tsv,
    const char **out_location, const char **out_storage_options_tsv,
    const char *expected_managed_uri);
int32_t lance_namespace_drop_table(const char *endpoint, const char *table_id,
                                   const char *bearer_token,
                                   const char *api_key, const char *delimiter,
                                   const char *headers_tsv, bool if_exists);
void *
lance_open_dataset_in_namespace(const char *endpoint, const char *table_id,
                                const char *bearer_token, const char *api_key,
                                const char *delimiter, const char *headers_tsv,
                                const char **out_table_uri);
void *lance_open_dataset_in_namespace_with_session(
    const char *endpoint, const char *table_id, const char *bearer_token,
    const char *api_key, const char *delimiter, const char *headers_tsv,
    void *session, const char **out_table_uri);
void *lance_open_namespace_version(const char *endpoint, const char *table_id,
                                   const char *bearer_token,
                                   const char *api_key, const char *delimiter,
                                   const char *headers_tsv, void *session,
                                   int64_t version, const char *tag,
                                   const char **out_table_uri);
int32_t lance_namespace_list_tags(const char *endpoint, const char *table_id,
                                  const char *bearer_token, const char *api_key,
                                  const char *delimiter,
                                  const char *headers_tsv, void *session,
                                  LanceStringList *out_tags);
const char *
lance_namespace_request_identity(const char *endpoint, const char *table_id,
                                 const char *bearer_token, const char *api_key,
                                 const char *delimiter, const char *headers);
int32_t lance_dataset_checkout_latest_if_stale(void *dataset,
                                               void **out_new_dataset);
int32_t lance_dataset_namespace_checkout_latest_if_stale(
    void *dataset, const char *endpoint, const char *table_id,
    const char *bearer_token, const char *api_key, const char *delimiter,
    const char *headers_tsv, void *session, void **out_new_dataset,
    const char **out_table_uri);
void lance_close_dataset(void *dataset);

void *lance_get_schema(void *dataset);
void *lance_get_schema_for_scan(void *dataset);
void lance_free_schema(void *schema);
int32_t lance_schema_to_arrow(void *schema, ArrowSchema *out_schema);

int32_t lance_stream_next(void *stream, void **out_batch);
void lance_close_stream(void *stream);

void *lance_get_exec_schema(void *dataset, const uint8_t *exec_ir,
                            size_t exec_ir_len);
// A planned exec IR, whose output partitions can be read concurrently.
void *lance_create_exec_plan(void *dataset, const uint8_t *exec_ir,
                             size_t exec_ir_len,
                             const LanceExecContext *exec_ctx);
size_t lance_exec_plan_partition_count(void *plan);
// A stream over one output partition; it may outlive the plan.
void *lance_exec_plan_execute(void *plan, size_t partition);
void lance_free_exec_plan(void *plan);

int32_t lance_last_error_code();
const char *lance_last_error_message();
void lance_free_string(const char *s);
void lance_free_string_list(LanceStringList *list);
int32_t lance_normalize_source_uri(const char *uri, const char **out_uri);

int64_t lance_dataset_count_rows(void *dataset);
// DELETE, UPDATE and MERGE finish consume the handle on every return path.
// Abort only a handle that has not been passed to finish. A successful
// finish can return a null transaction when there is nothing to publish.
int32_t lance_delete_begin(void *dataset, void **out_delete_handle);
int32_t lance_delete_add_rowids(void *delete_handle, const uint64_t *row_ids,
                                size_t row_ids_len);
int32_t lance_delete_finish_uncommitted(void *delete_handle,
                                        void **out_transaction,
                                        int64_t *out_deleted_rows);
void lance_delete_abort(void *delete_handle);
int32_t lance_delete_all_uncommitted(void *dataset, void **out_transaction,
                                     int64_t *out_deleted_rows);

int32_t lance_dataset_add_columns(void *dataset,
                                  const ArrowSchema *new_columns_schema,
                                  const char **expressions,
                                  size_t expressions_len, uint32_t batch_size,
                                  const uint8_t *blob_columns,
                                  size_t blob_columns_len);
int32_t lance_dataset_drop_columns(void *dataset, const char **columns,
                                   size_t columns_len);
int32_t lance_dataset_alter_columns_rename(void *dataset, const char *path,
                                           const char *new_name);
int32_t lance_dataset_alter_columns_set_nullable(void *dataset,
                                                 const char *path,
                                                 uint8_t nullable);
int32_t lance_dataset_alter_columns_cast(void *dataset, const char *path,
                                         const ArrowSchema *new_type_schema);

int32_t lance_dataset_update_table_metadata(void *dataset, const char *key,
                                            const char *value);
int32_t lance_dataset_set_auto_cleanup(void *dataset, const char *options_json,
                                       const char **out_metrics);
int32_t lance_dataset_update_config_batch(void *dataset, const char **keys,
                                          const size_t *key_lens,
                                          const char **values,
                                          const size_t *value_lens, size_t len);
int32_t lance_dataset_update_schema_metadata(void *dataset, const char *key,
                                             const char *value);
int32_t lance_dataset_update_field_metadata(void *dataset,
                                            const char *field_path,
                                            const char *key, const char *value);

// Lance calls made on this thread fail once check(ctx) returns non-zero. A NULL
// check clears the hook.
void lance_set_interrupt_check(int32_t (*check)(void *ctx), void *ctx);

int32_t lance_dataset_compact_files(void *dataset);
int32_t lance_dataset_compact_files_with_options(void *dataset,
                                                 const char *options_json,
                                                 uint8_t dry_run,
                                                 const char **out_metrics_json);
int32_t lance_dataset_cleanup_old_versions(void *dataset,
                                           int64_t older_than_seconds,
                                           uint8_t delete_unverified);
int32_t lance_dataset_cleanup_old_versions_with_options(
    void *dataset, const char *options_json, const char **out_metrics_json);

typedef struct LanceConfigEntry {
  const char *key;
  size_t key_len;
  const char *value;
  size_t value_len;
} LanceConfigEntry;

int32_t lance_dataset_list_config_entries(void *dataset,
                                          LanceConfigEntry **out_entries,
                                          size_t *out_len);
void lance_free_config_entries(LanceConfigEntry *ptr, size_t len);
// Returns bytes borrowed from the dataset, or NULL for a missing key or error.
// The caller must use out_len and keep the dataset handle alive while reading.
const char *lance_dataset_get_table_metadata(void *dataset, const char *key,
                                             size_t *out_len);
const char *lance_dataset_list_schema_metadata(void *dataset);
const char *lance_dataset_list_field_metadata(void *dataset,
                                              const char *field_path);
const char *lance_dataset_list_indices(void *dataset);

// Version rows contain version, timestamp_micros, timestamp_nanos, tag_count
// and that many tag names. Tag rows contain name, version, branch,
// created_micros and updated_micros.
int32_t lance_dataset_list_versions(void *dataset, bool include_timestamp,
                                    bool include_tags,
                                    bool include_timestamp_ns,
                                    uint64_t recent_count,
                                    uint64_t requested_version,
                                    LanceStringList *out);
int32_t lance_dataset_list_tags(void *dataset, LanceStringList *out);
// Branches are returned as a positional string stream: six fields per branch
// (name, parent_branch, parent_version, created_micros, manifest_size,
// metadata_count) followed by that many key/value pairs.
int32_t lance_dataset_list_branches(void *dataset,
                                    LanceStringList *out_branches);
// A null version deletes the tag. An empty source branch uses the open dataset.
int32_t lance_dataset_mutate_tag(void *dataset, const char *tag,
                                 const char *from_branch,
                                 const int64_t *version);
int32_t lance_dataset_create_scalar_index(void *dataset, const char *column,
                                          const char *index_name,
                                          uint8_t replace);

uint64_t *lance_dataset_list_fragments(void *dataset, size_t *out_len);
void lance_free_fragment_list(uint64_t *ptr, size_t len);
typedef struct LanceFieldStats {
  uint32_t field_id;
  uint64_t bytes_on_disk;
} LanceFieldStats;

typedef struct LanceFragmentStats {
  uint64_t fragment_id;
  int64_t num_rows;
  // Physical row slots, deleted rows included; -1 when unknown or when the
  // dataset cannot be scanned in physical slices.
  int64_t physical_rows;
  uint64_t bytes_on_disk;
} LanceFragmentStats;

LanceFragmentStats *lance_dataset_list_fragment_stats(void *dataset,
                                                      size_t *out_len);
void lance_free_fragment_stats_list(LanceFragmentStats *ptr, size_t len);

LanceFieldStats *lance_dataset_list_field_stats(void *dataset, size_t *out_len);
void lance_free_field_stats_list(LanceFieldStats *ptr, size_t len);

typedef struct LanceNamedFieldStats {
  const char *name;
  uint64_t bytes_on_disk;
} LanceNamedFieldStats;

LanceNamedFieldStats *lance_dataset_list_named_field_stats(void *dataset,
                                                           const char **paths,
                                                           size_t paths_len,
                                                           size_t *out_len);
void lance_free_named_field_stats_list(LanceNamedFieldStats *ptr, size_t len);
// Scans the listed fragments, in their order. `slice_rows` < 0 scans them
// whole; otherwise there is one fragment and only its physical rows
// [slice_offset, slice_offset + slice_rows) are read. With `condition_ir`, rows
// on which it is not true get NULL in `conditional_columns`, and the row order
// is undefined.
void *lance_create_fragment_stream_ir(
    void *dataset, const uint64_t *fragment_ids, size_t fragment_ids_len,
    int64_t slice_offset, int64_t slice_rows, const char **columns,
    size_t columns_len, uint8_t nested_projection, const uint8_t *filter_ir,
    size_t filter_ir_len, const char **conditional_columns,
    size_t conditional_columns_len, const uint8_t *condition_ir,
    size_t condition_ir_len, uint8_t scan_in_order);
void *lance_create_dataset_stream_ir(void *dataset, const char **columns,
                                     size_t columns_len,
                                     uint8_t nested_projection,
                                     const uint8_t *filter_ir,
                                     size_t filter_ir_len, int64_t limit,
                                     int64_t offset, uint8_t scan_in_order);
void *lance_create_dataset_sample_stream_ir(void *dataset, const char **columns,
                                            size_t columns_len,
                                            double sample_percentage,
                                            int64_t seed, uint8_t repeatable);
void *lance_create_dataset_take_stream(void *dataset, const uint64_t *row_ids,
                                       size_t row_ids_len, const char **columns,
                                       size_t columns_len);
void *lance_create_dataset_take_stream_unfiltered(void *dataset,
                                                  const uint64_t *row_ids,
                                                  size_t row_ids_len,
                                                  const char **columns,
                                                  size_t columns_len);

struct LanceNamespaceCreateTarget {
  const char *endpoint;
  const char *table_id;
  const char *bearer_token;
  const char *api_key;
  const char *delimiter;
  const char *headers_tsv;
};

void *lance_open_writer_with_storage_options(
    const LanceNamespaceCreateTarget *namespace_target, const char *path,
    const char *mode, const char **option_keys, const char **option_values,
    size_t options_len, uint64_t max_rows_per_file, uint64_t max_rows_per_group,
    uint64_t max_bytes_per_file, const char *data_storage_version,
    int8_t enable_stable_row_ids, void *session, const ArrowSchema *schema,
    const uint8_t *blob_columns, size_t blob_columns_len,
    uint64_t ingest_batch_budget);
// A non-null dataset supplies the writer's destination, store and session.
void *lance_open_uncommitted_writer_with_storage_options(
    void *dataset, const char *path, const char *mode, const char **option_keys,
    const char **option_values, size_t options_len, uint64_t max_rows_per_file,
    uint64_t max_rows_per_group, uint64_t max_bytes_per_file,
    const char *data_storage_version, int8_t enable_stable_row_ids,
    void *session, const ArrowSchema *schema, const uint8_t *blob_columns,
    size_t blob_columns_len, uint64_t ingest_batch_budget);
// Input arrays transfer when Rust clears release. The caller releases any
// still-owned array on return, including on failure. Const schemas are
// borrowed.
int32_t lance_writer_write_batch(void *writer, ArrowArray *array);
int32_t lance_writer_write_batch_with_source_options(
    void *writer, ArrowArray *array, const char **source_uris,
    const char ***source_uri_keys, const char ***source_uri_values,
    const size_t *source_uri_counts, size_t source_uri_count);
// Both finish operations borrow the writer. Close it once after either
// outcome. Never retry a failed batch or finish on the same writer.
int32_t lance_writer_finish(void *writer);
int32_t lance_writer_finish_uncommitted(void *writer, void **out_transaction);
void lance_close_writer(void *writer);
int32_t lance_validate_write_schema(const ArrowSchema *schema);

// Both commits consume a non-null transaction even on validation failure.
// Only free transactions that have not been handed to a commit.
int32_t lance_commit_transaction_with_storage_options(
    const char *path, const char **option_keys, const char **option_values,
    size_t options_len, void *session, void *transaction);
int32_t lance_commit_transaction_to_dataset(void *dataset, void *transaction);
void lance_free_transaction(void *transaction);
// Borrows both staged transactions; reports whether their DELETE row sets
// intersect. Neither handle is consumed.
int32_t lance_transactions_share_affected_rows(const void *first,
                                               const void *second,
                                               uint8_t *out_shared);

// `spill_directory` is DuckDB's temp directory, where buffered new values
// spill beyond `ingest_batch_budget`, up to `spill_limit` bytes; NULL keeps
// them in memory.
int32_t lance_update_begin(void *dataset, uint64_t ingest_batch_budget,
                           const char *spill_directory, uint64_t spill_limit,
                           void **out_update_handle);
int32_t lance_update_add_value_batch(
    void *update_handle, const ArrowSchema *schema, ArrowArray *array,
    const char **source_uris, const char ***source_uri_keys,
    const char ***source_uri_values, const size_t *source_uri_counts,
    size_t source_uri_count);
int32_t lance_update_finish_uncommitted(void *update_handle,
                                        void **out_transaction);
void lance_update_abort(void *update_handle);

// The mutable input schema and array transfer independently via release.
// The caller owns the output stream only on success.
int32_t lance_blob_ingest_batches(ArrowSchema *schema, ArrowArray *array,
                                  const char **source_uris,
                                  const char ***source_uri_keys,
                                  const char ***source_uri_values,
                                  const size_t *source_uri_counts,
                                  size_t source_uri_count, size_t budget,
                                  void *session, ArrowArrayStream *out);
int32_t lance_blob_inputs_to_binary(
    const ArrowSchema *schema, ArrowArray *array, const char **source_uris,
    const char ***source_uri_keys, const char ***source_uri_values,
    const size_t *source_uri_counts, size_t source_uri_count,
    uint64_t ingest_batch_budget, void *session, ArrowSchema *out_schema,
    ArrowArray *out_array);

int32_t lance_merge_begin(void *dataset, uint64_t max_rows_per_file,
                          uint64_t max_rows_per_group,
                          uint64_t max_bytes_per_file,
                          uint64_t ingest_batch_budget,
                          const char *spill_directory, uint64_t spill_limit,
                          void **out_merge_handle);
int32_t lance_merge_add_delete_rowids(void *merge_handle,
                                      const uint64_t *row_ids,
                                      size_t row_ids_len);
int32_t lance_merge_add_update_batch(
    void *merge_handle, const ArrowSchema *schema, ArrowArray *array,
    const char **source_uris, const char ***source_uri_keys,
    const char ***source_uri_values, const size_t *source_uri_counts,
    size_t source_uri_count);
int32_t lance_merge_add_insert_batch(
    void *merge_handle, const ArrowSchema *schema, ArrowArray *array,
    const char **source_uris, const char ***source_uri_keys,
    const char ***source_uri_values, const size_t *source_uri_counts,
    size_t source_uri_count);
int32_t lance_merge_finish_uncommitted(void *merge_handle,
                                       void **out_transaction);
void lance_merge_abort(void *merge_handle);

const char *lance_explain_dataset_scan_ir(void *dataset, const char **columns,
                                          size_t columns_len,
                                          uint8_t nested_projection,
                                          const uint8_t *filter_ir,
                                          size_t filter_ir_len, int64_t limit,
                                          int64_t offset, uint8_t verbose);

// Borrowed UTF-8 bytes. Search terms and filters can contain embedded NULs.
struct LanceStringView {
  const char *data;
  size_t len;
};

struct LanceKnnQuery {
  const void *values;
  size_t len;
  // Zero for a flat query, otherwise the number of elements per token.
  int32_t token_width;
  uint8_t element_type;
};

void *lance_get_knn_schema(void *dataset, const char *vector_column,
                           LanceKnnQuery query, uint64_t k, uint64_t nprobes,
                           uint64_t refine_factor, uint64_t ef,
                           const char *distance_type, uint8_t prefilter,
                           uint8_t use_index);
void *lance_create_knn_stream_ir(void *dataset, const char *vector_column,
                                 LanceKnnQuery query, uint64_t k,
                                 uint64_t nprobes, uint64_t refine_factor,
                                 uint64_t ef, const char *distance_type,
                                 const char **columns, size_t columns_len,
                                 const uint8_t *filter_ir, size_t filter_ir_len,
                                 LanceStringView filter_sql, uint8_t prefilter,
                                 uint8_t use_index, uint8_t profile);
const char *lance_search_stream_plan(void *stream, uint8_t verbose);

const char *lance_normalize_distance_type(const char *distance_type);
const char *lance_explain_knn_scan_ir(
    void *dataset, const char *vector_column, LanceKnnQuery query, uint64_t k,
    uint64_t nprobes, uint64_t refine_factor, uint64_t ef,
    const char *distance_type, const char **columns, size_t columns_len,
    const uint8_t *filter_ir, size_t filter_ir_len, LanceStringView filter_sql,
    uint8_t prefilter, uint8_t use_index, uint8_t verbose);

// In the FTS and hybrid calls, a null text_column means the query is a Lance
// FtsQuery in its JSON form.
void *lance_get_fts_schema(void *dataset, const char *text_column,
                           LanceStringView query, uint64_t k,
                           uint8_t prefilter);
void *lance_create_fts_stream_ir(void *dataset, const char *text_column,
                                 LanceStringView query, uint64_t k,
                                 const char **columns, size_t columns_len,
                                 const uint8_t *filter_ir, size_t filter_ir_len,
                                 LanceStringView filter_sql, uint8_t prefilter,
                                 uint8_t profile);
const char *lance_explain_fts_scan_ir(
    void *dataset, const char *text_column, LanceStringView query, uint64_t k,
    const char **columns, size_t columns_len, const uint8_t *filter_ir,
    size_t filter_ir_len, LanceStringView filter_sql, uint8_t prefilter);

typedef struct LanceNamespaceQueryConfig {
  uint8_t namespace_kind;
  const char *root;
  const char **option_keys;
  const char **option_values;
  size_t options_len;
  const char *endpoint;
  const char *table_id;
  const char *bearer_token;
  const char *api_key;
  const char *delimiter;
  const char *headers_tsv;
  const char **columns;
  size_t columns_len;
  LanceStringView filter;
  uint64_t k;
  uint8_t prefilter;
} LanceNamespaceQueryConfig;

typedef struct LanceNamespaceVectorSearchOptions {
  const char *vector_column;
  const float *query_values;
  size_t query_len;
  uint64_t nprobes;
  uint64_t refine_factor;
  uint64_t ef;
  const char *distance_type;
  uint8_t use_index;
  uint8_t with_row_id;
} LanceNamespaceVectorSearchOptions;

typedef struct LanceNamespaceFtsSearchOptions {
  // Null when query is a Lance FtsQuery in its JSON form.
  const char *text_column;
  LanceStringView query;
  uint8_t with_row_id;
} LanceNamespaceFtsSearchOptions;

void *lance_create_namespace_vector_search_stream(
    const LanceNamespaceQueryConfig *config,
    const LanceNamespaceVectorSearchOptions *options, const uint8_t *filter_ir,
    size_t filter_ir_len);
void *lance_create_namespace_fts_search_stream(
    const LanceNamespaceQueryConfig *config,
    const LanceNamespaceFtsSearchOptions *options, const uint8_t *filter_ir,
    size_t filter_ir_len);
void *lance_create_namespace_scan_stream_ir(
    const LanceNamespaceQueryConfig *config, const uint8_t *filter_ir,
    size_t filter_ir_len, int64_t limit, int64_t offset, uint8_t with_row_id);

void *lance_get_hybrid_schema(void *dataset);
struct LanceHybridQuery {
  const char *vector_column;
  LanceKnnQuery vector;
  const char *text_column;
  LanceStringView text_query;
  uint64_t k;
  uint64_t nprobes;
  uint64_t refine_factor;
  uint64_t ef;
  const char *distance_type;
  uint8_t prefilter;
  uint8_t use_index;
  uint32_t oversample_factor;
};

// Plan lists contain the vector candidate plan followed by the full-text plan.
int32_t lance_explain_hybrid_scan_ir(void *dataset, LanceHybridQuery query,
                                     const uint8_t *filter_ir,
                                     size_t filter_ir_len,
                                     LanceStringList *plans);
void *lance_create_hybrid_stream_ir(void *dataset, LanceHybridQuery query,
                                    const char **columns, size_t columns_len,
                                    const uint8_t *filter_ir,
                                    size_t filter_ir_len, float alpha,
                                    LanceStringList *executed_plans);

// Index DDL / metadata
// `if_clause` is non-zero for CREATE INDEX IF NOT EXISTS / DROP INDEX IF
// EXISTS. Index mutations return 0 when applied, 1 for a no-op and -1 on error.
// A no-op leaves *out_transaction untouched and writes no dataset version.
int32_t lance_dataset_create_index(void *dataset, const char *index_name,
                                   const char **columns, size_t columns_len,
                                   const char *index_type,
                                   const char *params_json, uint8_t replace,
                                   uint8_t train, uint8_t if_clause,
                                   void **out_transaction);
int32_t lance_dataset_drop_index(void *dataset, const char *index_name,
                                 uint8_t if_clause, void **out_transaction);
int32_t lance_dataset_prewarm_index(void *dataset, const char *index_name);
int32_t lance_dataset_optimize_index(void *dataset, const char *index_name,
                                     uint8_t retrain);
// A null index_name optimizes every index of the table.
int32_t
lance_dataset_optimize_index_with_options(void *dataset, const char *index_name,
                                          const char *options_json,
                                          const char **out_metrics_json);
void *lance_get_index_list_schema(uint8_t with_coverage);
void *lance_create_index_list_stream(void *dataset, const void *pending,
                                     uint8_t with_coverage);
char **lance_dataset_list_scalar_indexed_columns(void *dataset,
                                                 size_t *out_len);
void lance_free_scalar_indexed_columns(char **ptr, size_t len);

void lance_free_batch(void *batch);
int32_t lance_batch_to_arrow(void *batch, ArrowArray *out_array,
                             ArrowSchema *out_schema);

typedef struct LanceBlobRangeRequest {
  uint64_t row;
  uint64_t offset;
  uint64_t length;
} LanceBlobRangeRequest;

typedef struct LanceBlobRangeResult {
  uint64_t request_index;
  uint64_t row_address;
  uint8_t is_null;
  size_t data_len;
  const uint8_t *data_ptr;
} LanceBlobRangeResult;

int32_t lance_read_blob_ranges(void *dataset, const char *column,
                               uint8_t selector,
                               const LanceBlobRangeRequest *requests,
                               size_t requests_len,
                               LanceBlobRangeResult **out_results,
                               size_t *out_results_len);
void lance_free_blob_range_results(LanceBlobRangeResult *results,
                                   size_t results_len);
}
