#pragma once

#include "lance_dataset_cache.hpp"

#include "duckdb/common/arrow/arrow_wrapper.hpp"
#include "duckdb/common/optional_idx.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/table_function.hpp"

#include <cstdint>
#include <unordered_set>

namespace duckdb {
class TableCatalogEntry;
struct LanceNamespaceTableConfig;

struct LanceScanBindData : public TableFunctionData {
  string file_path;
  bool explain_verbose = false;
  shared_ptr<LanceDatasetCacheEntry> dataset_entry;
  void *dataset = nullptr;
  bool dataset_cache_hit = false;
  // Physical nested field names belong to this immutable scan snapshot.
  shared_ptr<ArrowSchemaWrapper> schema_root;
  ArrowSchemaWrapper scan_schema_root;
  ArrowTableSchema arrow_table;
  ArrowTableSchema scan_arrow_table;
  // Physical Lance field names. These can differ from the DuckDB-visible
  // column names, which DuckDB deduplicates case-insensitively.
  vector<string> names;
  vector<LogicalType> types;
  vector<string> json_columns;
  vector<bool> blob_columns;
  // Internal scan columns whose values are known to be irrelevant to the
  // consumer. Emit typed NULLs without adding them to the Lance read.
  unordered_set<column_t> forced_null_columns;
  // Wide columns that matter only for some rows, by name. The scan reads them
  // for the rows on which `lance_condition_ir` is true and may emit NULL for
  // the others. Without a condition, they matter for the rows that pass the
  // scan's filters, and a filter above the scan reads them.
  vector<string> conditional_columns;
  string lance_condition_ir;
  vector<string> lance_pushed_filter_ir_parts;
  vector<string> duckdb_pushed_filter_sql_parts;
  optional_ptr<TableCatalogEntry> table_entry = nullptr;
  unique_ptr<LanceNamespaceTableConfig> namespace_query_config;

  bool sampling_pushed_down = false;
  double sample_percentage = 0.0;
  int64_t sample_seed = -1;
  bool sample_repeatable = false;
  vector<uint64_t> take_row_ids;

  bool limit_offset_pushed_down = false;
  optional_idx pushed_limit = optional_idx::Invalid();
  idx_t pushed_offset = 0;

  bool UsesNamespaceQuery() const { return namespace_query_config != nullptr; }

  unique_ptr<FunctionData> Copy() const override;

  // The bind data pins a dataset handle checked out at bind time. Cached
  // prepared statements would keep scanning that version forever, bypassing
  // the cache revalidation that runs at bind; force a rebind per execution so
  // prepared statements observe external commits like ad-hoc statements
  // (same approach as DuckDB's multi-file scans).
  bool SupportStatementCache() const override { return false; }

  ~LanceScanBindData() override;
};

} // namespace duckdb
