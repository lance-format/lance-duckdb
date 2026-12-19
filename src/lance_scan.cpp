#include "duckdb.hpp"
#include "duckdb/common/arrow/arrow.hpp"
#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/arrow/schema_metadata.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/partition_stats.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/main/profiler/profiling_node.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parallel/pipeline.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parsed_data/sample_options.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/buffer/buffer_pool_reservation.hpp"
#include "duckdb/storage/buffer_manager.hpp"

#include "lance_arrow_compat.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_exec_ir.hpp"
#include "lance_ffi.hpp"
#include "lance_filter_ir.hpp"
#include "lance_logical_exec.hpp"
#include "lance_scan_bind_data.hpp"
#include "lance_table_entry.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

// FFI ownership contract (Arrow C Data Interface):
// `lance_get_schema` returns an opaque schema handle; caller frees it via
// `lance_free_schema` exactly once.
// `lance_schema_to_arrow` populates `out_schema` on success (return 0) and
// transfers ownership of the ArrowSchema to the caller, who must call
// `out_schema->release(out_schema)` exactly once (or wrap it in RAII).
// `lance_create_fragment_stream_ir` returns an opaque stream handle; caller
// closes it via `lance_close_stream` exactly once.
// `lance_stream_next` returns an opaque RecordBatch handle; caller frees it via
// `lance_free_batch` exactly once after use.
// `lance_batch_to_arrow` populates `out_array` and `out_schema` on success
// (return 0) and transfers ownership of both to the caller, who must call
// `release` exactly once on each.
// On error, the callee leaves output `ArrowSchema` / `ArrowArray` untouched; do
// not call `release` unless the caller initialized them to a valid value.
namespace duckdb {

static TableFunction LanceExecFunction();

static bool LanceFieldPathSegmentNeedsQuoting(const string &segment) {
  if (segment.empty()) {
    return true;
  }
  for (auto c : segment) {
    if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '_') {
      return true;
    }
  }
  return false;
}

static string FormatLanceFieldPath(const vector<string> &segments) {
  if (segments.empty()) {
    return "";
  }

  string out;
  for (idx_t i = 0; i < segments.size(); i++) {
    if (i > 0) {
      out.push_back('.');
    }

    auto &segment = segments[i];
    if (!LanceFieldPathSegmentNeedsQuoting(segment)) {
      out += segment;
      continue;
    }

    out.push_back('`');
    for (auto c : segment) {
      if (c == '`') {
        out += "``";
      } else {
        out.push_back(c);
      }
    }
    out.push_back('`');
  }
  return out;
}

static bool TryBuildLanceColumnIndexPath(const vector<string> &names,
                                         const vector<LogicalType> &types,
                                         const ColumnIndex &col_index,
                                         string &out_path) {
  out_path.clear();
  if (col_index.IsVirtualColumn()) {
    return false;
  }

  auto col_id = col_index.GetPrimaryIndex();
  if (col_id >= names.size() || col_id >= types.size()) {
    return false;
  }

  vector<string> segments;
  segments.push_back(names[col_id]);
  auto leaf_type = types[col_id];

  std::function<bool(const vector<ColumnIndex> &)> append_children;
  append_children = [&](const vector<ColumnIndex> &children) -> bool {
    if (children.empty()) {
      return true;
    }
    if (children.size() != 1) {
      return false;
    }

    auto &child = children[0];
    if (child.IsVirtualColumn()) {
      return false;
    }
    auto child_idx = child.GetPrimaryIndex();
    if (leaf_type.id() != LogicalTypeId::STRUCT ||
        child_idx >= StructType::GetChildCount(leaf_type)) {
      return false;
    }

    segments.push_back(
        StructType::GetChildName(leaf_type, child_idx).GetIdentifierName());
    leaf_type = StructType::GetChildType(leaf_type, child_idx);
    return append_children(child.GetChildIndexes());
  };

  if (!append_children(col_index.GetChildIndexes())) {
    return false;
  }

  out_path = FormatLanceFieldPath(segments);
  return !out_path.empty();
}

// FULL_READ child indexes are advisory. DuckDB still owns the extract and
// expects the bound STRUCT, including the positions of its unread siblings.
static LogicalType ProjectStructFields(const LogicalType &type,
                                       const ArrowSchema &field,
                                       const ColumnIndex &index,
                                       vector<string> &segments,
                                       vector<string> &paths) {
  if (type.id() == LogicalTypeId::STRUCT && index.HasChildren() &&
      field.format && strcmp(field.format, "+s") == 0 &&
      field.n_children == int64_t(StructType::GetChildCount(type)) &&
      !StructType::IsUnnamed(type)) {
    vector<const ColumnIndex *> selected(StructType::GetChildCount(type),
                                         nullptr);
    bool compatible = true;
    for (auto &child : index.GetChildIndexes()) {
      if (!child.HasPrimaryIndex() ||
          child.GetPrimaryIndex() >= selected.size()) {
        compatible = false;
        break;
      }
      selected[child.GetPrimaryIndex()] = &child;
    }
    // The named STRUCT cast must be able to identify every target child,
    // including unread siblings. Lance permits case-distinct names.
    identifier_set_t names;
    for (idx_t i = 0; compatible && i < selected.size(); i++) {
      auto &name = StructType::GetChildName(type, i);
      compatible = field.children[i]->name &&
                   name.GetIdentifierName() == field.children[i]->name &&
                   names.insert(name).second;
    }
    if (compatible) {
      child_list_t<LogicalType> children;
      for (idx_t i = 0; i < selected.size(); i++) {
        if (!selected[i]) {
          continue;
        }
        segments.emplace_back(field.children[i]->name);
        auto child_type = ProjectStructFields(StructType::GetChildType(type, i),
                                              *field.children[i], *selected[i],
                                              segments, paths);
        children.emplace_back(StructType::GetChildName(type, i),
                              std::move(child_type));
        segments.pop_back();
      }
      return LogicalType::STRUCT(std::move(children));
    }
  }
  paths.push_back(FormatLanceFieldPath(segments));
  return type;
}

static unique_ptr<BaseStatistics>
LanceScanStatistics(ClientContext &context, const FunctionData *bind_data_p,
                    column_t column_id) {
  (void)context;
  if (!bind_data_p) {
    return nullptr;
  }
  auto &bind_data = bind_data_p->Cast<LanceScanBindData>();
  if (column_id >= bind_data.types.size()) {
    return nullptr;
  }
  return BaseStatistics::CreateUnknown(bind_data.types[column_id]).ToUnique();
}

static unique_ptr<NodeStatistics>
LanceScanCardinality(ClientContext &context, const FunctionData *bind_data_p) {
  (void)context;
  if (!bind_data_p) {
    return nullptr;
  }
  auto &bind_data = bind_data_p->Cast<LanceScanBindData>();

  idx_t count = 0;
  if (!bind_data.take_row_ids.empty()) {
    count = NumericCast<idx_t>(bind_data.take_row_ids.size());
  } else {
    if (!bind_data.dataset) {
      return nullptr;
    }
    auto rows = lance_dataset_count_rows(bind_data.dataset);
    if (rows < 0) {
      LanceCheckFallback(LanceTakeError(),
                         "Failed to estimate Lance row count");
      return nullptr;
    }
    count = NumericCast<idx_t>(rows);
  }

  if (bind_data.sampling_pushed_down) {
    auto pct = bind_data.sample_percentage / 100.0;
    pct = MaxValue<double>(0.0, MinValue<double>(1.0, pct));
    auto sampled_rows =
        static_cast<int64_t>(std::floor(static_cast<double>(count) * pct));
    count = NumericCast<idx_t>(sampled_rows);
  }

  if (bind_data.limit_offset_pushed_down) {
    if (bind_data.pushed_offset >= count) {
      count = 0;
    } else {
      count -= bind_data.pushed_offset;
      if (bind_data.pushed_limit.IsValid()) {
        count = MinValue<idx_t>(count, bind_data.pushed_limit.GetIndex());
      }
    }
  }

  return make_uniq<NodeStatistics>(count, count);
}

static idx_t LanceLineageColumnPosition(column_t col_id);

static bool LanceIsRowIdOrLineageColumn(column_t col_id) {
  return col_id == COLUMN_IDENTIFIER_ROW_ID ||
         col_id == LANCE_COLUMN_IDENTIFIER_ROW_ID ||
         LanceLineageColumnPosition(col_id) != DConstants::INVALID_INDEX;
}

static bool LanceExpressionReferencesRowId(const LogicalGet &get,
                                           const Expression &expr) {
  bool found = false;
  std::function<void(const Expression &)> visit = [&](const Expression &node) {
    if (found) {
      return;
    }
    if (node.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
      auto &colref = node.Cast<BoundColumnRefExpression>();
      auto &column_ids = get.GetColumnIds();
      if (colref.Binding().table_index == get.table_index &&
          colref.Binding().column_index < column_ids.size()) {
        auto col_id =
            column_ids[colref.Binding().column_index].GetPrimaryIndex();
        if (LanceIsRowIdOrLineageColumn(col_id)) {
          found = true;
          return;
        }
      }
    }
    if (node.GetExpressionClass() == ExpressionClass::BOUND_REF) {
      auto ref_index = node.Cast<BoundReferenceExpression>().Index();
      auto &column_ids = get.GetColumnIds();
      if (ref_index < column_ids.size()) {
        auto col_id = column_ids[ref_index].GetPrimaryIndex();
        if (LanceIsRowIdOrLineageColumn(col_id)) {
          found = true;
          return;
        }
      }
    }
    ExpressionIterator::EnumerateChildren(node, visit);
  };
  visit(expr);
  return found;
}

static bool LancePushdownExpression(ClientContext &, const LogicalGet &get,
                                    Expression &expr) {
  // Keep rowid predicates as expressions. DuckDB's table-filter path drops
  // the virtual rowid binding before physical planning for single-value
  // equality, while LanceRowIdInRewrite can turn the expression directly into
  // a native point lookup. The row address and lineage columns are not table
  // columns either, so DuckDB evaluates their predicates itself.
  if (LanceExpressionReferencesRowId(get, expr)) {
    return false;
  }
  if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
    return true;
  }
  auto &func = expr.Cast<BoundFunctionExpression>();
  auto &name = func.Function().GetName().GetIdentifierName();
  // Keep LIKE/NOT LIKE/ILIKE as expressions so we can build and surface Lance
  // Filter IR (instead of letting DuckDB rewrite them into TableFilters).
  if (name == "~~" || name == "!~~" || name == "~~*" || name == "like_escape" ||
      name == "not_like_escape" || name == "ilike_escape") {
    return false;
  }
  return true;
}

static vector<PartitionStatistics>
LanceScanGetPartitionStats(ClientContext &context,
                           GetPartitionStatsInput &input) {
  (void)context;
  if (!input.bind_data) {
    return {};
  }
  auto &bind_data = input.bind_data->Cast<LanceScanBindData>();
  PartitionStatistics stats;
  stats.row_start = 0;

  idx_t count = 0;
  if (!bind_data.take_row_ids.empty()) {
    count = NumericCast<idx_t>(bind_data.take_row_ids.size());
  } else {
    if (!bind_data.dataset) {
      return {};
    }
    auto rows = lance_dataset_count_rows(bind_data.dataset);
    if (rows < 0) {
      LanceCheckFallback(LanceTakeError(),
                         "Failed to estimate Lance row count");
      return {};
    }
    count = NumericCast<idx_t>(rows);
  }

  if (bind_data.sampling_pushed_down) {
    auto pct = bind_data.sample_percentage / 100.0;
    pct = MaxValue<double>(0.0, MinValue<double>(1.0, pct));
    auto sampled_rows =
        static_cast<int64_t>(std::floor(static_cast<double>(count) * pct));
    count = NumericCast<idx_t>(sampled_rows);
  }

  if (bind_data.limit_offset_pushed_down) {
    if (bind_data.pushed_offset >= count) {
      count = 0;
    } else {
      count -= bind_data.pushed_offset;
      if (bind_data.pushed_limit.IsValid()) {
        count = MinValue<idx_t>(count, bind_data.pushed_limit.GetIndex());
      }
    }
  }

  stats.count = count;
  stats.count_type = bind_data.sampling_pushed_down
                         ? CountType::COUNT_APPROXIMATE
                         : CountType::COUNT_EXACT;
  vector<PartitionStatistics> out;
  out.push_back(stats);
  return out;
}

LanceScanBindData::~LanceScanBindData() {}

unique_ptr<FunctionData> LanceScanBindData::Copy() const {
  auto result = make_uniq<LanceScanBindData>();
  result->column_ids = column_ids;
  result->file_path = file_path;
  result->explain_verbose = explain_verbose;
  // Both sides of late materialization must read the same immutable snapshot.
  result->dataset_entry = dataset_entry;
  result->dataset = dataset;
  result->dataset_cache_hit = dataset_cache_hit;
  // A copied scan needs the same physical field mapping and conversion types.
  result->schema_root = schema_root;
  result->arrow_table = arrow_table;
  result->scan_arrow_table = scan_arrow_table;
  result->names = names;
  result->types = types;
  result->json_columns = json_columns;
  result->blob_columns = blob_columns;
  result->forced_null_columns = forced_null_columns;
  result->lance_pushed_filter_ir_parts = lance_pushed_filter_ir_parts;
  result->duckdb_pushed_filter_sql_parts = duckdb_pushed_filter_sql_parts;
  result->table_entry = table_entry;
  if (namespace_query_config) {
    result->namespace_query_config =
        make_uniq<LanceNamespaceTableConfig>(*namespace_query_config);
  }
  result->sampling_pushed_down = sampling_pushed_down;
  result->sample_percentage = sample_percentage;
  result->sample_seed = sample_seed;
  result->sample_repeatable = sample_repeatable;
  result->take_row_ids = take_row_ids;
  result->limit_offset_pushed_down = limit_offset_pushed_down;
  result->pushed_limit = pushed_limit;
  result->pushed_offset = pushed_offset;
  return std::move(result);
}

static constexpr const char *LANCE_DEFERRED_SETTING =
    "lance_deferred_materialization";
static constexpr uint64_t DEFERRED_AVG_BYTES_THRESHOLD = 1024;

static bool IsLanceVirtualRowIdColumnId(column_t col_id) {
  return col_id == LANCE_COLUMN_IDENTIFIER_ROW_ID;
}

// The row address and row lineage columns, in the order the scan schema lists
// them after `_rowid`.
struct LanceLineageColumn {
  column_t col_id;
  const char *name;
};

static const LanceLineageColumn LANCE_LINEAGE_COLUMNS[] = {
    {LANCE_COLUMN_IDENTIFIER_ROW_ADDR, LANCE_ROW_ADDR_COLUMN_NAME},
    {LANCE_COLUMN_IDENTIFIER_ROW_CREATED_AT_VERSION,
     LANCE_ROW_CREATED_AT_VERSION_COLUMN_NAME},
    {LANCE_COLUMN_IDENTIFIER_ROW_LAST_UPDATED_AT_VERSION,
     LANCE_ROW_LAST_UPDATED_AT_VERSION_COLUMN_NAME},
};

// The position of a lineage column after `_rowid` in the scan schema, or
// INVALID_INDEX when `col_id` is not one.
static idx_t LanceLineageColumnPosition(column_t col_id) {
  for (idx_t i = 0; i < 3; i++) {
    if (LANCE_LINEAGE_COLUMNS[i].col_id == col_id) {
      return i;
    }
  }
  return DConstants::INVALID_INDEX;
}

static vector<bool> LanceBlobColumnsFromSchema(const ArrowSchema &schema_root) {
  vector<bool> result;
  result.reserve(schema_root.n_children);
  for (int64_t i = 0; i < schema_root.n_children; i++) {
    result.push_back(schema_root.children && schema_root.children[i] &&
                     LanceArrowFieldContainsBlob(*schema_root.children[i]));
  }
  return result;
}

static bool IsLikelyHeavyColumnType(const LogicalType &type) {
  switch (type.id()) {
  case LogicalTypeId::BLOB:
    return true;
  case LogicalTypeId::LIST: {
    auto &child = ListType::GetChildType(type);
    if (child.IsNumeric() || child.id() == LogicalTypeId::BLOB) {
      return true;
    }
    return IsLikelyHeavyColumnType(child);
  }
  case LogicalTypeId::ARRAY: {
    auto &child = ArrayType::GetChildType(type);
    auto size = ArrayType::GetSize(type);
    if (child.id() == LogicalTypeId::BLOB) {
      return true;
    }
    if (child.IsNumeric() && size >= 256) {
      return true;
    }
    return IsLikelyHeavyColumnType(child);
  }
  case LogicalTypeId::MAP:
    return true;
  case LogicalTypeId::STRUCT: {
    auto &children = StructType::GetChildTypes(type);
    for (auto &entry : children) {
      if (IsLikelyHeavyColumnType(entry.second)) {
        return true;
      }
    }
    return false;
  }
  default:
    return false;
  }
}

static bool LanceDeferredMaterializationEnabled(ClientContext &context) {
  Value val;
  if (context.TryGetCurrentSetting(LANCE_DEFERRED_SETTING, val)) {
    return val.GetValue<bool>();
  }
  return true; // default on
}

static virtual_column_map_t LanceBuildVirtualColumns() {
  virtual_column_map_t result;
  result.emplace(COLUMN_IDENTIFIER_ROW_ID,
                 TableColumn("rowid", LogicalType::ROW_TYPE));
  result.emplace(COLUMN_IDENTIFIER_EMPTY,
                 TableColumn("", LogicalType::BOOLEAN));
  result.emplace(LANCE_COLUMN_IDENTIFIER_ROW_ID,
                 TableColumn(LANCE_ROW_ID_COLUMN_NAME, LogicalType::UBIGINT));
  for (auto &column : LANCE_LINEAGE_COLUMNS) {
    result.emplace(column.col_id,
                   TableColumn(column.name, LogicalType::UBIGINT));
  }
  return result;
}

static virtual_column_map_t LanceGetVirtualColumns(ClientContext &,
                                                   optional_ptr<FunctionData>) {
  return LanceBuildVirtualColumns();
}

static vector<column_t> LanceGetRowIdColumns(ClientContext &,
                                             optional_ptr<FunctionData>) {
  return {LANCE_COLUMN_IDENTIFIER_ROW_ID};
}

static bool LanceCanLateMaterialize(ClientContext &context) {
  // Complex filter pushdown opts static point selections out before DuckDB
  // rewrites TopN. Without that pass, a later duplicate-id take could make
  // reconstruction lose rows selected by LIMIT.
  return !Optimizer::OptimizerDisabled(context, OptimizerType::FILTER_PUSHDOWN);
}

static bool TryLanceExplainDatasetScan(
    void *dataset, const vector<string> *columns, bool nested_projection,
    const string *filter_ir, const optional_idx &pushed_limit,
    idx_t pushed_offset, bool verbose, string &out_plan, string &out_error) {
  out_plan.clear();
  out_error.clear();

  if (!dataset) {
    out_error = "dataset is null";
    return false;
  }

  vector<const char *> col_ptrs;
  if (columns) {
    col_ptrs.reserve(columns->size());
    for (auto &col : *columns) {
      col_ptrs.push_back(col.c_str());
    }
  }

  const uint8_t *filter_ptr = nullptr;
  idx_t filter_len = 0;
  if (filter_ir && !filter_ir->empty()) {
    filter_ptr = reinterpret_cast<const uint8_t *>(filter_ir->data()); // NOLINT
    filter_len = NumericCast<idx_t>(filter_ir->size());
  }

  auto limit_i64 = pushed_limit.IsValid()
                       ? NumericCast<int64_t>(pushed_limit.GetIndex())
                       : int64_t(-1);
  auto offset_i64 = NumericCast<int64_t>(pushed_offset);

  auto *plan_ptr = lance_explain_dataset_scan_ir(
      dataset, col_ptrs.empty() ? nullptr : col_ptrs.data(), col_ptrs.size(),
      nested_projection, filter_ptr, NumericCast<size_t>(filter_len), limit_i64,
      offset_i64, verbose ? 1 : 0);
  if (!plan_ptr) {
    auto error = LanceTakeError();
    LanceCheckFallback(error, "Failed to explain Lance dataset scan");
    out_error = LanceConsumeLastError(error);
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }

  std::unique_ptr<const char, decltype(&lance_free_string)> plan(
      plan_ptr, lance_free_string);
  out_plan = plan.get();
  return true;
}

// Slices are only worth their per-stream setup cost when they hold a few
// DuckDB row groups; two per thread keeps threads busy despite uneven decode.
static constexpr uint64_t LANCE_MIN_SLICE_ROWS = 131072;
static constexpr uint64_t LANCE_SLICES_PER_THREAD = 2;

struct LanceScanMorsel {
  uint64_t fragment_id = 0;
  // Physical rows [slice_offset, slice_offset + slice_rows) of the fragment.
  // A negative slice_rows scans the whole fragment.
  int64_t slice_offset = 0;
  int64_t slice_rows = -1;
};

struct LanceScanGlobalState : public GlobalTableFunctionState {
  std::atomic<idx_t> next_morsel_idx{0};
  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};
  std::atomic<idx_t> streams_opened{0};
  std::atomic<idx_t> filter_pushdown_fallbacks{0};

  std::mutex metrics_mutex;
  idx_t active_workers = 0;
  bool had_active_worker = false;
  bool stop_new_workers = false;

  // REST scans choose query_table or native access after the projection is
  // known. Native access pins the dataset and its materialized Arrow schemas.
  shared_ptr<LanceDatasetCacheEntry> native_dataset_entry;
  void *native_dataset = nullptr;
  bool native_dataset_cache_hit = false;
  ArrowSchemaWrapper native_schema_root;
  ArrowSchemaWrapper native_scan_schema_root;
  ArrowTableSchema native_arrow_table;
  ArrowTableSchema native_scan_arrow_table;
  bool use_dataset_scanner = false;
  bool use_namespace_query = false;
  bool sampling_pushed_down = false;
  double sample_percentage = 0.0;
  int64_t sample_seed = -1;
  bool sample_repeatable = false;
  bool use_dataset_take = false;
  bool scan_includes_virtual_rowid = false;
  bool limit_offset_pushed_down = false;
  optional_idx pushed_limit = optional_idx::Invalid();
  idx_t pushed_offset = 0;

  vector<uint64_t> take_row_ids;
  // Scan tasks. A task is a whole fragment or, when there are fewer fragments
  // than scan threads, a slice of one so that every thread has work.
  vector<LanceScanMorsel> morsels;
  vector<idx_t> morsel_batch_offsets;
  idx_t fragment_count = 0;
  idx_t max_threads = 1;

  vector<idx_t> projection_ids;
  // Types for DuckDB's expected scan columns (input.column_ids order).
  // This can include virtual columns like `rowid` and `_rowid`.
  vector<LogicalType> scanned_types;

  // Types for the Arrow->DuckDB conversion chunk. This is a de-duplicated set
  // of underlying columns that we actually request from Lance.
  vector<LogicalType> scan_converted_types;

  // Mapping from DuckDB scan columns (input.column_ids order) into the
  // conversion chunk.
  vector<idx_t> output_to_scan_converted_idx;
  vector<bool> output_is_duckdb_rowid;
  vector<bool> output_is_empty;
  vector<bool> output_is_forced_null;

  vector<column_t> scan_column_ids;
  vector<string> scan_column_names;
  vector<string> nested_projection;
  const vector<string> &ReadColumns() const {
    return nested_projection.empty() ? scan_column_names : nested_projection;
  }
  string lance_filter_ir;
  bool filter_pushed_down = false;

  bool count_only = false;
  idx_t count_only_total_rows = 0;
  std::atomic<idx_t> count_only_offset{0};

  // Deferred materialization for heavy columns when filter pushdown fails.
  bool deferred_materialization = false;
  vector<string> deferred_column_names;
  vector<LogicalType> deferred_column_types;
  vector<string> deferred_projection;
  const vector<string> &DeferredReadColumns() const {
    return deferred_projection.empty() ? deferred_column_names
                                       : deferred_projection;
  }
  vector<idx_t> output_to_deferred_idx;
  idx_t rowid_scan_converted_idx = DConstants::INVALID_INDEX;

  std::atomic<bool> explain_computed{false};
  string explain_plan;
  string explain_error;
  std::mutex explain_mutex;

  idx_t MaxThreads() const override { return max_threads; }
  bool CanRemoveFilterColumns() const { return !projection_ids.empty(); }
};

static void *LanceScanDatasetHandle(const LanceScanBindData &bind_data,
                                    const LanceScanGlobalState &global_state) {
  return global_state.native_dataset ? global_state.native_dataset
                                     : bind_data.dataset;
}

struct LanceScanLocalState : public ArrowScanLocalState {
  explicit LanceScanLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                               ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context),
        filter_sel(STANDARD_VECTOR_SIZE) {}

  DataChunk scan_converted;
  arrow_column_map_t projected_arrow_columns;
  unique_ptr<LanceNamespaceResult> namespace_result;
  DataChunk deferred_converted;
  shared_ptr<ArrowArrayWrapper> deferred_arrow_owner;
  void *stream = nullptr;
  LanceScanGlobalState *global_state = nullptr;
  idx_t morsel_pos = 0;
  idx_t next_batch_index = 0;
  idx_t rows_scanned = 0;
  bool scan_in_order = false;
  bool filter_pushed_down = false;
  bool metric_slot_held = false;
  SelectionVector filter_sel;

  ~LanceScanLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
    if (metric_slot_held && global_state) {
      std::lock_guard<std::mutex> guard(global_state->metrics_mutex);
      global_state->active_workers--;
    }
  }
};

struct LanceExecBindData : public TableFunctionData {
  string file_path;
  string exec_ir;

  shared_ptr<LanceDatasetCacheEntry> dataset_entry;
  void *dataset = nullptr;
  bool dataset_cache_hit = false;
  ArrowSchemaWrapper schema_root;
  ArrowTableSchema arrow_table;
  vector<string> names;
  vector<LogicalType> types;

  // Pins a dataset handle checked out at bind time; force a rebind per
  // execution so prepared statements observe external commits (see
  // LanceScanBindData::SupportStatementCache).
  bool SupportStatementCache() const override { return false; }
};

static bool LanceSupportsPushdownType(const FunctionData &bind_data,
                                      idx_t col_idx) {
  (void)bind_data;
  (void)col_idx;
  // The scan applies a pushed filter on any type (Lance IR, else
  // ApplyDuckDBFilters); returning false makes DuckDB retain the filter-only
  // column and desync join layout.
  return true;
}

static bool TryParseRowIdValue(const Value &value, uint64_t &out) {
  if (value.IsNull()) {
    return false;
  }

  auto cast_signed = [&out](int64_t v) {
    if (v < 0) {
      return false;
    }
    out = NumericCast<uint64_t>(v);
    return true;
  };

  switch (value.type().id()) {
  case LogicalTypeId::TINYINT:
    return cast_signed(value.GetValue<int8_t>());
  case LogicalTypeId::SMALLINT:
    return cast_signed(value.GetValue<int16_t>());
  case LogicalTypeId::INTEGER:
    return cast_signed(value.GetValue<int32_t>());
  case LogicalTypeId::BIGINT:
    return cast_signed(value.GetValue<int64_t>());
  case LogicalTypeId::UTINYINT:
    out = value.GetValue<uint8_t>();
    return true;
  case LogicalTypeId::USMALLINT:
    out = value.GetValue<uint16_t>();
    return true;
  case LogicalTypeId::UINTEGER:
    out = value.GetValue<uint32_t>();
    return true;
  case LogicalTypeId::UBIGINT:
    out = value.GetValue<uint64_t>();
    return true;
  default:
    return false;
  }
}

static bool TryGetRowIdConstant(const Expression &expr, Value &out) {
  if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
    out = expr.Cast<BoundConstantExpression>().GetValue();
    return true;
  }
  if (!BoundCastExpression::IsCast(expr)) {
    return false;
  }
  auto &cast = expr.Cast<BoundFunctionExpression>();
  if (BoundCastExpression::IsTryCast(cast) || cast.GetChildren().size() != 1 ||
      !cast.GetChildren()[0] ||
      cast.GetChildren()[0]->GetExpressionClass() !=
          ExpressionClass::BOUND_CONSTANT) {
    return false;
  }
  try {
    out = cast.GetChildren()[0]
              ->Cast<BoundConstantExpression>()
              .GetValue()
              .DefaultCastAs(cast.GetReturnType());
    return true;
  } catch (...) {
    return false;
  }
}

static void CastRowIdToDuckDBRowType(Vector &src, Vector &dst, idx_t count) {
  if (count == 0) {
    return;
  }
  if (src.GetType() != LogicalType::UBIGINT ||
      dst.GetType() != LogicalType::ROW_TYPE) {
    throw InternalException("Invalid rowid cast types");
  }

  UnifiedVectorFormat format;
  src.ToUnifiedFormat(format);
  auto src_data = UnifiedVectorFormat::GetData<uint64_t>(format);

  dst.SetVectorType(VectorType::FLAT_VECTOR);
  FlatVector::SetSize(dst, count);
  auto dst_data = FlatVector::GetDataMutable<int64_t>(dst);
  auto &dst_validity = FlatVector::ValidityMutable(dst);
  dst_validity.SetAllValid(count);

  for (idx_t i = 0; i < count; i++) {
    auto idx = format.sel->get_index(i);
    if (!format.validity.RowIsValid(idx)) {
      dst_validity.SetInvalid(i);
      continue;
    }
    auto v = src_data[idx];
    if (v > NumericLimits<int64_t>::Maximum()) {
      throw InvalidInputException(
          "Lance rowid values must fit in signed 64-bit integers");
    }
    dst_data[i] = NumericCast<int64_t>(v);
  }
}

static bool TryExtractRowIdValues(const Expression &expr,
                                  vector<Value> &values) {
  if (auto child = ExpressionFilter::GetOptionalFilterChild(expr)) {
    return TryExtractRowIdValues(*child, values);
  }
  if (BoundComparisonExpression::IsComparison(expr)) {
    auto &comparison_expr = expr.Cast<BoundFunctionExpression>();
    auto comparison = expr.GetExpressionType();
    if (comparison != ExpressionType::COMPARE_EQUAL ||
        comparison_expr.GetChildren().size() != 2) {
      return false;
    }
    Value value;
    if (ExpressionFilter::IsSimpleFilterColumnRef(
            *comparison_expr.GetChildren()[0]) &&
        TryGetRowIdConstant(*comparison_expr.GetChildren()[1], value)) {
      values.push_back(std::move(value));
    } else if (ExpressionFilter::IsSimpleFilterColumnRef(
                   *comparison_expr.GetChildren()[1]) &&
               TryGetRowIdConstant(*comparison_expr.GetChildren()[0], value)) {
      values.push_back(std::move(value));
    } else {
      return false;
    }
  } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
             expr.GetExpressionType() == ExpressionType::COMPARE_IN) {
    const auto &children = expr.Cast<BoundOperatorExpression>().GetChildren();
    if (children.size() < 2 ||
        !ExpressionFilter::IsSimpleFilterColumnRef(*children[0])) {
      return false;
    }
    for (idx_t i = 1; i < children.size(); i++) {
      Value value;
      if (!TryGetRowIdConstant(*children[i], value)) {
        return false;
      }
      values.push_back(std::move(value));
    }
  } else {
    return false;
  }
  return true;
}

static bool TryExtractTakeRowIdsFromExpression(const Expression &expr,
                                               vector<uint64_t> &out_row_ids) {
  vector<Value> values;
  if (!TryExtractRowIdValues(expr, values)) {
    return false;
  }
  for (const auto &value : values) {
    uint64_t row_id;
    if (!TryParseRowIdValue(value, row_id)) {
      throw InvalidInputException("Lance point lookup requires non-negative "
                                  "integer rowid/_rowid values");
    }
    out_row_ids.push_back(row_id);
  }
  return true;
}

static bool TryExtractTakeRowIdsFromFilter(const TableFilter &filter,
                                           vector<uint64_t> &out_row_ids) {
  const auto &expression_filter =
      ExpressionFilter::GetExpressionFilter(filter, "Lance rowid lookup");
  // The caller has already verified that this filter targets the rowid
  // column. `column_indexes` is not a safe gating signal here: DuckDB's
  // single-value equality filter prunes the rowid projection before physical
  // planning, so a fallback that recreates the logical filter would reference
  // a binding that no longer exists.
  return TryExtractTakeRowIdsFromExpression(*expression_filter.expr,
                                            out_row_ids);
}

static bool IsTakeRowIdFilter(const TableFilter &filter) {
  vector<uint64_t> row_ids;
  return TryExtractTakeRowIdsFromFilter(filter, row_ids);
}

static bool TryExtractRuntimeTakeRowIds(const Expression &expr,
                                        vector<uint64_t> &out_row_ids) {
  if (auto child = ExpressionFilter::GetOptionalFilterChild(expr)) {
    return TryExtractRuntimeTakeRowIds(*child, out_row_ids);
  }
  if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
      expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
    // One finite candidate set is enough: all predicates, including the
    // remaining conjuncts and optional bloom/range filters, still run locally.
    for (const auto &child :
         expr.Cast<BoundConjunctionExpression>().GetChildren()) {
      if (TryExtractRuntimeTakeRowIds(*child, out_row_ids)) {
        return true;
      }
    }
    return false;
  }
  vector<Value> values;
  if (!TryExtractRowIdValues(expr, values)) {
    return false;
  }
  vector<uint64_t> row_ids;
  for (const auto &value : values) {
    uint64_t row_id;
    if (!TryParseRowIdValue(value, row_id)) {
      // Runtime join keys need not be valid Lance ids. Keep the scan fallback
      // instead of turning an optional filter into a query error.
      return false;
    }
    row_ids.push_back(row_id);
  }
  std::sort(row_ids.begin(), row_ids.end());
  row_ids.erase(std::unique(row_ids.begin(), row_ids.end()), row_ids.end());
  out_row_ids = std::move(row_ids);
  return true;
}

// A point lookup would replace the sample. Keep the predicate so DuckDB
// filters the sampled rows, even when it only needs the ID for filtering.
static bool CanPushDownRowIdLookup(const LogicalGet &get,
                                   const LanceScanBindData &bind) {
  return !get.extra_info.sample_options && !bind.UsesNamespaceQuery();
}

static void
LancePushdownComplexFilter(ClientContext &context, LogicalGet &get,
                           FunctionData *bind_data,
                           vector<unique_ptr<Expression>> &filters) {
  if (!bind_data || filters.empty()) {
    return;
  }
  auto &scan_bind = bind_data->Cast<LanceScanBindData>();

  auto quote_identifier = [](const string &name) {
    string escaped;
    escaped.reserve(name.size() + 2);
    for (auto c : name) {
      if (c == '`') {
        escaped.push_back('`');
        escaped.push_back('`');
      } else {
        escaped.push_back(c);
      }
    }
    return "`" + escaped + "`";
  };

  vector<string> get_column_names;
  auto &col_ids = get.GetColumnIds();
  get_column_names.reserve(col_ids.size());
  for (idx_t i = 0; i < col_ids.size(); i++) {
    auto col_id = col_ids[i].GetPrimaryIndex();
    if (col_id == COLUMN_IDENTIFIER_ROW_ID ||
        col_id == COLUMN_IDENTIFIER_EMPTY) {
      get_column_names.push_back("");
      continue;
    }
    if (col_id >= scan_bind.names.size()) {
      get_column_names.push_back("");
      continue;
    }
    get_column_names.push_back(scan_bind.names[col_id]);
  }

  auto is_rowid_ref = [&](const BoundColumnRefExpression &colref) {
    if (colref.Binding().table_index != get.table_index ||
        colref.Binding().column_index >= col_ids.size()) {
      return false;
    }
    auto col_id = col_ids[colref.Binding().column_index].GetPrimaryIndex();
    return col_id == COLUMN_IDENTIFIER_ROW_ID ||
           IsLanceVirtualRowIdColumnId(col_id);
  };

  std::function<bool(const Expression &, vector<uint64_t> &)>
      try_extract_rowids;
  try_extract_rowids = [&](const Expression &expr, vector<uint64_t> &out) {
    if (expr.GetExpressionType() == ExpressionType::COMPARE_IN &&
        expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
      auto &op = expr.Cast<BoundOperatorExpression>();
      if (op.GetChildren().size() <= 1 || !op.GetChildren()[0] ||
          op.GetChildren()[0]->GetExpressionClass() !=
              ExpressionClass::BOUND_COLUMN_REF) {
        return false;
      }
      auto &colref = op.GetChildren()[0]->Cast<BoundColumnRefExpression>();
      if (!is_rowid_ref(colref)) {
        return false;
      }
      out.clear();
      out.reserve(op.GetChildren().size() - 1);
      for (idx_t i = 1; i < op.GetChildren().size(); i++) {
        auto &child = op.GetChildren()[i];
        Value value;
        if (!child || !TryGetRowIdConstant(*child, value)) {
          return false;
        }
        uint64_t row_id = 0;
        if (!TryParseRowIdValue(value, row_id)) {
          throw InvalidInputException(
              "Lance point lookup requires non-negative integer rowid/_rowid "
              "values");
        }
        out.push_back(row_id);
      }
      return true;
    }

    if (expr.GetExpressionType() == ExpressionType::COMPARE_EQUAL &&
        BoundComparisonExpression::IsComparison(expr)) {
      auto &cmp = expr.Cast<BoundFunctionExpression>();
      if (!cmp.GetChildren()[0] || !cmp.GetChildren()[1]) {
        return false;
      }
      auto extract_one = [&](const Expression &lhs,
                             const Expression &rhs) -> bool {
        if (lhs.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
          return false;
        }
        auto &colref = lhs.Cast<BoundColumnRefExpression>();
        if (!is_rowid_ref(colref)) {
          return false;
        }
        uint64_t row_id = 0;
        Value value;
        if (!TryGetRowIdConstant(rhs, value)) {
          return false;
        }
        if (!TryParseRowIdValue(value, row_id)) {
          throw InvalidInputException(
              "Lance point lookup requires non-negative integer rowid/_rowid "
              "values");
        }
        out.clear();
        out.push_back(row_id);
        return true;
      };
      if (extract_one(*cmp.GetChildren()[0], *cmp.GetChildren()[1])) {
        return true;
      }
      if (extract_one(*cmp.GetChildren()[1], *cmp.GetChildren()[0])) {
        return true;
      }
      return false;
    }

    if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_OR &&
        expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
      auto &conj = expr.Cast<BoundConjunctionExpression>();
      vector<uint64_t> child_out;
      out.clear();
      out.reserve(conj.GetChildren().size());
      for (auto &child : conj.GetChildren()) {
        if (!child) {
          return false;
        }
        child_out.clear();
        if (!try_extract_rowids(*child, child_out) || child_out.empty()) {
          return false;
        }
        out.insert(out.end(), child_out.begin(), child_out.end());
      }
      return !out.empty();
    }

    return false;
  };

  for (auto &expr : filters) {
    if (!expr || expr->HasParameter() || expr->IsVolatile()) {
      continue;
    }
    if (CanPushDownRowIdLookup(get, scan_bind) &&
        scan_bind.take_row_ids.empty()) {
      vector<uint64_t> take_row_ids;
      if (try_extract_rowids(*expr, take_row_ids) && !take_row_ids.empty()) {
        scan_bind.take_row_ids = std::move(take_row_ids);
        // Point selections are already narrow and may contain repeated ids.
        // A SEMI join on those ids would not preserve LIMIT cardinality.
        get.function.late_materialization = false;
      }
    }
    if (BoundComparisonExpression::IsComparison(*expr)) {
      auto &cmp = expr->Cast<BoundFunctionExpression>();
      if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
          cmp.GetExpressionType() ==
              ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        auto is_constant = [](const unique_ptr<Expression> &node) -> bool {
          if (!node) {
            return false;
          }
          if (node->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            return true;
          }
          if (BoundCastExpression::IsCast(*node)) {
            auto &cast = node->Cast<BoundFunctionExpression>();
            return !BoundCastExpression::IsTryCast(cast) &&
                   cast.GetChildren()[0] &&
                   cast.GetChildren()[0]->GetExpressionClass() ==
                       ExpressionClass::BOUND_CONSTANT;
          }
          return false;
        };

        auto is_column = [](const unique_ptr<Expression> &node) -> bool {
          if (!node) {
            return false;
          }
          return node->GetExpressionClass() ==
                     ExpressionClass::BOUND_COLUMN_REF ||
                 node->GetExpressionClass() == ExpressionClass::BOUND_REF;
        };

        // Prefer TableFilterSet + ExpressionFilter for the 1-column + constant
        // form (keeps DuckDB fallback available without duplicating the
        // predicate in LancePushedFilterParts).
        if ((is_column(cmp.GetChildren()[0]) &&
             is_constant(cmp.GetChildren()[1])) ||
            (is_column(cmp.GetChildren()[1]) &&
             is_constant(cmp.GetChildren()[0]))) {
          continue;
        }
      }
    }
    string filter_ir;
    if (!TryBuildLanceExprFilterIR(
            get, scan_bind.names, scan_bind.types, scan_bind.json_columns,
            {LanceFilterLayout::Scan}, *expr, filter_ir)) {
      continue;
    }
    scan_bind.lance_pushed_filter_ir_parts.push_back(std::move(filter_ir));

    auto expr_copy = expr->Copy();
    ExpressionIterator::EnumerateExpression(expr_copy, [&](Expression &node) {
      if (node.GetExpressionType() != ExpressionType::BOUND_COLUMN_REF) {
        return;
      }
      auto &colref = node.Cast<BoundColumnRefExpression>();
      if (colref.Binding().table_index != get.table_index ||
          colref.Binding().column_index >= get_column_names.size()) {
        throw NotImplementedException(
            "Lance scan filter pushdown does not support joins");
      }
      auto &name = get_column_names[colref.Binding().column_index];
      if (name.empty()) {
        throw NotImplementedException(
            "Lance scan filter pushdown could not resolve column name");
      }
      colref.SetAlias(Identifier(quote_identifier(name)));
    });
    auto sql_part = expr_copy->ToString();
    scan_bind.duckdb_pushed_filter_sql_parts.push_back(sql_part);
  }
}

static unique_ptr<FunctionData> LanceScanBind(ClientContext &context,
                                              TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types,
                                              vector<Identifier> &names) {
  if (input.inputs.empty() || input.inputs[0].IsNull()) {
    throw InvalidInputException("Lance scan requires a dataset root path");
  }

  auto result = make_uniq<LanceScanBindData>();
  result->file_path = input.inputs[0].GetValue<string>();
  auto verbose_it = input.named_parameters.find("explain_verbose");
  if (verbose_it != input.named_parameters.end() &&
      !verbose_it->second.IsNull()) {
    result->explain_verbose =
        verbose_it->second.DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  }

  result->dataset_entry = LanceGetOrOpenDatasetEntry(
      context, result->file_path, &result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;
  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  result->schema_root = make_shared_ptr<ArrowSchemaWrapper>();
  auto *schema_handle = lance_get_schema(result->dataset);
  if (!schema_handle) {
    throw IOException("Failed to get schema from Lance dataset: " +
                      result->file_path + LanceFormatErrorSuffix());
  }

  memset(&result->schema_root->arrow_schema, 0,
         sizeof(result->schema_root->arrow_schema));
  LanceExportSchema(schema_handle, result->schema_root->arrow_schema,
                    "Failed to export Lance schema to Arrow C Data Interface");
  auto schema_coercion =
      LanceCoerceArrowSchemaForDuckDB(&result->schema_root->arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root->arrow_schema);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root->arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = std::move(schema_coercion.json_columns);
  result->blob_columns =
      LanceBlobColumnsFromSchema(result->schema_root->arrow_schema);

  auto *scan_schema_handle = lance_get_schema_for_scan(result->dataset);
  if (!scan_schema_handle) {
    throw IOException("Failed to get scan schema from Lance dataset: " +
                      result->file_path + LanceFormatErrorSuffix());
  }
  memset(&result->scan_schema_root.arrow_schema, 0,
         sizeof(result->scan_schema_root.arrow_schema));
  LanceExportSchema(
      scan_schema_handle, result->scan_schema_root.arrow_schema,
      "Failed to export Lance scan schema to Arrow C Data Interface");
  LanceCoerceArrowSchemaForDuckDB(&result->scan_schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->scan_arrow_table, result->scan_schema_root.arrow_schema);
  names.clear();
  for (const auto &name : result->arrow_table.GetNames()) {
    names.emplace_back(name);
  }
  return_types = result->types;
  return std::move(result);
}

static unique_ptr<FunctionData>
LanceNamespaceScanBind(ClientContext &context, TableFunctionBindInput &input,
                       vector<LogicalType> &return_types,
                       vector<Identifier> &names) {
  if (input.inputs.size() < 2 || input.inputs[0].IsNull() ||
      input.inputs[1].IsNull()) {
    throw InvalidInputException(
        "Lance namespace scan requires (endpoint, table_id[, delimiter])");
  }

  auto endpoint =
      input.inputs[0].DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
  auto table_id =
      input.inputs[1].DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
  string delimiter;
  if (input.inputs.size() >= 3 && !input.inputs[2].IsNull()) {
    delimiter =
        input.inputs[2].DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
  }

  auto result = make_uniq<LanceScanBindData>();
  result->file_path = endpoint + "/" + table_id;

  auto verbose_it = input.named_parameters.find("explain_verbose");
  if (verbose_it != input.named_parameters.end() &&
      !verbose_it->second.IsNull()) {
    result->explain_verbose =
        verbose_it->second.DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  }

  string bearer_token;
  string api_key;
  ResolveLanceNamespaceAuth(context, endpoint, input.named_parameters,
                            bearer_token, api_key);

  string table_uri;
  string headers_tsv; // TODO: Add support for headers in table function
  result->dataset_entry = LanceGetOrOpenDatasetEntryInNamespace(
      context, endpoint, table_id, bearer_token, api_key, delimiter,
      headers_tsv, table_uri, &result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;
  if (!table_uri.empty()) {
    result->file_path = table_uri;
  }
  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset via namespace: " +
                      result->file_path + LanceFormatErrorSuffix());
  }

  result->schema_root = make_shared_ptr<ArrowSchemaWrapper>();
  auto *schema_handle = lance_get_schema(result->dataset);
  if (!schema_handle) {
    throw IOException(
        "Failed to get schema from Lance dataset via namespace: " +
        result->file_path + LanceFormatErrorSuffix());
  }

  memset(&result->schema_root->arrow_schema, 0,
         sizeof(result->schema_root->arrow_schema));
  LanceExportSchema(schema_handle, result->schema_root->arrow_schema,
                    "Failed to export Lance schema to Arrow C Data Interface");
  auto schema_coercion =
      LanceCoerceArrowSchemaForDuckDB(&result->schema_root->arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root->arrow_schema);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root->arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = std::move(schema_coercion.json_columns);
  result->blob_columns =
      LanceBlobColumnsFromSchema(result->schema_root->arrow_schema);

  auto *scan_schema_handle = lance_get_schema_for_scan(result->dataset);
  if (!scan_schema_handle) {
    throw IOException(
        "Failed to get scan schema from Lance dataset via namespace: " +
        result->file_path + LanceFormatErrorSuffix());
  }
  memset(&result->scan_schema_root.arrow_schema, 0,
         sizeof(result->scan_schema_root.arrow_schema));
  LanceExportSchema(
      scan_schema_handle, result->scan_schema_root.arrow_schema,
      "Failed to export Lance scan schema to Arrow C Data Interface");
  LanceCoerceArrowSchemaForDuckDB(&result->scan_schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->scan_arrow_table, result->scan_schema_root.arrow_schema);
  names.clear();
  for (const auto &name : result->arrow_table.GetNames()) {
    names.emplace_back(name);
  }
  return_types = result->types;
  return std::move(result);
}

// A root may expand to several paths but still occupies one Arrow column.
// Retain its path range until light and deferred columns have been split.
static vector<idx_t> SetNestedProjection(const LanceScanBindData &bind_data,
                                         const TableFunctionInitInput &input,
                                         LanceScanGlobalState &state) {
  if (!bind_data.schema_root || bind_data.UsesNamespaceQuery() ||
      state.sampling_pushed_down ||
      std::none_of(
          input.column_indexes.begin(), input.column_indexes.end(),
          [](const ColumnIndex &index) { return index.HasChildren(); })) {
    return {};
  }
  // Lance 15 reparses raw top-level names when resolving a partial schema.
  for (auto &name : state.scan_column_names) {
    if (name.empty() || name.find_first_of(".`") != string::npos) {
      return {};
    }
  }
  unordered_map<column_t, const ColumnIndex *> hints;
  for (auto &index : input.column_indexes) {
    auto entry = hints.emplace(index.GetPrimaryIndex(), &index);
    if (!entry.second) {
      // Two scan slots for a root may need different subsets.
      entry.first->second = nullptr;
    }
  }
  vector<string> paths;
  vector<idx_t> offsets;
  bool narrowed = false;
  for (idx_t i = 0; i < state.scan_column_ids.size(); i++) {
    offsets.push_back(paths.size());
    auto id = state.scan_column_ids[i];
    auto hint = hints.find(id);
    vector<string> segments{state.scan_column_names[i]};
    if (id >= bind_data.types.size() || hint == hints.end() || !hint->second ||
        !hint->second->HasChildren() || bind_data.blob_columns[id]) {
      paths.push_back(FormatLanceFieldPath(segments));
      continue;
    }
    auto &field = *bind_data.schema_root->arrow_schema.children[id];
    auto &type = state.scan_converted_types[i];
    auto projected =
        ProjectStructFields(type, field, *hint->second, segments, paths);
    if (type != projected) {
      narrowed = true;
      type = std::move(projected);
    }
  }
  if (!narrowed) {
    return {};
  }
  offsets.push_back(paths.size());
  state.nested_projection = std::move(paths);
  return offsets;
}

static unique_ptr<GlobalTableFunctionState>
LanceScanInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceScanBindData>();
  auto state = make_uniq_base<GlobalTableFunctionState, LanceScanGlobalState>();
  auto &scan_state = state->Cast<LanceScanGlobalState>();

  scan_state.limit_offset_pushed_down = bind_data.limit_offset_pushed_down;
  scan_state.pushed_limit = bind_data.pushed_limit;
  scan_state.pushed_offset = bind_data.pushed_offset;

  scan_state.projection_ids = input.projection_ids;
  auto rowid_internal_index = NumericCast<column_t>(bind_data.types.size());

  scan_state.scanned_types.reserve(input.column_ids.size());
  scan_state.output_to_scan_converted_idx.reserve(input.column_ids.size());
  scan_state.output_is_duckdb_rowid.reserve(input.column_ids.size());
  scan_state.output_is_empty.reserve(input.column_ids.size());
  scan_state.output_is_forced_null.reserve(input.column_ids.size());

  unordered_map<column_t, idx_t> scan_idx_by_col_id;
  scan_idx_by_col_id.reserve(input.column_ids.size());
  auto add_scan_column = [&](column_t col_id, const string &name,
                             const LogicalType &type) -> idx_t {
    auto it = scan_idx_by_col_id.find(col_id);
    if (it != scan_idx_by_col_id.end()) {
      return it->second;
    }
    auto idx = scan_state.scan_column_ids.size();
    scan_state.scan_column_ids.push_back(col_id);
    scan_state.scan_column_names.push_back(name);
    scan_state.scan_converted_types.push_back(type);
    scan_idx_by_col_id.emplace(col_id, idx);
    return idx;
  };

  bool has_projected_blob = false;
  bool has_lineage_column = false;
  bool has_version_column = false;

  for (auto col_id : input.column_ids) {
    if (col_id == COLUMN_IDENTIFIER_EMPTY) {
      scan_state.scanned_types.push_back(LogicalType::BOOLEAN);
      scan_state.output_to_scan_converted_idx.push_back(
          DConstants::INVALID_INDEX);
      scan_state.output_is_duckdb_rowid.push_back(false);
      scan_state.output_is_empty.push_back(true);
      scan_state.output_is_forced_null.push_back(false);
      continue;
    }

    if (col_id == COLUMN_IDENTIFIER_ROW_ID) {
      scan_state.scan_includes_virtual_rowid = true;
      auto scan_idx = add_scan_column(
          rowid_internal_index, LANCE_ROW_ID_COLUMN_NAME, LogicalType::UBIGINT);
      scan_state.scanned_types.push_back(LogicalType::ROW_TYPE);
      scan_state.output_to_scan_converted_idx.push_back(scan_idx);
      scan_state.output_is_duckdb_rowid.push_back(true);
      scan_state.output_is_empty.push_back(false);
      scan_state.output_is_forced_null.push_back(false);
      continue;
    }

    if (IsLanceVirtualRowIdColumnId(col_id)) {
      scan_state.scan_includes_virtual_rowid = true;
      auto scan_idx = add_scan_column(
          rowid_internal_index, LANCE_ROW_ID_COLUMN_NAME, LogicalType::UBIGINT);
      scan_state.scanned_types.push_back(LogicalType::UBIGINT);
      scan_state.output_to_scan_converted_idx.push_back(scan_idx);
      scan_state.output_is_duckdb_rowid.push_back(false);
      scan_state.output_is_empty.push_back(false);
      scan_state.output_is_forced_null.push_back(false);
      continue;
    }

    auto lineage_position = LanceLineageColumnPosition(col_id);
    if (lineage_position != DConstants::INVALID_INDEX) {
      has_lineage_column = true;
      has_version_column =
          has_version_column || col_id != LANCE_COLUMN_IDENTIFIER_ROW_ADDR;
      scan_state.scan_includes_virtual_rowid = true;
      auto scan_idx = add_scan_column(
          rowid_internal_index + 1 + lineage_position,
          LANCE_LINEAGE_COLUMNS[lineage_position].name, LogicalType::UBIGINT);
      scan_state.scanned_types.push_back(LogicalType::UBIGINT);
      scan_state.output_to_scan_converted_idx.push_back(scan_idx);
      scan_state.output_is_duckdb_rowid.push_back(false);
      scan_state.output_is_empty.push_back(false);
      scan_state.output_is_forced_null.push_back(false);
      continue;
    }

    if (col_id >= bind_data.types.size() || col_id >= bind_data.names.size()) {
      throw IOException("Invalid column id in projection");
    }
    if (bind_data.forced_null_columns.count(col_id)) {
      scan_state.scanned_types.push_back(bind_data.types[col_id]);
      scan_state.output_to_scan_converted_idx.push_back(
          DConstants::INVALID_INDEX);
      scan_state.output_is_duckdb_rowid.push_back(false);
      scan_state.output_is_empty.push_back(false);
      scan_state.output_is_forced_null.push_back(true);
      continue;
    }
    auto scan_idx = add_scan_column(col_id, bind_data.names[col_id],
                                    bind_data.types[col_id]);
    if (col_id < bind_data.blob_columns.size() &&
        bind_data.blob_columns[col_id]) {
      has_projected_blob = true;
    }
    scan_state.scanned_types.push_back(bind_data.types[col_id]);
    scan_state.output_to_scan_converted_idx.push_back(scan_idx);
    scan_state.output_is_duckdb_rowid.push_back(false);
    scan_state.output_is_empty.push_back(false);
    scan_state.output_is_forced_null.push_back(false);
  }

  if (has_version_column) {
    // Lance's unsorted take and sampling plans carry the row address through
    // the projection, so a version-only projection misaligns without it. Scan
    // the address as an extra column that no output refers to.
    add_scan_column(rowid_internal_index + 1, LANCE_ROW_ADDR_COLUMN_NAME,
                    LogicalType::UBIGINT);
  }

  shared_ptr<LanceDatasetCacheEntry> write_dataset;
  if (bind_data.UsesNamespaceQuery() && bind_data.table_entry) {
    write_dataset = LanceGetDatasetPinnedForWrite(
        context, bind_data.table_entry->Cast<LanceTableEntry>());
  }

  // Blob projection and a write's statement-pinned dataset force native access,
  // but the bind schema stays unchanged. Decode with the native Arrow schema.
  auto open_native_dataset = [&]() {
    if (scan_state.native_dataset) {
      return;
    }
    if (!bind_data.table_entry) {
      throw InternalException(
          "Lance namespace query scan is missing its table entry");
    }
    auto &table = bind_data.table_entry.get_mutable()->Cast<LanceTableEntry>();
    string display_uri;
    scan_state.native_dataset_entry = write_dataset;
    if (!scan_state.native_dataset_entry) {
      scan_state.native_dataset_entry = LanceGetOrOpenDatasetEntryForTable(
          context, table, display_uri, &scan_state.native_dataset_cache_hit);
    } else {
      display_uri = scan_state.native_dataset_entry->DisplayUri();
    }
    scan_state.native_dataset = scan_state.native_dataset_entry
                                    ? scan_state.native_dataset_entry->Handle()
                                    : nullptr;
    if (!scan_state.native_dataset) {
      throw IOException("Failed to open Lance dataset: " + display_uri +
                        LanceFormatErrorSuffix());
    }
    table.VerifySchemaFreshness(context);

    auto *schema_handle = lance_get_schema(scan_state.native_dataset);
    if (!schema_handle) {
      throw IOException("Failed to get schema from Lance dataset: " +
                        display_uri + LanceFormatErrorSuffix());
    }
    scan_state.native_schema_root.arrow_schema = {};
    LanceExportSchema(
        schema_handle, scan_state.native_schema_root.arrow_schema,
        "Failed to export Lance schema to Arrow C Data Interface");
    LanceCoerceArrowSchemaForDuckDB(
        &scan_state.native_schema_root.arrow_schema);
    ArrowTableFunction::PopulateArrowTableSchema(
        context, scan_state.native_arrow_table,
        scan_state.native_schema_root.arrow_schema);

    auto *scan_schema_handle =
        lance_get_schema_for_scan(scan_state.native_dataset);
    if (!scan_schema_handle) {
      throw IOException("Failed to get scan schema from Lance dataset: " +
                        display_uri + LanceFormatErrorSuffix());
    }
    scan_state.native_scan_schema_root.arrow_schema = {};
    LanceExportSchema(
        scan_schema_handle, scan_state.native_scan_schema_root.arrow_schema,
        "Failed to export Lance scan schema to Arrow C Data Interface");
    LanceCoerceArrowSchemaForDuckDB(
        &scan_state.native_scan_schema_root.arrow_schema);
    ArrowTableFunction::PopulateArrowTableSchema(
        context, scan_state.native_scan_arrow_table,
        scan_state.native_scan_schema_root.arrow_schema);
  };
  if (bind_data.UsesNamespaceQuery() && (has_projected_blob || write_dataset)) {
    open_native_dataset();
  }

  if (input.sample_options &&
      input.sample_options->method == SampleMethod::SYSTEM_SAMPLE &&
      input.sample_options->is_percentage) {
    scan_state.sampling_pushed_down = true;
    scan_state.sample_percentage =
        input.sample_options->sample_size.DefaultCastAs(LogicalType::DOUBLE)
            .GetValue<double>();
    scan_state.sample_seed = input.sample_options->GetSeed();
    scan_state.sample_repeatable = input.sample_options->repeatable;

    // Sampling is applied before filtering and limiting, so do not combine it
    // with the Lance-side filter / limit-offset pushdown paths.
    scan_state.limit_offset_pushed_down = false;
    scan_state.pushed_limit = optional_idx::Invalid();
    scan_state.pushed_offset = 0;

    scan_state.filter_pushed_down = false;
    scan_state.lance_filter_ir.clear();

    scan_state.use_dataset_scanner = true;
    scan_state.max_threads = 1;
  } else {
    vector<string> filter_parts;

    auto table_filters = BuildLanceTableFilterIRParts(
        bind_data.names, bind_data.types, bind_data.json_columns, input,
        {LanceFilterLayout::Scan}, true);
    filter_parts = std::move(table_filters.parts);

    if (!bind_data.lance_pushed_filter_ir_parts.empty()) {
      filter_parts.reserve(filter_parts.size() +
                           bind_data.lance_pushed_filter_ir_parts.size());
      for (auto &part : bind_data.lance_pushed_filter_ir_parts) {
        filter_parts.push_back(part);
      }
    }

    string filter_ir_msg;
    if (!filter_parts.empty() &&
        TryEncodeLanceFilterIRMessage(filter_parts, filter_ir_msg)) {
      scan_state.lance_filter_ir = std::move(filter_ir_msg);
    }
    scan_state.filter_pushed_down =
        table_filters.all_filters_pushed && !scan_state.lance_filter_ir.empty();
  }

  if (bind_data.UsesNamespaceQuery() && !scan_state.native_dataset) {
    if (has_lineage_column) {
      throw NotImplementedException(
          "Lance row address and row lineage columns (_rowaddr, "
          "_row_created_at_version, _row_last_updated_at_version) are not "
          "available on tables read through a namespace query_table endpoint");
    }
    if (scan_state.sampling_pushed_down) {
      throw InternalException(
          "Lance namespace query_table scan does not support sampling");
    }

    if (has_projected_blob) {
      // Blob projections must use the native dataset path; query_table would
      // return Lance's physical descriptor structs.
      throw InternalException(
          "Namespace query_table scan cannot materialize Lance blob columns");
    } else {
      scan_state.use_namespace_query = true;
      scan_state.use_dataset_scanner = true;
      scan_state.max_threads = 1;
      bool namespace_query_applicable = true;

      if (scan_state.pushed_limit.IsValid() &&
          scan_state.pushed_limit.GetIndex() == 0) {
        scan_state.count_only = true;
        scan_state.count_only_total_rows = 0;
        return state;
      }

      // query_table treats an omitted projection as "all columns". Request one
      // physical column for count(*) and rowid-only scans so the response has
      // a stable, minimal schema while preserving its row count.
      bool has_physical_column = false;
      for (auto col_id : scan_state.scan_column_ids) {
        if (col_id < bind_data.types.size()) {
          has_physical_column = true;
          break;
        }
      }
      if (!has_physical_column && !bind_data.names.empty()) {
        idx_t driver = bind_data.names.size();
        for (idx_t col_idx = 0; col_idx < bind_data.names.size(); col_idx++) {
          if (col_idx >= bind_data.blob_columns.size() ||
              !bind_data.blob_columns[col_idx]) {
            driver = col_idx;
            break;
          }
        }
        if (driver == bind_data.names.size()) {
          // Blob-only tables cannot express an empty query_table projection.
          // Fall back to the native dataset.
          namespace_query_applicable = false;
          scan_state.use_namespace_query = false;
          scan_state.use_dataset_scanner = true;
          open_native_dataset();
        } else {
          add_scan_column(driver, bind_data.names[driver],
                          bind_data.types[driver]);
        }
      }
      if (namespace_query_applicable) {
        return state;
      }
    }
  }

  auto *dataset = LanceScanDatasetHandle(bind_data, scan_state);

  if (has_version_column && dataset) {
    // Without stable row ids Lance has no per-row version history and reports
    // the dataset's first version for every row.
    uint8_t uses_stable_row_ids = 0;
    if (lance_dataset_uses_stable_row_ids(dataset, &uses_stable_row_ids) != 0) {
      throw IOException("Failed to read the dataset's row id mode" +
                        LanceFormatErrorSuffix());
    }
    if (!uses_stable_row_ids) {
      throw InvalidInputException(
          "_row_created_at_version and _row_last_updated_at_version require a "
          "Lance dataset with stable row ids (enable_stable_row_ids)");
    }
  }

  auto path_offsets = SetNestedProjection(bind_data, input, scan_state);

  if (!bind_data.take_row_ids.empty()) {
    if (scan_state.sampling_pushed_down) {
      // Sampling is applied before filtering, so do not combine it with point
      // lookup pushdown (which would filter first).
      return state;
    }
    if (bind_data.limit_offset_pushed_down) {
      throw IOException(
          "Lance point lookup does not support limit/offset pushdown");
    }
    scan_state.lance_filter_ir.clear();
    scan_state.filter_pushed_down = false;
    scan_state.use_dataset_scanner = true;
    scan_state.use_dataset_take = true;
    scan_state.max_threads = 1;
    scan_state.take_row_ids = bind_data.take_row_ids;
    return state;
  }

  if (input.filters && !scan_state.sampling_pushed_down &&
      !scan_state.limit_offset_pushed_down) {
    for (idx_t i = 0; i < input.column_ids.size(); i++) {
      auto col_id = input.column_ids[i];
      if (col_id != COLUMN_IDENTIFIER_ROW_ID &&
          !IsLanceVirtualRowIdColumnId(col_id)) {
        continue;
      }
      auto filter =
          input.filters->TryGetFilterByColumnIndex(ProjectionIndex(i));
      if (!filter ||
          !TryExtractRuntimeTakeRowIds(*ExpressionFilter::GetExpressionFilter(
                                            *filter, "Lance rowid lookup")
                                            .expr,
                                       scan_state.take_row_ids)) {
        continue;
      }
      scan_state.lance_filter_ir.clear();
      scan_state.filter_pushed_down = false;
      scan_state.use_dataset_scanner = true;
      scan_state.use_dataset_take = true;
      scan_state.max_threads = 1;
      return state;
    }
  }

  if (scan_state.scan_column_names.empty() &&
      (!input.filters || !(input.filters->HasFilters() ||
                           input.filters->HasMultiColumnFilters())) &&
      scan_state.lance_filter_ir.empty()) {
    auto rows = lance_dataset_count_rows(dataset);
    if (rows < 0) {
      throw IOException("Failed to count Lance rows" +
                        LanceFormatErrorSuffix());
    }
    if (scan_state.sampling_pushed_down) {
      auto pct = scan_state.sample_percentage / 100.0;
      pct = MaxValue<double>(0.0, MinValue<double>(1.0, pct));
      rows = static_cast<int64_t>(std::floor(static_cast<double>(rows) * pct));
    }
    scan_state.count_only = true;
    auto total_rows = NumericCast<idx_t>(rows);
    if (scan_state.limit_offset_pushed_down) {
      if (scan_state.pushed_offset >= total_rows) {
        scan_state.count_only_total_rows = 0;
      } else {
        auto remaining = total_rows - scan_state.pushed_offset;
        if (scan_state.pushed_limit.IsValid()) {
          scan_state.count_only_total_rows =
              MinValue<idx_t>(remaining, scan_state.pushed_limit.GetIndex());
        } else {
          scan_state.count_only_total_rows = remaining;
        }
      }
    } else {
      scan_state.count_only_total_rows = total_rows;
    }
    scan_state.max_threads = 1;
    return state;
  }

  // -- Deferred materialization for heavy columns --
  // Activates when DuckDB has filters that were NOT fully pushed to Lance,
  // meaning DuckDB will filter post-scan. We defer heavy columns to avoid
  // reading them for rows that will be filtered out.
  // (When filter IS pushed, Lance SDK handles late materialization internally.)
  if (!scan_state.sampling_pushed_down && !scan_state.filter_pushed_down &&
      !scan_state.scan_column_names.empty() && input.filters &&
      (input.filters->HasFilters() || input.filters->HasMultiColumnFilters()) &&
      LanceDeferredMaterializationEnabled(context)) {
    // Collect columns referenced by DuckDB-side filters.
    unordered_set<string> filter_referenced_columns;
    for (auto &it : *input.filters) {
      auto scan_col_idx = it.GetIndex();
      if (scan_col_idx < input.column_ids.size()) {
        auto col_id = input.column_ids[scan_col_idx];
        if (col_id < bind_data.names.size()) {
          filter_referenced_columns.insert(bind_data.names[col_id]);
        }
      }
    }

    for (const auto &filter : input.filters->GetMultiColumnFilters()) {
      const auto &expression_filter = ExpressionFilter::GetExpressionFilter(
          *filter, "Lance deferred materialization");
      for (auto projection : expression_filter.column_indexes) {
        if (projection < input.column_ids.size() &&
            input.column_ids[projection] < bind_data.names.size()) {
          filter_referenced_columns.insert(
              bind_data.names[input.column_ids[projection]]);
        }
      }
    }

    // Detect heavy columns: stats-based with type-based fallback.
    unordered_set<string> heavy_columns;
    auto total_rows = lance_dataset_count_rows(dataset);
    if (total_rows < 0) {
      LanceCheckFallback(
          LanceTakeError(),
          "Failed to count Lance rows for deferred materialization");
    }
    if (total_rows > 0) {
      size_t stats_len = 0;
      vector<const char *> paths;
      for (auto &path : scan_state.nested_projection) {
        paths.push_back(path.c_str());
      }
      auto stats = lance_dataset_list_named_field_stats(
          dataset, paths.data(), paths.size(), &stats_len);
      unordered_set<string> stats_covered;
      if (!stats) {
        LanceCheckFallback(LanceTakeError(),
                           "Failed to read Lance field statistics");
      } else {
        auto free_stats = [stats_len](LanceNamedFieldStats *ptr) {
          lance_free_named_field_stats_list(ptr, stats_len);
        };
        std::unique_ptr<LanceNamedFieldStats, decltype(free_stats)> owner(
            stats, free_stats);
        for (size_t i = 0; i < stats_len; i++) {
          if (!stats[i].name) {
            continue;
          }
          string col_name = stats[i].name;
          stats_covered.insert(col_name);
          auto avg_bytes =
              stats[i].bytes_on_disk / static_cast<uint64_t>(total_rows);
          if (avg_bytes > DEFERRED_AVG_BYTES_THRESHOLD) {
            heavy_columns.insert(col_name);
          }
        }
      }
      for (idx_t ci = 0; ci < scan_state.scan_column_names.size(); ci++) {
        auto &name = scan_state.scan_column_names[ci];
        bool source_blob_column =
            ci < scan_state.scan_column_ids.size() &&
            scan_state.scan_column_ids[ci] < bind_data.blob_columns.size() &&
            bind_data.blob_columns[scan_state.scan_column_ids[ci]];
        if (source_blob_column ||
            (stats_covered.count(name) == 0 &&
             IsLikelyHeavyColumnType(scan_state.scan_converted_types[ci]))) {
          heavy_columns.insert(name);
        }
      }
    }

    // Never defer filter-referenced or _rowid columns.
    for (auto &name : filter_referenced_columns) {
      heavy_columns.erase(name);
    }
    heavy_columns.erase(LANCE_ROW_ID_COLUMN_NAME);

    // Identify heavy scan column indices.
    unordered_set<idx_t> heavy_scan_indices;
    for (idx_t i = 0; i < scan_state.scan_column_names.size(); i++) {
      if (heavy_columns.count(scan_state.scan_column_names[i])) {
        heavy_scan_indices.insert(i);
      }
    }

    if (!heavy_scan_indices.empty()) {
      scan_state.deferred_materialization = true;

      vector<column_t> new_scan_column_ids;
      vector<string> new_scan_column_names;
      vector<LogicalType> new_scan_converted_types;
      unordered_map<idx_t, idx_t> old_to_new_scan_idx;
      unordered_map<idx_t, idx_t> old_to_deferred_idx;

      vector<string> light_projection;
      for (idx_t i = 0; i < scan_state.scan_column_names.size(); i++) {
        bool defer = heavy_scan_indices.count(i) != 0;
        if (!path_offsets.empty()) {
          auto &paths =
              defer ? scan_state.deferred_projection : light_projection;
          for (auto j = path_offsets[i]; j < path_offsets[i + 1]; j++) {
            paths.push_back(std::move(scan_state.nested_projection[j]));
          }
        }
        if (defer) {
          auto deferred_idx = scan_state.deferred_column_names.size();
          old_to_deferred_idx[i] = deferred_idx;
          scan_state.deferred_column_names.push_back(
              scan_state.scan_column_names[i]);
          scan_state.deferred_column_types.push_back(
              scan_state.scan_converted_types[i]);
          continue;
        }
        auto new_idx = new_scan_column_names.size();
        old_to_new_scan_idx[i] = new_idx;
        new_scan_column_ids.push_back(scan_state.scan_column_ids[i]);
        new_scan_column_names.push_back(scan_state.scan_column_names[i]);
        new_scan_converted_types.push_back(scan_state.scan_converted_types[i]);
      }

      // Ensure _rowid is in the light scan.
      bool has_rowid = false;
      for (idx_t i = 0; i < new_scan_column_names.size(); i++) {
        if (new_scan_column_names[i] == LANCE_ROW_ID_COLUMN_NAME) {
          has_rowid = true;
          scan_state.rowid_scan_converted_idx = i;
          break;
        }
      }
      if (!has_rowid) {
        scan_state.rowid_scan_converted_idx = new_scan_column_names.size();
        auto rowid_col_id = NumericCast<column_t>(bind_data.types.size());
        new_scan_column_ids.push_back(rowid_col_id);
        new_scan_column_names.push_back(LANCE_ROW_ID_COLUMN_NAME);
        if (!path_offsets.empty()) {
          light_projection.push_back(LANCE_ROW_ID_COLUMN_NAME);
        }
        new_scan_converted_types.push_back(LogicalType::UBIGINT);
        scan_state.scan_includes_virtual_rowid = true;
      }

      scan_state.nested_projection = std::move(light_projection);
      scan_state.scan_column_ids = std::move(new_scan_column_ids);
      scan_state.scan_column_names = std::move(new_scan_column_names);
      scan_state.scan_converted_types = std::move(new_scan_converted_types);

      // Update output→scan and output→deferred mappings.
      scan_state.output_to_deferred_idx.resize(
          scan_state.output_to_scan_converted_idx.size(),
          DConstants::INVALID_INDEX);
      for (idx_t i = 0; i < scan_state.output_to_scan_converted_idx.size();
           i++) {
        auto old_idx = scan_state.output_to_scan_converted_idx[i];
        if (old_idx == DConstants::INVALID_INDEX) {
          continue;
        }
        auto it_new = old_to_new_scan_idx.find(old_idx);
        if (it_new != old_to_new_scan_idx.end()) {
          scan_state.output_to_scan_converted_idx[i] = it_new->second;
        } else {
          scan_state.output_to_scan_converted_idx[i] =
              DConstants::INVALID_INDEX;
          auto it_def = old_to_deferred_idx.find(old_idx);
          if (it_def != old_to_deferred_idx.end()) {
            scan_state.output_to_deferred_idx[i] = it_def->second;
          }
        }
      }
    }
  }

  if (!scan_state.sampling_pushed_down && bind_data.limit_offset_pushed_down) {
    // Limit/offset pushdown requires that any TableFilterSet predicates are
    // evaluated by Lance. Otherwise limit/offset would apply before filtering.
    // Filter pushability is pre-checked in LanceLimitOffsetPushdown (the
    // optimizer pass that sets limit_offset_pushed_down), so reaching here
    // with a non-pushable filter set indicates an optimizer bug.
    if (input.filters &&
        (input.filters->HasFilters() ||
         input.filters->HasMultiColumnFilters()) &&
        !scan_state.filter_pushed_down) {
      throw IOException("Lance limit/offset pushdown requires filter pushdown");
    }
    scan_state.use_dataset_scanner = true;
    scan_state.max_threads = 1;
    return state;
  }

  if (scan_state.sampling_pushed_down) {
    scan_state.use_dataset_scanner = true;
    scan_state.max_threads = 1;
    return state;
  }

  // Index-aware scanner selection: if any filtered column has a scalar index,
  // use the dataset scanner so Lance can leverage the index (e.g. BTree skip).
  if (!scan_state.lance_filter_ir.empty()) {
    unordered_set<string> filtered_columns;
    if (input.filters) {
      for (auto &it : *input.filters) {
        auto scan_col_idx = it.GetIndex();
        if (scan_col_idx < input.column_ids.size()) {
          string filtered_path;
          if (scan_col_idx < input.column_indexes.size() &&
              TryBuildLanceColumnIndexPath(bind_data.names, bind_data.types,
                                           input.column_indexes[scan_col_idx],
                                           filtered_path)) {
            filtered_columns.insert(std::move(filtered_path));
          } else {
            auto col_id = input.column_ids[scan_col_idx];
            if (col_id < bind_data.names.size()) {
              filtered_columns.insert(bind_data.names[col_id]);
            }
          }
        }
      }
    }

    if (!filtered_columns.empty()) {
      size_t indexed_cols_len = 0;
      auto indexed_cols_ptr =
          lance_dataset_list_scalar_indexed_columns(dataset, &indexed_cols_len);
      if (!indexed_cols_ptr) {
        // An empty index list is also returned as null, with a clear error
        // slot.
        LanceCheckFallback(LanceTakeError(),
                           "Failed to list Lance scalar indexes");
        if (indexed_cols_len) {
          throw InternalException(
              "Lance returned null scalar indexes with a nonzero count");
        }
      }
      auto free_columns = [indexed_cols_len](char **ptr) {
        lance_free_scalar_indexed_columns(ptr, indexed_cols_len);
      };
      std::unique_ptr<char *, decltype(free_columns)> owner(indexed_cols_ptr,
                                                            free_columns);
      bool has_indexed_filter = false;
      for (size_t i = 0; i < indexed_cols_len; i++) {
        if (indexed_cols_ptr[i] &&
            filtered_columns.count(indexed_cols_ptr[i])) {
          has_indexed_filter = true;
          break;
        }
      }
      if (has_indexed_filter) {
        scan_state.use_dataset_scanner = true;
        scan_state.max_threads = 1;
        return state;
      }
    }
  }

  if (scan_state.use_dataset_scanner) {
    scan_state.max_threads = 1;
    return state;
  }

  size_t ffi_fragment_count = 0;
  auto fragments_ptr =
      lance_dataset_list_fragment_stats(dataset, &ffi_fragment_count);
  if (!fragments_ptr) {
    throw IOException("Failed to list Lance fragments" +
                      LanceFormatErrorSuffix());
  }
  auto fragment_count = NumericCast<idx_t>(ffi_fragment_count);
  auto free_fragments = [ffi_fragment_count](LanceFragmentStats *ptr) {
    lance_free_fragment_stats_list(ptr, ffi_fragment_count);
  };
  std::unique_ptr<LanceFragmentStats, decltype(free_fragments)> fragments(
      fragments_ptr, free_fragments);
  scan_state.fragment_count = fragment_count;
  auto threads = context.db->NumberOfThreads();

  // A fragment is one scan task, so fewer fragments than threads leaves threads
  // idle. Split fragments into physical row slices to give every thread work;
  // with enough fragments the scan keeps one task per fragment.
  uint64_t slice_rows = 0;
  if (fragment_count < threads) {
    uint64_t total_rows = 0;
    for (idx_t i = 0; i < fragment_count; i++) {
      if (fragments_ptr[i].physical_rows > 0) {
        total_rows += uint64_t(fragments_ptr[i].physical_rows);
      }
    }
    auto target_tasks = uint64_t(threads) * LANCE_SLICES_PER_THREAD;
    slice_rows = MaxValue<uint64_t>(
        LANCE_MIN_SLICE_ROWS, (total_rows + target_tasks - 1) / target_tasks);
  }

  scan_state.morsels.reserve(fragment_count);
  scan_state.morsel_batch_offsets.reserve(fragment_count + 1);
  scan_state.morsel_batch_offsets.push_back(0);
  idx_t batch_end = 0;
  bool known_row_counts = true;
  // Each nonempty output chunk consumes one ID, so the row count of a task
  // bounds its ID range even after filter pushdown.
  auto add_morsel = [&](uint64_t fragment_id, int64_t slice_offset,
                        int64_t task_slice_rows, int64_t reserved_rows) {
    scan_state.morsels.push_back({fragment_id, slice_offset, task_slice_rows});
    if (reserved_rows < 0 ||
        uint64_t(reserved_rows) >=
            PipelineBuildState::BATCH_INCREMENT - 2 - batch_end) {
      known_row_counts = false;
    } else if (known_row_counts) {
      batch_end += NumericCast<idx_t>(reserved_rows);
    }
    scan_state.morsel_batch_offsets.push_back(batch_end);
  };
  for (idx_t fragment_idx = 0; fragment_idx < fragment_count; fragment_idx++) {
    const auto &fragment = fragments_ptr[fragment_idx];
    if (slice_rows == 0 || fragment.physical_rows <= 0 ||
        uint64_t(fragment.physical_rows) <= slice_rows) {
      // The undeleted row count bounds the fragment's ID range.
      add_morsel(fragment.fragment_id, 0, -1, fragment.num_rows);
      continue;
    }
    auto physical_rows = uint64_t(fragment.physical_rows);
    for (uint64_t offset = 0; offset < physical_rows; offset += slice_rows) {
      auto rows = MinValue<uint64_t>(slice_rows, physical_rows - offset);
      add_morsel(fragment.fragment_id, int64_t(offset), int64_t(rows),
                 int64_t(rows));
    }
  }

  scan_state.max_threads =
      MaxValue<idx_t>(1, MinValue<idx_t>(threads, scan_state.morsels.size()));
  if (!known_row_counts) {
    // Legacy metadata cannot reserve disjoint ranges safely. Keep one producer
    // with sequential chunk IDs rather than guessing a fragment's size.
    scan_state.morsel_batch_offsets.clear();
    scan_state.max_threads = 1;
  }

  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceScanLocalInit(ExecutionContext &context, TableFunctionInitInput &input,
                   GlobalTableFunctionState *global_state) {
  auto &scan_global = global_state->Cast<LanceScanGlobalState>();
  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result =
      make_uniq<LanceScanLocalState>(std::move(chunk), context.client);
  result->column_ids = scan_global.scan_column_ids;
  result->filters = input.filters.get();
  result->global_state = &scan_global;
  result->scan_in_order =
      Settings::Get<PreserveInsertionOrderSetting>(context.client);
  if (context.pipeline && context.pipeline->GetSink()) {
    // A sink can require order independently of preserve_insertion_order,
    // including serial COPY, which does not request batch indexes.
    auto &sink = *context.pipeline->GetSink();
    result->scan_in_order |=
        sink.RequiredPartitionInfo().RequiresBatchIndex() ||
        (sink.SinkOrderDependent() && !sink.ParallelSink());
  }
  result->filter_pushed_down = scan_global.filter_pushed_down;
  if (scan_global.CanRemoveFilterColumns()) {
    result->all_columns.Initialize(context.client, scan_global.scanned_types);
  }
  result->scan_converted.Initialize(context.client,
                                    scan_global.scan_converted_types);
  if (scan_global.use_namespace_query) {
    result->namespace_result = make_uniq<LanceNamespaceResult>(
        scan_global.scan_column_names, scan_global.scan_converted_types);
  }
  if (scan_global.deferred_materialization) {
    result->deferred_converted.Initialize(context.client,
                                          scan_global.deferred_column_types);
  }
  std::lock_guard<std::mutex> guard(scan_global.metrics_mutex);
  if (scan_global.stop_new_workers) {
    return nullptr;
  }
  if (!scan_global.count_only && !scan_global.use_dataset_scanner) {
    auto morsel_pos = scan_global.next_morsel_idx.fetch_add(1);
    if (morsel_pos >= scan_global.morsels.size()) {
      scan_global.stop_new_workers = true;
      return nullptr;
    }
    result->morsel_pos = morsel_pos;
  }
  scan_global.active_workers++;
  scan_global.had_active_worker = true;
  result->metric_slot_held = true;
  return std::move(result);
}

static bool LanceScanOpenStream(ClientContext &context,
                                const LanceScanBindData &bind_data,
                                LanceScanGlobalState &global_state,
                                LanceScanLocalState &local_state) {
  if (local_state.stream) {
    lance_close_stream(local_state.stream);
    local_state.stream = nullptr;
  }

  auto *dataset = LanceScanDatasetHandle(bind_data, global_state);
  vector<const char *> columns;
  const bool nested_projection = !global_state.nested_projection.empty();
  columns.reserve(global_state.ReadColumns().size());
  for (auto &name : global_state.ReadColumns()) {
    columns.push_back(name.c_str());
  }

  const uint8_t *filter_ir = global_state.lance_filter_ir.empty()
                                 ? nullptr
                                 : reinterpret_cast<const uint8_t *>(
                                       global_state.lance_filter_ir.data());
  auto filter_ir_len = global_state.lance_filter_ir.size();
  local_state.filter_pushed_down =
      global_state.filter_pushed_down && filter_ir && filter_ir_len > 0;

  void *stream = nullptr;
  if (global_state.use_namespace_query) {
    if (!bind_data.namespace_query_config) {
      throw InternalException(
          "Lance namespace query scan is missing its namespace config");
    }

    vector<const char *> option_key_ptrs;
    vector<const char *> option_value_ptrs;
    vector<const char *> namespace_column_ptrs;
    string bearer_token;
    string api_key;
    LanceNamespaceQueryConfig config{};
    FillLanceNamespaceQueryConfig(
        context, *bind_data.namespace_query_config, 0, true, "",
        global_state.scan_column_names, option_key_ptrs, option_value_ptrs,
        namespace_column_ptrs, bearer_token, api_key, config);

    auto limit_i64 =
        global_state.pushed_limit.IsValid()
            ? NumericCast<int64_t>(global_state.pushed_limit.GetIndex())
            : int64_t(-1);
    auto offset_i64 = NumericCast<int64_t>(global_state.pushed_offset);
    stream = lance_create_namespace_scan_stream_ir(
        &config, filter_ir, filter_ir_len, limit_i64, offset_i64,
        global_state.scan_includes_virtual_rowid ? 1 : 0);
    if (!stream && filter_ir) {
      if (global_state.limit_offset_pushed_down) {
        throw IOException("Lance namespace query_table filter pushdown failed" +
                          LanceFormatErrorSuffix());
      }
      // Without a pushed LIMIT, retrying without the remote filter preserves
      // correctness because DuckDB still evaluates the predicate locally.
      LanceCheckFallback(LanceTakeError(),
                         "Lance namespace query_table filter pushdown failed");
      global_state.filter_pushdown_fallbacks.fetch_add(1);
      local_state.filter_pushed_down = false;
      stream = lance_create_namespace_scan_stream_ir(
          &config, nullptr, 0, limit_i64, offset_i64,
          global_state.scan_includes_virtual_rowid ? 1 : 0);
    }
  } else if (global_state.sampling_pushed_down) {
    local_state.filter_pushed_down = false;
    stream = lance_create_dataset_sample_stream_ir(
        dataset, columns.data(), columns.size(), global_state.sample_percentage,
        global_state.sample_seed, global_state.sample_repeatable ? 1 : 0);
  } else if (global_state.use_dataset_take) {
    auto row_ids_ptr = global_state.take_row_ids.empty()
                           ? nullptr
                           : global_state.take_row_ids.data();
    stream = lance_create_dataset_take_stream(dataset, row_ids_ptr,
                                              global_state.take_row_ids.size(),
                                              columns.data(), columns.size());
  } else if (global_state.use_dataset_scanner) {
    auto limit_i64 =
        global_state.pushed_limit.IsValid()
            ? NumericCast<int64_t>(global_state.pushed_limit.GetIndex())
            : int64_t(-1);
    auto offset_i64 = NumericCast<int64_t>(global_state.pushed_offset);
    stream = lance_create_dataset_stream_ir(
        dataset, columns.data(), columns.size(), nested_projection, filter_ir,
        filter_ir_len, limit_i64, offset_i64,
        local_state.scan_in_order ? 1 : 0);
    if (!stream && filter_ir) {
      if (global_state.limit_offset_pushed_down &&
          local_state.filter_pushed_down) {
        throw IOException("Lance dataset scan filter pushdown failed" +
                          LanceFormatErrorSuffix());
      }
      // Best-effort: if filter pushdown failed, retry without it and rely on
      // DuckDB-side filter execution for correctness.
      LanceCheckFallback(LanceTakeError(),
                         "Lance dataset scan filter pushdown failed");
      global_state.filter_pushdown_fallbacks.fetch_add(1);
      local_state.filter_pushed_down = false;
      stream = lance_create_dataset_stream_ir(
          dataset, columns.data(), columns.size(), nested_projection, nullptr,
          0, limit_i64, offset_i64, local_state.scan_in_order ? 1 : 0);
    }
  } else {
    if (local_state.morsel_pos >= global_state.morsels.size()) {
      return false;
    }
    const auto &morsel = global_state.morsels[local_state.morsel_pos];

    stream = lance_create_fragment_stream_ir(
        dataset, morsel.fragment_id, morsel.slice_offset, morsel.slice_rows,
        columns.data(), columns.size(), nested_projection, filter_ir,
        filter_ir_len, local_state.scan_in_order ? 1 : 0);
    if (!stream && filter_ir) {
      // Best-effort: if filter pushdown failed, retry without it and rely on
      // DuckDB-side filter execution for correctness.
      LanceCheckFallback(LanceTakeError(),
                         "Lance fragment scan filter pushdown failed");
      global_state.filter_pushdown_fallbacks.fetch_add(1);
      local_state.filter_pushed_down = false;
      stream = lance_create_fragment_stream_ir(
          dataset, morsel.fragment_id, morsel.slice_offset, morsel.slice_rows,
          columns.data(), columns.size(), nested_projection, nullptr, 0,
          local_state.scan_in_order ? 1 : 0);
    }
  }
  if (!stream) {
    auto message = global_state.use_namespace_query
                       ? "Failed to create Lance namespace query_table stream"
                       : "Failed to create Lance scan stream";
    throw IOException(message + LanceFormatErrorSuffix());
  }
  global_state.streams_opened.fetch_add(1);
  local_state.stream = stream;
  return true;
}

static bool LanceScanLoadNextBatch(LanceScanLocalState &local_state) {
  if (!local_state.stream) {
    return false;
  }
  void *batch = nullptr;
  auto rc = lance_stream_next(local_state.stream, &batch);
  if (rc == 1) {
    lance_close_stream(local_state.stream);
    local_state.stream = nullptr;
    return false;
  }
  if (rc != 0) {
    throw IOException("Failed to read next Lance RecordBatch" +
                      LanceFormatErrorSuffix());
  }

  LanceArrowBatch exported(batch);
  auto &new_chunk = exported.array;
  auto &tmp_schema = exported.schema.arrow_schema;

  if (local_state.namespace_result) {
    local_state.namespace_result->SetBatch(local_state, exported);
  } else if (local_state.global_state && tmp_schema.n_children > 0 &&
             new_chunk->arrow_array.n_children == tmp_schema.n_children &&
             !local_state.global_state->scan_column_names.empty()) {
    unordered_map<string, idx_t> idx_by_name;
    idx_t child_count = NumericCast<idx_t>(tmp_schema.n_children);
    idx_by_name.reserve(child_count);
    for (idx_t i = 0; i < child_count; i++) {
      auto *child_schema = tmp_schema.children[i];
      if (!child_schema || !child_schema->name) {
        continue;
      }
      idx_by_name.emplace(child_schema->name, i);
    }

    auto expected_count =
        NumericCast<idx_t>(local_state.global_state->scan_column_names.size());
    const bool import_projection =
        !local_state.global_state->nested_projection.empty() &&
        local_state.projected_arrow_columns.empty();
    if (import_projection) {
      LanceCoerceArrowSchemaForDuckDB(&tmp_schema);
    }
    vector<ArrowArray *> old_children;
    old_children.reserve(child_count);
    for (idx_t i = 0; i < child_count; i++) {
      old_children.push_back(new_chunk->arrow_array.children[i]);
    }

    for (idx_t i = 0; i < expected_count; i++) {
      auto &expected = local_state.global_state->scan_column_names[i];
      auto it = idx_by_name.find(expected);
      if (it == idx_by_name.end()) {
        throw IOException("Missing expected column in Arrow batch: " +
                          expected);
      }
      if (import_projection) {
        auto arrow_type = ArrowType::GetArrowLogicalType(
            local_state.context, *tmp_schema.children[it->second]);
        arrow_type->ThrowIfInvalid();
        if (arrow_type->GetDuckType(true) !=
            local_state.global_state->scan_converted_types[i]) {
          throw IOException("Unexpected projected Lance type for column %s",
                            expected);
        }
        local_state.projected_arrow_columns.emplace(local_state.column_ids[i],
                                                    std::move(arrow_type));
      }
      new_chunk->arrow_array.children[i] = old_children[it->second];
    }
  }

  if (local_state.global_state) {
    local_state.global_state->record_batches.fetch_add(1);
    auto rows = NumericCast<idx_t>(new_chunk->arrow_array.length);
    local_state.global_state->record_batch_rows.fetch_add(rows);
  }

  local_state.chunk = std::move(new_chunk);
  local_state.Reset();
  return true;
}

static void LanceFillDeferredColumns(ClientContext &context,
                                     const LanceScanBindData &bind_data,
                                     LanceScanGlobalState &global_state,
                                     LanceScanLocalState &local_state,
                                     DataChunk &target, idx_t pre_filter_size) {
  auto surviving_count = target.size();
  if (surviving_count == 0) {
    return;
  }

  auto rowid_idx = global_state.rowid_scan_converted_idx;
  auto &rowid_vec = local_state.scan_converted.data[rowid_idx];
  auto *rowid_data = FlatVector::GetData<uint64_t>(rowid_vec);

  vector<uint64_t> row_ids(surviving_count);
  bool filter_sliced =
      !local_state.filter_pushed_down && surviving_count < pre_filter_size;
  for (idx_t i = 0; i < surviving_count; i++) {
    row_ids[i] = filter_sliced ? rowid_data[local_state.filter_sel.get_index(i)]
                               : rowid_data[i];
  }

  vector<const char *> col_ptrs;
  col_ptrs.reserve(global_state.DeferredReadColumns().size());
  for (auto &name : global_state.DeferredReadColumns()) {
    col_ptrs.push_back(name.c_str());
  }
  auto *dataset = LanceScanDatasetHandle(bind_data, global_state);
  auto take_stream = lance_create_dataset_take_stream_unfiltered(
      dataset, row_ids.data(), row_ids.size(), col_ptrs.data(),
      col_ptrs.size());
  if (!take_stream) {
    throw IOException("Failed to create deferred take stream" +
                      LanceFormatErrorSuffix());
  }

  std::unique_ptr<void, decltype(&lance_close_stream)> stream_owner(
      take_stream, lance_close_stream);

  void *batch = nullptr;
  auto rc = lance_stream_next(take_stream, &batch);
  if (rc != 0 || !batch) {
    throw IOException(rc == 1 ? "Deferred take returned no data for " +
                                    to_string(surviving_count) + " row IDs"
                              : "Failed to read deferred take batch" +
                                    LanceFormatErrorSuffix());
  }

  LanceArrowBatch exported(batch, "Failed to export deferred take batch");
  auto &take_arrow = exported.array;
  auto &take_schema = exported.schema.arrow_schema;

  // Verify take stream is exhausted (take_rows should return exactly one
  // batch).
  void *extra_batch = nullptr;
  auto extra_rc = lance_stream_next(take_stream, &extra_batch);
  std::unique_ptr<void, decltype(&lance_free_batch)> extra_owner(
      extra_batch, lance_free_batch);
  if (extra_rc != 0 && extra_rc != 1) {
    throw IOException("Failed to finish deferred take stream" +
                      LanceFormatErrorSuffix());
  }
  if (extra_rc != 1 || extra_batch) {
    throw InternalException(
        "Deferred take returned multiple batches (expected one)");
  }
  stream_owner.reset();

  LanceCoerceArrowSchemaForDuckDB(&take_schema);

  ArrowTableSchema take_table;
  ArrowTableFunction::PopulateArrowTableSchema(context, take_table,
                                               take_schema);
  if (NumericCast<idx_t>(take_arrow->arrow_array.length) != surviving_count ||
      take_table.GetTypes() != global_state.deferred_column_types ||
      LanceArrowPhysicalFieldNames(take_schema) !=
          global_state.deferred_column_names) {
    throw IOException("Unexpected row count or schema in deferred Lance take");
  }

  // Temporarily swap local_state fields for ArrowToDuckDB.
  // Use a scope guard to guarantee restoration even if ArrowToDuckDB throws.
  auto saved_chunk = local_state.chunk;
  auto saved_offset = local_state.chunk_offset;
  auto saved_column_ids = local_state.column_ids;

  auto restore_state = [&]() {
    local_state.chunk = saved_chunk;
    local_state.chunk_offset = saved_offset;
    local_state.column_ids = saved_column_ids;
  };

  local_state.chunk = std::move(take_arrow);
  local_state.chunk_offset = 0;
  local_state.column_ids.clear();
  for (idx_t i = 0; i < global_state.deferred_column_names.size(); i++) {
    local_state.column_ids.push_back(NumericCast<column_t>(i));
  }

  try {
    local_state.deferred_converted.Reset();
    local_state.deferred_converted.SetChildCardinality(surviving_count);
    ArrowTableFunction::ArrowToDuckDB(local_state, take_table.GetColumns(),
                                      local_state.deferred_converted);
  } catch (...) {
    restore_state();
    throw;
  }

  // Keep take Arrow batch alive: deferred_converted vectors (BLOB, LIST, etc.)
  // hold pointers into the Arrow buffers.
  local_state.deferred_arrow_owner = local_state.chunk;
  restore_state();

  for (idx_t i = 0; i < target.ColumnCount(); i++) {
    auto deferred_idx = global_state.output_to_deferred_idx[i];
    if (deferred_idx == DConstants::INVALID_INDEX) {
      continue;
    }
    if (deferred_idx >= local_state.deferred_converted.ColumnCount()) {
      throw InternalException("Deferred column index out of range");
    }
    auto &source = local_state.deferred_converted.data[deferred_idx];
    if (source.GetType() != target.data[i].GetType()) {
      // The filtered placeholder can be a dictionary over a constant NULL.
      Vector widened(target.data[i].GetType(), surviving_count);
      VectorOperations::DefaultCast(source, widened, surviving_count);
      target.data[i].Reference(widened);
    } else {
      target.data[i].Reference(source);
    }
  }
}

static void LanceScanSetBatchIndex(const LanceScanGlobalState &global_state,
                                   LanceScanLocalState &local_state) {
  auto batch_index = local_state.next_batch_index++;
  if (!global_state.morsel_batch_offsets.empty()) {
    auto start = global_state.morsel_batch_offsets[local_state.morsel_pos];
    auto end = global_state.morsel_batch_offsets[local_state.morsel_pos + 1];
    if (batch_index >= end - start) {
      throw IOException(
          "Lance fragment emitted more batches than its row count");
    }
    batch_index += start;
  }
  if (batch_index >= PipelineBuildState::BATCH_INCREMENT - 2) {
    throw IOException("Lance scan exceeded DuckDB's batch index range");
  }
  local_state.batch_index = batch_index;
}

static void LanceScanFunc(ClientContext &context, TableFunctionInput &data,
                          DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceScanBindData>();
  auto &global_state = data.global_state->Cast<LanceScanGlobalState>();
  auto &local_state = data.local_state->Cast<LanceScanLocalState>();
  auto &arrow_columns =
      global_state.native_dataset
          ? (global_state.scan_includes_virtual_rowid
                 ? global_state.native_scan_arrow_table.GetColumns()
                 : global_state.native_arrow_table.GetColumns())
          : (global_state.scan_includes_virtual_rowid
                 ? bind_data.scan_arrow_table.GetColumns()
                 : bind_data.arrow_table.GetColumns());

  if (global_state.count_only) {
    auto start = global_state.count_only_offset.fetch_add(STANDARD_VECTOR_SIZE);
    if (start >= global_state.count_only_total_rows) {
      return;
    }
    auto output_size = MinValue<idx_t>(
        STANDARD_VECTOR_SIZE, global_state.count_only_total_rows - start);
    for (auto &column : output.data) {
      column.Reference(Value::BOOLEAN(true), count_t(output_size));
    }
    output.CheckCardinality(output_size);
    output.Verify();
    LanceScanSetBatchIndex(global_state, local_state);
    return;
  }

  while (true) {
    if (!local_state.stream) {
      if (!LanceScanOpenStream(context, bind_data, global_state, local_state)) {
        return;
      }
    }

    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceScanLoadNextBatch(local_state)) {
        if (global_state.use_dataset_scanner) {
          return;
        }
        // Stream finished, try next fragment.
        local_state.morsel_pos = global_state.next_morsel_idx.fetch_add(1);
        if (!global_state.morsel_batch_offsets.empty()) {
          local_state.next_batch_index = 0;
        }
        continue;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);
    local_state.rows_scanned += output_size;

    local_state.scan_converted.Reset();
    local_state.scan_converted.SetChildCardinality(output_size);
    if (local_state.namespace_result) {
      local_state.namespace_result->Scan(local_state,
                                         local_state.scan_converted);
    } else {
      ArrowTableFunction::ArrowToDuckDB(
          local_state,
          local_state.projected_arrow_columns.empty()
              ? arrow_columns
              : local_state.projected_arrow_columns,
          local_state.scan_converted);
    }

    auto fill_output_from_converted = [&](DataChunk &target) {
      if (target.ColumnCount() !=
          global_state.output_to_scan_converted_idx.size()) {
        throw InternalException(
            "Lance scan output column count does not match mapping");
      }
      for (idx_t i = 0; i < target.ColumnCount(); i++) {
        if (global_state.output_is_empty[i]) {
          target.data[i].Reference(Value::BOOLEAN(true), count_t(output_size));
          continue;
        }
        if (global_state.output_is_forced_null[i]) {
          target.data[i].Reference(Value(target.data[i].GetType()),
                                   count_t(output_size));
          continue;
        }
        auto scan_idx = global_state.output_to_scan_converted_idx[i];
        if (scan_idx == DConstants::INVALID_INDEX) {
          if (global_state.deferred_materialization &&
              i < global_state.output_to_deferred_idx.size() &&
              global_state.output_to_deferred_idx[i] !=
                  DConstants::INVALID_INDEX) {
            // Deferred column: init to constant NULL so Slice in
            // ApplyDuckDBFilters operates on a valid vector.
            target.data[i].Reference(Value(target.data[i].GetType()),
                                     count_t(output_size));
            continue;
          }
          throw InternalException(
              "Lance scan output references invalid column");
        }
        if (scan_idx >= local_state.scan_converted.ColumnCount()) {
          throw InternalException(
              "Lance scan output references invalid column");
        }
        if (global_state.output_is_duckdb_rowid[i]) {
          CastRowIdToDuckDBRowType(local_state.scan_converted.data[scan_idx],
                                   target.data[i], output_size);
          continue;
        }
        auto &source = local_state.scan_converted.data[scan_idx];
        if (!global_state.nested_projection.empty() &&
            source.GetType() != target.data[i].GetType()) {
          // DuckDB's STRUCT cast preserves parent validity and gives unread
          // fields constant NULL vectors without decoding their payload.
          VectorOperations::DefaultCast(source, target.data[i], output_size);
        } else {
          target.data[i].Reference(source);
        }
      }
      target.CheckCardinality(output_size);
    };

    if (global_state.CanRemoveFilterColumns()) {
      local_state.all_columns.Reset();
      fill_output_from_converted(local_state.all_columns);
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters,
                           local_state.all_columns, local_state.filter_sel);
      }
      if (global_state.deferred_materialization &&
          local_state.all_columns.size() > 0) {
        LanceFillDeferredColumns(context, bind_data, global_state, local_state,
                                 local_state.all_columns, output_size);
      }
      output.ReferenceColumns(local_state.all_columns,
                              global_state.projection_ids);
    } else {
      fill_output_from_converted(output);
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters, output,
                           local_state.filter_sel);
      }
      if (global_state.deferred_materialization && output.size() > 0) {
        LanceFillDeferredColumns(context, bind_data, global_state, local_state,
                                 output, output_size);
      }
    }

    if (output.size() == 0) {
      // Filtering can leave dictionary vectors; restore the output cache
      // before materializing the next batch.
      output.Reset();
      continue;
    }
    output.Verify();
    LanceScanSetBatchIndex(global_state, local_state);
    return;
  }
}

static InsertionOrderPreservingMap<string>
LanceScanToString(TableFunctionToStringInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceScanBindData>();

  result["Lance Path"] = bind_data.file_path;
  result["Lance Explain Verbose"] =
      bind_data.explain_verbose ? "true" : "false";
  result["Lance Pushed Filter Parts"] =
      to_string(bind_data.lance_pushed_filter_ir_parts.size());
  result["Lance Scan Backend"] =
      bind_data.UsesNamespaceQuery() ? "namespace_query_table" : "dataset";
  result["Lance Dataset Cache Hit"] =
      bind_data.dataset_cache_hit ? "true" : "false";
  result["Lance Sampling Pushdown"] =
      bind_data.sampling_pushed_down ? "true" : "false";
  if (bind_data.sampling_pushed_down) {
    result["Lance Sample Percentage"] = to_string(bind_data.sample_percentage);
    result["Lance Sample Seed"] = to_string(bind_data.sample_seed);
    result["Lance Sample Repeatable"] =
        bind_data.sample_repeatable ? "true" : "false";
  }
  result["Lance Limit Offset Pushdown"] =
      bind_data.limit_offset_pushed_down ? "true" : "false";
  result["Lance Limit"] = bind_data.pushed_limit.IsValid()
                              ? to_string(bind_data.pushed_limit.GetIndex())
                              : "none";
  result["Lance Offset"] = to_string(bind_data.pushed_offset);

  string filter_ir_msg;
  if (!bind_data.lance_pushed_filter_ir_parts.empty()) {
    TryEncodeLanceFilterIRMessage(bind_data.lance_pushed_filter_ir_parts,
                                  filter_ir_msg);
  }

  result["Lance Filter IR Bytes (Bind)"] = to_string(filter_ir_msg.size());

  string plan;
  string error;
  if (!bind_data.UsesNamespaceQuery()) {
    if (TryLanceExplainDatasetScan(
            bind_data.dataset, nullptr, false,
            filter_ir_msg.empty() ? nullptr : &filter_ir_msg,
            bind_data.pushed_limit, bind_data.pushed_offset,
            bind_data.explain_verbose, plan, error)) {
      result["Lance Plan (Bind)"] = plan;
    } else if (!error.empty()) {
      result["Lance Plan Error (Bind)"] = error;
    }
  }

  return result;
}

static OperatorPartitionData
LanceScanGetPartitionData(ClientContext &,
                          TableFunctionGetPartitionInput &input) {
  if (input.partition_info.RequiresPartitionColumns()) {
    throw InternalException("Lance scan does not support partition columns");
  }
  auto &local_state = input.local_state->Cast<LanceScanLocalState>();
  return OperatorPartitionData(local_state.batch_index);
}

static void LanceScanGetMetrics(TableFunctionGetMetricsInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceScanBindData>();
  auto &global_state = input.global_state->Cast<LanceScanGlobalState>();

  // Shared counters are complete only after the last active worker finishes.
  // Other workers leave extra_info empty because profiler flushes can arrive
  // out of order and overwrite a previously published snapshot.
  if (!input.local_state) {
    input.operator_metrics.rows_scanned = 0;
    std::lock_guard<std::mutex> guard(global_state.metrics_mutex);
    if (global_state.had_active_worker) {
      input.operator_metrics.SetExtraInfo({});
      return;
    }
  } else {
    auto &local_state = input.local_state->Cast<LanceScanLocalState>();
    input.operator_metrics.rows_scanned = local_state.rows_scanned;
    bool is_last_active_worker = false;
    {
      std::lock_guard<std::mutex> guard(global_state.metrics_mutex);
      global_state.stop_new_workers = true;
      if (local_state.metric_slot_held) {
        local_state.metric_slot_held = false;
        global_state.active_workers--;
        is_last_active_worker = global_state.active_workers == 0;
      }
    }
    if (!is_last_active_worker) {
      input.operator_metrics.SetExtraInfo({});
      return;
    }
  }

  result["Lance Path"] = bind_data.file_path;
  result["Lance Explain Verbose"] =
      bind_data.explain_verbose ? "true" : "false";
  result["Lance Dataset Cache Hit"] =
      (global_state.native_dataset ? global_state.native_dataset_cache_hit
                                   : bind_data.dataset_cache_hit)
          ? "true"
          : "false";
  result["Lance Scan Backend"] =
      global_state.use_namespace_query ? "namespace_query_table" : "dataset";
  result["Lance Scan Mode"] = global_state.use_namespace_query
                                  ? "namespace_query_table"
                              : global_state.use_dataset_scanner ? "dataset"
                                                                 : "fragment";
  result["Lance Deferred Materialization"] =
      global_state.deferred_materialization ? "true" : "false";
  if (global_state.deferred_materialization) {
    result["Lance Deferred Columns"] =
        StringUtil::Join(global_state.DeferredReadColumns(), ", ");
  }
  result["Lance Sampling Pushdown"] =
      global_state.sampling_pushed_down ? "true" : "false";
  if (global_state.sampling_pushed_down) {
    result["Lance Sample Percentage"] =
        to_string(global_state.sample_percentage);
    result["Lance Sample Seed"] = to_string(global_state.sample_seed);
    result["Lance Sample Repeatable"] =
        global_state.sample_repeatable ? "true" : "false";
  }
  result["Lance Limit Offset Pushdown"] =
      global_state.limit_offset_pushed_down ? "true" : "false";
  result["Lance Limit"] = global_state.pushed_limit.IsValid()
                              ? to_string(global_state.pushed_limit.GetIndex())
                              : "none";
  result["Lance Offset"] = to_string(global_state.pushed_offset);
  result["Lance Fragments"] = to_string(global_state.fragment_count);
  result["Lance Scan Tasks"] = to_string(global_state.morsels.size());
  result["Lance Max Threads"] = to_string(global_state.max_threads);
  result["Lance Streams Opened"] =
      to_string(global_state.streams_opened.load());
  result["Lance Filter Pushdown Fallbacks"] =
      to_string(global_state.filter_pushdown_fallbacks.load());
  result["Lance Record Batches"] =
      to_string(global_state.record_batches.load());
  result["Lance Record Batch Rows"] =
      to_string(global_state.record_batch_rows.load());
  result["Lance Rows Out"] = to_string(global_state.lines_read.load());

  if (global_state.count_only) {
    result["Lance Count Only"] = "true";
    result["Lance Count Total Rows"] =
        to_string(global_state.count_only_total_rows);
    input.operator_metrics.SetExtraInfo(std::move(result));
    return;
  }

  result["Lance Filter IR Bytes"] =
      to_string(global_state.lance_filter_ir.size());
  if (!global_state.scan_column_names.empty()) {
    result["Lance Projection"] =
        StringUtil::Join(global_state.ReadColumns(), "\n");
  }

  if (global_state.use_namespace_query) {
    // A namespace query has no local dataset handle, so there is no plan to
    // explain, but the pushdown metrics above are still meaningful.
    input.operator_metrics.SetExtraInfo(std::move(result));
    return;
  }

  if (!global_state.explain_computed.load()) {
    std::lock_guard<std::mutex> guard(global_state.explain_mutex);
    if (!global_state.explain_computed.load()) {
      string plan;
      string error;
      auto ok = TryLanceExplainDatasetScan(
          LanceScanDatasetHandle(bind_data, global_state),
          &global_state.ReadColumns(), !global_state.nested_projection.empty(),
          global_state.lance_filter_ir.empty() ? nullptr
                                               : &global_state.lance_filter_ir,
          global_state.pushed_limit, global_state.pushed_offset,
          bind_data.explain_verbose, plan, error);
      if (ok) {
        global_state.explain_plan = std::move(plan);
      } else {
        global_state.explain_error = std::move(error);
      }
      global_state.explain_computed.store(true);
    }
  }

  if (!global_state.explain_plan.empty()) {
    result["Lance Plan"] = global_state.explain_plan;
  } else if (!global_state.explain_error.empty()) {
    result["Lance Plan Error"] = global_state.explain_error;
  }

  input.operator_metrics.SetExtraInfo(std::move(result));
}

static bool TryParseConstantLimitOffset(const LogicalLimit &limit_op,
                                        optional_idx &out_limit,
                                        idx_t &out_offset) {
  auto limit_type = limit_op.limit_val.Type();
  switch (limit_type) {
  case LimitNodeType::UNSET:
    out_limit.SetInvalid();
    break;
  case LimitNodeType::CONSTANT_VALUE:
    out_limit = optional_idx(limit_op.limit_val.GetConstantValue());
    break;
  default:
    return false;
  }

  auto offset_type = limit_op.offset_val.Type();
  switch (offset_type) {
  case LimitNodeType::UNSET:
    out_offset = 0;
    break;
  case LimitNodeType::CONSTANT_VALUE:
    out_offset = limit_op.offset_val.GetConstantValue();
    break;
  default:
    return false;
  }
  return true;
}

static bool IsLanceScanTableFunction(const BoundTableFunction &fn) {
  return fn.GetName() == "__lance_scan" ||
         fn.GetName() == "__lance_table_scan" ||
         fn.GetName() == "__lance_namespace_scan";
}

static bool IsLanceRowIdColumn(const LogicalGet &get,
                               const LanceScanBindData &scan_bind,
                               const BoundColumnRefExpression &colref) {
  if (colref.Binding().table_index != get.table_index) {
    return false;
  }
  auto &col_ids = get.GetColumnIds();
  if (colref.Binding().column_index >= col_ids.size()) {
    return false;
  }

  auto col_id = col_ids[colref.Binding().column_index].GetPrimaryIndex();
  (void)scan_bind;
  return col_id == COLUMN_IDENTIFIER_ROW_ID ||
         IsLanceVirtualRowIdColumnId(col_id);
}

static bool IsLanceRowIdColumn(const LogicalGet &get,
                               const LanceScanBindData &scan_bind,
                               const BoundReferenceExpression &ref) {
  auto &col_ids = get.GetColumnIds();
  auto idx = NumericCast<idx_t>(ref.Index());
  if (idx >= col_ids.size()) {
    return false;
  }

  auto col_id = col_ids[idx].GetPrimaryIndex();
  (void)scan_bind;
  return col_id == COLUMN_IDENTIFIER_ROW_ID ||
         IsLanceVirtualRowIdColumnId(col_id);
}

static bool TryExtractTakeRowIdsFromExpression(
    const LogicalGet &get, const LanceScanBindData &scan_bind,
    const Expression &expr, vector<uint64_t> &out_row_ids) {
  auto is_row_id = [&](const Expression &candidate) {
    switch (candidate.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
      return IsLanceRowIdColumn(get, scan_bind,
                                candidate.Cast<BoundColumnRefExpression>());
    case ExpressionClass::BOUND_REF:
      return IsLanceRowIdColumn(get, scan_bind,
                                candidate.Cast<BoundReferenceExpression>());
    default:
      return false;
    }
  };

  auto parse_row_id = [&](const Value &v, uint64_t &out) {
    if (!TryParseRowIdValue(v, out)) {
      throw InvalidInputException("Lance point lookup requires non-negative "
                                  "integer rowid/_rowid values");
    }
    return true;
  };

  if (expr.GetExpressionType() == ExpressionType::COMPARE_IN &&
      expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
    auto &op = expr.Cast<BoundOperatorExpression>();
    if (op.GetChildren().size() <= 1 || !op.GetChildren()[0] ||
        !is_row_id(*op.GetChildren()[0])) {
      return false;
    }

    out_row_ids.clear();
    out_row_ids.reserve(op.GetChildren().size() - 1);
    for (idx_t i = 1; i < op.GetChildren().size(); i++) {
      auto &child = op.GetChildren()[i];
      Value value;
      if (!child || !TryGetRowIdConstant(*child, value)) {
        return false;
      }
      uint64_t row_id = 0;
      parse_row_id(value, row_id);
      out_row_ids.push_back(row_id);
    }
    return true;
  }

  auto try_extract_equal = [&](const Expression &candidate, uint64_t &out) {
    if (candidate.GetExpressionType() != ExpressionType::COMPARE_EQUAL ||
        !BoundComparisonExpression::IsComparison(candidate)) {
      return false;
    }
    auto &cmp = candidate.Cast<BoundFunctionExpression>();
    if (!cmp.GetChildren()[0] || !cmp.GetChildren()[1]) {
      return false;
    }

    Value value;
    if (is_row_id(*cmp.GetChildren()[0]) &&
        TryGetRowIdConstant(*cmp.GetChildren()[1], value)) {
      parse_row_id(value, out);
      return true;
    }
    if (is_row_id(*cmp.GetChildren()[1]) &&
        TryGetRowIdConstant(*cmp.GetChildren()[0], value)) {
      parse_row_id(value, out);
      return true;
    }
    return false;
  };

  if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_OR &&
      expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
    out_row_ids.clear();
    vector<const Expression *> stack;
    stack.push_back(&expr);
    while (!stack.empty()) {
      auto *current = stack.back();
      stack.pop_back();
      if (!current) {
        continue;
      }
      if (current->GetExpressionType() == ExpressionType::CONJUNCTION_OR &&
          current->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        auto &conj = current->Cast<BoundConjunctionExpression>();
        // Preserve left-to-right evaluation order.
        for (auto it = conj.GetChildren().rbegin();
             it != conj.GetChildren().rend(); ++it) {
          stack.push_back(it->get());
        }
        continue;
      }
      uint64_t row_id = 0;
      if (!try_extract_equal(*current, row_id)) {
        return false;
      }
      out_row_ids.push_back(row_id);
    }
    return !out_row_ids.empty();
  }

  return false;
}

static unique_ptr<LogicalOperator>
LanceRowIdInRewrite(unique_ptr<LogicalOperator> op) {
  for (auto &child : op->children) {
    child = LanceRowIdInRewrite(std::move(child));
  }

  if (op->type == LogicalOperatorType::LOGICAL_GET) {
    auto &get = op->Cast<LogicalGet>();
    if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
      return op;
    }
    auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();
    if (!CanPushDownRowIdLookup(get, scan_bind)) {
      return op;
    }

    const auto &col_ids = get.GetColumnIds();
    ProjectionIndex filter_index;
    column_t filter_col_id = COLUMN_IDENTIFIER_ROW_ID;
    optional_ptr<const TableFilter> rowid_filter;
    for (idx_t i = 0; i < col_ids.size(); i++) {
      auto id = col_ids[i].GetPrimaryIndex();
      if (id == LANCE_COLUMN_IDENTIFIER_ROW_ID ||
          id == COLUMN_IDENTIFIER_ROW_ID) {
        auto candidate =
            get.table_filters.TryGetFilterByColumnIndex(ProjectionIndex(i));
        if (candidate) {
          filter_index = ProjectionIndex(i);
          filter_col_id = id;
          rowid_filter = candidate;
          break;
        }
      }
    }
    if (!rowid_filter) {
      return op;
    }

    auto col_type = filter_col_id == COLUMN_IDENTIFIER_ROW_ID
                        ? LogicalType::ROW_TYPE
                        : LogicalType::UBIGINT;
    auto colref = make_uniq<BoundColumnRefExpression>(
        col_type, ColumnBinding(get.table_index, filter_index));
    vector<uint64_t> row_ids;
    bool can_take = scan_bind.take_row_ids.empty();
    if (can_take) {
      auto filter_expr = rowid_filter->ToExpression(*colref);
      can_take = TryExtractTakeRowIdsFromExpression(*filter_expr, row_ids) &&
                 !row_ids.empty();
    }
    if (can_take) {
      scan_bind.take_row_ids = std::move(row_ids);
      get.table_filters.RemoveFilterByColumnIndex(filter_index);
      return op;
    }
    auto filter_expr = rowid_filter->ToExpression(*colref);
    get.table_filters.RemoveFilterByColumnIndex(filter_index);

    // DuckDB may have pruned the rowid column from the scan projection after
    // moving the predicate into table filters (only the referenced data
    // columns remain in `projection_ids`). The recreated LogicalFilter above
    // references the rowid binding, so the scan must keep producing it. An
    // empty `projection_ids` already projects all `column_ids`.
    if (!get.projection_ids.empty()) {
      bool rowid_projected = false;
      for (auto proj_id : get.projection_ids) {
        if (proj_id == filter_index) {
          rowid_projected = true;
          break;
        }
      }
      if (!rowid_projected) {
        get.projection_ids.push_back(filter_index);
      }
    }

    auto estimated = op->estimated_cardinality;
    auto filter = make_uniq<LogicalFilter>();
    filter->expressions.push_back(std::move(filter_expr));
    filter->children.push_back(std::move(op));
    filter->estimated_cardinality = estimated;
    return std::move(filter);
  }

  if (op->type != LogicalOperatorType::LOGICAL_FILTER ||
      op->children.size() != 1 || !op->children[0]) {
    return op;
  }

  auto &filter_op = op->Cast<LogicalFilter>();
  auto *node = op->children[0].get();
  while (node && node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    if (node->children.empty() || !node->children[0]) {
      return op;
    }
    node = node->children[0].get();
  }
  if (!node || node->type != LogicalOperatorType::LOGICAL_GET) {
    return op;
  }

  auto &get = node->Cast<LogicalGet>();
  if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
    return op;
  }
  auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();
  if (!CanPushDownRowIdLookup(get, scan_bind)) {
    return op;
  }

  vector<uint64_t> row_ids;
  idx_t idx = 0;
  bool found = false;
  for (idx_t i = 0; i < filter_op.expressions.size(); i++) {
    if (TryExtractTakeRowIdsFromExpression(
            get, scan_bind, *filter_op.expressions[i], row_ids)) {
      found = true;
      idx = i;
      break;
    }
  }
  if (!found) {
    return op;
  }

  scan_bind.take_row_ids = row_ids;
  filter_op.expressions.erase(filter_op.expressions.begin() +
                              NumericCast<std::ptrdiff_t>(idx));
  if (filter_op.expressions.empty()) {
    auto child = std::move(op->children[0]);
    child->estimated_cardinality = op->estimated_cardinality;
    return child;
  }
  return op;
}

static bool TryBuildLanceFilterIRThroughProjections(
    const LogicalFilter &filter, const LogicalGet &get,
    const vector<string> &names, const vector<LogicalType> &types,
    const vector<string> &json_columns, const Expression &expression,
    string &out_ir) {
  auto rewritten = expression.Copy();
  auto *node = filter.children[0].get();

  while (node && node != &get) {
    if (node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      auto &projection = node->Cast<LogicalProjection>();
      bool valid = true;
      ExpressionIterator::VisitExpressionMutable<BoundColumnRefExpression>(
          rewritten, [&](BoundColumnRefExpression &column_ref,
                         unique_ptr<Expression> &current) {
            if (column_ref.Depth() != 0 ||
                column_ref.Binding().table_index != projection.table_index ||
                column_ref.Binding().column_index >=
                    projection.expressions.size()) {
              valid = false;
              return;
            }

            auto replacement =
                projection.expressions[column_ref.Binding().column_index]
                    ->Copy();
            if (!column_ref.GetAlias().empty()) {
              replacement->SetAlias(column_ref.GetAlias());
            }
            current = std::move(replacement);
          });
      if (!valid) {
        return false;
      }
    } else if (node->type != LogicalOperatorType::LOGICAL_FILTER) {
      return false;
    }

    if (node->children.size() != 1 || !node->children[0]) {
      return false;
    }
    node = node->children[0].get();
  }

  return node == &get && TryBuildLanceExprFilterIR(
                             get, names, types, json_columns,
                             {LanceFilterLayout::Scan}, *rewritten, out_ir);
}

static unique_ptr<LogicalOperator>
LanceLimitOffsetPushdown(unique_ptr<LogicalOperator> op) {
  for (auto &child : op->children) {
    child = LanceLimitOffsetPushdown(std::move(child));
  }

  if (op->type == LogicalOperatorType::LOGICAL_TOP_N) {
    LancePushdownVersionHistoryTopN(op->Cast<LogicalTopN>());
    return op;
  }

  if (op->type == LogicalOperatorType::LOGICAL_GET) {
    auto &get = op->Cast<LogicalGet>();
    if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
      return op;
    }

    auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();
    scan_bind.sampling_pushed_down = false;
    scan_bind.sample_percentage = 0.0;
    scan_bind.sample_seed = -1;
    scan_bind.sample_repeatable = false;

    if (get.extra_info.sample_options &&
        get.extra_info.sample_options->method == SampleMethod::SYSTEM_SAMPLE &&
        get.extra_info.sample_options->is_percentage) {
      scan_bind.sampling_pushed_down = true;
      scan_bind.sample_percentage = get.extra_info.sample_options->sample_size
                                        .DefaultCastAs(LogicalType::DOUBLE)
                                        .GetValue<double>();
      scan_bind.sample_seed = get.extra_info.sample_options->GetSeed();
      scan_bind.sample_repeatable = get.extra_info.sample_options->repeatable;
    }
    return op;
  }

  if (op->type != LogicalOperatorType::LOGICAL_LIMIT) {
    return op;
  }

  auto &limit_op = op->Cast<LogicalLimit>();
  optional_idx pushed_limit = optional_idx::Invalid();
  idx_t pushed_offset = 0;
  if (!TryParseConstantLimitOffset(limit_op, pushed_limit, pushed_offset)) {
    return op;
  }
  if (op->children.empty() || !op->children[0]) {
    return op;
  }

  auto *node = op->children[0].get();
  vector<LogicalFilter *> intermediate_filters;
  while (node && (node->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                  node->type == LogicalOperatorType::LOGICAL_FILTER)) {
    if (node->type == LogicalOperatorType::LOGICAL_FILTER) {
      intermediate_filters.push_back(&node->Cast<LogicalFilter>());
    } else if (pushed_offset > 0) {
      // Match DuckDB's LimitPushdown: skipped rows still evaluate volatile
      // expressions such as nextval().
      for (auto &expr : node->expressions) {
        if (expr->IsVolatile()) {
          return op;
        }
      }
    }
    if (node->children.empty() || !node->children[0]) {
      return op;
    }
    node = node->children[0].get();
  }
  if (!node || node->type != LogicalOperatorType::LOGICAL_GET) {
    return op;
  }

  auto &get = node->Cast<LogicalGet>();
  if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
    return op;
  }
  auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();
  // The bottom-up walk may have already installed an inner LIMIT or OFFSET.
  // Leave the outer bound in DuckDB so it applies to that bounded result.
  if (scan_bind.limit_offset_pushed_down || get.extra_info.sample_options) {
    return op;
  }
  if (scan_bind.UsesNamespaceQuery()) {
    auto max_query_value =
        static_cast<idx_t>(std::numeric_limits<int32_t>::max());
    if ((!pushed_limit.IsValid() && pushed_offset != 0) ||
        (pushed_limit.IsValid() && pushed_limit.GetIndex() > max_query_value) ||
        pushed_offset > max_query_value) {
      return op;
    }
  }
  if (!scan_bind.take_row_ids.empty()) {
    return op;
  }
  auto &col_ids = get.GetColumnIds();
  for (auto &entry : get.table_filters) {
    if (entry.GetIndex() >= col_ids.size()) {
      continue;
    }
    auto col_id = col_ids[entry.GetIndex()].GetPrimaryIndex();
    if (col_id != COLUMN_IDENTIFIER_ROW_ID &&
        !IsLanceVirtualRowIdColumnId(col_id)) {
      continue;
    }
    if (IsTakeRowIdFilter(entry.Filter())) {
      return op;
    }
  }

  // Pre-check filter pushability: limit/offset pushdown requires filter
  // pushdown (otherwise Lance would apply LIMIT before DuckDB's filter,
  // producing wrong results). If any table filter cannot be encoded to
  // Lance IR (e.g., LIKE with interior wildcards, unsupported column types,
  // or 'infinity' literals), keep the LogicalLimit in the plan and skip
  // limit pushdown. DuckDB then applies LIMIT on top of the filtered
  // stream — slower than Lance-side pushdown, but correct and strictly
  // better than the previous "IO Error: Lance limit/offset pushdown
  // requires filter pushdown" failure.
  auto probe = ProbeLanceTableFilterIR(get, scan_bind.names, scan_bind.types,
                                       scan_bind.json_columns);
  if (!probe.all_filters_pushed) {
    return op;
  }

  // An encodable residual predicate need not have reached the scan. Only
  // cross it if the scan will apply the same predicate before the limit.
  for (auto *filter : intermediate_filters) {
    for (auto &expr : filter->expressions) {
      string ir;
      if (!TryBuildLanceFilterIRThroughProjections(
              *filter, get, scan_bind.names, scan_bind.types,
              scan_bind.json_columns, *expr, ir)) {
        return op;
      }
      auto contains = [&](const vector<string> &parts) {
        return std::find(parts.begin(), parts.end(), ir) != parts.end();
      };
      if (!contains(scan_bind.lance_pushed_filter_ir_parts) &&
          !contains(probe.parts)) {
        return op;
      }
    }
  }

  scan_bind.limit_offset_pushed_down = true;
  scan_bind.pushed_limit = pushed_limit;
  scan_bind.pushed_offset = pushed_offset;

  auto child = std::move(op->children[0]);
  child->estimated_cardinality = op->estimated_cardinality;
  return child;
}

static void
LanceLimitOffsetPushdownOptimizer(OptimizerExtensionInput &,
                                  unique_ptr<LogicalOperator> &plan) {
  plan = LanceLimitOffsetPushdown(std::move(plan));
}

// The early pass runs before constant folding. Fold only immutable constants
// in a private copy, retaining the original predicate when pushdown is
// rejected.
static void FoldLanceExecFilterConstants(ClientContext &context,
                                         unique_ptr<Expression> &expr) {
  ExpressionIterator::EnumerateChildren(
      *expr, [&](unique_ptr<Expression> &child) {
        FoldLanceExecFilterConstants(context, child);
      });
  if (!expr->HasParameter() && !expr->IsVolatile() && expr->IsFoldable()) {
    Value value;
    if (ExpressionExecutor::TryEvaluateScalar(context, *expr, value)) {
      expr = make_uniq<BoundConstantExpression>(std::move(value));
    }
  }
}

// Resolve view/projection bindings before encoding a filter in the early pass.
// Each projection is visited from the filter down towards the scan.
static void InlineLanceFilterProjection(unique_ptr<Expression> &expr,
                                        const LogicalProjection &projection) {
  if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
    const auto &ref = expr->Cast<BoundColumnRefExpression>();
    if (ref.Depth() == 0 &&
        ref.Binding().table_index == projection.table_index) {
      expr = projection.GetExpression(ref.Binding()).Copy();
      return;
    }
  }
  ExpressionIterator::EnumerateChildren(
      *expr, [&](unique_ptr<Expression> &child) {
        InlineLanceFilterProjection(child, projection);
      });
}

static unique_ptr<LogicalOperator>
LanceExecPushdown(ClientContext &context, Optimizer &optimizer,
                  unique_ptr<LogicalOperator> op, bool preserve_avg = false,
                  bool under_join = false) {
  auto failfast = []() {
    return std::getenv("LANCE_EXEC_PUSHDOWN_FAILFAST") != nullptr;
  };

  auto try_rewrite =
      [&](LogicalAggregate &agg_op, const vector<LogicalType> &expected_types,
          idx_t estimated_cardinality) -> unique_ptr<LogicalOperator> {
    auto bail = [&](const string &msg) -> unique_ptr<LogicalOperator> {
      if (failfast()) {
        throw IOException(msg);
      }
      return nullptr;
    };

    if (preserve_avg) {
      bool has_avg = false;
      for (const auto &expr : agg_op.expressions) {
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
          continue;
        }
        auto &aggr = expr->Cast<BoundAggregateExpression>();
        if (aggr.Function().GetName() != "avg") {
          continue;
        }
        has_avg = true;
        // DuckDB divides an integer or DECIMAL AVG either as SUM / COUNT,
        // when AggregateFunctionRewriter rewrites it, or in AVG's finalize,
        // and the two round differently. Leave it to the later pass, which
        // sees DuckDB's decision.
        if (aggr.GetChildren().size() == 1) {
          switch (aggr.GetChildren()[0]->GetReturnType().id()) {
          case LogicalTypeId::SMALLINT:
          case LogicalTypeId::INTEGER:
          case LogicalTypeId::BIGINT:
          case LogicalTypeId::DECIMAL:
            return nullptr;
          default:
            break;
          }
        }
      }
      if (!has_avg) {
        return nullptr;
      }
    }

    if (agg_op.children.size() != 1 || !agg_op.children[0]) {
      return bail("Lance exec pushdown: aggregate child shape not supported");
    }

    vector<const vector<unique_ptr<Expression>> *> projection_stack;
    projection_stack.reserve(2);
    vector<unique_ptr<Expression>> *filter_exprs = nullptr;
    vector<const LogicalProjection *> filter_projections;

    auto *child = agg_op.children[0].get();
    while (child) {
      if (child->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        auto &proj = child->Cast<LogicalProjection>();
        projection_stack.push_back(&proj.expressions);
        if (filter_exprs) {
          filter_projections.push_back(&proj);
        }
        if (child->children.size() != 1 || !child->children[0]) {
          return bail(
              "Lance exec pushdown: projection child shape not supported");
        }
        child = child->children[0].get();
        continue;
      }
      if (child->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (filter_exprs) {
          return bail("Lance exec pushdown: multiple filters not supported");
        }
        auto &filter_op = child->Cast<LogicalFilter>();
        filter_exprs = &filter_op.expressions;
        if (child->children.size() != 1 || !child->children[0]) {
          return bail("Lance exec pushdown: filter child shape not supported");
        }
        child = child->children[0].get();
        continue;
      }
      break;
    }

    if (!child || child->type != LogicalOperatorType::LOGICAL_GET) {
      return bail("Lance exec pushdown: expected LogicalGet child");
    }
    auto &scan_get = child->Cast<LogicalGet>();
    if (!IsLanceScanTableFunction(scan_get.function) || !scan_get.bind_data) {
      return bail("Lance exec pushdown: expected Lance scan LogicalGet");
    }
    auto &scan_bind = scan_get.bind_data->Cast<LanceScanBindData>();
    if (scan_bind.UsesNamespaceQuery()) {
      return bail(
          "Lance exec pushdown: namespace query_table scans not supported");
    }
    // Exec IR has no sampling step. Replacing the scan would aggregate
    // the entire dataset instead of the sample.
    if (scan_get.extra_info.sample_options) {
      return bail("Lance exec pushdown: sampled scans are not supported");
    }
    // A join filters this scan at runtime (JoinFilterPushdownOptimizer), often
    // down to a few rows. The exec plan is fixed before the join's build side
    // runs and could not apply that filter, so DuckDB keeps the aggregate.
    if (scan_get.dynamic_filters) {
      return bail("Lance exec pushdown: a join filters this scan at runtime");
    }

    vector<string> filter_parts;
    string filter_ir_msg;
    vector<idx_t> extra_scan_col_ids;
    extra_scan_col_ids.reserve(scan_get.table_filters.FilterCount());

    if (scan_get.table_filters.HasFilters() ||
        scan_get.table_filters.HasMultiColumnFilters()) {
      // rowid filters have exec-pushdown-specific semantics; the shared
      // probe below only covers IR encodability, so bail early here.
      for (auto &it : scan_get.table_filters) {
        auto col_id = scan_get.GetColumnIds()[it.GetIndex()].GetPrimaryIndex();
        if (col_id >= scan_bind.names.size() ||
            col_id >= scan_bind.types.size()) {
          return bail(
              "Lance exec pushdown: table_filters column out of bounds");
        }
        if (col_id == COLUMN_IDENTIFIER_ROW_ID ||
            IsLanceVirtualRowIdColumnId(col_id)) {
          return bail("Lance exec pushdown: rowid filters not supported");
        }
      }

      auto table_filters = ProbeLanceTableFilterIR(
          scan_get, scan_bind.names, scan_bind.types, scan_bind.json_columns);
      if (!table_filters.all_filters_pushed) {
        return bail("Lance exec pushdown: table_filters not fully pushable");
      }
      filter_parts = std::move(table_filters.parts);

      for (auto &it : scan_get.table_filters) {
        auto col_id = scan_get.GetColumnIds()[it.GetIndex()].GetPrimaryIndex();
        extra_scan_col_ids.push_back(col_id);
      }
    }

    for (const auto &filter : scan_get.table_filters.GetMultiColumnFilters()) {
      const auto &expression_filter = ExpressionFilter::GetExpressionFilter(
          *filter, "Lance aggregate pushdown");
      for (auto projection : expression_filter.column_indexes) {
        extra_scan_col_ids.push_back(
            scan_get.GetColumnIds()[projection].GetPrimaryIndex());
      }
    }

    if (filter_exprs && !filter_exprs->empty()) {
      filter_parts.reserve(filter_parts.size() + filter_exprs->size());
      for (auto &original : *filter_exprs) {
        auto expr = original ? original->Copy() : nullptr;
        if (expr) {
          for (auto projection : filter_projections) {
            InlineLanceFilterProjection(expr, *projection);
          }
          FoldLanceExecFilterConstants(context, expr);
        }
        if (!expr || expr->HasParameter() || expr->IsVolatile() ||
            expr->CanThrow()) {
          return bail("Lance exec pushdown: filter expression not pushable");
        }
        string part;
        if (!TryBuildLanceExprFilterIR(scan_get, scan_bind.names,
                                       scan_bind.types, scan_bind.json_columns,
                                       {LanceFilterLayout::Scan}, *expr,
                                       part)) {
          return bail("Lance exec pushdown: filter IR encode failed");
        }
        filter_parts.push_back(std::move(part));
      }
    }

    if (!scan_bind.lance_pushed_filter_ir_parts.empty()) {
      filter_parts.reserve(filter_parts.size() +
                           scan_bind.lance_pushed_filter_ir_parts.size());
      for (auto &part : scan_bind.lance_pushed_filter_ir_parts) {
        filter_parts.push_back(part);
      }
    }

    if (!filter_parts.empty()) {
      if (!TryEncodeLanceFilterIRMessage(filter_parts, filter_ir_msg)) {
        return bail("Lance exec pushdown: filter message encode failed");
      }
    }

    string exec_ir;
    vector<LanceExecIRAggregate> aggregates;
    if (!TryEncodeLanceExecIRv1(scan_get, scan_bind, filter_ir_msg,
                                extra_scan_col_ids, projection_stack, agg_op,
                                exec_ir, aggregates)) {
      if (failfast()) {
        throw IOException("Lance exec pushdown: ExecIR encode failed");
      }
      return nullptr;
    }
    // The exec plan returns the group keys, then the partial aggregates.
    auto group_count = agg_op.groups.size();
    vector<LogicalType> exec_expected_types(
        expected_types.begin(), expected_types.begin() + group_count);
    for (auto &aggregate : aggregates) {
      for (auto &type : aggregate.partial_types) {
        exec_expected_types.push_back(type);
      }
    }

    vector<LogicalType> exec_types;
    vector<string> exec_names;
    unique_ptr<LanceExecBindData> exec_bind;
    try {
      exec_bind = make_uniq<LanceExecBindData>();
      exec_bind->file_path = scan_bind.file_path;
      exec_bind->exec_ir = exec_ir;
      // The bound scan owns the resolved snapshot and its manifest authority.
      exec_bind->dataset_entry = scan_bind.dataset_entry;
      exec_bind->dataset_cache_hit = scan_bind.dataset_cache_hit;
      exec_bind->dataset = exec_bind->dataset_entry
                               ? exec_bind->dataset_entry->Handle()
                               : nullptr;
      if (!exec_bind->dataset) {
        throw IOException("Failed to open Lance dataset for exec pushdown: " +
                          exec_bind->file_path + LanceFormatErrorSuffix());
      }

      auto *schema_handle = lance_get_exec_schema(
          exec_bind->dataset,
          exec_bind->exec_ir.empty()
              ? nullptr
              : reinterpret_cast<const uint8_t *>(exec_bind->exec_ir.data()),
          exec_bind->exec_ir.size());
      if (!schema_handle) {
        auto error = LanceTakeError();
        LanceCheckFallback(error, "Failed to validate Lance exec IR");
        throw IOException("Failed to validate Lance exec IR: " +
                          LanceConsumeLastError(error));
      }
      memset(&exec_bind->schema_root.arrow_schema, 0,
             sizeof(exec_bind->schema_root.arrow_schema));
      LanceExportSchema(schema_handle, exec_bind->schema_root.arrow_schema,
                        "Failed to export exec schema to Arrow C interface: ");
      LanceCoerceArrowSchemaForDuckDB(&exec_bind->schema_root.arrow_schema);
      ArrowTableFunction::PopulateArrowTableSchema(
          context, exec_bind->arrow_table, exec_bind->schema_root.arrow_schema);
      exec_names = exec_bind->arrow_table.GetNames();
      exec_types = exec_bind->arrow_table.GetTypes();
    } catch (const LancePanicIOException &) {
      throw;
    } catch (...) {
      if (failfast()) {
        throw;
      }
      return nullptr;
    }

    if (exec_types.size() != exec_expected_types.size()) {
      if (failfast()) {
        throw IOException("Lance exec pushdown: type count mismatch");
      }
      return nullptr;
    }
    for (idx_t i = 0; i < exec_types.size(); i++) {
      if (exec_types[i] != exec_expected_types[i]) {
        if (failfast()) {
          throw IOException("Lance exec pushdown: type mismatch at column " +
                            to_string(i) + ": expected " +
                            exec_expected_types[i].ToString() + ", got " +
                            exec_types[i].ToString());
        }
        return nullptr;
      }
    }

    auto exec_get = make_uniq<LogicalGet>(
        optimizer.binder.GenerateTableIndex(),
        BoundTableFunction(LanceExecFunction()), std::move(exec_bind),
        exec_types, StringsToIdentifiers(exec_names));
    exec_get->parameters.push_back(
        Value(exec_get->bind_data->Cast<LanceExecBindData>().file_path));
    exec_get->parameters.push_back(Value::BLOB_RAW(exec_ir));

    vector<ColumnIndex> column_ids;
    column_ids.reserve(exec_types.size());
    for (idx_t i = 0; i < exec_types.size(); i++) {
      column_ids.emplace_back(NumericCast<column_t>(i));
    }
    exec_get->SetColumnIds(std::move(column_ids));
    exec_get->SetEstimatedCardinality(estimated_cardinality);
    auto exec_index = exec_get->table_index;

    // DuckDB's aggregate combines the partial aggregates per group, within
    // memory_limit and spilling to the temp directory like any aggregate.
    vector<unique_ptr<Expression>> combine_expressions;
    vector<idx_t> combine_offsets;
    auto column = group_count;
    for (auto &aggregate : aggregates) {
      vector<unique_ptr<Expression>> partials;
      for (auto &type : aggregate.partial_types) {
        partials.push_back(make_uniq<BoundColumnRefExpression>(
            type, ColumnBinding(exec_index, ProjectionIndex(column++))));
      }
      combine_offsets.push_back(combine_expressions.size());
      for (auto &combine :
           BuildLanceExecCombine(context, aggregate, std::move(partials))) {
        combine_expressions.push_back(std::move(combine));
      }
    }
    auto combine_group_index = optimizer.binder.GenerateTableIndex();
    auto combine_aggregate_index = optimizer.binder.GenerateTableIndex();
    auto combine = make_uniq<LogicalAggregate>(combine_group_index,
                                               combine_aggregate_index,
                                               std::move(combine_expressions));
    if (group_count > 0) {
      GroupingSet grouping_set;
      for (idx_t i = 0; i < group_count; i++) {
        combine->groups.push_back(make_uniq<BoundColumnRefExpression>(
            exec_types[i], ColumnBinding(exec_index, ProjectionIndex(i))));
        grouping_set.insert(ProjectionIndex(i));
      }
      combine->grouping_sets.push_back(std::move(grouping_set));
    }
    combine->children.push_back(std::move(exec_get));
    combine->ResolveOperatorTypes();
    combine->SetEstimatedCardinality(estimated_cardinality);

    // The results, under the bindings of the aggregate this replaces.
    vector<unique_ptr<Expression>> outputs;
    for (idx_t i = 0; i < group_count; i++) {
      outputs.push_back(make_uniq<BoundColumnRefExpression>(
          exec_types[i],
          ColumnBinding(combine_group_index, ProjectionIndex(i))));
    }
    for (idx_t i = 0; i < aggregates.size(); i++) {
      vector<unique_ptr<Expression>> combined;
      for (idx_t j = 0; j < aggregates[i].partial_types.size(); j++) {
        auto offset = combine_offsets[i] + j;
        combined.push_back(make_uniq<BoundColumnRefExpression>(
            combine->expressions[offset]->GetReturnType(),
            ColumnBinding(combine_aggregate_index, ProjectionIndex(offset))));
      }
      auto &result_type = expected_types[group_count + i];
      auto result = BuildLanceExecFinish(context, aggregates[i],
                                         std::move(combined), result_type);
      if (result->GetReturnType() != result_type) {
        return bail("Lance exec pushdown: aggregate result type mismatch");
      }
      outputs.push_back(std::move(result));
    }

    auto exec = make_uniq<LogicalLanceExec>(
        agg_op.group_index, agg_op.aggregate_index, group_count, expected_types,
        std::move(combine), std::move(outputs));
    exec->SetEstimatedCardinality(estimated_cardinality);
    return std::move(exec);
  };

  // An aggregate pushed by the earlier pass; its child is DuckDB's combining
  // aggregate over the exec plan, not a Lance scan.
  if (dynamic_cast<LogicalLanceExec *>(op.get())) {
    return op;
  }
  // The earlier pass runs before JoinFilterPushdownOptimizer, so an aggregate
  // under a join is left to the later pass, which sees the join's filters.
  auto child_under_join =
      under_join || op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
      op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
      op->type == LogicalOperatorType::LOGICAL_ASOF_JOIN ||
      op->type == LogicalOperatorType::LOGICAL_ANY_JOIN;
  if (preserve_avg && under_join) {
    return op;
  }
  for (auto &child : op->children) {
    child = LanceExecPushdown(context, optimizer, std::move(child),
                              preserve_avg, child_under_join);
  }

  if (op->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    return op;
  }
  auto &agg = op->Cast<LogicalAggregate>();
  if (auto rewritten = try_rewrite(agg, op->types, op->estimated_cardinality)) {
    return rewritten;
  }
  return op;
}

static void LanceExecPushdownOptimizer(OptimizerExtensionInput &input,
                                       unique_ptr<LogicalOperator> &plan) {
  // Built-in passes after AggregateFunctionRewriter can leave operator types
  // stale, and the exec rewrite compares them with the exec schema.
  plan->ResolveOperatorTypes();
  plan = LanceExecPushdown(input.context, input.optimizer, std::move(plan));
}

static void LanceRowIdInRewriteOptimizer(OptimizerExtensionInput &,
                                         unique_ptr<LogicalOperator> &plan) {
  plan = LanceRowIdInRewrite(std::move(plan));
}

static unique_ptr<LogicalOperator>
LanceLikePushdown(unique_ptr<LogicalOperator> op) {
  for (auto &child : op->children) {
    child = LanceLikePushdown(std::move(child));
  }

  if (op->type != LogicalOperatorType::LOGICAL_FILTER ||
      op->children.size() != 1 || !op->children[0]) {
    return op;
  }

  auto &filter_op = op->Cast<LogicalFilter>();
  auto *node = op->children[0].get();
  while (node && node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    if (node->children.empty() || !node->children[0]) {
      return op;
    }
    node = node->children[0].get();
  }
  if (!node || node->type != LogicalOperatorType::LOGICAL_GET) {
    return op;
  }

  auto &get = node->Cast<LogicalGet>();
  if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
    return op;
  }
  auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();

  for (auto &expr : filter_op.expressions) {
    if (!expr || expr->HasParameter() || expr->IsVolatile() ||
        expr->CanThrow()) {
      continue;
    }
    if (expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
      continue;
    }
    auto &func = expr->Cast<BoundFunctionExpression>();
    auto &name = func.Function().GetName().GetIdentifierName();
    if (name != "~~" && name != "!~~" && name != "~~*" &&
        name != "like_escape" && name != "not_like_escape" &&
        name != "ilike_escape") {
      continue;
    }

    string filter_ir;
    if (!TryBuildLanceExprFilterIR(
            get, scan_bind.names, scan_bind.types, scan_bind.json_columns,
            {LanceFilterLayout::Scan}, *expr, filter_ir)) {
      continue;
    }
    scan_bind.lance_pushed_filter_ir_parts.push_back(std::move(filter_ir));
  }

  return op;
}

static void LanceLikePushdownOptimizer(OptimizerExtensionInput &,
                                       unique_ptr<LogicalOperator> &plan) {
  plan = LanceLikePushdown(std::move(plan));
}

// Lowers a Lance scan's estimate to `rows`, the rows it can return at most.
// DuckDB's own estimate starts from the dataset's row count
// (LanceScanCardinality) and applies the scan's filters, so a higher count
// would only discard that selectivity. A filtered build side estimated at its
// table's full size looks as large as its probe side, and DuckDB then does not
// schedule the probe-side scan after the build that publishes the join's
// runtime filter.
static void LanceLowerEstimatedCardinality(LogicalGet &get, idx_t rows) {
  if (get.has_estimated_cardinality && get.estimated_cardinality <= rows) {
    return;
  }
  get.SetEstimatedCardinality(rows);
}

static unique_ptr<LogicalOperator>
LanceCardinalityFixup(ClientContext &context, unique_ptr<LogicalOperator> op) {
  for (auto &child : op->children) {
    child = LanceCardinalityFixup(context, std::move(child));
  }

  if (op->type != LogicalOperatorType::LOGICAL_GET) {
    return op;
  }

  auto &get = op->Cast<LogicalGet>();
  if (!IsLanceScanTableFunction(get.function) || !get.bind_data) {
    if (get.function.GetName().GetIdentifierName() != "__lance_scan" ||
        get.parameters.size() != 1 || get.parameters[0].IsNull() ||
        get.parameters[0].type() != LogicalType::VARCHAR) {
      return op;
    }

    auto path = get.parameters[0].GetValue<string>();
    std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
        LanceOpenDataset(context, path), lance_close_dataset);
    if (!dataset) {
      LanceCheckFallback(
          LanceTakeError(),
          "Failed to open Lance dataset for cardinality estimation");
      return op;
    }
    auto rows = lance_dataset_count_rows(dataset.get());
    if (rows < 0) {
      LanceCheckFallback(LanceTakeError(),
                         "Failed to estimate Lance row count");
      return op;
    }
    LanceLowerEstimatedCardinality(get, NumericCast<idx_t>(rows));
    return op;
  }

  auto &scan_bind = get.bind_data->Cast<LanceScanBindData>();
  if (!scan_bind.take_row_ids.empty()) {
    get.SetEstimatedCardinality(scan_bind.take_row_ids.size());
    return op;
  }

  if (!scan_bind.dataset) {
    return op;
  }

  auto rows = lance_dataset_count_rows(scan_bind.dataset);
  if (rows < 0) {
    LanceCheckFallback(LanceTakeError(), "Failed to estimate Lance row count");
    return op;
  }
  LanceLowerEstimatedCardinality(get, NumericCast<idx_t>(rows));
  return op;
}

static void LanceCardinalityFixupOptimizer(OptimizerExtensionInput &input,
                                           unique_ptr<LogicalOperator> &plan) {
  plan = LanceCardinalityFixup(input.context, std::move(plan));
}

static bool LanceHasUnorderedLimit(const LogicalOperator &op) {
  if (op.type == LogicalOperatorType::LOGICAL_LIMIT) {
    auto *node = &op;
    do {
      if (node->children.size() != 1) {
        return true;
      }
      node = node->children[0].get();
    } while (node->type == LogicalOperatorType::LOGICAL_PROJECTION ||
             node->type == LogicalOperatorType::LOGICAL_FILTER);
    if (node->type != LogicalOperatorType::LOGICAL_ORDER_BY) {
      return true;
    }
  }
  for (const auto &child : op.children) {
    if (LanceHasUnorderedLimit(*child)) {
      return true;
    }
  }
  return false;
}

static void LanceSetLateMaterialization(LogicalOperator &op, bool enabled) {
  for (auto &child : op.children) {
    LanceSetLateMaterialization(*child, enabled);
  }
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto &get = op.Cast<LogicalGet>();
    if (IsLanceScanTableFunction(get.function) && get.bind_data) {
      auto &bind = get.bind_data->Cast<LanceScanBindData>();
      get.function.late_materialization =
          enabled && bind.dataset && !bind.UsesNamespaceQuery() &&
          bind.take_row_ids.empty() && !bind.limit_offset_pushed_down;
    }
  }
}

void RegisterLanceScanOptimizer(DBConfig &config) {
  OptimizerExtension exec_ext;
  // Preserve native AVG before DuckDB rewrites it into SUM/COUNT. Retain
  // the later pass for plans that first need DuckDB's filter/projection
  // rewrites.
  exec_ext.pre_optimize_function = [](OptimizerExtensionInput &input,
                                      unique_ptr<LogicalOperator> &plan) {
    // Plain LIMIT already uses a bounded Lance scan. CTE inlining and other
    // later rewrites can expose that scan, so retain the original path for the
    // whole statement instead of moving filters, limits or optimizer passes.
    LanceSetLateMaterialization(*plan, LanceCanLateMaterialize(input.context) &&
                                           !LanceHasUnorderedLimit(*plan));
    plan->ResolveOperatorTypes();
    plan = LanceExecPushdown(input.context, input.optimizer, std::move(plan),
                             true);
  };
  exec_ext.optimize_function = LanceExecPushdownOptimizer;
  OptimizerExtension::Register(config, std::move(exec_ext));

  OptimizerExtension rowid_take_ext;
  rowid_take_ext.optimize_function = LanceRowIdInRewriteOptimizer;
  OptimizerExtension::Register(config, std::move(rowid_take_ext));

  OptimizerExtension like_ext;
  like_ext.optimize_function = LanceLikePushdownOptimizer;
  OptimizerExtension::Register(config, std::move(like_ext));

  OptimizerExtension limit_ext;
  limit_ext.optimize_function = LanceLimitOffsetPushdownOptimizer;
  OptimizerExtension::Register(config, std::move(limit_ext));

  OptimizerExtension cardinality_ext;
  cardinality_ext.optimize_function = LanceCardinalityFixupOptimizer;
  OptimizerExtension::Register(config, std::move(cardinality_ext));
}

// ---- __lance_exec (internal-only) ----

class LanceExecMemoryPool {
public:
  explicit LanceExecMemoryPool(ClientContext &context)
      : db(context.db), manager(db->GetBufferManager()),
        operator_limit(
            BufferManager::GetBufferManager(context).GetOperatorMemoryLimit()),
        reservation(MemoryTag::EXTENSION, manager.GetBufferPool(), 0) {}

  static void Grow(void *pool, size_t bytes) noexcept {
    auto &self = *static_cast<LanceExecMemoryPool *>(pool);
    std::lock_guard<std::mutex> guard(self.lock);
    // DataFusion's infallible growth must be accounted even above the limit.
    self.reservation.Resize(self.reservation.size + bytes);
  }

  static void Shrink(void *pool, size_t bytes) noexcept {
    auto &self = *static_cast<LanceExecMemoryPool *>(pool);
    std::lock_guard<std::mutex> guard(self.lock);
    D_ASSERT(bytes <= self.reservation.size);
    self.reservation.Resize(self.reservation.size - bytes);
  }

  static int32_t TryGrow(void *pool, size_t bytes, uint8_t can_spill,
                         char *error, size_t capacity) noexcept {
    auto &self = *static_cast<LanceExecMemoryPool *>(pool);
    try {
      std::lock_guard<std::mutex> guard(self.lock);
      // A consumer that releases memory when refused (the partial aggregation
      // emits its groups early) gets the share DuckDB's TemporaryMemoryManager
      // guarantees an operator, leaving the rest of the budget to DuckDB's
      // combining aggregate. Other consumers keep the operator limit.
      auto limit = can_spill ? self.PartialLimit() : self.Limit();
      if (self.reservation.size > limit ||
          bytes > limit - self.reservation.size) {
        std::snprintf(
            error, capacity,
            "Lance exec memory reservation exceeds the operator memory limit");
        return 1;
      }
      self.manager.ReserveMemory(bytes);
      // ReserveMemory already charged the shared pool. Adopt that charge;
      // Resize here would charge it twice.
      self.reservation.size += bytes;
      return 0;
    } catch (const std::exception &ex) {
      try {
        ErrorData data(ex);
        std::snprintf(error, capacity, "%s", data.Message().c_str());
        return data.Type() == ExceptionType::OUT_OF_MEMORY ? 1 : 2;
      } catch (...) {
        std::snprintf(error, capacity, "%s", ex.what());
        return 2;
      }
    } catch (...) {
      std::snprintf(error, capacity,
                    "Unknown error reserving Lance exec memory");
      return 2;
    }
  }

  static size_t Reserved(void *pool) noexcept {
    auto &self = *static_cast<LanceExecMemoryPool *>(pool);
    std::lock_guard<std::mutex> guard(self.lock);
    return self.reservation.size;
  }

  static size_t MemoryLimit(void *pool) noexcept {
    return static_cast<LanceExecMemoryPool *>(pool)->Limit();
  }

  static void Release(void *pool) noexcept {
    delete static_cast<LanceExecMemoryPool *>(pool);
  }

private:
  idx_t Limit() const {
    return MinValue(operator_limit, manager.GetMaxMemory());
  }

  // memory_limit / MINIMUM_RESERVATION_MEMORY_LIMIT_DIVISOR in DuckDB's
  // TemporaryMemoryManager.
  static constexpr idx_t PARTIAL_LIMIT_DIVISOR = 16;

  idx_t PartialLimit() const {
    return MinValue(Limit(), manager.GetMaxMemory() / PARTIAL_LIMIT_DIVISOR);
  }

  // Keep the database manager alive until Rust drops its last reservation,
  // including asynchronous cleanup after the DuckDB client is destroyed.
  shared_ptr<DatabaseInstance> db;
  BufferManager &manager;
  const idx_t operator_limit;
  std::mutex lock;
  TempBufferPoolReservation reservation;
};

// The exec plan's output partitions are independent partial aggregations, one
// per scan partition, so DuckDB threads read them concurrently.
struct LanceExecGlobalState : public GlobalTableFunctionState {
  ~LanceExecGlobalState() override {
    if (plan) {
      lance_free_exec_plan(plan);
    }
  }

  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};

  vector<idx_t> projection_ids;

  void *plan = nullptr;
  idx_t partition_count = 0;
  std::atomic<idx_t> next_partition{0};

  idx_t MaxThreads() const override {
    return MaxValue<idx_t>(partition_count, 1);
  }
};

[[noreturn]] static void ThrowLanceExecError(const string &message) {
  // Mirrored by ErrorCode::OutOfMemory in rust/error.rs.
  static constexpr int32_t LANCE_FFI_OUT_OF_MEMORY = 65;
  auto error = LanceTakeError();
  auto suffix = LanceFormatErrorSuffix(error);
  if (error.code == LANCE_FFI_OUT_OF_MEMORY) {
    throw OutOfMemoryException(message + suffix);
  }
  throw IOException(message + suffix);
}

struct LanceExecLocalState : public ArrowScanLocalState {
  explicit LanceExecLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                               ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context) {}

  void *stream = nullptr;
  LanceExecGlobalState *global_state = nullptr;

  ~LanceExecLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
  }
};

static unique_ptr<FunctionData> LanceExecBind(ClientContext &context,
                                              TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types,
                                              vector<Identifier> &names) {
  if (input.inputs.size() != 2 || input.inputs[0].IsNull() ||
      input.inputs[1].IsNull()) {
    throw InvalidInputException("__lance_exec requires (path, exec_ir)");
  }

  auto result = make_uniq<LanceExecBindData>();
  result->file_path = input.inputs[0].GetValue<string>();
  result->exec_ir =
      input.inputs[1].DefaultCastAs(LogicalType::BLOB).GetValue<string>();

  result->dataset_entry = LanceGetOrOpenDatasetEntry(
      context, result->file_path, &result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;
  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  auto *schema_handle = lance_get_exec_schema(
      result->dataset,
      result->exec_ir.empty()
          ? nullptr
          : reinterpret_cast<const uint8_t *>(result->exec_ir.data()),
      result->exec_ir.size());
  if (!schema_handle) {
    throw IOException("Failed to validate Lance exec IR: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  LanceExportSchema(
      schema_handle, result->schema_root.arrow_schema,
      "Failed to export Lance exec schema to Arrow C Data Interface");
  LanceCoerceArrowSchemaForDuckDB(&result->schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  result->names = result->arrow_table.GetNames();
  result->types = result->arrow_table.GetTypes();

  names.clear();
  for (const auto &name : result->names) {
    names.emplace_back(name);
  }
  return_types = result->types;
  return std::move(result);
}

static unique_ptr<GlobalTableFunctionState>
LanceExecInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceExecBindData>();
  auto state = make_uniq_base<GlobalTableFunctionState, LanceExecGlobalState>();
  auto &global = state->Cast<LanceExecGlobalState>();
  global.projection_ids = input.projection_ids;

  LanceExecContext exec_ctx;
  exec_ctx.threads = NumericCast<uint32_t>(
      DBConfig::GetConfig(context).options.maximum_threads);
  auto memory_pool = make_uniq<LanceExecMemoryPool>(context);
  exec_ctx.memory_pool = {memory_pool.get(),
                          LanceExecMemoryPool::Grow,
                          LanceExecMemoryPool::Shrink,
                          LanceExecMemoryPool::TryGrow,
                          LanceExecMemoryPool::Reserved,
                          LanceExecMemoryPool::MemoryLimit,
                          LanceExecMemoryPool::Release};
  memory_pool.release(); // The FFI call takes ownership even on failure.
  global.plan = lance_create_exec_plan(
      bind_data.dataset,
      bind_data.exec_ir.empty()
          ? nullptr
          : reinterpret_cast<const uint8_t *>(bind_data.exec_ir.data()),
      bind_data.exec_ir.size(), &exec_ctx);
  if (!global.plan) {
    ThrowLanceExecError("Failed to plan Lance exec");
  }
  global.partition_count = lance_exec_plan_partition_count(global.plan);
  if (!global.partition_count && lance_last_error_code() != 0) {
    ThrowLanceExecError("Failed to count Lance exec partitions");
  }
  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceExecLocalInit(ExecutionContext &context, TableFunctionInitInput &,
                   GlobalTableFunctionState *global_state) {
  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result =
      make_uniq<LanceExecLocalState>(std::move(chunk), context.client);
  result->global_state = &global_state->Cast<LanceExecGlobalState>();
  return std::move(result);
}

// Reads the next batch of this thread's partition, claiming the next unread
// partition when it has none or its partition is exhausted.
static bool LanceExecLoadNextBatch(LanceExecLocalState &local_state) {
  auto &global = *local_state.global_state;
  void *batch = nullptr;
  while (true) {
    if (!local_state.stream) {
      auto partition = global.next_partition.fetch_add(1);
      if (partition >= global.partition_count) {
        return false;
      }
      local_state.stream = lance_exec_plan_execute(global.plan, partition);
      if (!local_state.stream) {
        ThrowLanceExecError("Failed to create Lance exec stream");
      }
    }
    auto rc = lance_stream_next(local_state.stream, &batch);
    if (rc == 0) {
      break;
    }
    if (rc != 1) {
      ThrowLanceExecError("Failed to read next Lance RecordBatch");
    }
    lance_close_stream(local_state.stream);
    local_state.stream = nullptr;
  }

  LanceArrowBatch exported(batch);
  auto &new_chunk = exported.array;

  if (local_state.global_state) {
    local_state.global_state->record_batches.fetch_add(1);
    auto rows = NumericCast<idx_t>(new_chunk->arrow_array.length);
    local_state.global_state->record_batch_rows.fetch_add(rows);
  }

  local_state.chunk = std::move(new_chunk);
  local_state.Reset();
  return true;
}

static void LanceExecFunc(ClientContext &context, TableFunctionInput &data,
                          DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceExecBindData>();
  auto &global_state = data.global_state->Cast<LanceExecGlobalState>();
  auto &local_state = data.local_state->Cast<LanceExecLocalState>();

  while (true) {
    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceExecLoadNextBatch(local_state)) {
        return;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);

    output.SetChildCardinality(output_size);
    ArrowTableFunction::ArrowToDuckDB(
        local_state, bind_data.arrow_table.GetColumns(), output, false);
    local_state.chunk_offset += output_size;

    if (output.size() == 0) {
      continue;
    }
    output.Verify();
    return;
  }
}

static InsertionOrderPreservingMap<string>
LanceExecToString(TableFunctionToStringInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceExecBindData>();
  result["Lance Path"] = bind_data.file_path;
  result["Lance Exec IR Bytes"] = to_string(bind_data.exec_ir.size());
  result["Lance Dataset Cache Hit"] =
      bind_data.dataset_cache_hit ? "true" : "false";
  return result;
}

static void LanceExecGetMetrics(TableFunctionGetMetricsInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceExecBindData>();
  auto &global_state = input.global_state->Cast<LanceExecGlobalState>();
  result["Lance Path"] = bind_data.file_path;
  result["Lance Exec IR Bytes"] = to_string(bind_data.exec_ir.size());
  result["Lance Dataset Cache Hit"] =
      bind_data.dataset_cache_hit ? "true" : "false";
  result["Lance Record Batches"] =
      to_string(global_state.record_batches.load());
  result["Lance Record Batch Rows"] =
      to_string(global_state.record_batch_rows.load());
  result["Lance Rows Out"] = to_string(global_state.lines_read.load());
  input.operator_metrics.SetExtraInfo(std::move(result));
}

// A plan cannot rebuild these scans from their serialized form: an attached
// table's scan is bound from its catalog entry and is not in the function
// catalog, and `__lance_exec` rebound from its serialized arguments receives a
// corrupted exec IR. Reporting that the way DuckDB's own scans do lets
// optimizers that copy plans (CTE inlining, window self-joins) keep the
// original plan instead of failing the query.
static void LanceScanSerialize(Serializer &, const optional_ptr<FunctionData>,
                               const BoundTableFunction &function) {
  throw NotImplementedException("%s cannot be serialized", function.GetName());
}

static unique_ptr<FunctionData>
LanceScanDeserialize(Deserializer &, BoundTableFunction &function) {
  throw NotImplementedException("%s cannot be deserialized",
                                function.GetName());
}

static TableFunction LanceExecFunction() {
  TableFunction function(
      "__lance_exec", {LogicalType::VARCHAR, LogicalType::BLOB}, LanceExecFunc,
      LanceExecBind, LanceExecInitGlobal, LanceExecLocalInit);
  function.serialize = LanceScanSerialize;
  function.deserialize = LanceScanDeserialize;
  function.to_string = LanceExecToString;
  function.get_metrics = LanceExecGetMetrics;
  // Partial aggregates in no order, which only DuckDB's aggregate reads.
  function.order_preservation_type = OrderPreservationType::NO_ORDER;
  return function;
}

// A scan of an attached table is bound from its catalog entry and is not in
// the function catalog, so a plan holding it cannot be rebuilt from its
// serialized form. Reporting that the way DuckDB's own scans do lets
// optimizers that copy plans (CTE inlining, window self-joins) keep the
// original plan instead of failing the query.
static void LanceTableScanSerialize(Serializer &,
                                    const optional_ptr<FunctionData>,
                                    const BoundTableFunction &) {
  throw NotImplementedException("__lance_table_scan cannot be serialized");
}

static unique_ptr<FunctionData>
LanceTableScanDeserialize(Deserializer &, BoundTableFunction &) {
  throw NotImplementedException("__lance_table_scan cannot be deserialized");
}

static TableFunction LanceTableScanFunction() {
  TableFunction function("__lance_table_scan", {}, LanceScanFunc);
  function.serialize = LanceTableScanSerialize;
  function.deserialize = LanceTableScanDeserialize;
  function.projection_pushdown = true;
  function.filter_pushdown = true;
  function.filter_prune = true;
  function.sampling_pushdown = true;
  function.statistics = LanceScanStatistics;
  function.cardinality = LanceScanCardinality;
  function.get_partition_stats = LanceScanGetPartitionStats;
  function.get_partition_data = LanceScanGetPartitionData;
  function.supports_pushdown_type = LanceSupportsPushdownType;
  function.pushdown_expression = LancePushdownExpression;
  function.pushdown_complex_filter = LancePushdownComplexFilter;
  function.pushdown_expression = LancePushdownExpression;
  function.get_virtual_columns = LanceGetVirtualColumns;
  function.late_materialization = false;
  function.get_row_id_columns = LanceGetRowIdColumns;
  function.to_string = LanceScanToString;
  function.get_metrics = LanceScanGetMetrics;
  function.get_table_entry = [](optional_ptr<const FunctionData> bind_data)
      -> optional_ptr<TableCatalogEntry> {
    const auto &scan_bind = bind_data->Cast<LanceScanBindData>();
    return scan_bind.table_entry;
  };
  function.init_global = LanceScanInitGlobal;
  function.init_local = LanceScanLocalInit;
  return function;
}

static void PopulateNamespaceQueryScanSchema(const LanceTableEntry &table,
                                             LanceScanBindData &result) {
  result.names = table.PhysicalColumnNames();
  for (auto &column : table.GetColumns().Physical()) {
    result.types.push_back(column.Type());
  }
  result.json_columns = table.JsonColumnNames();
  result.blob_columns = table.GetBlobColumns();
}

virtual_column_map_t LanceTableEntry::GetVirtualColumns() const {
  return LanceBuildVirtualColumns();
}

vector<column_t> LanceTableEntry::GetRowIdColumns() const {
  return {LANCE_COLUMN_IDENTIFIER_ROW_ID};
}

TableFunction
LanceTableEntry::GetScanFunction(ClientContext &context,
                                 unique_ptr<FunctionData> &bind_data) {
  auto result = make_uniq<LanceScanBindData>();
  result->table_entry = this;
  result->file_path = dataset_uri;

  if (IsNamespaceBacked() && NamespaceConfig().IsRest() && !IsHistorical() &&
      LanceNamespaceQueryTableEnabled(context)) {
    result->namespace_query_config =
        make_uniq<LanceNamespaceTableConfig>(NamespaceConfig());
    PopulateNamespaceQueryScanSchema(*this, *result);
    bind_data = std::move(result);
    auto function = LanceTableScanFunction();
    function.sampling_pushdown = false;
    // query_table cannot pin both requests to one dataset version or take ids.
    function.late_materialization = false;
    return function;
  }

  string display_uri;
  result->dataset_entry = LanceGetOrOpenDatasetEntryForTable(
      context, *this, display_uri, &result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;
  result->file_path = display_uri;
  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  result->schema_root = make_shared_ptr<ArrowSchemaWrapper>();
  auto *schema_handle = lance_get_schema(result->dataset);
  if (!schema_handle) {
    throw IOException("Failed to get schema from Lance dataset: " +
                      result->file_path + LanceFormatErrorSuffix());
  }

  memset(&result->schema_root->arrow_schema, 0,
         sizeof(result->schema_root->arrow_schema));
  LanceExportSchema(schema_handle, result->schema_root->arrow_schema,
                    "Failed to export Lance schema to Arrow C Data Interface");
  auto live = LanceTableSchema::FromArrow(
      context, result->schema_root->arrow_schema, result->arrow_table);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root->arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = live.json_columns;
  result->blob_columns = live.blob_columns;

  ValidateLiveSchemaOrReplace(context, live, result->file_path);

  auto *scan_schema_handle = lance_get_schema_for_scan(result->dataset);
  if (!scan_schema_handle) {
    throw IOException("Failed to get scan schema from Lance dataset: " +
                      result->file_path + LanceFormatErrorSuffix());
  }
  memset(&result->scan_schema_root.arrow_schema, 0,
         sizeof(result->scan_schema_root.arrow_schema));
  LanceExportSchema(
      scan_schema_handle, result->scan_schema_root.arrow_schema,
      "Failed to export Lance scan schema to Arrow C Data Interface");
  LanceCoerceArrowSchemaForDuckDB(&result->scan_schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->scan_arrow_table, result->scan_schema_root.arrow_schema);

  bind_data = std::move(result);
  return LanceTableScanFunction();
}

void RegisterLanceScan(ExtensionLoader &loader) {
  TableFunction internal_scan("__lance_scan", {LogicalType::VARCHAR},
                              LanceScanFunc, LanceScanBind, LanceScanInitGlobal,
                              LanceScanLocalInit);

  internal_scan.GetSignature().WithTypedKwargs(
      "options", [](TypedKwargs &options) {
        options.Add("explain_verbose", LogicalType::BOOLEAN);
      });
  internal_scan.projection_pushdown = true;
  internal_scan.filter_pushdown = true;
  internal_scan.filter_prune = true;
  internal_scan.sampling_pushdown = true;
  internal_scan.statistics = LanceScanStatistics;
  internal_scan.cardinality = LanceScanCardinality;
  internal_scan.get_partition_stats = LanceScanGetPartitionStats;
  internal_scan.get_partition_data = LanceScanGetPartitionData;
  internal_scan.supports_pushdown_type = LanceSupportsPushdownType;
  internal_scan.pushdown_expression = LancePushdownExpression;
  internal_scan.pushdown_complex_filter = LancePushdownComplexFilter;
  internal_scan.pushdown_expression = LancePushdownExpression;
  internal_scan.get_virtual_columns = LanceGetVirtualColumns;
  // Enable per plan above. Late CTE copies can rebind after that check, and
  // must retain this conservative default rather than re-enable plain LIMIT.
  internal_scan.late_materialization = false;
  internal_scan.get_row_id_columns = LanceGetRowIdColumns;
  internal_scan.to_string = LanceScanToString;
  internal_scan.get_metrics = LanceScanGetMetrics;

  CreateTableFunctionInfo scan_info(std::move(internal_scan));
  scan_info.internal = true;
  loader.RegisterFunction(std::move(scan_info));

  TableFunction internal_namespace_scan(
      "__lance_namespace_scan",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
      LanceScanFunc, LanceNamespaceScanBind, LanceScanInitGlobal,
      LanceScanLocalInit);

  internal_namespace_scan.GetSignature().WithTypedKwargs(
      "options", [](TypedKwargs &options) {
        options.Add("explain_verbose", LogicalType::BOOLEAN);
        options.Add("token", LogicalType::VARCHAR);
        options.Add("bearer_token", LogicalType::VARCHAR);
        options.Add("api_key", LogicalType::VARCHAR);
      });
  internal_namespace_scan.projection_pushdown = true;
  internal_namespace_scan.filter_pushdown = true;
  internal_namespace_scan.filter_prune = true;
  internal_namespace_scan.sampling_pushdown = true;
  internal_namespace_scan.statistics = LanceScanStatistics;
  internal_namespace_scan.cardinality = LanceScanCardinality;
  internal_namespace_scan.get_partition_stats = LanceScanGetPartitionStats;
  internal_namespace_scan.get_partition_data = LanceScanGetPartitionData;
  internal_namespace_scan.supports_pushdown_type = LanceSupportsPushdownType;
  internal_namespace_scan.pushdown_expression = LancePushdownExpression;
  internal_namespace_scan.pushdown_complex_filter = LancePushdownComplexFilter;
  internal_namespace_scan.pushdown_expression = LancePushdownExpression;
  internal_namespace_scan.get_virtual_columns = LanceGetVirtualColumns;
  internal_namespace_scan.late_materialization = false;
  internal_namespace_scan.get_row_id_columns = LanceGetRowIdColumns;
  internal_namespace_scan.to_string = LanceScanToString;
  internal_namespace_scan.get_metrics = LanceScanGetMetrics;

  CreateTableFunctionInfo internal_info(std::move(internal_namespace_scan));
  internal_info.internal = true;
  internal_info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
  loader.RegisterFunction(std::move(internal_info));

  TableFunction exec_fun = LanceExecFunction();
  CreateTableFunctionInfo exec_info(std::move(exec_fun));
  exec_info.internal = true;
  loader.RegisterFunction(std::move(exec_info));
}

} // namespace duckdb
