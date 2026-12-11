#include "duckdb/main/profiler/profiling_node.hpp"
#include "duckdb/main/query_profiler.hpp"
#include "duckdb.hpp"
#include "duckdb/common/arrow/arrow.hpp"
#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"

#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_filter_ir.hpp"
#include "lance_arrow_compat.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace duckdb {

struct LanceQueryVector {
  vector<float> float32_values;
  vector<uint8_t> uint8_values;
  bool is_uint8 = false;
  int32_t token_width = 0;

  size_t size() const {
    return is_uint8 ? uint8_values.size() : float32_values.size();
  }
  bool empty() const { return size() == 0; }
  const void *data() const {
    return is_uint8 ? static_cast<const void *>(uint8_values.data())
                    : static_cast<const void *>(float32_values.data());
  }
  const float *float32_data() const { return float32_values.data(); }
  uint8_t ffi_element_type() const { return is_uint8 ? 1 : 0; }
  size_t dimension() const {
    return token_width ? NumericCast<size_t>(token_width) : size();
  }
  LanceKnnQuery knn_query() const {
    return {data(), size(), token_width, ffi_element_type()};
  }
};

static bool TryLanceExplainKnn(
    void *dataset, const string &vector_column, const LanceQueryVector &query,
    const vector<string> *projected_columns, uint64_t k, uint64_t nprobes,
    uint64_t refine_factor, uint64_t ef, const string &distance_type,
    const string *filter_ir, const string &filter_sql, bool prefilter,
    bool use_index, bool verbose, string &out_plan, string &out_error) {
  out_plan.clear();
  out_error.clear();

  if (!dataset) {
    out_error = "dataset is null";
    return false;
  }
  if (query.empty()) {
    out_error = "query is empty";
    return false;
  }

  // Pass a non-null sentinel for an explicit empty projection (`SELECT
  // count(*)`) so Rust can distinguish it from bind-time EXPLAIN (`nullptr`).
  static const char *empty_column_sentinel = nullptr;
  vector<const char *> column_ptrs;
  const char **columns_arg = nullptr;
  size_t columns_len = 0;
  if (projected_columns) {
    column_ptrs.reserve(projected_columns->size());
    for (const auto &col : *projected_columns) {
      column_ptrs.push_back(col.c_str());
    }
    columns_arg =
        column_ptrs.empty() ? &empty_column_sentinel : column_ptrs.data();
    columns_len = column_ptrs.size();
  }

  const uint8_t *filter_ptr = nullptr;
  idx_t filter_len = 0;
  if (filter_ir && !filter_ir->empty()) {
    filter_ptr = reinterpret_cast<const uint8_t *>(filter_ir->data());
    filter_len = NumericCast<idx_t>(filter_ir->size());
  }

  auto *plan_ptr = lance_explain_knn_scan_ir(
      dataset, vector_column.c_str(), query.knn_query(), k, nprobes,
      refine_factor, ef,
      distance_type.empty() ? nullptr : distance_type.c_str(), columns_arg,
      columns_len, filter_ptr, NumericCast<size_t>(filter_len),
      filter_sql.empty() ? nullptr : filter_sql.c_str(), prefilter ? 1 : 0,
      use_index ? 1 : 0, verbose ? 1 : 0);
  if (!plan_ptr) {
    out_error = LanceConsumeLastError();
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }

  out_plan = plan_ptr;
  lance_free_string(plan_ptr);
  return true;
}

static LanceQueryVector ParseQueryVector(const Value &value,
                                         const string &function_name) {
  if (value.IsNull()) {
    throw InvalidInputException(function_name +
                                " requires a non-null query vector");
  }
  if (value.type().id() != LogicalTypeId::LIST &&
      value.type().id() != LogicalTypeId::ARRAY) {
    throw InvalidInputException(function_name +
                                " requires query vector to be a LIST or ARRAY");
  }
  const auto get_children = [](const Value &list) -> const vector<Value> & {
    return list.type().id() == LogicalTypeId::LIST
               ? ListValue::GetChildren(list)
               : ArrayValue::GetChildren(list);
  };
  const auto &children = get_children(value);
  if (children.empty()) {
    throw InvalidInputException(function_name +
                                " requires a non-empty query vector");
  }

  const auto &element_type = value.type().id() == LogicalTypeId::LIST
                                 ? ListType::GetChildType(value.type())
                                 : ArrayType::GetChildType(value.type());
  LanceQueryVector result;
  if (element_type.id() == LogicalTypeId::UTINYINT) {
    result.is_uint8 = true;
    result.uint8_values.reserve(children.size());
    for (auto &child : children) {
      if (child.IsNull()) {
        throw InvalidInputException(function_name +
                                    " query vector contains NULL");
      }
      result.uint8_values.push_back(
          NumericCast<uint8_t>(child.GetValue<uint64_t>()));
    }
    return result;
  }

  auto cast_f32 = [&function_name](double v) {
    if (!std::isfinite(v)) {
      throw InvalidInputException(function_name +
                                  " query vector contains non-finite value");
    }
    auto max_v = static_cast<double>(std::numeric_limits<float>::max());
    if (v > max_v || v < -max_v) {
      throw InvalidInputException(
          function_name + " query vector value is out of float32 range");
    }
    return static_cast<float>(v);
  };

  const auto append_float = [&](const Value &child) {
    if (child.IsNull()) {
      throw InvalidInputException(function_name +
                                  " query vector contains NULL");
    }
    switch (child.type().id()) {
    case LogicalTypeId::FLOAT:
      result.float32_values.push_back(cast_f32(child.GetValue<float>()));
      break;
    case LogicalTypeId::DOUBLE:
      result.float32_values.push_back(cast_f32(child.GetValue<double>()));
      break;
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
      result.float32_values.push_back(
          cast_f32(static_cast<double>(child.GetValue<int64_t>())));
      break;
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
      result.float32_values.push_back(
          cast_f32(static_cast<double>(child.GetValue<uint64_t>())));
      break;
    default:
      try {
        auto dbl = child.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        result.float32_values.push_back(cast_f32(dbl));
      } catch (Exception &) {
        throw InvalidInputException(function_name +
                                    " query vector elements must be numeric");
      }
    }
  };
  if (element_type.id() == LogicalTypeId::LIST ||
      element_type.id() == LogicalTypeId::ARRAY) {
    for (const auto &token : children) {
      if (token.IsNull()) {
        throw InvalidInputException(function_name +
                                    " query vector contains a NULL token");
      }
      const auto &values = get_children(token);
      if (values.empty()) {
        throw InvalidInputException(function_name +
                                    " requires non-empty query tokens");
      }
      auto width = NumericCast<int32_t>(values.size());
      if (result.token_width && result.token_width != width) {
        throw InvalidInputException(
            function_name +
            " requires all query tokens to have the same dimension");
      }
      result.token_width = width;
      for (const auto &child : values) {
        append_float(child);
      }
    }
  } else {
    result.float32_values.reserve(children.size());
    for (const auto &child : children) {
      append_float(child);
    }
  }
  return result;
}

static string ParseOptionalNamedString(const TableFunctionBindInput &input,
                                       const string &name) {
  auto it = input.named_parameters.find(Identifier(name));
  if (it == input.named_parameters.end() || it->second.IsNull()) {
    return string();
  }
  return it->second.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
}

// Reads distance_type and validates it with Lance's parser, so every search
// path rejects an unsupported value at bind time. Returns Lance's name for it,
// or an empty string when it is unset.
static string ParseDistanceType(const TableFunctionBindInput &input,
                                const string &function_name) {
  auto it = input.named_parameters.find("distance_type");
  if (it == input.named_parameters.end() || it->second.IsNull()) {
    return string();
  }
  auto value =
      it->second.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
  auto *name = lance_normalize_distance_type(value.c_str());
  if (!name) {
    throw InvalidInputException("%s: invalid distance_type '%s'%s",
                                function_name, value, LanceFormatErrorSuffix());
  }
  string result = name;
  lance_free_string(name);
  return result;
}

static string RequireNamespaceSearchColumn(const LanceTableEntry &table,
                                           const string &column,
                                           const string &function_name,
                                           const string &argument_name) {
  // The argument names a physical Lance field, as it does for path and
  // versioned searches, so deduplicated catalog names never reach query_table.
  for (auto &physical : table.PhysicalColumnNames()) {
    if (physical == column) {
      return physical;
    }
  }
  for (auto &physical : table.PhysicalColumnNames()) {
    if (StringUtil::CIEquals(physical, column)) {
      return physical;
    }
  }
  if (table.IsHistorical()) {
    // Lance resolves nested and escaped field paths against the pinned schema.
    return column;
  }
  throw InvalidInputException(function_name + " requires " + argument_name +
                              " to name an existing column on " +
                              "namespace-backed table: " + column);
}

// Search schemas end with `_rowid`. It stays in the bind data's names and
// types, which index the Arrow batches, but DuckDB binds it only as the
// virtual column LANCE_COLUMN_IDENTIFIER_ROW_ID, as for table scans: it can be
// selected by name and `SELECT *` leaves it out. `result_names` are the
// physical Lance names that projections and filters address; `visible_names`
// are the (possibly deduplicated) names DuckDB binds. Returns its index.
static idx_t ExposeSearchColumns(const vector<string> &result_names,
                                 const vector<string> &visible_names,
                                 const vector<LogicalType> &result_types,
                                 vector<Identifier> &names,
                                 vector<LogicalType> &return_types) {
  if (result_names.empty() || result_names.back() != LANCE_ROW_ID_COLUMN_NAME) {
    throw InternalException("Lance search schema must end with _rowid");
  }
  auto rowid_index = result_names.size() - 1;
  names.clear();
  return_types.clear();
  for (idx_t i = 0; i < rowid_index; i++) {
    names.emplace_back(visible_names[i]);
    return_types.push_back(result_types[i]);
  }
  return rowid_index;
}

static virtual_column_map_t
LanceSearchGetVirtualColumns(ClientContext &, optional_ptr<FunctionData>) {
  virtual_column_map_t result;
  result.emplace(LANCE_COLUMN_IDENTIFIER_ROW_ID,
                 TableColumn(LANCE_ROW_ID_COLUMN_NAME, LogicalType::UBIGINT));
  return result;
}

// Replaces the virtual `_rowid` column id with its index in the bind data's
// names. Returns whether `_rowid` is scanned.
static bool ResolveSearchColumnIds(const vector<column_t> &column_ids,
                                   idx_t rowid_index,
                                   vector<column_t> &out_column_ids) {
  bool with_row_id = false;
  out_column_ids.clear();
  out_column_ids.reserve(column_ids.size());
  for (auto col_id : column_ids) {
    if (col_id == LANCE_COLUMN_IDENTIFIER_ROW_ID) {
      col_id = rowid_index;
      with_row_id = true;
    }
    out_column_ids.push_back(col_id);
  }
  return with_row_id;
}

static idx_t PopulateNamespaceSearchSchema(const LanceTableEntry &table,
                                           const vector<string> &metrics,
                                           vector<string> &result_names,
                                           vector<LogicalType> &result_types,
                                           vector<Identifier> &names,
                                           vector<LogicalType> &return_types) {
  vector<string> field_names = table.PhysicalColumnNames();
  vector<string> visible_names;
  vector<LogicalType> field_types;
  field_names.reserve(table.GetColumns().PhysicalColumnCount() +
                      metrics.size() + 1);
  visible_names.reserve(table.GetColumns().PhysicalColumnCount() +
                        metrics.size() + 1);
  field_types.reserve(table.GetColumns().PhysicalColumnCount() +
                      metrics.size() + 1);
  for (auto &col : table.GetColumns().Physical()) {
    visible_names.push_back(col.Name().GetIdentifierName());
    field_types.push_back(col.Type());
  }
  for (const auto &metric : metrics) {
    field_names.push_back(metric);
    visible_names.push_back(metric);
    field_types.push_back(LogicalType::FLOAT);
  }
  field_names.push_back(LANCE_ROW_ID_COLUMN_NAME);
  visible_names.push_back(LANCE_ROW_ID_COLUMN_NAME);
  field_types.push_back(LogicalType::UBIGINT);

  result_names = std::move(field_names);
  result_types = std::move(field_types);
  return ExposeSearchColumns(result_names, visible_names, result_types, names,
                             return_types);
}

// A DELETE pins its target dataset for the whole statement, and a table scan
// of that target reads the pinned dataset. A namespace-backed search of the
// target must do the same instead of calling query_table, which can answer
// from a newer version or, once the namespace is repointed, from another
// table, so its `_rowid` values would not address the rows being deleted.
// Returns the pinned dataset, if any.
static shared_ptr<LanceDatasetCacheEntry>
GetSearchPinnedDataset(ClientContext &context,
                       const LanceDatasetReference &target,
                       const LanceNamespaceTableConfig &cfg) {
  // Statements without a write pin skip resolving the table again.
  if (!target.is_table || !LanceHasDatasetPinnedForWrite(context)) {
    return nullptr;
  }
  auto resolved = target.Resolve(context);
  if (!resolved.table) {
    return nullptr;
  }
  auto pin = LanceGetDatasetPinnedForWrite(context, *resolved.table);
  return pin && cfg.read_binding && cfg.read_binding->managed
             ? LanceOpenManagedRead(context, cfg, pin)
             : pin;
}

// Binding is complete before the first pipeline starts. Every native search of
// this table therefore makes the same choice, independent of operator order.
static shared_ptr<LanceDatasetCacheEntry>
GetNativeSearchDataset(ClientContext &context,
                       const LanceDatasetReference &target,
                       const LanceNamespaceTableConfig &cfg) {
  if (!cfg.read_binding || !cfg.read_binding->managed) {
    return nullptr;
  }
  if (auto pin = GetSearchPinnedDataset(context, target, cfg)) {
    return pin;
  }
  auto &binding = *cfg.read_binding;
  {
    lock_guard<mutex> guard(binding.native_lock);
    if (!binding.may_delegate) {
      if (!binding.current_search) {
        string uri;
        binding.current_search = LanceGetOrOpenDatasetEntryInNamespace(
            context, binding.endpoint, binding.table_id, binding.bearer_token,
            binding.api_key, binding.delimiter, binding.headers_tsv, uri,
            &binding.current_search_cache_hit);
        if (!binding.current_search) {
          throw IOException("Failed to open native Lance search: " +
                            binding.table_id + LanceFormatErrorSuffix());
        }
      }
      return binding.current_search;
    }
  }
  return LanceOpenManagedRead(context, cfg);
}

// Builds the Arrow schema that decodes a pinned dataset's search batches. The
// bind schema came from the catalog, so the dataset must describe the same
// columns, and each column the search reads must have the type it was bound
// with; anything else is an error rather than a misread.
static void PopulatePinnedSearchSchema(
    ClientContext &context, void *schema_handle, const string &function_name,
    const string &table_name, const vector<string> &names,
    const vector<LogicalType> &types, const vector<column_t> &column_ids,
    ArrowSchemaWrapper &schema_root, ArrowTableSchema &arrow_table) {
  if (!schema_handle) {
    throw IOException("Failed to get the " + function_name +
                      " schema of the statement's pinned dataset" +
                      LanceFormatErrorSuffix());
  }
  memset(&schema_root.arrow_schema, 0, sizeof(schema_root.arrow_schema));
  auto rc = lance_schema_to_arrow(schema_handle, &schema_root.arrow_schema);
  lance_free_schema(schema_handle);
  if (rc != 0) {
    throw IOException("Failed to export the " + function_name +
                      " schema to Arrow C Data Interface" +
                      LanceFormatErrorSuffix());
  }
  LanceCoerceArrowSchemaForDuckDB(&schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(context, arrow_table,
                                               schema_root.arrow_schema);
  if (LanceArrowPhysicalFieldNames(schema_root.arrow_schema) != names) {
    throw CatalogException(
        "Lance table \"%s\" was changed externally: its dataset no longer "
        "matches the schema %s was bound with - please re-run the query.",
        table_name, function_name);
  }
  auto &pinned_types = arrow_table.GetTypes();
  for (auto col_id : column_ids) {
    if (col_id < types.size() && pinned_types[col_id] != types[col_id]) {
      throw CatalogException(
          "%s cannot read column \"%s\" of Lance table \"%s\" as %s from the "
          "dataset this statement pinned, which stores it as %s",
          function_name, names[col_id], table_name, types[col_id].ToString(),
          pinned_types[col_id].ToString());
    }
  }
}

struct LanceKnnBindData : public TableFunctionData {
  string file_path;
  string vector_column;
  LanceQueryVector query;
  uint64_t k = 0;
  uint64_t nprobes = 0;
  uint64_t refine_factor = 0;
  uint64_t ef = 0;
  string distance_type;
  bool prefilter = true;
  bool use_index = true;
  bool explain_verbose = false;
  bool namespace_backed = false;
  LanceNamespaceTableConfig namespace_config;
  string namespace_filter;
  //! The searched table, for GetSearchPinnedDataset
  LanceDatasetReference target{string(), false};

  shared_ptr<LanceDatasetCacheEntry> dataset_entry;
  void *dataset = nullptr;
  bool dataset_cache_hit = false;
  ArrowSchemaWrapper schema_root;
  ArrowTableSchema arrow_table;
  vector<string> names;
  vector<LogicalType> types;
  vector<string> json_columns;
  //! Index of `_rowid` in names and types (see ExposeSearchColumns)
  idx_t rowid_index = DConstants::INVALID_INDEX;

  vector<string> lance_pushed_filter_ir_parts;

  // Pins a dataset handle checked out at bind time; force a rebind per
  // execution so prepared statements observe external commits (see
  // LanceScanBindData::SupportStatementCache).
  bool SupportStatementCache() const override { return false; }
};

struct LanceKnnGlobalState : public GlobalTableFunctionState {
  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};
  string lance_filter_ir;
  bool filter_pushed_down = false;
  std::atomic<idx_t> filter_pushdown_fallbacks{0};

  //! Scanned column ids, with `_rowid` resolved to the bind data's index
  vector<column_t> column_ids;
  bool with_row_id = false;
  //! Set when a namespace-backed search reads its statement's pinned dataset
  shared_ptr<LanceDatasetCacheEntry> pinned_dataset;
  ArrowSchemaWrapper pinned_schema_root;
  ArrowTableSchema pinned_arrow_table;
  vector<idx_t> projection_ids;
  vector<LogicalType> scanned_types;
  vector<string> native_columns;

  std::atomic<bool> explain_computed{false};
  string explain_plan;
  string explain_error;
  std::mutex explain_mutex;

  idx_t MaxThreads() const override { return 1; }
  bool CanRemoveFilterColumns() const { return !projection_ids.empty(); }
};

struct LanceKnnLocalState : public ArrowScanLocalState {
  explicit LanceKnnLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                              ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context),
        filter_sel(STANDARD_VECTOR_SIZE) {}

  void *stream = nullptr;
  unique_ptr<LanceNamespaceResult> namespace_result;
  LanceKnnGlobalState *global_state = nullptr;
  bool filter_pushed_down = false;
  SelectionVector filter_sel;

  ~LanceKnnLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
  }
};

// One stream-creation policy for every search backend, dataset- and
// namespace-backed alike. Generated filter IR is best-effort when
// prefilter=false: a stream that fails to open with pushed IR is retried
// without it and DuckDB re-applies the filters after top-k. The explicit
// namespace filter is unaffected by the retry -- it travels in the query
// config, not in the IR. With prefilter=true the IR is required for
// correctness, so the failure surfaces to the caller.
template <class GLOBAL, class LOCAL, class CREATE>
static void *CreateLanceSearchStreamWithFallback(GLOBAL &global, LOCAL &local,
                                                 bool prefilter,
                                                 CREATE &&create) {
  const uint8_t *filter_ir =
      global.lance_filter_ir.empty()
          ? nullptr
          : reinterpret_cast<const uint8_t *>(global.lance_filter_ir.data());
  auto *stream = create(filter_ir, global.lance_filter_ir.size());
  if (!stream && filter_ir && !prefilter) {
    global.filter_pushdown_fallbacks.fetch_add(1);
    global.filter_pushed_down = false;
    local.filter_pushed_down = false;
    stream = create(nullptr, size_t{0});
  }
  return stream;
}

// Encodes whatever DuckDB could not express as a TableFilter -- scalar
// functions, LIKE/regexp, containment -- into filter IR parts the search
// functions hand to Lance as a prefilter.
//
// Returns false when any predicate could not be encoded. Callers that require
// a complete prefilter (prefilter=true) must reject the query in that case:
// Lance would run top-k before the missing predicate, and DuckDB's post-scan
// filter cannot restore rows lost to the truncation. Silent skipping is only
// sound for prefilter=false, where filtering after top-k is the documented
// semantics. `out_unencodable` receives the first predicate that failed.
static bool CollectLancePushedFilterIRParts(
    LogicalGet &get, const vector<string> &names,
    const vector<LogicalType> &types, const vector<string> &json_columns,
    LanceFilterColumns columns, const vector<unique_ptr<Expression>> &filters,
    vector<string> &out_parts, string &out_unencodable) {
  auto complete = true;
  auto mark_unencodable = [&](const Expression &expr) {
    if (complete) {
      out_unencodable = expr.ToString();
    }
    complete = false;
  };
  for (auto &expr : filters) {
    if (!expr) {
      continue;
    }
    // Parameters are exempt from completeness: PREPARE plans once with the
    // parameter unbound, and every EXECUTE re-plans with the value folded to a
    // constant, which then encodes (or fails) here. Deferral, not loss.
    if (expr->HasParameter()) {
      continue;
    }
    if (expr->IsVolatile()) {
      mark_unencodable(*expr);
      continue;
    }
    string filter_ir;
    if (!TryBuildLanceExprFilterIR(get, names, types, json_columns, columns,
                                   *expr, filter_ir)) {
      mark_unencodable(*expr);
      continue;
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

        // DuckDB supplies pushable column-constant DISTINCT comparisons as
        // table filters. Skip adding a second copy of the same predicate.
        if ((is_column(cmp.GetChildren()[0]) &&
             is_constant(cmp.GetChildren()[1])) ||
            (is_column(cmp.GetChildren()[1]) &&
             is_constant(cmp.GetChildren()[0]))) {
          continue;
        }
      }
    }
    out_parts.push_back(std::move(filter_ir));
  }
  return complete;
}

static void
LancePushdownComplexFilter(ClientContext &, LogicalGet &get,
                           FunctionData *bind_data,
                           vector<unique_ptr<Expression>> &filters) {
  if (!bind_data || filters.empty()) {
    return;
  }
  auto &scan_bind = bind_data->Cast<LanceKnnBindData>();
  string unencodable;
  if (!CollectLancePushedFilterIRParts(
          get, scan_bind.names, scan_bind.types, scan_bind.json_columns,
          {LanceFilterLayout::StandaloneSearch}, filters,
          scan_bind.lance_pushed_filter_ir_parts, unencodable) &&
      scan_bind.prefilter) {
    throw InvalidInputException(
        "lance_vector_search: predicate %s cannot be pushed to Lance as a "
        "required prefilter; rewrite the predicate or set prefilter := false "
        "to filter after top-k",
        unencodable);
  }
}

static bool LancePushdownExpression(ClientContext &, const LogicalGet &,
                                    Expression &expr) {
  if (!BoundComparisonExpression::IsComparison(expr)) {
    return false;
  }
  auto &cmp = expr.Cast<BoundFunctionExpression>();
  return cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
         cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
}

static unique_ptr<BoundAtClause>
BindSearchVersion(const TableFunctionBindInput &input) {
  auto it = input.named_parameters.find("version");
  if (it == input.named_parameters.end()) {
    return nullptr;
  }
  const auto &value = it->second;
  if (value.type().id() == LogicalTypeId::VARCHAR) {
    auto at = make_uniq<BoundAtClause>(Identifier("VERSION"), value);
    if (LanceTableEntry::NamedAtReference(*at)) {
      return at;
    }
  }
  if (!value.IsNull() && !value.type().IsNumeric() &&
      value.type().id() != LogicalTypeId::BIGNUM) {
    throw BinderException(
        "Search version requires a positive integer, tag:<name>, "
        "branch:<name> or branch:<name>:<version>");
  }
  auto version = LanceParseNumericVersion(value, "Search version");
  return make_uniq<BoundAtClause>(Identifier("VERSION"),
                                  Value::UBIGINT(version));
}

static LanceResolvedDataset
ResolveSearchDataset(ClientContext &context, const Value &target,
                     const string &function_name,
                     optional_ptr<BoundAtClause> at) {
  auto scope = at && LanceTableEntry::IsNumericAtVersion(*at)
                   ? LanceVersionScope::ALL_NAMESPACES
                   : LanceVersionScope::DIRECTORY;
  return ResolveLanceDataset(context, target,
                             LanceResolvePolicy::FALLBACK_TO_PATH,
                             function_name, at, scope);
}

static bool UseNamespaceSearch(ClientContext &context,
                               const LanceTableEntry &table,
                               optional_ptr<BoundAtClause> version) {
  return !version && !table.HasBlobColumns() &&
         (table.NamespaceConfig().IsDirectory() ||
          LanceNamespaceQueryTableEnabled(context));
}

// An attached table already exposes the columns needed to bind the SQL result.
// A managed native search selects its handle at init, after every scan had a
// chance to bind a delegated read of the same table.
template <class BIND_DATA>
static bool
TryBindCatalogSearch(ClientContext &context, const LanceResolvedDataset &target,
                     optional_ptr<BoundAtClause> at, bool delegate,
                     const vector<string> &metrics, BIND_DATA &data,
                     vector<Identifier> &names, vector<LogicalType> &types) {
  if (at || !target.table || !target.table->IsNamespaceBacked()) {
    return false;
  }
  auto &table = *target.table;
  if (!delegate && (!table.NamespaceConfig().IsRest() ||
                    !LanceNamespaceQueryTableEnabled(context))) {
    return false;
  }
  auto cfg = LanceBindNamespaceRead(context, table, delegate);
  if (!delegate && !cfg.read_binding->managed) {
    return false;
  }
  data.namespace_config = std::move(cfg);
  data.namespace_backed = delegate;
  data.target = target.Reference();
  data.file_path = table.DatasetUri();
  data.rowid_index = PopulateNamespaceSearchSchema(table, metrics, data.names,
                                                   data.types, names, types);
  data.json_columns = table.JsonColumnNames();
  return true;
}

static shared_ptr<LanceDatasetCacheEntry>
OpenSearchDataset(ClientContext &context, const LanceResolvedDataset &target,
                  optional_ptr<BoundAtClause> at, string &display_uri,
                  bool &cache_hit) {
  if (!at || target.table) {
    return target.GetOrOpenCached(context, display_uri, &cache_hit);
  }
  display_uri = target.path;
  if (auto reference = LanceTableEntry::NamedAtReference(*at)) {
    return LanceGetNamedSnapshotForPath(context, target.path, *reference);
  }
  auto version = at->GetValue().GetValue<uint64_t>();
  auto *dataset = LanceOpenDatasetAtVersion(context, target.path, version);
  if (!dataset) {
    throw IOException("Failed to open version %llu of Lance dataset %s%s",
                      static_cast<unsigned long long>(version), target.path,
                      LanceFormatErrorSuffix());
  }
  return make_shared_ptr<LanceDatasetCacheEntry>(dataset, target.path);
}

static unique_ptr<FunctionData>
LanceSearchVectorBind(ClientContext &context, TableFunctionBindInput &input,
                      vector<LogicalType> &return_types,
                      vector<Identifier> &names) {
  if (input.inputs.size() < 3) {
    throw InvalidInputException(
        "lance_vector_search requires (path, vector_column, vector)");
  }
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException(
        "lance_vector_search requires a dataset root path");
  }
  if (input.inputs[1].IsNull()) {
    throw InvalidInputException(
        "lance_vector_search requires a non-null vector_column");
  }
  if (input.inputs[2].IsNull()) {
    throw InvalidInputException(
        "lance_vector_search requires a non-null query vector");
  }

  auto result = make_uniq<LanceKnnBindData>();
  result->vector_column = input.inputs[1].GetValue<string>();
  result->query = ParseQueryVector(input.inputs[2], "lance_vector_search");
  result->prefilter = false;
  result->namespace_filter = ParseOptionalNamedString(input, "filter");

  auto verbose_it = input.named_parameters.find("explain_verbose");
  if (verbose_it != input.named_parameters.end() &&
      !verbose_it->second.IsNull()) {
    result->explain_verbose =
        verbose_it->second.DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  }

  int64_t k_val = 10;
  auto k_named = input.named_parameters.find("k");
  if (k_named != input.named_parameters.end() && !k_named->second.IsNull()) {
    k_val =
        k_named->second.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
  }
  if (k_val <= 0) {
    throw InvalidInputException("lance_vector_search requires k > 0");
  }
  result->k = NumericCast<uint64_t>(k_val);

  bool has_nprobes = false;
  int64_t nprobes_val = 0;
  auto nprobes_named = input.named_parameters.find("nprobs");
  if (nprobes_named != input.named_parameters.end() &&
      !nprobes_named->second.IsNull()) {
    has_nprobes = true;
    nprobes_val = nprobes_named->second.DefaultCastAs(LogicalType::BIGINT)
                      .GetValue<int64_t>();
  }
  if (has_nprobes && nprobes_val <= 0) {
    throw InvalidInputException("lance_vector_search requires nprobs > 0");
  }
  result->nprobes = has_nprobes ? NumericCast<uint64_t>(nprobes_val) : 0;

  bool has_refine_factor = false;
  int64_t refine_factor_val = 0;
  auto refine_factor_named = input.named_parameters.find("refine_factor");
  if (refine_factor_named != input.named_parameters.end() &&
      !refine_factor_named->second.IsNull()) {
    has_refine_factor = true;
    refine_factor_val =
        refine_factor_named->second.DefaultCastAs(LogicalType::BIGINT)
            .GetValue<int64_t>();
  }
  if (has_refine_factor && refine_factor_val <= 0) {
    throw InvalidInputException(
        "lance_vector_search requires refine_factor > 0");
  }
  result->refine_factor =
      has_refine_factor ? NumericCast<uint64_t>(refine_factor_val) : 0;

  auto ef_named = input.named_parameters.find("ef");
  if (ef_named != input.named_parameters.end() && !ef_named->second.IsNull()) {
    auto ef_val =
        ef_named->second.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (ef_val <= 0) {
      throw InvalidInputException("lance_vector_search requires ef > 0");
    }
    result->ef = NumericCast<uint64_t>(ef_val);
  }
  result->distance_type = ParseDistanceType(input, "lance_vector_search");

  auto prefilter_named = input.named_parameters.find("prefilter");
  if (prefilter_named != input.named_parameters.end() &&
      !prefilter_named->second.IsNull()) {
    result->prefilter =
        prefilter_named->second.DefaultCastAs(LogicalType::BOOLEAN)
            .GetValue<bool>();
  }
  auto use_index_named = input.named_parameters.find("use_index");
  if (use_index_named != input.named_parameters.end() &&
      !use_index_named->second.IsNull()) {
    result->use_index =
        use_index_named->second.DefaultCastAs(LogicalType::BOOLEAN)
            .GetValue<bool>();
  }

  auto version = BindSearchVersion(input);
  auto target = ResolveSearchDataset(context, input.inputs[0],
                                     "lance_vector_search", version.get());
  auto table = target.table;
  if (table && result->query.token_width) {
    throw InvalidInputException("lance_vector_search multi-vector queries "
                                "require a dataset path or URI");
  }
  if (table && table->IsNamespaceBacked()) {
    if (result->query.is_uint8 && !version) {
      throw InvalidInputException(
          "lance_vector_search UINT8 query vectors require a dataset path, "
          "URI or attached table with a supported explicit version");
    }
    result->vector_column = RequireNamespaceSearchColumn(
        *table, result->vector_column, "lance_vector_search", "vector_column");
    if (TryBindCatalogSearch(context, target, version.get(),
                             UseNamespaceSearch(context, *table, version.get()),
                             {"_distance"}, *result, names, return_types)) {
      return std::move(result);
    }
  }

  if (!result->namespace_filter.empty() &&
      !(table && table->IsNamespaceBacked())) {
    throw InvalidInputException(
        "lance_vector_search filter parameter is only supported for "
        "namespace-backed tables");
  }

  result->dataset_entry =
      OpenSearchDataset(context, target, version.get(), result->file_path,
                        result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;

  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  auto *schema_handle = lance_get_knn_schema(
      result->dataset, result->vector_column.c_str(), result->query.knn_query(),
      result->k, result->nprobes, result->refine_factor, result->ef,
      result->distance_type.empty() ? nullptr : result->distance_type.c_str(),
      result->prefilter ? 1 : 0, result->use_index ? 1 : 0);
  if (!schema_handle) {
    throw IOException("Failed to get Lance KNN schema: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  if (lance_schema_to_arrow(schema_handle, &result->schema_root.arrow_schema) !=
      0) {
    lance_free_schema(schema_handle);
    throw IOException(
        "Failed to export Lance KNN schema to Arrow C Data Interface" +
        LanceFormatErrorSuffix());
  }
  lance_free_schema(schema_handle);
  auto schema_coercion =
      LanceCoerceArrowSchemaForDuckDB(&result->schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root.arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = std::move(schema_coercion.json_columns);
  result->rowid_index =
      ExposeSearchColumns(result->names, result->arrow_table.GetNames(),
                          result->types, names, return_types);
  return std::move(result);
}

static unique_ptr<GlobalTableFunctionState>
LanceKnnInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceKnnBindData>();
  auto state = make_uniq_base<GlobalTableFunctionState, LanceKnnGlobalState>();
  auto &global = state->Cast<LanceKnnGlobalState>();

  global.with_row_id = ResolveSearchColumnIds(
      input.column_ids, bind_data.rowid_index, global.column_ids);
  if (bind_data.namespace_backed) {
    global.pinned_dataset = GetSearchPinnedDataset(context, bind_data.target,
                                                   bind_data.namespace_config);
  } else {
    global.pinned_dataset = GetNativeSearchDataset(context, bind_data.target,
                                                   bind_data.namespace_config);
  }
  if (global.pinned_dataset) {
    PopulatePinnedSearchSchema(
        context,
        lance_get_knn_schema(
            global.pinned_dataset->Handle(), bind_data.vector_column.c_str(),
            bind_data.query.knn_query(), bind_data.k, bind_data.nprobes,
            bind_data.refine_factor, bind_data.ef,
            bind_data.distance_type.empty() ? nullptr
                                            : bind_data.distance_type.c_str(),
            bind_data.prefilter ? 1 : 0, bind_data.use_index ? 1 : 0),
        "lance_vector_search", bind_data.target.identifier, bind_data.names,
        bind_data.types, global.column_ids, global.pinned_schema_root,
        global.pinned_arrow_table);
  }
  global.projection_ids = input.projection_ids;
  global.native_columns.reserve(global.column_ids.size());
  for (auto col_id : global.column_ids) {
    if (col_id < bind_data.names.size()) {
      global.native_columns.push_back(bind_data.names[col_id]);
    }
  }
  if (!input.projection_ids.empty()) {
    global.scanned_types.reserve(global.column_ids.size());
    for (auto col_id : global.column_ids) {
      if (col_id >= bind_data.types.size()) {
        throw IOException("Invalid column id in projection");
      }
      global.scanned_types.push_back(bind_data.types[col_id]);
    }
  }

  // Filters on `_rowid` resolve to its Lance column like any other column.
  // Runtime join filters are left out: applying them as a search prefilter
  // would change which rows enter the top-k, so they stay in `input.filters`
  // and DuckDB evaluates them on the search's output instead.
  TableFunctionInitInput resolved_input(input.bind_data, global.column_ids,
                                        input.projection_ids, input.filters,
                                        input.sample_options, input.op);
  auto table_filters = BuildLanceTableFilterIRParts(
      bind_data.names, bind_data.types, bind_data.json_columns, resolved_input,
      {LanceFilterLayout::StandaloneSearch}, false, true);
  if (bind_data.prefilter && !table_filters.all_prefilterable_filters_pushed) {
    throw InvalidInputException("lance_vector_search requires filter pushdown "
                                "for prefilterable columns when "
                                "prefilter=true");
  }

  bool has_table_filter_parts = !table_filters.parts.empty();
  auto filter_parts = std::move(table_filters.parts);
  if (!bind_data.lance_pushed_filter_ir_parts.empty()) {
    filter_parts.reserve(filter_parts.size() +
                         bind_data.lance_pushed_filter_ir_parts.size());
    for (auto &part : bind_data.lance_pushed_filter_ir_parts) {
      filter_parts.push_back(part);
    }
  }

  string filter_ir_msg;
  if (!filter_parts.empty()) {
    if (!TryEncodeLanceFilterIRMessage(filter_parts, filter_ir_msg)) {
      filter_ir_msg.clear();
    }
    global.lance_filter_ir = std::move(filter_ir_msg);
  }
  if (bind_data.prefilter && has_table_filter_parts &&
      global.lance_filter_ir.empty()) {
    throw IOException("Failed to encode Lance filter IR");
  }
  global.filter_pushed_down = !table_filters.has_runtime_filters &&
                              table_filters.all_filters_pushed &&
                              !global.lance_filter_ir.empty();
  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceKnnLocalInit(ExecutionContext &context, TableFunctionInitInput &input,
                  GlobalTableFunctionState *global_state) {
  auto &bind_data = input.bind_data->Cast<LanceKnnBindData>();
  auto &global = global_state->Cast<LanceKnnGlobalState>();

  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result = make_uniq<LanceKnnLocalState>(std::move(chunk), context.client);
  result->column_ids = global.column_ids;
  result->filters = input.filters.get();
  result->global_state = &global;
  result->filter_pushed_down = global.filter_pushed_down;
  if (global.CanRemoveFilterColumns()) {
    result->all_columns.Initialize(context.client, global.scanned_types);
  }

  if (bind_data.namespace_backed && !global.pinned_dataset) {
    vector<LogicalType> types;
    for (auto col_id : global.column_ids) {
      types.push_back(bind_data.types[col_id]);
    }
    result->namespace_result = make_uniq<LanceNamespaceResult>(
        global.native_columns, std::move(types));
    vector<const char *> option_key_ptrs;
    vector<const char *> option_value_ptrs;
    vector<const char *> column_ptrs;
    LanceNamespaceQueryConfig config;
    FillLanceNamespaceQueryConfig(
        bind_data.namespace_config, bind_data.k, bind_data.prefilter,
        bind_data.namespace_filter, global.native_columns, option_key_ptrs,
        option_value_ptrs, column_ptrs, config);
    LanceNamespaceVectorSearchOptions options;
    options.vector_column = bind_data.vector_column.c_str();
    options.query_values = bind_data.query.float32_data();
    options.query_len = bind_data.query.size();
    options.nprobes = bind_data.nprobes;
    options.refine_factor = bind_data.refine_factor;
    options.ef = bind_data.ef;
    options.distance_type = bind_data.distance_type.empty()
                                ? nullptr
                                : bind_data.distance_type.c_str();
    options.use_index = bind_data.use_index ? 1 : 0;
    options.with_row_id = global.with_row_id ? 1 : 0;
    result->stream = CreateLanceSearchStreamWithFallback(
        global, *result, bind_data.prefilter,
        [&](const uint8_t *ir, size_t ir_len) {
          return lance_create_namespace_vector_search_stream(&config, &options,
                                                             ir, ir_len);
        });
    if (!result->stream) {
      throw IOException("Failed to create Lance namespace vector search "
                        "stream" +
                        LanceFormatErrorSuffix());
    }
    return std::move(result);
  }

  auto *dataset = global.pinned_dataset ? global.pinned_dataset->Handle()
                                        : bind_data.dataset;
  vector<const char *> native_column_ptrs;
  native_column_ptrs.reserve(global.native_columns.size());
  for (auto &name : global.native_columns) {
    native_column_ptrs.push_back(name.c_str());
  }
  result->stream = CreateLanceSearchStreamWithFallback(
      global, *result, bind_data.prefilter,
      [&](const uint8_t *ir, size_t ir_len) {
        return lance_create_knn_stream_ir(
            dataset, bind_data.vector_column.c_str(),
            bind_data.query.knn_query(), bind_data.k, bind_data.nprobes,
            bind_data.refine_factor, bind_data.ef,
            bind_data.distance_type.empty() ? nullptr
                                            : bind_data.distance_type.c_str(),
            native_column_ptrs.empty() ? nullptr : native_column_ptrs.data(),
            native_column_ptrs.size(), ir, ir_len,
            bind_data.namespace_filter.empty()
                ? nullptr
                : bind_data.namespace_filter.c_str(),
            bind_data.prefilter ? 1 : 0, bind_data.use_index ? 1 : 0);
      });
  if (!result->stream) {
    throw IOException("Failed to create Lance KNN stream" +
                      LanceFormatErrorSuffix());
  }

  return std::move(result);
}

static bool LanceKnnLoadNextBatch(LanceKnnLocalState &local_state) {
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

  if (local_state.namespace_result) {
    local_state.namespace_result->SetBatch(local_state, exported);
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

static void LanceKnnFunc(ClientContext &context, TableFunctionInput &data,
                         DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceKnnBindData>();
  auto &global_state = data.global_state->Cast<LanceKnnGlobalState>();
  auto &local_state = data.local_state->Cast<LanceKnnLocalState>();
  auto &arrow_columns = global_state.pinned_dataset
                            ? global_state.pinned_arrow_table.GetColumns()
                            : bind_data.arrow_table.GetColumns();

  while (true) {
    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceKnnLoadNextBatch(local_state)) {
        return;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);

    if (global_state.CanRemoveFilterColumns()) {
      local_state.all_columns.Reset();
      local_state.all_columns.SetChildCardinality(output_size);
      if (local_state.namespace_result) {
        local_state.namespace_result->Scan(local_state,
                                           local_state.all_columns);
      } else {
        ArrowTableFunction::ArrowToDuckDB(local_state, arrow_columns,
                                          local_state.all_columns, false);
      }
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters,
                           local_state.all_columns, local_state.filter_sel);
      }
      output.ReferenceColumns(local_state.all_columns,
                              global_state.projection_ids);
    } else {
      output.SetChildCardinality(output_size);
      if (local_state.namespace_result) {
        local_state.namespace_result->Scan(local_state, output);
      } else {
        ArrowTableFunction::ArrowToDuckDB(local_state, arrow_columns, output,
                                          false);
      }
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters, output,
                           local_state.filter_sel);
      }
    }

    if (output.size() == 0) {
      output.Reset();
      continue;
    }
    output.Verify();
    return;
  }
}

// EXPLAIN can inspect a dataset already opened to obtain the catalog schema.
// Formatting a metadata-only binding does not need to acquire storage access.
template <class BIND_DATA>
static void *SearchExplainDataset(InsertionOrderPreservingMap<string> &result,
                                  const BIND_DATA &data) {
  auto &binding = data.namespace_config.read_binding;
  if (data.namespace_backed || !binding || data.dataset) {
    return data.dataset;
  }
  lock_guard<mutex> guard(binding->native_lock);
  if (binding->native_dataset) {
    result["Lance Bind Plan Snapshot"] =
        "registered version " + to_string(binding->version);
    return binding->native_dataset->Handle();
  }
  return nullptr;
}

template <class BIND_DATA>
static void
AddSearchSnapshotMetrics(InsertionOrderPreservingMap<string> &result,
                         const BIND_DATA &data, bool executing) {
  auto &binding = data.namespace_config.read_binding;
  if (data.namespace_backed || !binding || !binding->managed) {
    result["Lance Dataset Cache Hit"] =
        data.dataset_cache_hit ? "true" : "false";
    return;
  }
  if (!executing) {
    result["Lance Native Snapshot"] = "selected at execution";
    return;
  }
  lock_guard<mutex> guard(binding->native_lock);
  if (binding->current_search) {
    result["Lance Native Snapshot"] = "current dataset";
    result["Lance Dataset Cache Hit"] =
        binding->current_search_cache_hit ? "true" : "false";
  } else {
    result["Lance Native Snapshot"] =
        "registered version " + to_string(binding->version);
  }
}

static InsertionOrderPreservingMap<string>
LanceKnnToString(TableFunctionToStringInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceKnnBindData>();

  result["Lance Path"] = bind_data.file_path;
  result["Lance Search Backend"] =
      bind_data.namespace_backed ? "namespace_query_table" : "dataset_scan";
  result["Lance Vector Column"] = bind_data.vector_column;
  result["Lance K"] = to_string(bind_data.k);
  result["Lance Nprobes"] = to_string(bind_data.nprobes);
  result["Lance Refine Factor"] = to_string(bind_data.refine_factor);
  result["Lance Ef"] = to_string(bind_data.ef);
  if (!bind_data.distance_type.empty()) {
    result["Lance Distance Type"] = bind_data.distance_type;
  }
  result["Lance Query Dim"] = to_string(bind_data.query.dimension());
  result["Lance Prefilter"] = bind_data.prefilter ? "true" : "false";
  result["Lance Use Index"] = bind_data.use_index ? "true" : "false";
  result["Lance Explain Verbose"] =
      bind_data.explain_verbose ? "true" : "false";
  AddSearchSnapshotMetrics(result, bind_data, false);
  if (!bind_data.namespace_filter.empty()) {
    result["Lance Namespace Filter"] = bind_data.namespace_filter;
  }

  result["Lance Pushed Filter Parts"] =
      to_string(bind_data.lance_pushed_filter_ir_parts.size());
  string filter_ir_msg;
  if (!bind_data.lance_pushed_filter_ir_parts.empty()) {
    TryEncodeLanceFilterIRMessage(bind_data.lance_pushed_filter_ir_parts,
                                  filter_ir_msg);
  }
  result["Lance Filter IR Bytes (Bind)"] = to_string(filter_ir_msg.size());

  auto *dataset = SearchExplainDataset(result, bind_data);
  if (!dataset) {
    return result;
  }

  string plan;
  string error;
  if (TryLanceExplainKnn(
          dataset, bind_data.vector_column, bind_data.query, nullptr,
          bind_data.k, bind_data.nprobes, bind_data.refine_factor, bind_data.ef,
          bind_data.distance_type,
          filter_ir_msg.empty() ? nullptr : &filter_ir_msg,
          bind_data.namespace_filter, bind_data.prefilter, bind_data.use_index,
          bind_data.explain_verbose, plan, error)) {
    result["Lance Plan (Bind)"] = plan;
  } else if (!error.empty()) {
    result["Lance Plan Error (Bind)"] = error;
  }

  return result;
}

static void LanceKnnGetMetrics(TableFunctionGetMetricsInput &input) {
  InsertionOrderPreservingMap<string> result;
  auto &bind_data = input.bind_data->Cast<LanceKnnBindData>();
  auto &global_state = input.global_state->Cast<LanceKnnGlobalState>();
  auto *dataset = global_state.pinned_dataset
                      ? global_state.pinned_dataset->Handle()
                      : bind_data.dataset;

  result["Lance Path"] = bind_data.file_path;
  result["Lance Search Backend"] =
      dataset ? "dataset_scan" : "namespace_query_table";
  result["Lance Vector Column"] = bind_data.vector_column;
  result["Lance K"] = to_string(bind_data.k);
  result["Lance Nprobes"] = to_string(bind_data.nprobes);
  result["Lance Refine Factor"] = to_string(bind_data.refine_factor);
  result["Lance Ef"] = to_string(bind_data.ef);
  if (!bind_data.distance_type.empty()) {
    result["Lance Distance Type"] = bind_data.distance_type;
  }
  result["Lance Query Dim"] = to_string(bind_data.query.dimension());
  result["Lance Prefilter"] = bind_data.prefilter ? "true" : "false";
  result["Lance Use Index"] = bind_data.use_index ? "true" : "false";
  result["Lance Explain Verbose"] =
      bind_data.explain_verbose ? "true" : "false";
  AddSearchSnapshotMetrics(result, bind_data, true);
  if (!bind_data.namespace_filter.empty()) {
    result["Lance Namespace Filter"] = bind_data.namespace_filter;
  }

  result["Lance Filter Pushed Down"] =
      global_state.filter_pushed_down ? "true" : "false";
  result["Lance Filter Pushdown Fallbacks"] =
      to_string(global_state.filter_pushdown_fallbacks.load());
  result["Lance Filter IR Bytes"] =
      to_string(global_state.lance_filter_ir.size());

  result["Lance Record Batches"] =
      to_string(global_state.record_batches.load());
  result["Lance Record Batch Rows"] =
      to_string(global_state.record_batch_rows.load());
  result["Lance Rows Out"] = to_string(global_state.lines_read.load());

  // A namespace query has no local dataset handle, so there is no plan to
  // explain, but the pushdown metrics above are still meaningful.
  if (!dataset) {
    input.operator_metrics.SetExtraInfo(std::move(result));
    return;
  }

  if (!global_state.explain_computed.load()) {
    std::lock_guard<std::mutex> guard(global_state.explain_mutex);
    if (!global_state.explain_computed.load()) {
      string plan;
      string error;
      // After a filter pushdown fallback the stream ran without the filter.
      const bool use_filter =
          !global_state.lance_filter_ir.empty() &&
          global_state.filter_pushdown_fallbacks.load() == 0;
      auto ok = TryLanceExplainKnn(
          dataset, bind_data.vector_column, bind_data.query,
          &global_state.native_columns, bind_data.k, bind_data.nprobes,
          bind_data.refine_factor, bind_data.ef, bind_data.distance_type,
          use_filter ? &global_state.lance_filter_ir : nullptr,
          bind_data.namespace_filter, bind_data.prefilter, bind_data.use_index,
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

static void RegisterLanceVectorSearch(ExtensionLoader &loader) {
  auto configure = [](TableFunction &fun) {
    fun.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
      // Preserve the input value so a fractional version cannot round to an
      // adjacent snapshot before the bind function sees it.
      options.Add("version", LogicalType::ANY);
      options.Add("k", LogicalType::BIGINT);
      options.Add("nprobs", LogicalType::BIGINT);
      options.Add("refine_factor", LogicalType::BIGINT);
      options.Add("ef", LogicalType::BIGINT);
      options.Add("distance_type", LogicalType::VARCHAR);
      options.Add("prefilter", LogicalType::BOOLEAN);
      options.Add("use_index", LogicalType::BOOLEAN);
      options.Add("explain_verbose", LogicalType::BOOLEAN);
      options.Add("filter", LogicalType::VARCHAR);
    });
    fun.projection_pushdown = true;
    fun.filter_pushdown = true;
    fun.filter_prune = true;
    fun.pushdown_expression = LancePushdownExpression;
    fun.pushdown_complex_filter = LancePushdownComplexFilter;
    fun.get_virtual_columns = LanceSearchGetVirtualColumns;
    fun.to_string = LanceKnnToString;
    fun.get_metrics = LanceKnnGetMetrics;
  };

  TableFunction search_f32("lance_vector_search",
                           {LogicalType::VARCHAR, LogicalType::VARCHAR,
                            LogicalType::LIST(LogicalType::FLOAT)},
                           LanceKnnFunc, LanceSearchVectorBind,
                           LanceKnnInitGlobal, LanceKnnLocalInit);
  configure(search_f32);
  loader.RegisterFunction(search_f32);

  TableFunction search_f64("lance_vector_search",
                           {LogicalType::VARCHAR, LogicalType::VARCHAR,
                            LogicalType::LIST(LogicalType::DOUBLE)},
                           LanceKnnFunc, LanceSearchVectorBind,
                           LanceKnnInitGlobal, LanceKnnLocalInit);
  configure(search_f64);
  loader.RegisterFunction(search_f64);

  TableFunction search_u8("lance_vector_search",
                          {LogicalType::VARCHAR, LogicalType::VARCHAR,
                           LogicalType::LIST(LogicalType::UTINYINT)},
                          LanceKnnFunc, LanceSearchVectorBind,
                          LanceKnnInitGlobal, LanceKnnLocalInit);
  configure(search_u8);
  loader.RegisterFunction(search_u8);

  for (const auto &type : {LogicalType::FLOAT, LogicalType::DOUBLE}) {
    TableFunction multi("lance_vector_search",
                        {LogicalType::VARCHAR, LogicalType::VARCHAR,
                         LogicalType::LIST(LogicalType::LIST(type))},
                        LanceKnnFunc, LanceSearchVectorBind, LanceKnnInitGlobal,
                        LanceKnnLocalInit);
    configure(multi);
    loader.RegisterFunction(multi);
  }
}

// --- FTS / hybrid search ---

enum class LanceSearchMode : uint8_t { Fts = 0, Hybrid = 1 };

struct LanceSearchBindData : public TableFunctionData {
  LanceSearchMode mode = LanceSearchMode::Fts;

  string file_path;
  bool prefilter = false;
  bool namespace_backed = false;
  LanceNamespaceTableConfig namespace_config;
  string namespace_filter;
  //! The searched table, for GetSearchPinnedDataset
  LanceDatasetReference target{string(), false};

  // FTS mode
  string text_column;
  string query;
  //! `query` (FTS) or `text_query` (hybrid) is a Lance FtsQuery in its JSON
  //! form, and `text_column` is unused
  bool structured_query = false;

  // Hybrid mode
  string vector_column;
  LanceQueryVector vector_query;
  string text_query;
  uint64_t nprobes = 0;
  uint64_t refine_factor = 0;
  uint64_t ef = 0;
  string distance_type;
  bool use_index = true;
  float alpha = 0.5F;
  uint32_t oversample_factor = 4;

  uint64_t k = 10;

  shared_ptr<LanceDatasetCacheEntry> dataset_entry;
  void *dataset = nullptr;
  bool dataset_cache_hit = false;
  ArrowSchemaWrapper schema_root;
  ArrowTableSchema arrow_table;
  vector<string> names;
  vector<LogicalType> types;
  vector<string> json_columns;
  //! Index of `_rowid` in names and types (see ExposeSearchColumns)
  idx_t rowid_index = DConstants::INVALID_INDEX;

  vector<string> lance_pushed_filter_ir_parts;

  // Pins a dataset handle checked out at bind time; force a rebind per
  // execution so prepared statements observe external commits (see
  // LanceScanBindData::SupportStatementCache).
  bool SupportStatementCache() const override { return false; }

  //! The text_column argument of the FFI search calls
  const char *TextColumnArg() const {
    return structured_query ? nullptr : text_column.c_str();
  }

  idx_t PhysicalColumnCount() const {
    return rowid_index - (mode == LanceSearchMode::Hybrid ? 3 : 1);
  }

  LanceFilterColumns FilterColumns() const {
    if (mode == LanceSearchMode::Hybrid) {
      return {LanceFilterLayout::HybridSearch, PhysicalColumnCount()};
    }
    return {LanceFilterLayout::StandaloneSearch};
  }

  LanceHybridQuery HybridQuery() const {
    return {vector_column.c_str(),
            vector_query.knn_query(),
            TextColumnArg(),
            text_query.c_str(),
            k,
            nprobes,
            refine_factor,
            ef,
            distance_type.empty() ? nullptr : distance_type.c_str(),
            static_cast<uint8_t>(prefilter),
            static_cast<uint8_t>(use_index),
            oversample_factor};
  }
};

struct LanceSearchGlobalState : public GlobalTableFunctionState {
  vector<string> hybrid_plans;
  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};
  string lance_filter_ir;
  bool filter_pushed_down = false;
  std::atomic<idx_t> filter_pushdown_fallbacks{0};

  //! Scanned column ids, with `_rowid` resolved to the bind data's index
  vector<column_t> column_ids;
  bool with_row_id = false;
  //! Set when a namespace-backed search reads its statement's pinned dataset
  shared_ptr<LanceDatasetCacheEntry> pinned_dataset;
  ArrowSchemaWrapper pinned_schema_root;
  ArrowTableSchema pinned_arrow_table;
  vector<idx_t> projection_ids;
  vector<LogicalType> scanned_types;
  vector<string> native_columns;

  std::atomic<bool> explain_computed{false};
  string explain_plan;
  string explain_error;
  std::mutex explain_mutex;

  idx_t MaxThreads() const override { return 1; }
  bool CanRemoveFilterColumns() const { return !projection_ids.empty(); }
};

struct LanceSearchLocalState : public ArrowScanLocalState {
  explicit LanceSearchLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                                 ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context),
        filter_sel(STANDARD_VECTOR_SIZE) {}

  void *stream = nullptr;
  unique_ptr<LanceNamespaceResult> namespace_result;
  LanceSearchGlobalState *global_state = nullptr;
  bool filter_pushed_down = false;
  SelectionVector filter_sel;

  ~LanceSearchLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
  }
};

static bool LanceSearchLoadNextBatch(ClientContext &context,
                                     LanceSearchLocalState &local_state,
                                     const LanceSearchBindData &bind_data,
                                     LanceSearchGlobalState &global) {
  if (!local_state.stream) {
    if (bind_data.namespace_backed && !global.pinned_dataset) {
      vector<const char *> option_key_ptrs;
      vector<const char *> option_value_ptrs;
      vector<const char *> column_ptrs;
      LanceNamespaceQueryConfig config;
      FillLanceNamespaceQueryConfig(
          bind_data.namespace_config, bind_data.k, bind_data.prefilter,
          bind_data.namespace_filter, global.native_columns, option_key_ptrs,
          option_value_ptrs, column_ptrs, config);
      LanceNamespaceFtsSearchOptions options;
      options.text_column = bind_data.TextColumnArg();
      options.query = bind_data.query.c_str();
      options.with_row_id = global.with_row_id ? 1 : 0;
      local_state.stream = CreateLanceSearchStreamWithFallback(
          global, local_state, bind_data.prefilter,
          [&](const uint8_t *ir, size_t ir_len) {
            return lance_create_namespace_fts_search_stream(&config, &options,
                                                            ir, ir_len);
          });
      if (!local_state.stream) {
        throw IOException("Failed to create Lance namespace FTS stream" +
                          LanceFormatErrorSuffix());
      }
    } else {
      auto *dataset = global.pinned_dataset ? global.pinned_dataset->Handle()
                                            : bind_data.dataset;
      vector<const char *> native_column_ptrs;
      native_column_ptrs.reserve(global.native_columns.size());
      for (auto &name : global.native_columns) {
        native_column_ptrs.push_back(name.c_str());
      }
      LanceStringList plans{};
      local_state.stream = CreateLanceSearchStreamWithFallback(
          global, local_state, bind_data.prefilter,
          [&](const uint8_t *ir, size_t ir_len) -> void * {
            if (bind_data.mode == LanceSearchMode::Fts) {
              return lance_create_fts_stream_ir(
                  dataset, bind_data.TextColumnArg(), bind_data.query.c_str(),
                  bind_data.k,
                  native_column_ptrs.empty() ? nullptr
                                             : native_column_ptrs.data(),
                  native_column_ptrs.size(), ir, ir_len,
                  bind_data.namespace_filter.empty()
                      ? nullptr
                      : bind_data.namespace_filter.c_str(),
                  bind_data.prefilter ? 1 : 0);
            }
            auto *out_plans =
                QueryProfiler::Get(context).IsEnabled() ? &plans : nullptr;
            return lance_create_hybrid_stream_ir(
                dataset, bind_data.HybridQuery(),
                native_column_ptrs.empty() ? nullptr
                                           : native_column_ptrs.data(),
                native_column_ptrs.size(), ir, ir_len, bind_data.alpha,
                out_plans);
          });
      if (!local_state.stream) {
        throw IOException("Failed to create Lance search stream" +
                          LanceFormatErrorSuffix());
      }
      if (plans.count) {
        auto executed = LanceConsumeStringList(plans);
        std::lock_guard<std::mutex> guard(global.explain_mutex);
        global.hybrid_plans = std::move(executed);
      }
    }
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

  if (local_state.namespace_result) {
    local_state.namespace_result->SetBatch(local_state, exported);
  }

  local_state.global_state->record_batches.fetch_add(1);
  auto rows = NumericCast<idx_t>(new_chunk->arrow_array.length);
  local_state.global_state->record_batch_rows.fetch_add(rows);

  local_state.chunk = std::move(new_chunk);
  local_state.Reset();
  return true;
}

static unique_ptr<FunctionData> LanceFtsBind(ClientContext &context,
                                             TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types,
                                             vector<Identifier> &names) {
  // lance_fts(path, text_column, query), or lance_fts(path, query) with query
  // a Lance FtsQuery in its JSON form.
  const bool structured_query = input.inputs.size() == 2;
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException("lance_fts requires a dataset root path");
  }
  if (!structured_query && input.inputs[1].IsNull()) {
    throw InvalidInputException("lance_fts requires a non-null text_column");
  }
  if (input.inputs.back().IsNull()) {
    throw InvalidInputException("lance_fts requires a non-null query");
  }

  auto result = make_uniq<LanceSearchBindData>();
  result->mode = LanceSearchMode::Fts;
  result->structured_query = structured_query;
  if (!structured_query) {
    result->text_column = input.inputs[1].GetValue<string>();
  }
  result->query = input.inputs.back().GetValue<string>();
  result->namespace_filter = ParseOptionalNamedString(input, "filter");

  int64_t k_val = 10;
  auto k_named = input.named_parameters.find("k");
  if (k_named != input.named_parameters.end() && !k_named->second.IsNull()) {
    k_val =
        k_named->second.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
  }
  if (k_val <= 0) {
    throw InvalidInputException("lance_fts requires k > 0");
  }
  result->k = NumericCast<uint64_t>(k_val);

  auto prefilter_named = input.named_parameters.find("prefilter");
  if (prefilter_named != input.named_parameters.end() &&
      !prefilter_named->second.IsNull()) {
    result->prefilter =
        prefilter_named->second.DefaultCastAs(LogicalType::BOOLEAN)
            .GetValue<bool>();
  }

  auto version = BindSearchVersion(input);
  auto target = ResolveSearchDataset(context, input.inputs[0], "lance_fts",
                                     version.get());
  auto table = target.table;
  if (table && table->IsNamespaceBacked()) {
    if (!structured_query) {
      result->text_column = RequireNamespaceSearchColumn(
          *table, result->text_column, "lance_fts", "text_column");
    }
    if (TryBindCatalogSearch(context, target, version.get(),
                             UseNamespaceSearch(context, *table, version.get()),
                             {"_score"}, *result, names, return_types)) {
      return std::move(result);
    }
  }

  if (!result->namespace_filter.empty() &&
      !(table && table->IsNamespaceBacked())) {
    throw InvalidInputException(
        "lance_fts filter parameter is only supported for namespace-backed "
        "tables");
  }

  result->dataset_entry =
      OpenSearchDataset(context, target, version.get(), result->file_path,
                        result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;

  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  auto *schema_handle = lance_get_fts_schema(
      result->dataset, result->TextColumnArg(), result->query.c_str(),
      result->k, result->prefilter ? 1 : 0);
  if (!schema_handle) {
    throw IOException("Failed to get Lance FTS schema: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  if (lance_schema_to_arrow(schema_handle, &result->schema_root.arrow_schema) !=
      0) {
    lance_free_schema(schema_handle);
    throw IOException(
        "Failed to export Lance FTS schema to Arrow C Data Interface" +
        LanceFormatErrorSuffix());
  }
  lance_free_schema(schema_handle);
  auto schema_coercion =
      LanceCoerceArrowSchemaForDuckDB(&result->schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root.arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = std::move(schema_coercion.json_columns);
  result->rowid_index =
      ExposeSearchColumns(result->names, result->arrow_table.GetNames(),
                          result->types, names, return_types);
  return std::move(result);
}

static unique_ptr<FunctionData>
LanceHybridBind(ClientContext &context, TableFunctionBindInput &input,
                vector<LogicalType> &return_types, vector<Identifier> &names) {
  // lance_hybrid_search(path, vector_column, vector, text_column, text), or
  // lance_hybrid_search(path, vector_column, vector, text) with text a Lance
  // FtsQuery in its JSON form.
  const bool structured_query = input.inputs.size() == 4;
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException(
        "lance_hybrid_search requires a dataset root path");
  }
  if (input.inputs[1].IsNull()) {
    throw InvalidInputException(
        "lance_hybrid_search requires a non-null vector_column");
  }
  if (input.inputs[2].IsNull()) {
    throw InvalidInputException(
        "lance_hybrid_search requires a non-null query vector");
  }
  if (!structured_query && input.inputs[3].IsNull()) {
    throw InvalidInputException(
        "lance_hybrid_search requires a non-null text_column");
  }
  if (input.inputs.back().IsNull()) {
    throw InvalidInputException(
        "lance_hybrid_search requires a non-null query");
  }

  auto result = make_uniq<LanceSearchBindData>();
  result->mode = LanceSearchMode::Hybrid;
  result->vector_column = input.inputs[1].GetValue<string>();
  result->vector_query =
      ParseQueryVector(input.inputs[2], "lance_hybrid_search");
  auto version = BindSearchVersion(input);
  auto target = ResolveSearchDataset(context, input.inputs[0],
                                     "lance_hybrid_search", version.get());
  if (!version && target.table && target.table->IsNamespaceBacked() &&
      result->vector_query.is_uint8) {
    throw InvalidInputException(
        "lance_hybrid_search UINT8 query vectors require a dataset path, "
        "URI or attached table with a supported explicit version");
  }
  result->structured_query = structured_query;
  if (!structured_query) {
    result->text_column = input.inputs[3].GetValue<string>();
  }
  result->text_query = input.inputs.back().GetValue<string>();

  int64_t k_val = 10;
  auto k_named = input.named_parameters.find("k");
  if (k_named != input.named_parameters.end() && !k_named->second.IsNull()) {
    k_val =
        k_named->second.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
  }
  if (k_val <= 0) {
    throw InvalidInputException("lance_hybrid_search requires k > 0");
  }
  result->k = NumericCast<uint64_t>(k_val);

  bool has_nprobes = false;
  int64_t nprobes_val = 0;
  auto nprobes_named = input.named_parameters.find("nprobs");
  if (nprobes_named != input.named_parameters.end() &&
      !nprobes_named->second.IsNull()) {
    has_nprobes = true;
    nprobes_val = nprobes_named->second.DefaultCastAs(LogicalType::BIGINT)
                      .GetValue<int64_t>();
  }
  if (has_nprobes && nprobes_val <= 0) {
    throw InvalidInputException("lance_hybrid_search requires nprobs > 0");
  }
  result->nprobes = has_nprobes ? NumericCast<uint64_t>(nprobes_val) : 0;

  bool has_refine_factor = false;
  int64_t refine_factor_val = 0;
  auto refine_factor_named = input.named_parameters.find("refine_factor");
  if (refine_factor_named != input.named_parameters.end() &&
      !refine_factor_named->second.IsNull()) {
    has_refine_factor = true;
    refine_factor_val =
        refine_factor_named->second.DefaultCastAs(LogicalType::BIGINT)
            .GetValue<int64_t>();
  }
  if (has_refine_factor && refine_factor_val <= 0) {
    throw InvalidInputException(
        "lance_hybrid_search requires refine_factor > 0");
  }
  result->refine_factor =
      has_refine_factor ? NumericCast<uint64_t>(refine_factor_val) : 0;

  auto ef_named = input.named_parameters.find("ef");
  if (ef_named != input.named_parameters.end() && !ef_named->second.IsNull()) {
    auto ef_val =
        ef_named->second.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (ef_val <= 0) {
      throw InvalidInputException("lance_hybrid_search requires ef > 0");
    }
    result->ef = NumericCast<uint64_t>(ef_val);
  }
  result->distance_type = ParseDistanceType(input, "lance_hybrid_search");

  auto prefilter_named = input.named_parameters.find("prefilter");
  if (prefilter_named != input.named_parameters.end() &&
      !prefilter_named->second.IsNull()) {
    result->prefilter =
        prefilter_named->second.DefaultCastAs(LogicalType::BOOLEAN)
            .GetValue<bool>();
  }
  if (!result->prefilter) {
    // Filtering either candidate stream would change the fused top-k.
    input.table_function.filter_pushdown = false;
    input.table_function.pushdown_complex_filter = nullptr;
  }
  auto use_index_named = input.named_parameters.find("use_index");
  if (use_index_named != input.named_parameters.end() &&
      !use_index_named->second.IsNull()) {
    result->use_index =
        use_index_named->second.DefaultCastAs(LogicalType::BOOLEAN)
            .GetValue<bool>();
  }

  auto alpha_named = input.named_parameters.find("alpha");
  if (alpha_named != input.named_parameters.end() &&
      !alpha_named->second.IsNull()) {
    result->alpha =
        alpha_named->second.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
  }
  auto oversample_named = input.named_parameters.find("oversample_factor");
  if (oversample_named != input.named_parameters.end() &&
      !oversample_named->second.IsNull()) {
    auto v = oversample_named->second.DefaultCastAs(LogicalType::INTEGER)
                 .GetValue<int32_t>();
    if (v > 0) {
      result->oversample_factor = NumericCast<uint32_t>(v);
    }
  }

  if (TryBindCatalogSearch(context, target, version.get(), false,
                           {"_distance", "_score", "_hybrid_score"}, *result,
                           names, return_types)) {
    return std::move(result);
  }
  result->dataset_entry =
      OpenSearchDataset(context, target, version.get(), result->file_path,
                        result->dataset_cache_hit);
  result->dataset =
      result->dataset_entry ? result->dataset_entry->Handle() : nullptr;
  if (!result->dataset) {
    throw IOException("Failed to open Lance dataset: " + result->file_path +
                      LanceFormatErrorSuffix());
  }

  auto *schema_handle = lance_get_hybrid_schema(result->dataset);
  if (!schema_handle) {
    throw IOException("Failed to get Lance hybrid schema: " +
                      result->file_path + LanceFormatErrorSuffix());
  }

  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  if (lance_schema_to_arrow(schema_handle, &result->schema_root.arrow_schema) !=
      0) {
    lance_free_schema(schema_handle);
    throw IOException(
        "Failed to export Lance hybrid schema to Arrow C Data Interface" +
        LanceFormatErrorSuffix());
  }
  lance_free_schema(schema_handle);
  auto schema_coercion =
      LanceCoerceArrowSchemaForDuckDB(&result->schema_root.arrow_schema);
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  result->names =
      LanceArrowPhysicalFieldNames(result->schema_root.arrow_schema);
  result->types = result->arrow_table.GetTypes();
  result->json_columns = std::move(schema_coercion.json_columns);
  result->rowid_index =
      ExposeSearchColumns(result->names, result->arrow_table.GetNames(),
                          result->types, names, return_types);
  return std::move(result);
}

static void
LanceSearchPushdownComplexFilter(ClientContext &, LogicalGet &get,
                                 FunctionData *bind_data,
                                 vector<unique_ptr<Expression>> &filters) {
  if (!bind_data || filters.empty()) {
    return;
  }
  auto &search_bind = bind_data->Cast<LanceSearchBindData>();
  string unencodable;
  if (!CollectLancePushedFilterIRParts(
          get, search_bind.names, search_bind.types, search_bind.json_columns,
          search_bind.FilterColumns(), filters,
          search_bind.lance_pushed_filter_ir_parts, unencodable) &&
      search_bind.prefilter) {
    throw InvalidInputException(
        "%s: predicate %s cannot be pushed to Lance as a required prefilter; "
        "rewrite the predicate or set prefilter := false to filter after "
        "top-k",
        search_bind.mode == LanceSearchMode::Fts ? "lance_fts"
                                                 : "lance_hybrid_search",
        unencodable);
  }
}

static unique_ptr<GlobalTableFunctionState>
LanceSearchInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceSearchBindData>();
  auto state =
      make_uniq_base<GlobalTableFunctionState, LanceSearchGlobalState>();
  auto &global = state->Cast<LanceSearchGlobalState>();

  global.with_row_id = ResolveSearchColumnIds(
      input.column_ids, bind_data.rowid_index, global.column_ids);
  if (bind_data.namespace_backed) {
    global.pinned_dataset = GetSearchPinnedDataset(context, bind_data.target,
                                                   bind_data.namespace_config);
  } else {
    global.pinned_dataset = GetNativeSearchDataset(context, bind_data.target,
                                                   bind_data.namespace_config);
  }
  if (global.pinned_dataset) {
    PopulatePinnedSearchSchema(
        context,
        bind_data.mode == LanceSearchMode::Hybrid
            ? lance_get_hybrid_schema(global.pinned_dataset->Handle())
            : lance_get_fts_schema(global.pinned_dataset->Handle(),
                                   bind_data.TextColumnArg(),
                                   bind_data.query.c_str(), bind_data.k,
                                   bind_data.prefilter ? 1 : 0),
        bind_data.mode == LanceSearchMode::Hybrid ? "lance_hybrid_search"
                                                  : "lance_fts",
        bind_data.file_path, bind_data.names, bind_data.types,
        global.column_ids, global.pinned_schema_root,
        global.pinned_arrow_table);
  }
  global.projection_ids = input.projection_ids;
  const auto native_column_count = bind_data.mode == LanceSearchMode::Hybrid
                                       ? bind_data.PhysicalColumnCount()
                                       : bind_data.names.size();
  global.native_columns.reserve(global.column_ids.size());
  for (auto col_id : global.column_ids) {
    if (col_id < native_column_count) {
      global.native_columns.push_back(bind_data.names[col_id]);
    }
  }
  if (!input.projection_ids.empty()) {
    global.scanned_types.reserve(global.column_ids.size());
    for (auto col_id : global.column_ids) {
      if (col_id >= bind_data.types.size()) {
        throw IOException("Invalid column id in projection");
      }
      global.scanned_types.push_back(bind_data.types[col_id]);
    }
  }

  // Filters on `_rowid` resolve to its Lance column like any other column.
  // Runtime join filters are left out: applying them as a search prefilter
  // would change which rows enter the top-k, so they stay in `input.filters`
  // and DuckDB evaluates them on the search's output instead.
  TableFunctionInitInput resolved_input(input.bind_data, global.column_ids,
                                        input.projection_ids, input.filters,
                                        input.sample_options, input.op);
  auto table_filters = BuildLanceTableFilterIRParts(
      bind_data.names, bind_data.types, bind_data.json_columns, resolved_input,
      bind_data.FilterColumns(), false, true);
  if (bind_data.prefilter && !table_filters.all_prefilterable_filters_pushed) {
    auto function_name = bind_data.mode == LanceSearchMode::Fts
                             ? "lance_fts"
                             : "lance_hybrid_search";
    throw InvalidInputException(string(function_name) +
                                " requires filter pushdown for prefilterable "
                                "columns when prefilter=true");
  }

  bool has_table_filter_parts = !table_filters.parts.empty();
  auto filter_parts = std::move(table_filters.parts);
  if (!bind_data.lance_pushed_filter_ir_parts.empty()) {
    filter_parts.reserve(filter_parts.size() +
                         bind_data.lance_pushed_filter_ir_parts.size());
    for (auto &part : bind_data.lance_pushed_filter_ir_parts) {
      filter_parts.push_back(part);
    }
  }

  string filter_ir_msg;
  if (!filter_parts.empty()) {
    if (!TryEncodeLanceFilterIRMessage(filter_parts, filter_ir_msg)) {
      filter_ir_msg.clear();
    }
    global.lance_filter_ir = std::move(filter_ir_msg);
  }
  if (bind_data.prefilter && has_table_filter_parts &&
      global.lance_filter_ir.empty()) {
    throw IOException("Failed to encode Lance filter IR");
  }
  global.filter_pushed_down = !table_filters.has_runtime_filters &&
                              table_filters.all_filters_pushed &&
                              !global.lance_filter_ir.empty();
  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceSearchLocalInit(ExecutionContext &context, TableFunctionInitInput &input,
                     GlobalTableFunctionState *global_state) {
  auto &global = global_state->Cast<LanceSearchGlobalState>();
  auto &bind_data = input.bind_data->Cast<LanceSearchBindData>();

  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result =
      make_uniq<LanceSearchLocalState>(std::move(chunk), context.client);
  result->column_ids = global.column_ids;
  result->filters = input.filters.get();
  result->global_state = &global;
  result->filter_pushed_down = global.filter_pushed_down;
  if (bind_data.namespace_backed && !global.pinned_dataset) {
    vector<LogicalType> types;
    for (auto col_id : global.column_ids) {
      types.push_back(bind_data.types[col_id]);
    }
    result->namespace_result = make_uniq<LanceNamespaceResult>(
        global.native_columns, std::move(types));
  }
  if (global.CanRemoveFilterColumns()) {
    result->all_columns.Initialize(context.client, global.scanned_types);
  }
  return std::move(result);
}

static void LanceSearchFunc(ClientContext &context, TableFunctionInput &data,
                            DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceSearchBindData>();
  auto &global_state = data.global_state->Cast<LanceSearchGlobalState>();
  auto &local_state = data.local_state->Cast<LanceSearchLocalState>();
  auto &arrow_columns = global_state.pinned_dataset
                            ? global_state.pinned_arrow_table.GetColumns()
                            : bind_data.arrow_table.GetColumns();

  while (true) {
    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceSearchLoadNextBatch(context, local_state, bind_data,
                                    global_state)) {
        return;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);

    if (global_state.CanRemoveFilterColumns()) {
      local_state.all_columns.Reset();
      local_state.all_columns.SetChildCardinality(output_size);
      if (local_state.namespace_result) {
        local_state.namespace_result->Scan(local_state,
                                           local_state.all_columns);
      } else {
        ArrowTableFunction::ArrowToDuckDB(local_state, arrow_columns,
                                          local_state.all_columns, false);
      }
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters,
                           local_state.all_columns, local_state.filter_sel);
      }
      output.ReferenceColumns(local_state.all_columns,
                              global_state.projection_ids);
    } else {
      output.SetChildCardinality(output_size);
      if (local_state.namespace_result) {
        local_state.namespace_result->Scan(local_state, output);
      } else {
        ArrowTableFunction::ArrowToDuckDB(local_state, arrow_columns, output,
                                          false);
      }
      local_state.chunk_offset += output_size;
      if (local_state.filters && !local_state.filter_pushed_down) {
        ApplyDuckDBFilters(context, *local_state.filters, output,
                           local_state.filter_sel);
      }
    }

    if (output.size() == 0) {
      output.Reset();
      continue;
    }
    output.Verify();
    return;
  }
}

static InsertionOrderPreservingMap<string>
LanceSearchBindToString(const LanceSearchBindData &bind_data,
                        bool executing = false) {
  InsertionOrderPreservingMap<string> result;
  result["Lance Path"] = bind_data.file_path;
  result["Lance Search Backend"] =
      bind_data.namespace_backed ? "namespace_query_table" : "dataset_scan";
  result["Lance Search Mode"] =
      bind_data.mode == LanceSearchMode::Fts ? "fts" : "hybrid";
  result["Lance K"] = to_string(bind_data.k);
  result["Lance Prefilter"] = bind_data.prefilter ? "true" : "false";
  AddSearchSnapshotMetrics(result, bind_data, executing);
  if (!bind_data.namespace_filter.empty()) {
    result["Lance Namespace Filter"] = bind_data.namespace_filter;
  }

  if (bind_data.mode == LanceSearchMode::Fts) {
    if (!bind_data.structured_query) {
      result["Lance Text Column"] = bind_data.text_column;
    }
    result["Lance Query"] = bind_data.query;
  } else {
    result["Lance Vector Column"] = bind_data.vector_column;
    if (!bind_data.structured_query) {
      result["Lance Text Column"] = bind_data.text_column;
    }
    result["Lance Vector Query Dim"] =
        to_string(bind_data.vector_query.dimension());
    result["Lance Text Query"] = bind_data.text_query;
    result["Lance Nprobes"] = to_string(bind_data.nprobes);
    result["Lance Refine Factor"] = to_string(bind_data.refine_factor);
    result["Lance Ef"] = to_string(bind_data.ef);
    if (!bind_data.distance_type.empty()) {
      result["Lance Distance Type"] = bind_data.distance_type;
    }
    result["Lance Use Index"] = bind_data.use_index ? "true" : "false";
    result["Lance Alpha"] = to_string(bind_data.alpha);
    result["Lance Oversample Factor"] = to_string(bind_data.oversample_factor);
  }

  return result;
}

// Explains the Lance scan that a full-text search's stream runs on `dataset`
// when it reads `columns` with `filter_ir`.
static bool TryLanceExplainFts(void *dataset,
                               const LanceSearchBindData &bind_data,
                               const vector<string> &columns,
                               const string &filter_ir, string &out_plan,
                               string &out_error) {
  vector<const char *> column_ptrs;
  column_ptrs.reserve(columns.size());
  for (auto &name : columns) {
    column_ptrs.push_back(name.c_str());
  }
  auto *plan_ptr = lance_explain_fts_scan_ir(
      dataset, bind_data.TextColumnArg(), bind_data.query.c_str(), bind_data.k,
      column_ptrs.empty() ? nullptr : column_ptrs.data(), column_ptrs.size(),
      filter_ir.empty() ? nullptr
                        : reinterpret_cast<const uint8_t *>(filter_ir.data()),
      filter_ir.size(),
      bind_data.namespace_filter.empty() ? nullptr
                                         : bind_data.namespace_filter.c_str(),
      bind_data.prefilter ? 1 : 0);
  if (!plan_ptr) {
    out_error = LanceConsumeLastError();
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }
  out_plan = plan_ptr;
  lance_free_string(plan_ptr);
  return true;
}

static InsertionOrderPreservingMap<string>
LanceSearchToString(TableFunctionToStringInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceSearchBindData>();
  auto result = LanceSearchBindToString(bind_data);
  auto *dataset = SearchExplainDataset(result, bind_data);
  if (!dataset) {
    return result;
  }

  string filter_ir_msg;
  TryEncodeLanceFilterIRMessage(bind_data.lance_pushed_filter_ir_parts,
                                filter_ir_msg);
  if (bind_data.mode == LanceSearchMode::Hybrid) {
    LanceStringList plans{};
    auto ir = reinterpret_cast<const uint8_t *>(filter_ir_msg.data());
    if (lance_explain_hybrid_scan_ir(dataset, bind_data.HybridQuery(),
                                     filter_ir_msg.empty() ? nullptr : ir,
                                     filter_ir_msg.size(), &plans) == 0) {
      auto pair = LanceConsumeStringList(plans);
      result["Lance Vector Plan (Bind)"] = std::move(pair[0]);
      result["Lance FTS Plan (Bind)"] = std::move(pair[1]);
    } else {
      result["Lance Plan Error (Bind)"] = LanceConsumeLastError();
    }
    return result;
  }
  string plan;
  string error;
  if (TryLanceExplainFts(dataset, bind_data, {}, filter_ir_msg, plan, error)) {
    result["Lance Plan (Bind)"] = plan;
  } else {
    result["Lance Plan Error (Bind)"] = error;
  }
  return result;
}

static void LanceSearchGetMetrics(TableFunctionGetMetricsInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceSearchBindData>();
  auto result = LanceSearchBindToString(bind_data, true);
  auto &global_state = input.global_state->Cast<LanceSearchGlobalState>();

  if (global_state.pinned_dataset) {
    result["Lance Search Backend"] = "dataset_scan";
  }
  result["Lance Filter Pushed Down"] =
      global_state.filter_pushed_down ? "true" : "false";
  result["Lance Filter Pushdown Fallbacks"] =
      to_string(global_state.filter_pushdown_fallbacks.load());
  result["Lance Filter IR Bytes"] =
      to_string(global_state.lance_filter_ir.size());
  result["Lance Record Batches"] =
      to_string(global_state.record_batches.load());
  result["Lance Record Batch Rows"] =
      to_string(global_state.record_batch_rows.load());
  result["Lance Rows Out"] = to_string(global_state.lines_read.load());

  auto *dataset = global_state.pinned_dataset
                      ? global_state.pinned_dataset->Handle()
                      : bind_data.dataset;
  if (bind_data.mode == LanceSearchMode::Fts && dataset) {
    if (!global_state.explain_computed.load()) {
      std::lock_guard<std::mutex> guard(global_state.explain_mutex);
      if (!global_state.explain_computed.load()) {
        // After a filter pushdown fallback the stream ran without the filter.
        const bool use_filter =
            global_state.filter_pushdown_fallbacks.load() == 0;
        TryLanceExplainFts(dataset, bind_data, global_state.native_columns,
                           use_filter ? global_state.lance_filter_ir : string(),
                           global_state.explain_plan,
                           global_state.explain_error);
        global_state.explain_computed.store(true);
      }
    }
    if (!global_state.explain_plan.empty()) {
      result["Lance Plan"] = global_state.explain_plan;
    } else if (!global_state.explain_error.empty()) {
      result["Lance Plan Error"] = global_state.explain_error;
    }
  } else if (bind_data.mode == LanceSearchMode::Hybrid) {
    std::lock_guard<std::mutex> guard(global_state.explain_mutex);
    if (!global_state.hybrid_plans.empty()) {
      result["Lance Vector Plan"] = global_state.hybrid_plans[0];
      result["Lance FTS Plan"] = global_state.hybrid_plans[1];
    }
  }

  input.operator_metrics.SetExtraInfo(std::move(result));
}

static void RegisterLanceFtsSearch(ExtensionLoader &loader) {
  auto configure = [](TableFunction &fun) {
    fun.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
      options.Add("version", LogicalType::ANY);
      options.Add("k", LogicalType::BIGINT);
      options.Add("prefilter", LogicalType::BOOLEAN);
      options.Add("filter", LogicalType::VARCHAR);
    });
    fun.projection_pushdown = true;
    fun.filter_pushdown = true;
    fun.filter_prune = true;
    fun.pushdown_expression = LancePushdownExpression;
    fun.pushdown_complex_filter = LanceSearchPushdownComplexFilter;
    fun.get_virtual_columns = LanceSearchGetVirtualColumns;
    fun.to_string = LanceSearchToString;
    fun.get_metrics = LanceSearchGetMetrics;
  };

  TableFunction fts(
      "lance_fts",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
      LanceSearchFunc, LanceFtsBind, LanceSearchInitGlobal,
      LanceSearchLocalInit);
  configure(fts);
  loader.RegisterFunction(fts);

  TableFunction fts_structured("lance_fts",
                               {LogicalType::VARCHAR, LogicalType::VARCHAR},
                               LanceSearchFunc, LanceFtsBind,
                               LanceSearchInitGlobal, LanceSearchLocalInit);
  configure(fts_structured);
  loader.RegisterFunction(fts_structured);
}

static void RegisterLanceHybridSearch(ExtensionLoader &loader) {
  auto configure = [](TableFunction &fun) {
    fun.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
      options.Add("version", LogicalType::ANY);
      options.Add("k", LogicalType::BIGINT);
      options.Add("nprobs", LogicalType::BIGINT);
      options.Add("refine_factor", LogicalType::BIGINT);
      options.Add("ef", LogicalType::BIGINT);
      options.Add("distance_type", LogicalType::VARCHAR);
      options.Add("prefilter", LogicalType::BOOLEAN);
      options.Add("use_index", LogicalType::BOOLEAN);
      options.Add("alpha", LogicalType::FLOAT);
      options.Add("oversample_factor", LogicalType::INTEGER);
    });
    fun.projection_pushdown = true;
    fun.filter_pushdown = true;
    fun.filter_prune = true;
    fun.pushdown_expression = LancePushdownExpression;
    fun.pushdown_complex_filter = LanceSearchPushdownComplexFilter;
    fun.get_virtual_columns = LanceSearchGetVirtualColumns;
    fun.to_string = LanceSearchToString;
    fun.get_metrics = LanceSearchGetMetrics;
  };

  for (const auto &query_type :
       {LogicalType::LIST(LogicalType::FLOAT),
        LogicalType::LIST(LogicalType::DOUBLE),
        LogicalType::LIST(LogicalType::UTINYINT),
        LogicalType::LIST(LogicalType::LIST(LogicalType::FLOAT)),
        LogicalType::LIST(LogicalType::LIST(LogicalType::DOUBLE))}) {
    vector<LogicalType> args = {LogicalType::VARCHAR, LogicalType::VARCHAR,
                                query_type, LogicalType::VARCHAR};
    TableFunction structured("lance_hybrid_search", args, LanceSearchFunc,
                             LanceHybridBind, LanceSearchInitGlobal,
                             LanceSearchLocalInit);
    configure(structured);
    loader.RegisterFunction(structured);

    args.push_back(LogicalType::VARCHAR);
    TableFunction text("lance_hybrid_search", args, LanceSearchFunc,
                       LanceHybridBind, LanceSearchInitGlobal,
                       LanceSearchLocalInit);
    configure(text);
    loader.RegisterFunction(text);
  }
}

void RegisterLanceSearch(ExtensionLoader &loader) {
  RegisterLanceVectorSearch(loader);
  RegisterLanceFtsSearch(loader);
  RegisterLanceHybridSearch(loader);
}

} // namespace duckdb
