#include "duckdb.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/arrow/arrow.hpp"
#include "duckdb/common/enums/on_create_conflict.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/index/index_type.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/operator/logical_create_index.hpp"

#include "lance_arrow_compat.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_parser.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"
#include "lance_write_fence.hpp"

#include <atomic>
#include <cstring>

namespace duckdb {

// --- Utilities ---

// DuckDB deduplicates case-insensitive column names, so the catalog name of a
// column can differ from its Lance field. Resolve the leading segment by its
// catalog position and keep nested segments, which are native field names.
static vector<string>
ResolveTableIndexFieldSegments(const LanceTableEntry &table,
                               vector<string> segments) {
  if (segments.empty()) {
    return segments;
  }
  const auto &columns = table.GetColumns();
  for (auto &column : columns.Logical()) {
    if (StringUtil::CIEquals(column.Name().GetIdentifierName(), segments[0])) {
      segments[0] = table.PhysicalColumnName(column.StorageOid());
      break;
    }
  }
  return segments;
}

// --- Lance index metadata listing (SHOW INDEXES / PRAGMA / system table) ---

struct LanceIndexListBindData final : public TableFunctionData {
  LanceDatasetReference target;
  bool with_coverage = false;
  ArrowSchemaWrapper schema_root;
  ArrowTableSchema arrow_table;
};

struct LanceIndexListGlobalState final : public GlobalTableFunctionState {
  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};

  idx_t MaxThreads() const override { return 1; }
};

struct LanceIndexListLocalState final : public ArrowScanLocalState {
  explicit LanceIndexListLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                                    ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context) {}

  void *stream = nullptr;
  LanceIndexListGlobalState *global_state = nullptr;

  ~LanceIndexListLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
  }
};

static unique_ptr<FunctionData>
BindIndexListSchema(ClientContext &context, LanceDatasetReference target,
                    bool with_coverage, vector<LogicalType> &return_types,
                    vector<Identifier> &names) {
  auto result = make_uniq<LanceIndexListBindData>();
  result->target = std::move(target);
  result->with_coverage = with_coverage;
  auto *schema_handle = lance_get_index_list_schema(with_coverage);
  if (!schema_handle) {
    throw IOException("Failed to get Lance index list schema" +
                      LanceFormatErrorSuffix());
  }
  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  LanceExportSchema(
      schema_handle, result->schema_root.arrow_schema,
      "Failed to export Lance index list schema to Arrow C Data Interface");
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  for (const auto &name : result->arrow_table.GetNames()) {
    names.emplace_back(name);
  }
  return_types = result->arrow_table.GetTypes();
  return std::move(result);
}

static LanceTableEntry &LookupIndexTable(ClientContext &context,
                                         const QualifiedName &name) {
  // DuckDB's TABLE_ENTRY lookup also returns views.
  auto &entry = LookupLanceDDLTarget(context, name);
  auto *table = dynamic_cast<LanceTableEntry *>(&entry);
  if (!table) {
    throw BinderException("Index target must be an attached Lance table");
  }
  return *table;
}

static unique_ptr<GlobalTableFunctionState>
LanceIndexListInitGlobal(ClientContext &, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceIndexListBindData>();
  auto state =
      make_uniq_base<GlobalTableFunctionState, LanceIndexListGlobalState>();
  (void)bind_data;
  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceIndexListInitLocal(ExecutionContext &context,
                        TableFunctionInitInput &input,
                        GlobalTableFunctionState *global_state) {
  auto &global = global_state->Cast<LanceIndexListGlobalState>();
  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result =
      make_uniq<LanceIndexListLocalState>(std::move(chunk), context.client);
  result->column_ids = input.column_ids;
  result->global_state = &global;
  auto &bind = input.bind_data->Cast<LanceIndexListBindData>();
  shared_ptr<LanceDatasetCacheEntry> pinned;
  void *pending = nullptr;
  auto target = ResolveLanceIndexTarget(context.client, bind.target);
  if (target.table && !context.client.transaction.IsAutoCommit()) {
    pending = LanceGetPendingIndex(context.client, target.table->catalog,
                                   bind.target.identifier, pinned);
  }
  if (!pinned) {
    string display_uri;
    auto handle = target.Open(context.client, display_uri);
    if (!handle) {
      throw IOException("Failed to open Lance dataset: " + display_uri +
                        LanceFormatErrorSuffix());
    }
    pinned = make_shared_ptr<LanceDatasetCacheEntry>(LanceDatasetHandle(handle),
                                                     display_uri);
  }
  result->stream = lance_create_index_list_stream(pinned->Handle(), pending,
                                                  bind.with_coverage);
  if (!result->stream) {
    throw IOException("Failed to open Lance index list stream" +
                      LanceFormatErrorSuffix());
  }
  return std::move(result);
}

static bool LanceIndexListLoadNextBatch(LanceIndexListLocalState &local_state,
                                        LanceIndexListGlobalState &global) {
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

  global.record_batches.fetch_add(1);
  auto rows = NumericCast<idx_t>(new_chunk->arrow_array.length);
  global.record_batch_rows.fetch_add(rows);

  local_state.chunk = std::move(new_chunk);
  local_state.chunk_offset = 0;
  local_state.Reset();
  return true;
}

static void LanceIndexListFunc(ClientContext &context, TableFunctionInput &data,
                               DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceIndexListBindData>();
  auto &global_state = data.global_state->Cast<LanceIndexListGlobalState>();
  auto &local_state = data.local_state->Cast<LanceIndexListLocalState>();

  while (true) {
    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceIndexListLoadNextBatch(local_state, global_state)) {
        return;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);

    output.SetChildCardinality(output_size);
    // The Lance index list stream always returns all columns (no projection
    // pushdown), so we must map DuckDB projection column ids to Arrow children.
    ArrowTableFunction::ArrowToDuckDB(
        local_state, bind_data.arrow_table.GetColumns(), output,
        /*arrow_scan_is_projected=*/false);
    local_state.chunk_offset += output_size;

    if (output.size() == 0) {
      continue;
    }
    output.Verify();
    return;
  }
}

// --- Internal DDL table functions ---

struct LanceIndexDdlBindData final : public FunctionData {
  LanceDatasetReference target;
  string index_name;
  LanceIndexColumn column;
  string index_type;
  string params_json;
  bool replace = false;
  bool train = true;
  // IF NOT EXISTS on CREATE INDEX, IF EXISTS on DROP INDEX.
  bool if_clause = false;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceIndexDdlBindData>(*this);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceIndexDdlBindData>();
    return target == other.target && index_name == other.index_name &&
           column == other.column && index_type == other.index_type &&
           params_json == other.params_json && replace == other.replace &&
           train == other.train && if_clause == other.if_clause;
  }
};

// Carry the typed index plan directly from LanceIndexPlan to the binder.
// Prepared statements retain neither credentials nor catalog pointers.
struct LanceIndexInfo final : public TableFunctionInfo {
  LanceIndexDdlBindData ddl;
  bool with_coverage = false;
};

struct LanceIndexDdlGlobalState final : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<FunctionData>
LanceIndexDdlBind(ClientContext &, TableFunctionBindInput &input,
                  vector<LogicalType> &return_types,
                  vector<Identifier> &names) {
  return_types = {LogicalType::BIGINT};
  names = {"Count"};
  return input.info->Cast<LanceIndexInfo>().ddl.Copy();
}

static unique_ptr<FunctionData>
LanceIndexListBind(ClientContext &context, TableFunctionBindInput &input,
                   vector<LogicalType> &return_types,
                   vector<Identifier> &names) {
  const auto &info = input.info->Cast<LanceIndexInfo>();
  return BindIndexListSchema(context, info.ddl.target, info.with_coverage,
                             return_types, names);
}

static unique_ptr<GlobalTableFunctionState>
LanceIndexDdlInitGlobal(ClientContext &, TableFunctionInitInput &) {
  return make_uniq<LanceIndexDdlGlobalState>();
}

struct LancePrewarmIndexData final : public TableFunctionData {
  string dataset_path;
  string index_name;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LancePrewarmIndexData>(*this);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LancePrewarmIndexData>();
    return dataset_path == other.dataset_path && index_name == other.index_name;
  }
};

static unique_ptr<FunctionData>
LancePrewarmIndexBind(ClientContext &, TableFunctionBindInput &input,
                      vector<LogicalType> &return_types,
                      vector<Identifier> &names) {
  for (auto &arg : input.inputs) {
    if (arg.IsNull() || StringValue::Get(arg).empty() ||
        StringValue::Get(arg).find('\0') != string::npos) {
      throw InvalidInputException(
          "lance_prewarm_index requires a non-empty "
          "dataset path and index name without NUL bytes");
    }
  }
  auto result = make_uniq<LancePrewarmIndexData>();
  result->dataset_path = input.inputs[0].GetValue<string>();
  result->index_name = input.inputs[1].GetValue<string>();
  names = {"success"};
  return_types = {LogicalType::BOOLEAN};
  return std::move(result);
}

static void LancePrewarmIndex(ClientContext &context, TableFunctionInput &data,
                              DataChunk &output) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  auto &bind = data.bind_data->Cast<LancePrewarmIndexData>();
  auto dataset = LanceGetOrOpenDatasetEntry(context, bind.dataset_path);
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + bind.dataset_path +
                      LanceFormatErrorSuffix());
  }
  LanceInterruptScope interrupt_scope(context);
  if (lance_dataset_prewarm_index(dataset->Handle(), bind.index_name.c_str()) !=
      0) {
    auto error = LanceTakeError();
    context.BlockingInterruptCheck();
    constexpr int32_t INDEX_NOT_FOUND = 67; // rust/error.rs
    if (error.code == INDEX_NOT_FOUND) {
      throw CatalogException("Failed to prewarm Lance index" +
                             LanceFormatErrorSuffix(error));
    }
    throw IOException("Failed to prewarm Lance index" +
                      LanceFormatErrorSuffix(error));
  }
  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
}

template <class MUTATION>
static void ExecuteIndexMutation(ClientContext &context,
                                 optional_ptr<LanceTableEntry> table,
                                 const string &path, const char *operation,
                                 MUTATION mutate) {
  const bool stage = table && !context.transaction.IsAutoCommit();
  if (stage) {
    LanceRejectWriteAfterPendingWrite(context, *table, LanceWriteKind::INDEX);
  }
  auto cache_key = table ? LanceBuildDatasetCacheKeyForTable(context, *table)
                         : LanceBuildPathDatasetCacheKey(context, path);
  auto write_ticket = LanceAcquireWriteTicket(
      context, cache_key, table != nullptr,
      table ? LanceFencePhysicalUriForTable(context, *table)
            : LanceFencePhysicalUriForPath(context, path));
  string uri = path;
  auto *handle = table ? LanceOpenDatasetForTable(context, *table, uri)
                       : LanceOpenDataset(context, path);
  if (!handle) {
    throw IOException("Failed to open Lance dataset: " + uri +
                      LanceFormatErrorSuffix());
  }
  auto dataset =
      make_shared_ptr<LanceDatasetCacheEntry>(LanceDatasetHandle(handle), uri);
  void *raw = nullptr;
  LanceInterruptScope interrupt_scope(context);
  auto status = mutate(handle, stage ? &raw : nullptr);
  LanceTransaction pending(raw);
  if (status == 1) {
    // IF [NOT] EXISTS did not create a version or a pending write.
    return;
  }
  if (stage) {
    if (status != 0 || !pending) {
      auto error = LanceTakeError();
      context.BlockingInterruptCheck();
      throw IOException("Failed to %s Lance index%s", operation,
                        LanceFormatErrorSuffix(error));
    }
    RegisterLancePinnedTransaction(context, *table, std::move(dataset),
                                   std::move(pending), LanceWriteKind::INDEX,
                                   std::move(write_ticket));
    return;
  }
  auto error = LanceFinishPublication(context, cache_key, status);
  if (!error.empty()) {
    LanceThrowPublicationError(
        context,
        StringUtil::Format("Failed to %s Lance index%s", operation, error));
  }
}

static void CreateLanceIndex(ClientContext &context,
                             optional_ptr<LanceTableEntry> table,
                             const string &path, const string &name,
                             const string &column, const string &type,
                             const string &params, bool replace, bool train,
                             bool if_clause) {
  const char *field = column.c_str();
  ExecuteIndexMutation(
      context, table, path, "create", [&](void *dataset, void **pending) {
        return lance_dataset_create_index(
            dataset, name.empty() ? nullptr : name.c_str(), &field, 1,
            type.c_str(), params.empty() ? nullptr : params.c_str(), replace,
            train, if_clause, pending);
      });
}

static void LanceCreateIndexFunc(ClientContext &context,
                                 TableFunctionInput &data, DataChunk &) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  const auto &bind = data.bind_data->Cast<LanceIndexDdlBindData>();
  auto resolved = ResolveLanceIndexTarget(context, bind.target);
  string column;
  if (bind.column.parsed) {
    auto segments = resolved.table ? ResolveTableIndexFieldSegments(
                                         *resolved.table, bind.column.segments)
                                   : bind.column.segments;
    column = FormatLanceFieldPath(segments);
  } else {
    column = bind.column.raw;
  }
  CreateLanceIndex(context, resolved.table, resolved.path, bind.index_name,
                   column, bind.index_type, bind.params_json, bind.replace,
                   bind.train, bind.if_clause);
}

static void LanceDropIndexFunc(ClientContext &context, TableFunctionInput &data,
                               DataChunk &) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  const auto &bind = data.bind_data->Cast<LanceIndexDdlBindData>();
  auto resolved = ResolveLanceIndexTarget(context, bind.target);
  ExecuteIndexMutation(context, resolved.table, resolved.path, "drop",
                       [&](void *dataset, void **pending) {
                         return lance_dataset_drop_index(
                             dataset, bind.index_name.c_str(), bind.if_clause,
                             pending);
                       });
}

// --- DuckDB CREATE INDEX integration (ON attached Lance tables) ---

static bool ValueToBoolOrThrow(const Value &value, const string &key) {
  if (value.IsNull()) {
    throw BinderException("WITH " + key + " cannot be NULL");
  }
  switch (value.type().id()) {
  case LogicalTypeId::BOOLEAN:
    return value.GetValue<bool>();
  case LogicalTypeId::TINYINT:
    return value.GetValue<int8_t>() != 0;
  case LogicalTypeId::SMALLINT:
    return value.GetValue<int16_t>() != 0;
  case LogicalTypeId::INTEGER:
    return value.GetValue<int32_t>() != 0;
  case LogicalTypeId::BIGINT:
    return value.GetValue<int64_t>() != 0;
  case LogicalTypeId::UTINYINT:
    return value.GetValue<uint8_t>() != 0;
  case LogicalTypeId::USMALLINT:
    return value.GetValue<uint16_t>() != 0;
  case LogicalTypeId::UINTEGER:
    return value.GetValue<uint32_t>() != 0;
  case LogicalTypeId::UBIGINT:
    return value.GetValue<uint64_t>() != 0;
  case LogicalTypeId::VARCHAR: {
    auto v = StringUtil::Lower(value.GetValue<string>());
    if (v == "true" || v == "1") {
      return true;
    }
    if (v == "false" || v == "0") {
      return false;
    }
    throw BinderException("WITH " + key + " must be a boolean");
  }
  default:
    throw BinderException("WITH " + key + " must be a boolean");
  }
}

static string ValueToStringOrThrow(const Value &value, const string &key) {
  if (value.IsNull()) {
    throw BinderException("WITH " + key + " cannot be NULL");
  }
  if (value.type().id() != LogicalTypeId::VARCHAR) {
    throw BinderException("WITH " + key + " must be a string");
  }
  return value.GetValue<string>();
}

static void AppendJsonValue(string &json, const Value &value) {
  if (value.IsNull()) {
    json += "null";
    return;
  }
  switch (value.type().id()) {
  case LogicalTypeId::BOOLEAN:
    json += value.GetValue<bool>() ? "true" : "false";
    return;
  case LogicalTypeId::TINYINT:
  case LogicalTypeId::SMALLINT:
  case LogicalTypeId::INTEGER:
  case LogicalTypeId::BIGINT:
  case LogicalTypeId::UTINYINT:
  case LogicalTypeId::USMALLINT:
  case LogicalTypeId::UINTEGER:
  case LogicalTypeId::UBIGINT:
  case LogicalTypeId::FLOAT:
  case LogicalTypeId::DOUBLE:
  case LogicalTypeId::DECIMAL:
    json += value.ToString();
    return;
  case LogicalTypeId::VARCHAR: {
    json += "\"";
    json += EscapeLegacyLanceJsonString(value.GetValue<string>());
    json += "\"";
    return;
  }
  default:
    json += "\"";
    json += EscapeLegacyLanceJsonString(value.ToString());
    json += "\"";
    return;
  }
}

static void BuildLanceParamsJsonFromDuckdbWithOptions(
    const case_insensitive_map_t<Value> &options, bool &out_replace,
    bool &out_train, string &out_params_json) {
  out_replace = false;
  out_train = true;
  out_params_json.clear();

  bool has_raw_params_json = false;
  string raw_params_json;
  vector<pair<string, Value>> passthrough;
  passthrough.reserve(options.size());

  for (auto &kv : options) {
    auto key_lower = StringUtil::Lower(kv.first);
    if (key_lower == "replace") {
      out_replace = ValueToBoolOrThrow(kv.second, "replace");
      continue;
    }
    if (key_lower == "train") {
      out_train = ValueToBoolOrThrow(kv.second, "train");
      continue;
    }
    if (key_lower == "retrain") {
      throw BinderException("CREATE INDEX does not accept retrain");
    }
    if (key_lower == "params") {
      raw_params_json = ValueToStringOrThrow(kv.second, "params");
      has_raw_params_json = true;
      continue;
    }
    passthrough.emplace_back(key_lower, kv.second);
  }

  if (has_raw_params_json) {
    // Mirror the SQL-string path: a raw `params` JSON is authoritative, so a
    // sibling option would be silently dropped. Reject rather than mislead.
    if (!passthrough.empty()) {
      throw BinderException(
          "WITH params cannot be combined with other index options");
    }
    out_params_json = raw_params_json;
    return;
  }

  if (passthrough.empty()) {
    out_params_json.clear();
    return;
  }

  string json = "{";
  bool first = true;
  for (auto &kv : passthrough) {
    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += EscapeLegacyLanceJsonString(kv.first);
    json += "\":";
    AppendJsonValue(json, kv.second);
  }
  json += "}";
  if (json == "{}") {
    out_params_json.clear();
  } else {
    out_params_json = std::move(json);
  }
}

class PhysicalLanceCreateIndex final : public PhysicalOperator {
public:
  static constexpr const PhysicalOperatorType TYPE =
      PhysicalOperatorType::EXTENSION;

  PhysicalLanceCreateIndex(PhysicalPlan &physical_plan,
                           vector<LogicalType> types, LanceTableEntry &table_p,
                           string index_name_p, string column_p,
                           string index_type_p, string params_json_p,
                           bool replace_p, bool train_p, bool if_clause_p,
                           idx_t estimated_cardinality)
      : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                         std::move(types), estimated_cardinality),
        table(table_p), index_name(std::move(index_name_p)),
        column(std::move(column_p)), index_type(std::move(index_type_p)),
        params_json(std::move(params_json_p)), replace(replace_p),
        train(train_p), if_clause(if_clause_p) {}

  SourceResultType GetDataInternal(ExecutionContext &context, DataChunk &,
                                   OperatorSourceInput &input) const override {
    (void)input;
    CreateLanceIndex(context.client, &table, string(), index_name, column,
                     index_type, params_json, replace, train, if_clause);
    return SourceResultType::FINISHED;
  }

  bool IsSource() const override { return true; }

private:
  LanceTableEntry &table;
  string index_name;
  string column;
  string index_type;
  string params_json;
  bool replace;
  bool train;
  bool if_clause;
};

static string GetSingleColumnNameOrThrow(const CreateIndexInfo &info,
                                         const TableCatalogEntry &table) {
  if (info.parsed_expressions.size() != 1) {
    throw NotImplementedException(
        "Lance CREATE INDEX currently supports a single column");
  }
  auto &expr = *info.parsed_expressions[0];
  if (expr.GetExpressionType() != ExpressionType::COLUMN_REF) {
    throw NotImplementedException(
        "Lance CREATE INDEX currently supports a single column");
  }
  auto &col_ref = expr.Cast<ColumnRefExpression>();
  if (col_ref.ColumnNames().empty()) {
    throw InternalException("column ref has no column names");
  }
  vector<string> table_qualifier = {
      table.catalog.GetName().GetIdentifierName(),
      table.ParentSchema().name.GetIdentifierName(),
      table.name.GetIdentifierName()};
  vector<string> column_names;
  column_names.reserve(col_ref.ColumnNames().size());
  for (const auto &ident : col_ref.ColumnNames()) {
    column_names.push_back(ident.GetIdentifierName());
  }
  auto field_path_segments =
      StripMatchingColumnQualifier(column_names, table_qualifier);
  return FormatLanceFieldPath(field_path_segments);
}

static PhysicalOperator &LanceBtreeCreatePlan(PlanIndexInput &input) {
  auto &op = input.op;
  auto &planner = input.planner;

  auto *lance_table = dynamic_cast<LanceTableEntry *>(&op.table);
  if (!lance_table) {
    throw NotImplementedException(
        "BTREE index type is only supported for Lance tables");
  }

  auto column = GetSingleColumnNameOrThrow(*op.info, *lance_table);
  auto index_type = NormalizeLanceIndexType(op.info->index_type);

  bool replace = false;
  bool train = true;
  string params_json;
  BuildLanceParamsJsonFromDuckdbWithOptions(op.info->options, replace, train,
                                            params_json);
  // DuckDB's own IF NOT EXISTS early-out only sees INDEX_ENTRYs in its catalog,
  // and Lance indexes are not registered there, so the clause must reach Rust.
  auto if_clause = op.info->on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT;

  return planner.Make<PhysicalLanceCreateIndex>(
      op.types, *lance_table, op.info->GetIndexName().GetIdentifierName(),
      std::move(column), std::move(index_type), std::move(params_json), replace,
      train, if_clause, op.estimated_cardinality);
}

// --- Parser extension ---

static ParserExtensionPlanResult
LanceIndexPlan(ParserExtensionInfo *, ClientContext &context,
               unique_ptr<ParserExtensionParseData> parse_data_p) {
  auto *parse_data = dynamic_cast<LanceIndexParseData *>(parse_data_p.get());
  if (!parse_data) {
    throw InternalException("LanceIndexPlan received unexpected parse data");
  }

  ParserExtensionPlanResult result;
  auto info = make_shared_ptr<LanceIndexInfo>();
  QualifiedName parsed;
  if (parse_data->target.is_path) {
    if (parse_data->target.dataset_uri.empty()) {
      throw BinderException("dataset uri cannot be empty");
    }
    info->ddl.target = {parse_data->target.dataset_uri, false};
  } else {
    parsed = parse_data->target.table_name;
    if (parsed.Path().empty()) {
      throw ParserException("expected dataset path or table identifier");
    }
    Binder::BindSchemaOrCatalog(context, parsed);
    auto &entry = LookupIndexTable(context, parsed);
    if (parse_data->kind != LanceIndexStmtKind::Show) {
      StatementProperties properties;
      properties.RegisterDBModify(
          entry.ParentCatalog(), context,
          parse_data->kind == LanceIndexStmtKind::Create
              ? DatabaseModificationType::CREATE_INDEX
              : DatabaseModificationType::DROP_CATALOG_ENTRY);
      result.modified_databases = std::move(properties.modified_databases);
    }
    parsed = entry.schema.GetQualifiedName(entry.name);
    info->ddl.target = LanceResolvedDataset{string(), &entry}.Reference();
  }

  switch (parse_data->kind) {
  case LanceIndexStmtKind::Create: {
    if (parse_data->columns.size() != 1) {
      throw NotImplementedException(
          "Lance CREATE INDEX currently supports a single column");
    }
    info->ddl.column = parse_data->columns[0];
    if (info->ddl.target.is_table && info->ddl.column.parsed) {
      vector<string> table_qualifier = {parsed.Catalog().GetIdentifierName(),
                                        parsed.Schema().GetIdentifierName(),
                                        parsed.Name().GetIdentifierName()};
      info->ddl.column.segments = StripMatchingColumnQualifier(
          info->ddl.column.segments, table_qualifier);
    }
    info->ddl.index_name = parse_data->index_name;
    info->ddl.index_type = parse_data->index_type;
    info->ddl.params_json = parse_data->params_json;
    info->ddl.replace = parse_data->replace;
    info->ddl.train = parse_data->train;
    info->ddl.if_clause = parse_data->if_clause;
    result.function =
        TableFunction("__lance_create_index", {}, LanceCreateIndexFunc,
                      LanceIndexDdlBind, LanceIndexDdlInitGlobal);
    result.return_type = StatementReturnType::NOTHING;
    break;
  }
  case LanceIndexStmtKind::Drop: {
    info->ddl.index_name = parse_data->index_name;
    info->ddl.if_clause = parse_data->if_clause;
    result.function =
        TableFunction("__lance_drop_index", {}, LanceDropIndexFunc,
                      LanceIndexDdlBind, LanceIndexDdlInitGlobal);
    result.return_type = StatementReturnType::NOTHING;
    break;
  }
  case LanceIndexStmtKind::Show: {
    info->with_coverage = parse_data->with_coverage;
    result.function = TableFunction(
        "__lance_indexes", {}, LanceIndexListFunc, LanceIndexListBind,
        LanceIndexListInitGlobal, LanceIndexListInitLocal);
    result.function.projection_pushdown = true;
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  }
  default:
    throw InternalException("unknown Lance index statement kind");
  }

  result.function.function_info = std::move(info);
  result.function.verify_serialization = false;
  return result;
}

void RegisterLanceIndex(DBConfig &config, ExtensionLoader &loader) {
  loader.RegisterFunction(TableFunction(
      "lance_prewarm_index", {LogicalType::VARCHAR, LogicalType::VARCHAR},
      LancePrewarmIndex, LancePrewarmIndexBind, LanceIndexDdlInitGlobal));
  ParserExtension extension;
  extension.parse_function = LanceParseIndexTokens;
  extension.plan_function = LanceIndexPlan;
  extension.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(extension));

  // Register DuckDB index types that should route to Lance index DDL when used
  // on tables in ATTACH TYPE LANCE namespaces.
  if (!config.GetIndexTypes().FindByName("BTREE")) {
    IndexType btree;
    btree.name = "BTREE";
    btree.create_plan = LanceBtreeCreatePlan;
    config.GetIndexTypes().RegisterIndexType(btree);
  }
}

} // namespace duckdb
