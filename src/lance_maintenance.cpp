#include "duckdb.hpp"
#include "lance_parser.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/json_document.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/transaction/meta_transaction.hpp"

#include "lance_common.hpp"
#include "lance_config.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"
#include "lance_write.hpp"
#include "lance_write_fence.hpp"

#include <algorithm>
#include <unordered_map>

namespace duckdb {

enum class LanceMaintenanceOp : uint8_t {
  COMPACT = 1,
  CLEANUP = 2,
  OPTIMIZE_INDEX = 3,
  AUTO_CLEANUP = 4,
};

enum class LanceMaintenanceMode { STANDARD, DELETE_UNVERIFIED, DRY_RUN };
static LanceMaintenanceMode GetMaintenanceMode(LanceMaintenanceOp op,
                                               const string &options_json);

struct LanceMaintenanceBindData final : public FunctionData {
  LanceMaintenanceBindData(LanceDatasetReference dataset_ref_p,
                           LanceMaintenanceOp op_p, string options_json_p,
                           string index_name_p)
      : dataset_ref(std::move(dataset_ref_p)), op(op_p),
        options_json(std::move(options_json_p)),
        index_name(std::move(index_name_p)) {}

  LanceDatasetReference dataset_ref;
  LanceMaintenanceOp op;
  string options_json;
  string index_name;
  Identifier write_catalog;
  LanceMaintenanceMode mode = LanceMaintenanceMode::STANDARD;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceMaintenanceBindData>(*this);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceMaintenanceBindData>();
    return dataset_ref == other.dataset_ref && op == other.op &&
           options_json == other.options_json && index_name == other.index_name;
  }
};

struct LanceMaintenanceGlobalState final : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<GlobalTableFunctionState>
LanceMaintenanceInitGlobal(ClientContext &, TableFunctionInitInput &) {
  return make_uniq<LanceMaintenanceGlobalState>();
}

struct LanceMaintenanceState final : public ClientContextState {
  mutex registration_lock;
};

static unique_ptr<GlobalTableFunctionState>
LanceMaintenanceWriteInit(ClientContext &context,
                          TableFunctionInitInput &input) {
  // Use the bound catalog at execution. RegisterDBModify during binding would
  // force a rebind of unqualified prepared targets after USE.
  auto &data = input.bind_data->Cast<LanceMaintenanceBindData>();
  auto &db = Catalog::GetCatalog(context, data.write_catalog).GetAttached();
  if (db.IsReadOnly()) {
    throw TransactionException(
        "Cannot run Lance maintenance on a read-only database");
  }
  // Independent recursive pipelines can schedule on separate workers.
  // Serialize transaction promotion on this connection, never the file I/O.
  auto state = context.registered_state->GetOrCreate<LanceMaintenanceState>(
      "lance_maintenance_state");
  lock_guard<mutex> guard(state->registration_lock);
  context.ActiveTransaction().ModifyDatabase(
      db, DatabaseModificationType::ALTER_TABLE);
  return LanceMaintenanceInitGlobal(context, input);
}

// Keep the resolved target kind in the plan parameters. Rebinding a
// serialized plan must not reinterpret a table name as a relative path.
static LanceResolvedDataset
ResolveMaintenanceTarget(ClientContext &context, const vector<Value> &args,
                         idx_t arity, const string &function_name) {
  if (args.size() != arity && args.size() != arity + 1) {
    throw BinderException("Invalid maintenance target");
  }
  if (!args[0].IsNull() &&
      args[0].GetValue<string>().find('\0') != string::npos) {
    throw BinderException("Lance maintenance target cannot contain a NUL byte");
  }
  if (args.size() == arity) {
    return ResolveLanceMaintenanceString(context, args[0], function_name);
  }
  if (args[0].IsNull() || args.back().IsNull()) {
    throw BinderException("Invalid maintenance target");
  }
  auto name = args[0].GetValue<string>();
  if (name.empty()) {
    throw InvalidInputException(
        function_name + " requires a non-empty dataset path or table name");
  }
  const bool is_table = args.back().GetValue<bool>();
  return ResolveLanceDDLTarget(context, {std::move(name), is_table});
}

struct LanceRefBindData final : public FunctionData {
  LanceDatasetReference table;
  idx_t oid;
  LanceRefChange change;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceRefBindData>(*this);
  }
  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceRefBindData>();
    return table == other.table && oid == other.oid && change == other.change;
  }
};

// Carry the typed ALTER target directly from the parser extension to the
// binder. Prepared statements retain neither credentials nor catalog pointers.
struct LanceRefInfo final : public TableFunctionInfo {
  LanceRefBindData data;
};

static unique_ptr<FunctionData> LanceRefBind(ClientContext &,
                                             TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types,
                                             vector<Identifier> &names) {
  return_types = {LogicalType::BOOLEAN};
  names = {"Success"};
  return input.info->Cast<LanceRefInfo>().data.Copy();
}

static void LanceRefExecute(ClientContext &context, TableFunctionInput &input,
                            DataChunk &) {
  auto &state = input.global_state->Cast<LanceMaintenanceGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  auto &data = input.bind_data->Cast<LanceRefBindData>();
  if (!context.transaction.IsAutoCommit()) {
    throw TransactionException("Lance %s changes require autocommit",
                               data.change.Kind());
  }
  auto target = ResolveLanceDDLTarget(context, data.table);
  auto &table = *target.table;
  if (table.oid != data.oid || !table.IsNamespaceBacked() ||
      !table.NamespaceConfig().IsDirectory()) {
    throw TransactionException(
        "Lance table changed concurrently; retry %s operation",
        data.change.Kind());
  }
  LanceWriteTicketPtr ticket;
  if (data.change.branch) {
    ticket = LanceAcquireWriteTicket(
        context, LanceBuildDatasetCacheKeyForTable(context, table), true,
        LanceFencePhysicalUriForResolved(context, target));
  }
  table.MutateRef(context, data.change);
}

static void ValidateAutoCleanupAge(const string &age) {
  if (HasInvalidLanceOptionControl(age)) {
    throw BinderException(
        "invalid control character in AUTO_CLEANUP older_than");
  }
}

static void ValidateAutoCleanupJSON(const string &json) {
  if (json.find('\0') != string::npos) {
    throw BinderException(
        "Lance maintenance options cannot contain a NUL byte");
  }
  if (std::all_of(json.begin(), json.end(),
                  [](char c) { return StringUtil::CharacterIsSpace(c); })) {
    throw BinderException("AUTO_CLEANUP requires interval and older_than");
  }
  // Escaped keys and string values must be checked after decoding. Reject
  // non-object JSON here as well so positional array deserialization cannot
  // bypass the older_than check. Leave schema validation and duration
  // parsing to the Lance maintenance code.
  JSONParseError error;
  auto doc = JSONDocument::TryParse(json.c_str(), json.size(), error);
  if (doc) {
    auto root = doc->GetRoot();
    if (!root.IsObject()) {
      throw BinderException("AUTO_CLEANUP options must be a JSON object");
    }
    root.IterateObject([&](const string &key, JSONValue value) {
      if (key == "older_than" && value.IsString()) {
        ValidateAutoCleanupAge(value.GetString());
      }
    });
  }
}

static unique_ptr<FunctionData>
LanceMaintenanceBind(ClientContext &context, TableFunctionBindInput &input,
                     vector<LogicalType> &return_types,
                     vector<Identifier> &names, LanceMaintenanceOp op,
                     idx_t expected_inputs, string options_json = {}) {
  auto target = ResolveMaintenanceTarget(context, input.inputs, expected_inputs,
                                         "__lance_maintenance");
  string index_name;
  switch (op) {
  case LanceMaintenanceOp::COMPACT:
  case LanceMaintenanceOp::CLEANUP:
  case LanceMaintenanceOp::AUTO_CLEANUP:
    if (expected_inputs == 2 && !input.inputs[1].IsNull()) {
      options_json = input.inputs[1].GetValue<string>();
      if (op == LanceMaintenanceOp::AUTO_CLEANUP) {
        ValidateAutoCleanupJSON(options_json);
      }
    }
    break;
  case LanceMaintenanceOp::OPTIMIZE_INDEX:
    // A NULL index name optimizes every index of the table.
    if (!input.inputs[1].IsNull()) {
      index_name = input.inputs[1].GetValue<string>();
      if (index_name.empty()) {
        throw BinderException("index_name must be non-empty");
      }
      if (index_name.find('\0') != string::npos) {
        throw BinderException("Lance identifiers cannot contain NUL bytes");
      }
    }
    if (!input.inputs[2].IsNull()) {
      options_json = input.inputs[2].GetValue<string>();
    }
    break;
  default:
    throw InternalException("unknown maintenance op");
  }

  return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR,
                  LogicalType::VARCHAR};
  names = {"Operation", "Target", "MetricsJSON"};
  auto mode = GetMaintenanceMode(op, options_json);
  auto data = make_uniq<LanceMaintenanceBindData>(
      target.Reference(), op, std::move(options_json), std::move(index_name));
  data->mode = mode;
  if (target.table && mode != LanceMaintenanceMode::DRY_RUN) {
    data->write_catalog = target.table->ParentCatalog().GetName();
    // Mutate the transaction before DuckDB dispatches parallel pipelines.
    input.table_function.init_global = LanceMaintenanceWriteInit;
    input.table_function.global_initialization =
        TableFunctionInitialization::INITIALIZE_ON_SCHEDULE;
  }
  return std::move(data);
}

static unique_ptr<FunctionData>
LanceCompactBind(ClientContext &context, TableFunctionBindInput &input,
                 vector<LogicalType> &return_types, vector<Identifier> &names) {
  return LanceMaintenanceBind(context, input, return_types, names,
                              LanceMaintenanceOp::COMPACT, 2);
}

static unique_ptr<FunctionData>
LanceCleanupBind(ClientContext &context, TableFunctionBindInput &input,
                 vector<LogicalType> &return_types, vector<Identifier> &names) {
  return LanceMaintenanceBind(context, input, return_types, names,
                              LanceMaintenanceOp::CLEANUP, 2);
}

static unique_ptr<FunctionData>
LanceOptimizeIndexBind(ClientContext &context, TableFunctionBindInput &input,
                       vector<LogicalType> &return_types,
                       vector<Identifier> &names) {
  return LanceMaintenanceBind(context, input, return_types, names,
                              LanceMaintenanceOp::OPTIMIZE_INDEX, 3);
}

static void LanceMaintenanceFunc(ClientContext &context,
                                 TableFunctionInput &data, DataChunk &output);

optional_ptr<const Identifier>
LanceMaintenanceWriteCatalog(const LogicalGet &get) {
  if (get.function.function != LanceMaintenanceFunc) {
    return nullptr;
  }
  auto &data = get.bind_data->Cast<LanceMaintenanceBindData>();
  return data.write_catalog.empty() ? nullptr : &data.write_catalog;
}

static TableFunction LanceInternalCompactTableFunction() {
  return TableFunction(
      "__lance_compact_files", {LogicalType::VARCHAR, LogicalType::VARCHAR},
      LanceMaintenanceFunc, LanceCompactBind, LanceMaintenanceInitGlobal);
}

static TableFunction LanceInternalCleanupTableFunction() {
  return TableFunction("__lance_cleanup_old_versions",
                       {LogicalType::VARCHAR, LogicalType::VARCHAR},
                       LanceMaintenanceFunc, LanceCleanupBind,
                       LanceMaintenanceInitGlobal);
}

static TableFunction LanceInternalOptimizeIndexTableFunction() {
  return TableFunction(
      "__lance_optimize_index",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
      LanceMaintenanceFunc, LanceOptimizeIndexBind, LanceMaintenanceInitGlobal);
}

// Only a preview is read-only. Of the writes, only delete_unverified needs
// the exclusive cleanup fence. Parse JSON keys (including escapes) as Rust
// does and fence conservatively if parsing fails.
static LanceMaintenanceMode GetMaintenanceMode(LanceMaintenanceOp op,
                                               const string &options_json) {
  if (options_json.find('\0') != string::npos) {
    throw BinderException(
        "Lance maintenance options cannot contain a NUL byte");
  }
  if (op != LanceMaintenanceOp::CLEANUP && op != LanceMaintenanceOp::COMPACT) {
    return LanceMaintenanceMode::STANDARD;
  }
  if (std::all_of(options_json.begin(), options_json.end(),
                  [](char c) { return StringUtil::CharacterIsSpace(c); })) {
    return LanceMaintenanceMode::STANDARD;
  }
  JSONParseError error;
  auto doc =
      JSONDocument::TryParse(options_json.c_str(), options_json.size(), error);
  if (!doc || !doc->GetRoot().IsObject()) {
    return op == LanceMaintenanceOp::CLEANUP
               ? LanceMaintenanceMode::DELETE_UNVERIFIED
               : LanceMaintenanceMode::STANDARD;
  }
  bool delete_unverified = false;
  bool dry_run = false;
  doc->GetRoot().IterateObject([&](const string &key, JSONValue value) {
    if (value.GetType() != JSONValueType::BOOLEAN) {
      return;
    }
    if (op == LanceMaintenanceOp::CLEANUP && key == "delete_unverified") {
      delete_unverified = value.GetBoolean();
    } else if (key == "dry_run") {
      dry_run = value.GetBoolean();
    }
  });
  if (dry_run) {
    return LanceMaintenanceMode::DRY_RUN;
  }
  return delete_unverified ? LanceMaintenanceMode::DELETE_UNVERIFIED
                           : LanceMaintenanceMode::STANDARD;
}

static void LanceMaintenanceFunc(ClientContext &context,
                                 TableFunctionInput &data, DataChunk &output) {
  auto &gstate = data.global_state->Cast<LanceMaintenanceGlobalState>();
  if (gstate.finished) {
    return;
  }
  gstate.finished = true;

  auto &bind_data = data.bind_data->Cast<LanceMaintenanceBindData>();
  // Lance deletes files immediately. Check at execution so prepared and
  // path-based calls cannot remove history inside a transaction either.
  const bool dry_run = bind_data.mode == LanceMaintenanceMode::DRY_RUN;
  // A dataset path has no attached database, so DuckDB's read-only check in
  // ModifyDatabase never sees it (attached targets already failed in
  // LanceMaintenanceWriteInit). Reject before any resolve, fence, ticket or
  // I/O.
  if (!dry_run && context.ActiveTransaction().IsReadOnly()) {
    throw TransactionException(
        "Cannot run Lance maintenance - transaction is launched in read-only "
        "mode");
  }
  if (!context.transaction.IsAutoCommit()) {
    if (bind_data.op == LanceMaintenanceOp::CLEANUP && !dry_run) {
      throw TransactionException(
          "VACUUM LANCE requires autocommit. Use dry_run = true to preview "
          "cleanup inside a transaction.");
    }
    // Lance commits the policy immediately and that commit can already clean
    // up under the new policy, so ROLLBACK restores neither.
    if (bind_data.op == LanceMaintenanceOp::AUTO_CLEANUP) {
      throw TransactionException(
          "AUTO_CLEANUP changes require autocommit: Lance commits the cleanup "
          "policy immediately and ROLLBACK cannot undo it");
    }
  }
  const char *options_ptr =
      bind_data.options_json.empty() ? nullptr : bind_data.options_json.c_str();

  auto target = ResolveLanceDDLTarget(context, bind_data.dataset_ref);
  // Arm before any ticket is reserved, so a cleanup-first test can hold the
  // cleanup ticket deterministically even on the connections that only run a
  // non-destructive cleanup.
  LanceFenceTestCleanupArm(context, target.path);
  // delete_unverified lists data files with no age cutoff, so it would delete
  // the files of a write that has not published its manifest yet. Fence the
  // whole operation against writers of this dataset identity. COMPACT,
  // OPTIMIZE_INDEX and AUTO_CLEANUP also write files before publishing their
  // manifest, so they take the writer side of the same fence.
  const bool destructive_cleanup =
      bind_data.mode == LanceMaintenanceMode::DELETE_UNVERIFIED;
  const bool writes_files =
      bind_data.op == LanceMaintenanceOp::COMPACT ||
      bind_data.op == LanceMaintenanceOp::OPTIMIZE_INDEX ||
      bind_data.op == LanceMaintenanceOp::AUTO_CLEANUP;
  LanceWriteTicketPtr cleanup_ticket;
  LanceWriteTicketPtr write_ticket;
  string cache_key;
  if (!dry_run) {
    cache_key = target.table
                    ? LanceBuildDatasetCacheKeyForTable(context, *target.table)
                    : LanceBuildPathDatasetCacheKey(context, target.path);
    if (destructive_cleanup) {
      auto physical_uri = LanceFencePhysicalUriForResolved(context, target);
      LanceFenceTestCleanupArrive(context, physical_uri);
      cleanup_ticket = LanceAcquireCleanupTicket(
          context, cache_key, target.table != nullptr, physical_uri);
      LanceFenceTestCleanupHold(context, physical_uri);
    } else if (writes_files) {
      write_ticket = LanceAcquireWriteTicket(
          context, cache_key, target.table != nullptr,
          LanceFencePhysicalUriForResolved(context, target));
    }
  }

  string display_uri;
  LanceDatasetHandle dataset(target.Open(context, display_uri));
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }

  int32_t rc = -1;
  const char *metrics_ptr = nullptr;
  string op_name;
  LanceInterruptScope interrupt_scope(context);
  switch (bind_data.op) {
  case LanceMaintenanceOp::COMPACT:
    op_name = "compact";
    rc = lance_dataset_compact_files_with_options(dataset.get(), options_ptr,
                                                  dry_run, &metrics_ptr);
    break;
  case LanceMaintenanceOp::CLEANUP:
    op_name = "cleanup";
    rc = lance_dataset_cleanup_old_versions_with_options(
        dataset.get(), options_ptr, &metrics_ptr);
    break;
  case LanceMaintenanceOp::AUTO_CLEANUP:
    op_name = options_ptr ? "set_auto_cleanup" : "unset_auto_cleanup";
    rc = lance_dataset_set_auto_cleanup(dataset.get(), options_ptr,
                                        &metrics_ptr);
    break;
  case LanceMaintenanceOp::OPTIMIZE_INDEX:
    op_name = "optimize_index";
    rc = lance_dataset_optimize_index_with_options(
        dataset.get(),
        bind_data.index_name.empty() ? nullptr : bind_data.index_name.c_str(),
        options_ptr, &metrics_ptr);
    break;
  default:
    throw InternalException("unknown maintenance op");
  }
  std::unique_ptr<const char, decltype(&lance_free_string)> metrics(
      metrics_ptr, lance_free_string);
  string error;
  if (!dry_run) {
    error = LanceFinishPublication(context, cache_key, rc);
  } else if (rc != 0) {
    error = LanceFormatErrorSuffix();
  }
  if (rc != 0 || !error.empty()) {
    auto message = "Failed to execute Lance maintenance operation '" + op_name +
                   "' on dataset: " + display_uri + error;
    if (dry_run) {
      context.BlockingInterruptCheck();
      throw IOException(message);
    }
    LanceThrowPublicationError(context, message);
  }

  if (target.table && target.table->IsNamespaceBacked()) {
    const auto &relative_uri = target.table->NamespaceConfig().relative_uri;
    if (!relative_uri.empty()) {
      display_uri = relative_uri;
    }
  }
  output.data[0].Append(Value(op_name));
  output.data[1].Append(Value(display_uri));
  output.data[2].Append(Value(metrics ? metrics.get() : "{}"));
}

struct LanceAutoCleanupShowBindData final : public FunctionData {
  LanceAutoCleanupShowBindData(LanceDatasetReference dataset_ref_p)
      : dataset_ref(std::move(dataset_ref_p)) {}

  LanceDatasetReference dataset_ref;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceAutoCleanupShowBindData>(dataset_ref);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceAutoCleanupShowBindData>();
    return dataset_ref == other.dataset_ref;
  }
};

struct LanceAutoCleanupShowGlobalState final : public GlobalTableFunctionState {
  explicit LanceAutoCleanupShowGlobalState(vector<pair<string, string>> rows_p)
      : rows(std::move(rows_p)) {}

  vector<pair<string, string>> rows;
  idx_t offset = 0;
};

static unique_ptr<FunctionData>
LanceSetAutoCleanupBind(ClientContext &context, TableFunctionBindInput &input,
                        vector<LogicalType> &return_types,
                        vector<Identifier> &names) {
  string json;
  const auto &args = input.inputs;
  if (args.size() == 5) {
    // The positional helper predates the SQL option map.
    if (args[4].IsNull() || !args[4].GetValue<bool>()) {
      if (args[1].IsNull() || args[2].IsNull()) {
        throw BinderException("AUTO_CLEANUP requires interval and older_than");
      }
      const auto older_than = args[2].GetValue<string>();
      ValidateAutoCleanupAge(older_than);
      JSONWriter writer;
      auto obj = writer.CreateObject();
      obj.Add("interval",
              writer.CreateSignedInteger(args[1].GetValue<int64_t>()));
      obj.AddString("older_than", older_than);
      if (!args[3].IsNull()) {
        obj.Add("retain_versions",
                writer.CreateSignedInteger(args[3].GetValue<int64_t>()));
      }
      writer.SetRoot(obj);
      json = WriteLanceJsonObject(writer);
    }
  }
  return LanceMaintenanceBind(context, input, return_types, names,
                              LanceMaintenanceOp::AUTO_CLEANUP,
                              args.size() == 5 ? 5 : 2, std::move(json));
}

static unique_ptr<FunctionData>
LanceShowAutoCleanupBind(ClientContext &context, TableFunctionBindInput &input,
                         vector<LogicalType> &return_types,
                         vector<Identifier> &names) {
  auto dataset_ref = ResolveMaintenanceTarget(context, input.inputs, 1,
                                              "__lance_show_auto_cleanup")
                         .Reference();
  return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR};
  names = {"Key", "Value"};
  return make_uniq<LanceAutoCleanupShowBindData>(std::move(dataset_ref));
}

static unique_ptr<GlobalTableFunctionState>
LanceShowAutoCleanupInitGlobal(ClientContext &context,
                               TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceAutoCleanupShowBindData>();
  const string prefix = "lance.auto_cleanup.";
  unordered_map<string, string> configs;
  auto target = ResolveLanceDDLTarget(context, bind_data.dataset_ref);
  for (auto &entry : LanceReadConfig(context, target)) {
    if (StringUtil::StartsWith(entry.first, prefix)) {
      configs.emplace(std::move(entry));
    }
  }
  vector<pair<string, string>> rows;
  auto enabled = configs.count(prefix + "interval") ||
                 configs.count(prefix + "policy_interval");
  rows.emplace_back("enabled", enabled ? "true" : "false");
  for (auto key :
       {"interval", "older_than", "retain_versions", "delete_rate_limit",
        "delete_concurrency", "policy_interval"}) {
    auto entry = configs.find(prefix + key);
    if (entry != configs.end()) {
      rows.emplace_back(key, entry->second);
    }
  }
  return make_uniq<LanceAutoCleanupShowGlobalState>(std::move(rows));
}

static void LanceShowAutoCleanupFunc(ClientContext &, TableFunctionInput &data,
                                     DataChunk &output) {
  auto &gstate = data.global_state->Cast<LanceAutoCleanupShowGlobalState>();
  if (gstate.offset >= gstate.rows.size()) {
    return;
  }

  auto remaining = gstate.rows.size() - gstate.offset;
  auto count = MinValue<idx_t>(remaining, STANDARD_VECTOR_SIZE);

  for (idx_t i = 0; i < count; i++) {
    auto &kv = gstate.rows[gstate.offset + i];
    output.data[0].Append(Value(kv.first));
    output.data[1].Append(Value(kv.second));
  }
  gstate.offset += count;
}

static TableFunction
LanceInternalSetAutoCleanupTableFunction(bool positional = false) {
  vector<LogicalType> types = {LogicalType::VARCHAR, LogicalType::VARCHAR};
  if (positional) {
    types = {LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::VARCHAR,
             LogicalType::BIGINT, LogicalType::BOOLEAN};
  }
  return TableFunction("__lance_set_auto_cleanup", std::move(types),
                       LanceMaintenanceFunc, LanceSetAutoCleanupBind,
                       LanceMaintenanceInitGlobal);
}

static TableFunction LanceInternalShowAutoCleanupTableFunction() {
  return TableFunction("__lance_show_auto_cleanup", {LogicalType::VARCHAR},
                       LanceShowAutoCleanupFunc, LanceShowAutoCleanupBind,
                       LanceShowAutoCleanupInitGlobal);
}

static TableFunction WithTargetKind(TableFunction function) {
  function.GetSignature().AddPositionalOnly("is_table", LogicalType::BOOLEAN);
  return function;
}

static TableFunctionSet MaintenanceOverloads(TableFunction function) {
  TableFunctionSet functions(function);
  functions.AddFunction(WithTargetKind(std::move(function)));
  return functions;
}

static ParserExtensionPlanResult
LanceMaintenancePlan(ParserExtensionInfo *, ClientContext &context,
                     unique_ptr<ParserExtensionParseData> parse_data_p) {
  auto *parse_data =
      dynamic_cast<LanceMaintenanceParseData *>(parse_data_p.get());
  if (!parse_data) {
    throw InternalException(
        "LanceMaintenancePlan received unexpected parse data");
  }

  ParserExtensionPlanResult result;
  LanceDatasetReference target;
  if (parse_data->target.is_path) {
    // Unlike index DDL, maintenance also accepts a table name as a string.
    const char *function_name =
        parse_data->kind == LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP
            ? "__lance_show_auto_cleanup"
            : "__lance_maintenance";
    target = ResolveLanceMaintenanceString(
                 context, Value(parse_data->target.dataset_uri), function_name)
                 .Reference();
  } else {
    auto qname = parse_data->target.table_name;
    if (qname.Path().empty()) {
      throw ParserException("expected dataset path or table identifier");
    }
    Binder::BindSchemaOrCatalog(context, qname);
    if (parse_data->kind == LanceMaintenanceStmtKind::CHANGE_REF) {
      const auto *kind = parse_data->change.branch ? "Branch" : "Tag";
      auto &table = LookupLanceRefTarget(
          context, qname,
          parse_data->change.branch
              ? "Branch changes require an attached Lance table"
              : "Tag changes require an attached Lance table");
      if (!table.IsNamespaceBacked() ||
          !table.NamespaceConfig().IsDirectory()) {
        throw NotImplementedException(
            "%s changes require a directory-attached Lance table", kind);
      }
      StatementProperties properties;
      properties.RegisterDBModify(table.ParentCatalog(), context,
                                  DatabaseModificationType::ALTER_TABLE);
      result.modified_databases = std::move(properties.modified_databases);
      auto info = make_shared_ptr<LanceRefInfo>();
      info->data.table = LanceResolvedDataset{string(), &table}.Reference();
      info->data.change = parse_data->change;
      info->data.oid = table.oid;
      result.function = TableFunction("__lance_mutate_ref", {}, LanceRefExecute,
                                      LanceRefBind, LanceMaintenanceInitGlobal);
      result.function.function_info = std::move(info);
      result.function.verify_serialization = false;
      return result;
    }
    auto &table = LookupLanceDDLTarget(
        context, qname, "Maintenance target must be an attached Lance table");
    target = LanceResolvedDataset{string(), &table}.Reference();
  }

  switch (parse_data->kind) {
  case LanceMaintenanceStmtKind::COMPACT:
    result.function = LanceInternalCompactTableFunction();
    result.parameters = {Value(target.identifier),
                         Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::CLEANUP:
    result.function = LanceInternalCleanupTableFunction();
    result.parameters = {Value(target.identifier),
                         Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::OPTIMIZE_INDEX:
    result.function = LanceInternalOptimizeIndexTableFunction();
    result.parameters = {Value(target.identifier),
                         parse_data->index_name.empty()
                             ? Value(LogicalType::VARCHAR)
                             : Value(parse_data->index_name),
                         Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::SET_AUTO_CLEANUP:
  case LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP:
    result.function = LanceInternalSetAutoCleanupTableFunction();
    result.parameters = {Value(target.identifier),
                         parse_data->kind ==
                                 LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP
                             ? Value(LogicalType::VARCHAR)
                             : Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP:
    result.function = LanceInternalShowAutoCleanupTableFunction();
    result.parameters = {Value(target.identifier)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  default:
    throw InternalException("unknown maintenance statement kind");
  }
  result.function = WithTargetKind(std::move(result.function));
  result.parameters.push_back(Value::BOOLEAN(target.is_table));
  return result;
}

void RegisterLanceMaintenance(ExtensionLoader &loader) {
  loader.RegisterFunction(
      MaintenanceOverloads(LanceInternalCompactTableFunction()));
  loader.RegisterFunction(
      MaintenanceOverloads(LanceInternalCleanupTableFunction()));
  loader.RegisterFunction(
      MaintenanceOverloads(LanceInternalOptimizeIndexTableFunction()));
  auto auto_cleanup =
      MaintenanceOverloads(LanceInternalSetAutoCleanupTableFunction());
  auto_cleanup.AddFunction(LanceInternalSetAutoCleanupTableFunction(true));
  loader.RegisterFunction(std::move(auto_cleanup));
  loader.RegisterFunction(
      MaintenanceOverloads(LanceInternalShowAutoCleanupTableFunction()));
}

void RegisterLanceMaintenanceParser(DBConfig &config) {
  ParserExtension extension;
  extension.parse_function = LanceParseMaintenanceTokens;
  extension.plan_function = LanceMaintenancePlan;
  extension.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(extension));
}

} // namespace duckdb
