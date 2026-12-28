#include "lance_parser.hpp"
#include "duckdb.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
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

#include <cctype>
#include <cstring>
#include <unordered_map>

namespace duckdb {

static string EscapeJsonString(const string &s);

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
  auto target = data.table.Resolve(context);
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

static unique_ptr<FunctionData>
LanceMaintenanceBind(ClientContext &context, TableFunctionBindInput &input,
                     vector<LogicalType> &return_types,
                     vector<Identifier> &names, LanceMaintenanceOp op,
                     idx_t expected_inputs, string options_json = {}) {
  if (input.inputs.size() != expected_inputs) {
    throw BinderException("invalid argument count");
  }

  auto target = ResolveLanceDataset(context, input.inputs[0],
                                    LanceResolvePolicy::FALLBACK_TO_PATH,
                                    "__lance_maintenance");
  string index_name;
  switch (op) {
  case LanceMaintenanceOp::COMPACT:
  case LanceMaintenanceOp::CLEANUP:
  case LanceMaintenanceOp::AUTO_CLEANUP:
    if (expected_inputs == 2 && !input.inputs[1].IsNull()) {
      options_json = input.inputs[1].GetValue<string>();
      if (op == LanceMaintenanceOp::AUTO_CLEANUP && options_json.empty()) {
        throw BinderException("AUTO_CLEANUP requires interval and older_than");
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
  if (op != LanceMaintenanceOp::CLEANUP && op != LanceMaintenanceOp::COMPACT) {
    return LanceMaintenanceMode::STANDARD;
  }
  if (options_json.find('\0') != string::npos) {
    throw BinderException(
        "Lance maintenance options cannot contain a NUL byte");
  }
  idx_t first = 0;
  while (first < options_json.size() &&
         std::isspace(static_cast<unsigned char>(options_json[first]))) {
    first++;
  }
  idx_t last = options_json.size();
  while (last > first &&
         std::isspace(static_cast<unsigned char>(options_json[last - 1]))) {
    last--;
  }
  if (first == last) {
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
  if (bind_data.op == LanceMaintenanceOp::CLEANUP && !dry_run &&
      !context.transaction.IsAutoCommit()) {
    throw TransactionException(
        "VACUUM LANCE requires autocommit. Use dry_run = true to preview "
        "cleanup inside a transaction.");
  }
  const char *options_ptr =
      bind_data.options_json.empty() ? nullptr : bind_data.options_json.c_str();

  auto target = bind_data.dataset_ref.Resolve(context);
  // Arm before any ticket is reserved, so a cleanup-first test can hold the
  // cleanup ticket deterministically even on the connections that only run a
  // non-destructive cleanup.
  LanceFenceTestCleanupArm(context, target.path);
  // delete_unverified lists data files with no age cutoff, so it would delete
  // the files of a write that has not published its manifest yet. Fence the
  // whole operation against writers of this dataset identity. COMPACT and
  // OPTIMIZE_INDEX also write data/index files before publishing, so they take
  // the writer side of the same fence.
  const bool destructive_cleanup =
      bind_data.mode == LanceMaintenanceMode::DELETE_UNVERIFIED;
  const bool writes_files = bind_data.op == LanceMaintenanceOp::COMPACT ||
                            bind_data.op == LanceMaintenanceOp::OPTIMIZE_INDEX;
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
      json = "{\"interval\":" + args[1].ToString() + ",\"older_than\":\"" +
             EscapeJsonString(args[2].GetValue<string>()) + "\"";
      if (!args[3].IsNull()) {
        json += ",\"retain_versions\":" + args[3].ToString();
      }
      json += "}";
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
  if (input.inputs.size() != 1) {
    throw BinderException("__lance_show_auto_cleanup requires 1 argument");
  }
  auto dataset_ref = ResolveLanceDataset(context, input.inputs[0],
                                         LanceResolvePolicy::FALLBACK_TO_PATH,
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
  for (auto &entry : LanceReadConfig(context, bind_data.dataset_ref)) {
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

enum class LanceMaintenanceStmtKind : uint8_t {
  COMPACT = 1,
  CLEANUP = 2,
  OPTIMIZE_INDEX = 3,
  SET_AUTO_CLEANUP = 4,
  UNSET_AUTO_CLEANUP = 5,
  SHOW_AUTO_CLEANUP = 6,
  CHANGE_REF,
};

static bool IsSpace(char c) {
  return std::isspace(static_cast<unsigned char>(c)) != 0;
}

static string TrimCopy(string s) {
  StringUtil::Trim(s);
  return s;
}

static string TrimTrailingSemicolons(string s) {
  StringUtil::Trim(s);
  while (!s.empty() && s.back() == ';') {
    s.pop_back();
    StringUtil::Trim(s);
  }
  return s;
}

static bool HasKeywordPrefix(const string &lower, const char *keyword) {
  auto kw_len = strlen(keyword);
  if (lower.size() < kw_len) {
    return false;
  }
  if (lower.compare(0, kw_len, keyword) != 0) {
    return false;
  }
  if (lower.size() == kw_len) {
    return true;
  }
  return IsSpace(lower[kw_len]);
}

static bool ConsumeKeyword(string &sql, const string &keyword) {
  auto trimmed = TrimCopy(sql);
  auto lower = StringUtil::Lower(trimmed);
  if (!HasKeywordPrefix(lower, keyword.c_str())) {
    return false;
  }
  sql = TrimCopy(trimmed.substr(keyword.size()));
  return true;
}

static bool StartsWithQuotedString(const string &sql) {
  return !sql.empty() && sql[0] == '\'';
}

static bool TryParseSqlStringLiteral(const string &sql, string &out_value,
                                     idx_t &out_consumed) {
  out_value.clear();
  out_consumed = 0;
  if (sql.empty() || sql[0] != '\'') {
    return false;
  }
  idx_t i = 1;
  while (i < sql.size()) {
    auto c = sql[i];
    if (c == '\'') {
      if (i + 1 < sql.size() && sql[i + 1] == '\'') {
        out_value.push_back('\'');
        i += 2;
        continue;
      }
      out_consumed = i + 1;
      return true;
    }
    out_value.push_back(c);
    i++;
  }
  return false;
}

static bool TryParseParenList(const string &sql, vector<string> &out_items,
                              idx_t &out_consumed, bool allow_lists) {
  out_items.clear();
  out_consumed = 0;
  auto s = TrimCopy(sql);
  if (s.empty() || s[0] != '(') {
    return false;
  }
  idx_t i = 1;
  idx_t start = i;
  bool in_str = false;
  bool in_list = false;
  for (; i < s.size(); i++) {
    auto c = s[i];
    if (c == '\'') {
      if (in_str) {
        if (i + 1 < s.size() && s[i + 1] == '\'') {
          i++;
          continue;
        }
        in_str = false;
      } else {
        in_str = true;
      }
      continue;
    }
    if (in_str) {
      continue;
    }
    if (allow_lists && c == '[' && !in_list) {
      in_list = true;
      continue;
    }
    if (allow_lists && c == ']' && in_list) {
      in_list = false;
      continue;
    }
    if (in_list) {
      continue;
    }
    if (c == ',') {
      auto part = TrimCopy(s.substr(start, i - start));
      if (!part.empty()) {
        out_items.push_back(part);
      }
      start = i + 1;
      continue;
    }
    if (c == ')') {
      auto part = TrimCopy(s.substr(start, i - start));
      if (!part.empty()) {
        out_items.push_back(part);
      }
      out_consumed = i + 1;
      return true;
    }
  }
  return false;
}

static bool IsNumberLiteral(const string &s) {
  if (s.empty()) {
    return false;
  }
  idx_t i = 0;
  if (s[i] == '-' || s[i] == '+') {
    i++;
  }
  bool saw_digit = false;
  bool saw_dot = false;
  for (; i < s.size(); i++) {
    auto c = s[i];
    if (c >= '0' && c <= '9') {
      saw_digit = true;
      continue;
    }
    if (c == '.' && !saw_dot) {
      saw_dot = true;
      continue;
    }
    return false;
  }
  return saw_digit;
}

static string EscapeJsonString(const string &s) {
  string out;
  out.reserve(s.size() + 8);
  for (auto c : s) {
    switch (c) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out.push_back(c);
      break;
    }
  }
  return out;
}

enum class MaintenanceOptions { GENERAL, COMPACT, VACUUM, AUTO_CLEANUP };
static bool TryParseIntegerLiteral(const string &value, int64_t &out);

static bool TryBuildOptionsJsonFromWithClause(
    const string &with_clause_sql, string &out_options_json, string &out_error,
    MaintenanceOptions kind = MaintenanceOptions::GENERAL) {
  out_error.clear();
  out_options_json.clear();

  auto rest = TrimCopy(with_clause_sql);
  if (rest.empty()) {
    return true;
  }

  auto lower = StringUtil::Lower(rest);
  if (HasKeywordPrefix(lower, "with")) {
    rest = TrimCopy(rest.substr(strlen("with")));
  }

  vector<string> kvs;
  idx_t consumed = 0;
  const bool allow_lists =
      kind == MaintenanceOptions::VACUUM || kind == MaintenanceOptions::COMPACT;
  if (!TryParseParenList(rest, kvs, consumed, allow_lists)) {
    out_error = "WITH clause must be a parenthesized key=value list";
    return false;
  }
  auto trailing = TrimCopy(rest.substr(consumed));
  if (!trailing.empty()) {
    out_error = "unexpected trailing tokens after WITH (...)";
    return false;
  }

  string json = "{";
  bool first = true;
  for (auto &kv : kvs) {
    auto eq_pos = kv.find('=');
    if (eq_pos == string::npos) {
      out_error = "WITH (...) entries must be key=value";
      return false;
    }
    auto key = StringUtil::Lower(TrimCopy(kv.substr(0, eq_pos)));
    auto val = TrimCopy(kv.substr(eq_pos + 1));
    if (key.empty()) {
      out_error = "WITH (...) entry key cannot be empty";
      return false;
    }

    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += EscapeJsonString(key);
    json += "\":";

    const bool vacuum_versions =
        kind == MaintenanceOptions::VACUUM && key == "versions";
    if (vacuum_versions || (kind == MaintenanceOptions::COMPACT &&
                            key == "excluded_fragment_ids")) {
      if (val.size() < 2 || val.front() != '[' || val.back() != ']' ||
          val.substr(1, val.size() - 2)
                  .find_first_not_of("0123456789, \t\n\r") != string::npos) {
        out_error = vacuum_versions
                        ? "VACUUM versions must be a list of unsigned integers"
                        : "OPTIMIZE excluded_fragment_ids must be a list of "
                          "unsigned integers";
        return false;
      }
      json += val;
      continue;
    }
    if (kind == MaintenanceOptions::AUTO_CLEANUP) {
      if (key != "older_than") {
        int64_t number;
        if (!TryParseIntegerLiteral(val, number) || number <= 0) {
          out_error = "AUTO_CLEANUP " + key + " must be > 0";
          return false;
        }
        json += to_string(number);
        continue;
      }
      if (!StartsWithQuotedString(val)) {
        out_error =
            "AUTO_CLEANUP older_than must be a single-quoted string literal";
        return false;
      }
    }

    if (StartsWithQuotedString(val)) {
      string lit;
      idx_t lit_consumed = 0;
      if (!TryParseSqlStringLiteral(val, lit, lit_consumed) ||
          TrimCopy(val.substr(lit_consumed)) != "") {
        out_error = "WITH string values must be single-quoted string literals";
        return false;
      }
      json += "\"";
      json += EscapeJsonString(lit);
      json += "\"";
      continue;
    }

    auto v_lower = StringUtil::Lower(val);
    if (kind == MaintenanceOptions::COMPACT &&
        key == "max_overlays_per_fragment" && v_lower == "null") {
      json += "null";
    } else if (v_lower == "true" || v_lower == "false") {
      json += v_lower;
    } else if (IsNumberLiteral(val)) {
      json += val;
    } else {
      json += "\"";
      json += EscapeJsonString(val);
      json += "\"";
    }
  }
  json += "}";
  if (json != "{}") {
    out_options_json = json;
  }
  return true;
}

static bool TryParseIntegerLiteral(const string &value, int64_t &out) {
  out = 0;
  if (value.empty()) {
    return false;
  }
  idx_t i = 0;
  if (value[0] == '+' || value[0] == '-') {
    i = 1;
  }
  if (i >= value.size()) {
    return false;
  }
  for (; i < value.size(); i++) {
    auto c = value[i];
    if (c < '0' || c > '9') {
      return false;
    }
  }
  try {
    auto pos = size_t(0);
    auto parsed = std::stoll(value, &pos);
    if (pos != value.size()) {
      return false;
    }
    out = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

struct LanceMaintenanceParseData final : public ParserExtensionParseData {
  explicit LanceMaintenanceParseData(LanceMaintenanceStmtKind kind_p)
      : kind(kind_p) {}

  LanceMaintenanceStmtKind kind;
  LanceRefChange change;
  bool target_is_path = false;
  string dataset_uri;
  string target_sql;
  string options_json;
  // Reparse must preserve dry_run and every limit before the binder sees them.
  string options_sql;
  string index_name;

  unique_ptr<ParserExtensionParseData> Copy() const override {
    auto out = make_uniq<LanceMaintenanceParseData>(kind);
    out->change = change;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->target_sql = target_sql;
    out->options_json = options_json;
    out->options_sql = options_sql;
    out->index_name = index_name;
    return std::move(out);
  }

  string ToString() const override {
    const auto options = options_sql.empty() ? "" : " " + options_sql;
    switch (kind) {
    case LanceMaintenanceStmtKind::CHANGE_REF: {
      auto sql = "ALTER TABLE " + target_sql +
                 (change.create ? " CREATE " : " DROP ") +
                 (change.branch ? "BRANCH " : "TAG ") +
                 Value(change.name).ToSQLString();
      if (!change.from_branch.empty()) {
        sql += " FROM BRANCH " + Value(change.from_branch).ToSQLString();
      }
      if (change.version) {
        sql += " AT VERSION " + to_string(change.version);
      }
      return sql;
    }
    case LanceMaintenanceStmtKind::COMPACT:
    case LanceMaintenanceStmtKind::CLEANUP:
      return (kind == LanceMaintenanceStmtKind::COMPACT ? "OPTIMIZE "
                                                        : "VACUUM LANCE ") +
             target_sql + options;
    case LanceMaintenanceStmtKind::OPTIMIZE_INDEX:
      if (index_name.empty()) {
        return "ALTER TABLE " + target_sql + " OPTIMIZE INDEXES" + options;
      }
      return "ALTER INDEX " + index_name + " ON " + target_sql + " OPTIMIZE" +
             options;
    case LanceMaintenanceStmtKind::SET_AUTO_CLEANUP:
      return "ALTER TABLE " + target_sql + " SET AUTO_CLEANUP";
    case LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP:
      return "ALTER TABLE " + target_sql + " UNSET AUTO_CLEANUP";
    case LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP:
      return "SHOW MAINTENANCE ON " + target_sql;
    default:
      return "LANCE MAINTENANCE";
    }
  }
};

static bool TryParseTarget(string &rest, bool &target_is_path,
                           string &dataset_uri, string &target_sql,
                           string &out_error) {
  out_error.clear();
  target_is_path = false;
  dataset_uri.clear();
  target_sql.clear();

  idx_t consumed = 0;
  if (StartsWithQuotedString(rest)) {
    string lit;
    idx_t lit_consumed = 0;
    if (!TryParseSqlStringLiteral(rest, lit, lit_consumed)) {
      out_error = "invalid dataset path string literal";
      return false;
    }
    dataset_uri = lit;
    target_sql = rest.substr(0, lit_consumed);
    rest = TrimCopy(rest.substr(lit_consumed));
    target_is_path = true;
    return true;
  }

  string ident;
  if (!TryParseLanceIdentifier(rest, ident, consumed, true)) {
    out_error = "expected dataset path or table identifier";
    return false;
  }
  target_sql = ident;
  rest = TrimCopy(rest.substr(consumed));
  return true;
}

static ParserExtensionParseResult LanceMaintenanceParse(ParserExtensionInfo *,
                                                        const string &query) {
  auto trimmed = TrimTrailingSemicolons(query);
  if (trimmed.empty()) {
    return ParserExtensionParseResult();
  }
  auto lower = StringUtil::Lower(trimmed);

  if (HasKeywordPrefix(lower, "optimize")) {
    auto rest = TrimCopy(trimmed.substr(strlen("optimize")));
    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    string parse_error;
    if (!TryParseTarget(rest, target_is_path, dataset_uri, target_sql,
                        parse_error)) {
      return ParserExtensionParseResult(parse_error);
    }

    string options_json;
    if (!TryBuildOptionsJsonFromWithClause(rest, options_json, parse_error,
                                           MaintenanceOptions::COMPACT)) {
      return ParserExtensionParseResult(parse_error);
    }

    auto out =
        make_uniq<LanceMaintenanceParseData>(LanceMaintenanceStmtKind::COMPACT);
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->target_sql = target_sql;
    out->options_sql = std::move(rest);
    out->options_json = options_json;
    return ParserExtensionParseResult(std::move(out));
  }

  if (HasKeywordPrefix(lower, "vacuum")) {
    auto rest = TrimCopy(trimmed.substr(strlen("vacuum")));
    if (!ConsumeKeyword(rest, "lance")) {
      return ParserExtensionParseResult();
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    string parse_error;
    if (!TryParseTarget(rest, target_is_path, dataset_uri, target_sql,
                        parse_error)) {
      return ParserExtensionParseResult(parse_error);
    }

    string options_json;
    if (!TryBuildOptionsJsonFromWithClause(rest, options_json, parse_error,
                                           MaintenanceOptions::VACUUM)) {
      return ParserExtensionParseResult(parse_error);
    }

    auto out =
        make_uniq<LanceMaintenanceParseData>(LanceMaintenanceStmtKind::CLEANUP);
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->target_sql = target_sql;
    out->options_sql = std::move(rest);
    out->options_json = options_json;
    return ParserExtensionParseResult(std::move(out));
  }

  if (HasKeywordPrefix(lower, "show")) {
    auto rest = TrimCopy(trimmed.substr(strlen("show")));
    if (!ConsumeKeyword(rest, "maintenance")) {
      return ParserExtensionParseResult();
    }
    if (!ConsumeKeyword(rest, "on") && !ConsumeKeyword(rest, "from")) {
      return ParserExtensionParseResult(
          "SHOW MAINTENANCE requires ON/FROM <target>");
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    string parse_error;
    if (!TryParseTarget(rest, target_is_path, dataset_uri, target_sql,
                        parse_error)) {
      return ParserExtensionParseResult(parse_error);
    }
    if (!TrimCopy(rest).empty()) {
      return ParserExtensionParseResult("unexpected trailing tokens");
    }

    auto out = make_uniq<LanceMaintenanceParseData>(
        LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP);
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->target_sql = target_sql;
    return ParserExtensionParseResult(std::move(out));
  }

  if (HasKeywordPrefix(lower, "alter")) {
    auto rest = TrimCopy(trimmed.substr(strlen("alter")));
    if (ConsumeKeyword(rest, "index")) {
      string index_name;
      idx_t consumed = 0;
      if (!TryParseLanceIdentifier(rest, index_name, consumed)) {
        return ParserExtensionParseResult("ALTER INDEX requires an index name");
      }
      rest = TrimCopy(rest.substr(consumed));
      if (!ConsumeKeyword(rest, "on")) {
        return ParserExtensionParseResult("ALTER INDEX requires ON <target>");
      }

      bool target_is_path = false;
      string dataset_uri;
      string target_sql;
      string parse_error;
      if (!TryParseTarget(rest, target_is_path, dataset_uri, target_sql,
                          parse_error)) {
        return ParserExtensionParseResult(parse_error);
      }
      if (!ConsumeKeyword(rest, "optimize")) {
        return ParserExtensionParseResult(
            "ALTER INDEX requires trailing OPTIMIZE");
      }

      string options_json;
      if (!TryBuildOptionsJsonFromWithClause(rest, options_json, parse_error)) {
        return ParserExtensionParseResult(parse_error);
      }

      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::OPTIMIZE_INDEX);
      out->target_is_path = target_is_path;
      out->dataset_uri = dataset_uri;
      out->target_sql = target_sql;
      out->options_json = options_json;
      out->options_sql = std::move(rest);
      out->index_name = index_name;
      return ParserExtensionParseResult(std::move(out));
    }

    if (!ConsumeKeyword(rest, "table")) {
      return ParserExtensionParseResult();
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    string parse_error;
    if (!TryParseTarget(rest, target_is_path, dataset_uri, target_sql,
                        parse_error)) {
      return ParserExtensionParseResult(parse_error);
    }

    bool create = ConsumeKeyword(rest, "create");
    if (create || ConsumeKeyword(rest, "drop")) {
      auto branch = ConsumeKeyword(rest, "branch");
      if (!branch && !ConsumeKeyword(rest, "tag")) {
        return ParserExtensionParseResult();
      }
      if (target_is_path) {
        return ParserExtensionParseResult(
            "reference changes require an attached Lance table");
      }
      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::CHANGE_REF);
      out->target_sql = target_sql;
      auto &change = out->change;
      change.create = create;
      change.branch = branch;
      auto parse_name = [&](string &name) {
        idx_t consumed;
        if (!TryParseSqlStringLiteral(rest, name, consumed) || name.empty() ||
            name.find('\0') != string::npos) {
          return false;
        }
        rest = TrimCopy(rest.substr(consumed));
        return true;
      };
      if (!parse_name(change.name)) {
        return ParserExtensionParseResult(string("expected a non-empty ") +
                                          change.Kind() +
                                          " name as a string literal");
      }
      if (create && ConsumeKeyword(rest, "from") &&
          (!ConsumeKeyword(rest, "branch") ||
           !parse_name(change.from_branch))) {
        return ParserExtensionParseResult(
            "expected FROM BRANCH followed by a branch name");
      }
      if (create && (!branch || !rest.empty())) {
        if (!ConsumeKeyword(rest, "at") || !ConsumeKeyword(rest, "version") ||
            !TryParseIntegerLiteral(rest, change.version) ||
            change.version <= 0) {
          return ParserExtensionParseResult(
              "expected AT VERSION followed by a positive integer");
        }
      } else if (!rest.empty()) {
        return ParserExtensionParseResult(
            "unexpected trailing tokens after DROP TAG or DROP BRANCH");
      }
      return ParserExtensionParseResult(std::move(out));
    }

    if (ConsumeKeyword(rest, "set")) {
      if (!ConsumeKeyword(rest, "auto_cleanup")) {
        return ParserExtensionParseResult();
      }

      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::SET_AUTO_CLEANUP);
      if (!TryBuildOptionsJsonFromWithClause(
              rest, out->options_json, parse_error,
              MaintenanceOptions::AUTO_CLEANUP)) {
        return ParserExtensionParseResult(parse_error);
      }
      if (out->options_json.empty()) {
        return ParserExtensionParseResult(
            "AUTO_CLEANUP requires interval and older_than");
      }
      out->target_is_path = target_is_path;
      out->dataset_uri = dataset_uri;
      out->target_sql = target_sql;
      return ParserExtensionParseResult(std::move(out));
    }

    if (ConsumeKeyword(rest, "unset")) {
      if (!ConsumeKeyword(rest, "auto_cleanup")) {
        return ParserExtensionParseResult();
      }
      if (!TrimCopy(rest).empty()) {
        return ParserExtensionParseResult("unexpected trailing tokens");
      }
      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP);
      out->target_is_path = target_is_path;
      out->dataset_uri = dataset_uri;
      out->target_sql = target_sql;
      return ParserExtensionParseResult(std::move(out));
    }

    if (ConsumeKeyword(rest, "optimize")) {
      if (!ConsumeKeyword(rest, "indexes")) {
        return ParserExtensionParseResult(
            "ALTER TABLE ... OPTIMIZE INDEXES is required");
      }
      string options_json;
      if (!TryBuildOptionsJsonFromWithClause(rest, options_json, parse_error)) {
        return ParserExtensionParseResult(parse_error);
      }
      // An empty index name optimizes every index of the table.
      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::OPTIMIZE_INDEX);
      out->target_is_path = target_is_path;
      out->dataset_uri = dataset_uri;
      out->target_sql = target_sql;
      out->options_json = options_json;
      out->options_sql = std::move(rest);
      return ParserExtensionParseResult(std::move(out));
    }

    return ParserExtensionParseResult(
        "ALTER TABLE maintenance syntax must be SET/UNSET AUTO_CLEANUP or "
        "OPTIMIZE INDEXES");
  }

  return ParserExtensionParseResult();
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
  string target;
  if (parse_data->target_is_path) {
    target = parse_data->dataset_uri;
  } else {
    QualifiedName qname;
    string error;
    if (!QualifiedName::TryParse(parse_data->target_sql, qname, error)) {
      throw ParserException(error);
    }
    Binder::BindSchemaOrCatalog(context, qname);
    auto &entry =
        parse_data->kind == LanceMaintenanceStmtKind::CHANGE_REF
            ? LookupLanceRefTarget(context, qname)
            : Catalog::GetEntry(context, CatalogType::TABLE_ENTRY, qname);
    if (parse_data->kind == LanceMaintenanceStmtKind::CHANGE_REF) {
      auto *table = dynamic_cast<LanceTableEntry *>(&entry);
      const auto *kind = parse_data->change.branch ? "Branch" : "Tag";
      if (!table) {
        throw BinderException("%s changes require an attached Lance table",
                              kind);
      }
      if (!table->IsNamespaceBacked() ||
          !table->NamespaceConfig().IsDirectory()) {
        throw NotImplementedException(
            "%s changes require a directory-attached Lance table", kind);
      }
      StatementProperties properties;
      properties.RegisterDBModify(entry.ParentCatalog(), context,
                                  DatabaseModificationType::ALTER_TABLE);
      result.modified_databases = std::move(properties.modified_databases);
      auto info = make_shared_ptr<LanceRefInfo>();
      info->data.table = {
          table->schema.GetQualifiedName(table->name).ToString(), true};
      info->data.change = parse_data->change;
      info->data.oid = entry.oid;
      result.function = TableFunction("__lance_mutate_ref", {}, LanceRefExecute,
                                      LanceRefBind, LanceMaintenanceInitGlobal);
      result.function.function_info = std::move(info);
      result.function.verify_serialization = false;
      return result;
    }
    auto &table = entry.Cast<TableCatalogEntry>();
    target = table.schema.GetQualifiedName(table.name).ToString();
  }

  switch (parse_data->kind) {
  case LanceMaintenanceStmtKind::COMPACT:
    result.function = LanceInternalCompactTableFunction();
    result.parameters = {Value(target), Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::CLEANUP:
    result.function = LanceInternalCleanupTableFunction();
    result.parameters = {Value(target), Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::OPTIMIZE_INDEX:
    result.function = LanceInternalOptimizeIndexTableFunction();
    result.parameters = {Value(target),
                         parse_data->index_name.empty()
                             ? Value(LogicalType::VARCHAR)
                             : Value(parse_data->index_name),
                         Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::SET_AUTO_CLEANUP:
  case LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP:
    result.function = LanceInternalSetAutoCleanupTableFunction();
    result.parameters = {Value(target),
                         parse_data->kind ==
                                 LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP
                             ? Value(LogicalType::VARCHAR)
                             : Value(parse_data->options_json)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  case LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP:
    result.function = LanceInternalShowAutoCleanupTableFunction();
    result.parameters = {Value(target)};
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  default:
    throw InternalException("unknown maintenance statement kind");
  }
  return result;
}

void RegisterLanceMaintenance(ExtensionLoader &loader) {
  loader.RegisterFunction(LanceInternalCompactTableFunction());
  loader.RegisterFunction(LanceInternalCleanupTableFunction());
  loader.RegisterFunction(LanceInternalOptimizeIndexTableFunction());
  TableFunctionSet auto_cleanup("__lance_set_auto_cleanup");
  auto_cleanup.AddFunction(LanceInternalSetAutoCleanupTableFunction());
  auto_cleanup.AddFunction(LanceInternalSetAutoCleanupTableFunction(true));
  loader.RegisterFunction(std::move(auto_cleanup));
  loader.RegisterFunction(LanceInternalShowAutoCleanupTableFunction());
}

void RegisterLanceMaintenanceParser(DBConfig &config) {
  ParserExtension extension;
  extension.parse_function = [](ParserExtensionInfo *info,
                                const vector<SimpleToken> &tokens) {
    return ParseLanceStatement(info, tokens, LanceMaintenanceParse);
  };
  extension.plan_function = LanceMaintenancePlan;
  extension.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(extension));
}

} // namespace duckdb
