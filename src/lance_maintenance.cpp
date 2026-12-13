#include "lance_parser.hpp"
#include "duckdb.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/json_document.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/statement/alter_statement.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/binder.hpp"

#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"
#include "lance_write_fence.hpp"

#include <cctype>
#include <cstring>
#include <unordered_map>

namespace duckdb {

static string EscapeJsonString(const string &s);

static vector<pair<string, string>> ParseTsvRows(const char *ptr) {
  if (!ptr) {
    throw IOException("Failed to read Lance dataset config" +
                      LanceFormatErrorSuffix());
  }

  string joined = ptr;
  lance_free_string(ptr);

  vector<pair<string, string>> out;
  for (auto &line : StringUtil::Split(joined, '\n')) {
    if (line.empty()) {
      continue;
    }
    auto parts = StringUtil::Split(line, '\t');
    if (parts.size() != 2) {
      continue;
    }
    out.emplace_back(std::move(parts[0]), std::move(parts[1]));
  }
  return out;
}

enum class LanceMaintenanceOp : uint8_t {
  COMPACT = 1,
  CLEANUP = 2,
  OPTIMIZE_INDEX = 3,
  AUTO_CLEANUP = 4,
};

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

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceMaintenanceBindData>(dataset_ref, op, options_json,
                                               index_name);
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

struct LanceTagBindData final : public FunctionData {
  LanceTagBindData(LanceDatasetReference table_p, idx_t oid_p, string tag_p,
                   Value version_p)
      : table(std::move(table_p)), oid(oid_p), tag(std::move(tag_p)),
        version(std::move(version_p)) {}
  LanceDatasetReference table;
  idx_t oid;
  string tag;
  Value version;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceTagBindData>(table, oid, tag, version);
  }
  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceTagBindData>();
    return table == other.table && oid == other.oid && tag == other.tag &&
           Value::NotDistinctFrom(version, other.version);
  }
};

static unique_ptr<FunctionData> LanceTagBind(ClientContext &,
                                             TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types,
                                             vector<Identifier> &names) {
  return_types = {LogicalType::BOOLEAN};
  names = {"Success"};
  return make_uniq<LanceTagBindData>(
      LanceDatasetReference{input.inputs[0].GetValue<string>(), true},
      input.inputs[1].GetValue<uint64_t>(), input.inputs[2].GetValue<string>(),
      input.inputs[3]);
}

static void LanceTagExecute(ClientContext &context, TableFunctionInput &input,
                            DataChunk &) {
  auto &state = input.global_state->Cast<LanceMaintenanceGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  if (!context.transaction.IsAutoCommit()) {
    throw TransactionException("Lance tag changes require autocommit");
  }
  auto &data = input.bind_data->Cast<LanceTagBindData>();
  auto target = data.table.Resolve(context);
  if (target.table->oid != data.oid) {
    throw TransactionException(
        "Lance table changed concurrently; retry tag operation");
  }
  if (data.version.IsNull()) {
    target.table->MutateTag(context, data.tag, nullptr);
  } else {
    auto version = data.version.GetValue<int64_t>();
    target.table->MutateTag(context, data.tag, &version);
  }
}

static unique_ptr<FunctionData>
LanceMaintenanceBind(ClientContext &context, TableFunctionBindInput &input,
                     vector<LogicalType> &return_types,
                     vector<Identifier> &names, LanceMaintenanceOp op,
                     idx_t expected_inputs, string options_json = {}) {
  if (input.inputs.size() != expected_inputs) {
    throw BinderException("invalid argument count");
  }

  auto dataset_ref = ResolveLanceDataset(context, input.inputs[0],
                                         LanceResolvePolicy::FALLBACK_TO_PATH,
                                         "__lance_maintenance")
                         .Reference();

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
  return make_uniq<LanceMaintenanceBindData>(std::move(dataset_ref), op,
                                             std::move(options_json),
                                             std::move(index_name));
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

// Rust deserializes the options with serde_json, so the fence must use the
// same JSON value: whitespace, escape sequences or duplicate keys must not
// change whether a destructive cleanup is fenced. When the options cannot be
// parsed they are treated as destructive; Rust rejects them before deleting.
static bool LanceCleanupIsDestructive(const string &options_json) {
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
    return false;
  }
  JSONParseError error;
  auto doc =
      JSONDocument::TryParse(options_json.c_str(), options_json.size(), error);
  if (!doc || !doc->GetRoot().IsObject()) {
    return true;
  }
  bool delete_unverified = false;
  bool dry_run = false;
  doc->GetRoot().IterateObject([&](const string &key, JSONValue value) {
    if (value.GetType() != JSONValueType::BOOLEAN) {
      return;
    }
    // serde_json keeps the last occurrence of a duplicated key.
    if (key == "delete_unverified") {
      delete_unverified = value.GetBoolean();
    } else if (key == "dry_run") {
      dry_run = value.GetBoolean();
    }
  });
  return delete_unverified && !dry_run;
}

static void LanceMaintenanceFunc(ClientContext &context,
                                 TableFunctionInput &data, DataChunk &output) {
  auto &gstate = data.global_state->Cast<LanceMaintenanceGlobalState>();
  if (gstate.finished) {
    return;
  }
  gstate.finished = true;

  auto &bind_data = data.bind_data->Cast<LanceMaintenanceBindData>();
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
      bind_data.op == LanceMaintenanceOp::CLEANUP &&
      LanceCleanupIsDestructive(bind_data.options_json);
  const bool maintenance_write =
      bind_data.op == LanceMaintenanceOp::COMPACT ||
      bind_data.op == LanceMaintenanceOp::OPTIMIZE_INDEX;
  LanceWriteTicketPtr cleanup_ticket;
  LanceWriteTicketPtr write_ticket;
  if (destructive_cleanup || maintenance_write) {
    auto cache_key =
        target.table ? LanceBuildDatasetCacheKeyForTable(context, *target.table)
                     : LanceBuildPathDatasetCacheKey(context, target.path);
    if (destructive_cleanup) {
      auto physical_uri = LanceFencePhysicalUriForResolved(context, target);
      LanceFenceTestCleanupArrive(context, physical_uri);
      cleanup_ticket = LanceAcquireCleanupTicket(
          context, cache_key, target.table != nullptr, physical_uri);
      LanceFenceTestCleanupHold(context, physical_uri);
    } else {
      write_ticket = LanceAcquireWriteTicket(
          context, cache_key, target.table != nullptr,
          LanceFencePhysicalUriForResolved(context, target));
    }
  }

  string display_uri;
  void *dataset = target.Open(context, display_uri);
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
    rc = lance_dataset_compact_files_with_options(dataset, options_ptr,
                                                  &metrics_ptr);
    op_name = "compact";
    break;
  case LanceMaintenanceOp::CLEANUP:
    rc = lance_dataset_cleanup_old_versions_with_options(dataset, options_ptr,
                                                         &metrics_ptr);
    op_name = "cleanup";
    break;
  case LanceMaintenanceOp::AUTO_CLEANUP:
    rc = lance_dataset_set_auto_cleanup(dataset, options_ptr, &metrics_ptr);
    op_name = options_ptr ? "set_auto_cleanup" : "unset_auto_cleanup";
    break;
  case LanceMaintenanceOp::OPTIMIZE_INDEX:
    rc = lance_dataset_optimize_index_with_options(
        dataset,
        bind_data.index_name.empty() ? nullptr : bind_data.index_name.c_str(),
        options_ptr, &metrics_ptr);
    op_name = "optimize_index";
    break;
  default:
    rc = -1;
    break;
  }
  lance_close_dataset(dataset);

  if (rc != 0) {
    context.BlockingInterruptCheck();
    throw IOException("Failed to execute Lance maintenance operation '" +
                      op_name + "' on dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }

  string metrics_json = "{}";
  if (metrics_ptr) {
    metrics_json = metrics_ptr;
    lance_free_string(metrics_ptr);
  }

  output.data[0].Append(Value(op_name));
  output.data[1].Append(Value(display_uri));
  output.data[2].Append(Value(metrics_json));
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
  string display_uri;
  auto target = bind_data.dataset_ref.Resolve(context);
  void *dataset = target.Open(context, display_uri);
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }

  vector<pair<string, string>> rows;
  try {
    auto all_configs = ParseTsvRows(lance_dataset_list_config(dataset));
    unordered_map<string, string> configs(all_configs.begin(),
                                          all_configs.end());
    const string prefix = "lance.auto_cleanup.";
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
  } catch (...) {
    lance_close_dataset(dataset);
    throw;
  }
  lance_close_dataset(dataset);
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

struct BranchAddColumnData final : public FunctionData {
  LanceDatasetReference table;
  idx_t oid;
  string branch;
  unique_ptr<AlterInfo> alter;

  unique_ptr<FunctionData> Copy() const override {
    auto copy = make_uniq<BranchAddColumnData>();
    copy->table = table;
    copy->oid = oid;
    copy->branch = branch;
    copy->alter = alter->Copy();
    return std::move(copy);
  }
  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<BranchAddColumnData>();
    return table == other.table && oid == other.oid && branch == other.branch &&
           alter->ToString() == other.alter->ToString();
  }
};

struct BranchAddColumnInfo final : public TableFunctionInfo {
  BranchAddColumnData data;
};

static unique_ptr<FunctionData>
BindBranchAddColumn(ClientContext &, TableFunctionBindInput &input,
                    vector<LogicalType> &types, vector<Identifier> &names) {
  types = {LogicalType::BOOLEAN};
  names = {"Success"};
  return input.info->Cast<BranchAddColumnInfo>().data.Copy();
}

static void ExecuteBranchAddColumn(ClientContext &context,
                                   TableFunctionInput &input, DataChunk &) {
  auto &state = input.global_state->Cast<LanceMaintenanceGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  if (!context.transaction.IsAutoCommit() ||
      !context.ActiveQueryIsLastStatement()) {
    throw TransactionException(
        "Lance branch ADD COLUMN requires a standalone autocommit statement");
  }
  auto &data = input.bind_data->Cast<BranchAddColumnData>();
  auto target = data.table.Resolve(context);
  if (target.table->oid != data.oid) {
    throw TransactionException(
        "Lance table changed concurrently; retry ADD COLUMN");
  }
  target.table->AddBranchColumn(context, data.branch,
                                data.alter->Cast<AddColumnInfo>());
}

// Delegate the complete column definition to DuckDB. In particular, constraints
// can expand to multiple statements that Lance cannot roll back as a unit.
static unique_ptr<AlterInfo> ParseBranchAddColumn(ClientContext &context,
                                                  LanceTableEntry &table,
                                                  const string &action) {
  Parser parser(context);
  parser.ParseQuery("ALTER TABLE t " + action);
  if (parser.statements.size() != 1 ||
      parser.statements[0]->type != StatementType::ALTER_STATEMENT) {
    throw BinderException("Lance ON BRANCH requires a single ADD COLUMN");
  }
  auto &alter = parser.statements[0]->Cast<AlterStatement>().info;
  if (alter->type != AlterType::ALTER_TABLE ||
      alter->Cast<AlterTableInfo>().alter_table_type !=
          AlterTableType::ADD_COLUMN) {
    throw BinderException("Lance ON BRANCH only supports ADD COLUMN");
  }
  auto &add = alter->Cast<AddColumnInfo>();
  if (add.add_column_constraints.add_not_null ||
      add.add_column_constraints.add_unique || add.new_column.Generated()) {
    throw BinderException(
        "Lance ON BRANCH does not support generated columns or constraints");
  }
  auto binder = Binder::CreateBinder(context);
  binder->SetSearchPath(table.catalog, table.schema.GetSchemaPath());
  binder->BindLogicalType(add.new_column.TypeMutable());
  const auto &type = add.new_column.Type();
  if ((type.id() == LogicalTypeId::VARCHAR &&
       !StringType::GetCollation(type).empty()) ||
      add.new_column.CompressionType() != CompressionType::COMPRESSION_AUTO) {
    throw BinderException(
        "Lance ON BRANCH does not support COLLATE or USING COMPRESSION");
  }
  return std::move(alter);
}

enum class LanceMaintenanceStmtKind : uint8_t {
  BRANCH_ADD_COLUMN = 0,
  COMPACT = 1,
  CLEANUP = 2,
  OPTIMIZE_INDEX = 3,
  SET_AUTO_CLEANUP = 4,
  UNSET_AUTO_CLEANUP = 5,
  SHOW_AUTO_CLEANUP = 6,
  CREATE_TAG,
  DROP_TAG,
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

static bool IsIdentChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' ||
         c == '.';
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
    auto key = TrimCopy(kv.substr(0, eq_pos));
    auto val = TrimCopy(kv.substr(eq_pos + 1));
    if (kind == MaintenanceOptions::VACUUM ||
        kind == MaintenanceOptions::AUTO_CLEANUP) {
      key = StringUtil::Lower(key);
    }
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

static bool TryParseIdentifier(const string &sql, string &out_ident,
                               idx_t &out_consumed, bool table_name = false) {
  out_ident.clear();
  out_consumed = 0;
  if (sql.empty()) {
    return false;
  }
  idx_t i = 0;
  bool quoted = false;
  for (; i < sql.size(); i++) {
    if (table_name && sql[i] == '"') {
      quoted = !quoted;
    } else if (!quoted && !IsIdentChar(sql[i]) &&
               !(table_name && (static_cast<unsigned char>(sql[i]) >= 128 ||
                                sql[i] == '$'))) {
      break;
    }
  }
  if (i == 0 || quoted || (table_name && sql[i - 1] == '.')) {
    return false;
  }
  out_ident = sql.substr(0, i);
  out_consumed = i;
  return true;
}

struct LanceMaintenanceParseData final : public ParserExtensionParseData {
  explicit LanceMaintenanceParseData(LanceMaintenanceStmtKind kind_p)
      : kind(kind_p) {}

  LanceMaintenanceStmtKind kind;
  string tag;
  int64_t tag_version = 0;
  bool target_is_path = false;
  string dataset_uri;
  string target_sql;
  string branch;
  string action;
  string options_json;
  string index_name;

  unique_ptr<ParserExtensionParseData> Copy() const override {
    auto out = make_uniq<LanceMaintenanceParseData>(kind);
    out->tag = tag;
    out->tag_version = tag_version;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->target_sql = target_sql;
    out->branch = branch;
    out->action = action;
    out->options_json = options_json;
    out->index_name = index_name;
    return std::move(out);
  }

  string ToString() const override {
    switch (kind) {
    case LanceMaintenanceStmtKind::CREATE_TAG:
      return "ALTER TABLE " + target_sql + " CREATE TAG " +
             Value(tag).ToSQLString() + " AT VERSION " + to_string(tag_version);
    case LanceMaintenanceStmtKind::DROP_TAG:
      return "ALTER TABLE " + target_sql + " DROP TAG " +
             Value(tag).ToSQLString();
    case LanceMaintenanceStmtKind::COMPACT:
      return "OPTIMIZE " + target_sql;
    case LanceMaintenanceStmtKind::BRANCH_ADD_COLUMN:
      return "ALTER TABLE " + target_sql + " ON BRANCH " +
             Value(branch).ToSQLString() + " " + action;
    case LanceMaintenanceStmtKind::CLEANUP:
      return "VACUUM LANCE " + target_sql;
    case LanceMaintenanceStmtKind::OPTIMIZE_INDEX:
      if (index_name.empty()) {
        return "ALTER TABLE " + target_sql + " OPTIMIZE INDEXES";
      }
      return "ALTER INDEX " + index_name + " ON " + target_sql + " OPTIMIZE";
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
  if (!TryParseIdentifier(rest, ident, consumed, true)) {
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
      if (!TryParseIdentifier(rest, index_name, consumed)) {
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

    bool create_tag = ConsumeKeyword(rest, "create");
    if (create_tag || ConsumeKeyword(rest, "drop")) {
      if (!ConsumeKeyword(rest, "tag")) {
        return ParserExtensionParseResult();
      }
      if (target_is_path) {
        return ParserExtensionParseResult(
            "tag changes require an attached Lance table");
      }
      auto out = make_uniq<LanceMaintenanceParseData>(
          create_tag ? LanceMaintenanceStmtKind::CREATE_TAG
                     : LanceMaintenanceStmtKind::DROP_TAG);
      out->target_sql = target_sql;
      idx_t consumed;
      if (!TryParseSqlStringLiteral(rest, out->tag, consumed) ||
          out->tag.empty() || out->tag.find('\0') != string::npos) {
        return ParserExtensionParseResult(
            "expected a non-empty tag name as a string literal");
      }
      rest = TrimCopy(rest.substr(consumed));
      if (create_tag) {
        if (!ConsumeKeyword(rest, "at") || !ConsumeKeyword(rest, "version") ||
            !TryParseIntegerLiteral(rest, out->tag_version) ||
            out->tag_version <= 0) {
          return ParserExtensionParseResult(
              "CREATE TAG requires AT VERSION followed by a positive integer");
        }
      } else if (!rest.empty()) {
        return ParserExtensionParseResult(
            "unexpected trailing tokens after DROP TAG");
      }
      return ParserExtensionParseResult(std::move(out));
    }

    if (ConsumeKeyword(rest, "on")) {
      if (!ConsumeKeyword(rest, "branch")) {
        return ParserExtensionParseResult();
      }
      if (target_is_path) {
        return ParserExtensionParseResult(
            "ON BRANCH requires an attached Lance table");
      }
      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::BRANCH_ADD_COLUMN);
      out->target_sql = target_sql;
      idx_t consumed;
      if (!TryParseSqlStringLiteral(rest, out->branch, consumed) ||
          out->branch.empty() || out->branch == "main" ||
          out->branch.find(':') != string::npos ||
          out->branch.find('\0') != string::npos) {
        return ParserExtensionParseResult(
            "expected a named branch without a version");
      }
      out->action = TrimCopy(rest.substr(consumed));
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
    auto &entry = Catalog::GetEntry(context, CatalogType::TABLE_ENTRY, qname);
    if (parse_data->kind == LanceMaintenanceStmtKind::CREATE_TAG ||
        parse_data->kind == LanceMaintenanceStmtKind::DROP_TAG) {
      auto *table = dynamic_cast<LanceTableEntry *>(&entry);
      if (!table) {
        throw BinderException("Tag changes require an attached Lance table");
      }
      if (!table->IsNamespaceBacked() ||
          !table->NamespaceConfig().IsDirectory()) {
        throw NotImplementedException(
            "Tag changes require a directory-attached Lance table");
      }
      target = table->schema.GetQualifiedName(table->name).ToString();
      StatementProperties properties;
      properties.RegisterDBModify(entry.ParentCatalog(), context,
                                  DatabaseModificationType::ALTER_TABLE);
      result.modified_databases = std::move(properties.modified_databases);
      // Bind the write directly so only the ALTER statement can execute it.
      result.function = TableFunction(
          "__lance_mutate_tag",
          {LogicalType::VARCHAR, LogicalType::UBIGINT, LogicalType::VARCHAR,
           LogicalType::BIGINT},
          LanceTagExecute, LanceTagBind, LanceMaintenanceInitGlobal);
      result.function.verify_serialization = false;
      result.parameters = {
          Value(target), Value::UBIGINT(entry.oid), Value(parse_data->tag),
          parse_data->kind == LanceMaintenanceStmtKind::CREATE_TAG
              ? Value::BIGINT(parse_data->tag_version)
              : Value(LogicalType::BIGINT)};
      return result;
    }
    auto &table = entry.Cast<TableCatalogEntry>();
    target = table.schema.GetQualifiedName(table.name).ToString();
    if (parse_data->kind == LanceMaintenanceStmtKind::BRANCH_ADD_COLUMN) {
      auto *lance_table = dynamic_cast<LanceTableEntry *>(&entry);
      if (!lance_table || !lance_table->IsNamespaceBacked() ||
          lance_table->IsHistorical()) {
        throw BinderException("ON BRANCH requires an attached Lance table");
      }
      auto info = make_shared_ptr<BranchAddColumnInfo>();
      info->data.table = {target, true};
      info->data.oid = lance_table->oid;
      info->data.branch = parse_data->branch;
      info->data.alter =
          ParseBranchAddColumn(context, *lance_table, parse_data->action);
      StatementProperties properties;
      properties.RegisterDBModify(entry.ParentCatalog(), context,
                                  DatabaseModificationType::ALTER_TABLE);
      result.modified_databases = std::move(properties.modified_databases);
      result.function =
          TableFunction("__lance_branch_add_column", {}, ExecuteBranchAddColumn,
                        BindBranchAddColumn, LanceMaintenanceInitGlobal);
      result.function.function_info = std::move(info);
      result.function.verify_serialization = false;
      return result;
    }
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
