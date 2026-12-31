#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/table_filter_set.hpp"
#include "lance_common.hpp"

#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_interrupt.hpp"
#include "lance_session_state.hpp"
#include "lance_source_resolver.hpp"
#include "lance_table_entry.hpp"
#include "duckdb/catalog/catalog_transaction.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/secret/secret_manager.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/storage/buffer_manager.hpp"

#include <cstring>
#include <limits>
#include <memory>

namespace duckdb {

bool LanceNamespaceQueryTableEnabled(ClientContext &context) {
  Value enabled;
  return !context.TryGetCurrentSetting("lance_namespace_query_table",
                                       enabled) ||
         enabled.GetValue<bool>();
}

using LanceStringOwner =
    std::unique_ptr<const char, decltype(&lance_free_string)>;

LanceErrorSnapshot LanceTakeError() {
  const auto code = lance_last_error_code();
  LanceStringOwner message(lance_last_error_message(), lance_free_string);
  return {code, message ? message.get() : ""};
}

string LanceConsumeLastError() {
  return LanceConsumeLastError(LanceTakeError());
}

string LanceConsumeLastError(const LanceErrorSnapshot &error) {
  const auto code = error.code;
  const auto &message = error.message;
  if (code == 0 && message.empty()) {
    return "";
  }
  if (message.empty()) {
    return "code=" + to_string(code);
  }
  if (code == 0) {
    return message;
  }
  return message + " (code=" + to_string(code) + ")";
}

string LanceFormatErrorSuffix() {
  return LanceFormatErrorSuffix(LanceTakeError());
}

string LanceFormatErrorSuffix(const LanceErrorSnapshot &error) {
  auto err = LanceConsumeLastError(error);
  if (err.empty()) {
    return "";
  }
  return " (Lance error: " + err + ")";
}

LanceErrorSnapshot LanceTakeCheckedError(const string &context) {
  auto error = LanceTakeError();
  if (error.code == LANCE_FFI_PANIC) {
    throw LancePanicIOException(context + LanceFormatErrorSuffix(error));
  }
  return error;
}

void LanceExportSchema(void *schema, ArrowSchema &out, const char *context) {
  std::unique_ptr<void, decltype(&lance_free_schema)> owner(schema,
                                                            lance_free_schema);
  if (lance_schema_to_arrow(schema, &out) != 0) {
    auto error = LanceTakeCheckedError(context);
    throw IOException(string(context) + LanceFormatErrorSuffix(error));
  }
}

static thread_local ClientContext *lance_interrupt_context = nullptr;

static void InstallLanceInterruptCheck(ClientContext *context) {
  if (context) {
    lance_set_interrupt_check(LanceIsInterrupted<ClientContext>, context);
  } else {
    lance_set_interrupt_check(nullptr, nullptr);
  }
}

LanceInterruptScope::LanceInterruptScope(ClientContext &context)
    : previous(lance_interrupt_context) {
  lance_interrupt_context = &context;
  InstallLanceInterruptCheck(&context);
}

LanceInterruptScope::~LanceInterruptScope() {
  lance_interrupt_context = previous;
  InstallLanceInterruptCheck(previous);
}

void LanceThrowIfInterrupted(ClientContext &context, const string &what) {
  try {
    context.BlockingInterruptCheck();
  } catch (const InterruptException &) {
    LanceTakeCheckedError(what);
    throw;
  }
}

int32_t LanceStreamNext(ClientContext &context, void *stream,
                        void **out_batch) {
  int32_t rc;
  {
    LanceInterruptScope interrupt_scope(context);
    rc = lance_stream_next(stream, out_batch);
  }
  if (rc < 0) {
    LanceThrowIfInterrupted(context, "Failed to read next Lance RecordBatch");
  }
  return rc;
}

vector<string> LanceConsumeStringList(LanceStringList &list) {
  std::unique_ptr<LanceStringList, decltype(&lance_free_string_list)> owner(
      &list, lance_free_string_list);
  if (list.count > 0 && (!list.items || !list.lengths)) {
    throw IOException("Malformed Lance string list");
  }
  vector<string> result;
  result.reserve(list.count);
  for (idx_t i = 0; i < list.count; i++) {
    result.emplace_back(list.items[i], list.lengths[i]);
  }
  return result;
}

void ValidateLanceFfiString(const string &value, const char *label) {
  if (value.find('\0') != string::npos) {
    throw InvalidInputException("%s cannot contain a NUL byte", label);
  }
}

void ValidateLanceRestNamespaceStrings(
    const string &endpoint, const string &identifier,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, const string &expected_managed_uri) {
  ValidateLanceFfiString(endpoint, "Lance namespace endpoint");
  ValidateLanceFfiString(identifier, "Lance namespace identifier");
  ValidateLanceFfiString(bearer_token, "Lance namespace bearer_token");
  ValidateLanceFfiString(api_key, "Lance namespace api_key");
  ValidateLanceFfiString(delimiter, "Lance namespace delimiter");
  ValidateLanceFfiString(headers_tsv, "Lance namespace header");
  ValidateLanceFfiString(expected_managed_uri, "Lance namespace URI");
}

static void BuildStringPointerArray(const vector<string> &values,
                                    vector<const char *> &out_ptrs) {
  out_ptrs.clear();
  out_ptrs.reserve(values.size());
  for (auto &value : values) {
    ValidateLanceFfiString(value, "Lance column name");
    out_ptrs.push_back(value.c_str());
  }
}

void FillLanceNamespaceQueryConfig(
    ClientContext &context, const LanceNamespaceTableConfig &cfg, uint64_t k,
    bool prefilter, const string &filter, const vector<string> &columns,
    vector<const char *> &option_key_ptrs,
    vector<const char *> &option_value_ptrs, vector<const char *> &column_ptrs,
    string &bearer_token, string &api_key,
    LanceNamespaceQueryConfig &out_config) {
  static constexpr uint8_t NAMESPACE_KIND_DIRECTORY = 0;
  static constexpr uint8_t NAMESPACE_KIND_REST = 1;

  out_config = {};
  ValidateLanceFfiString(cfg.table_id, "Lance table name");
  out_config.table_id = cfg.table_id.c_str();
  out_config.k = k;
  out_config.prefilter = prefilter ? 1 : 0;
  if (!filter.empty()) {
    out_config.filter = {filter.data(), filter.size()};
  }

  BuildStringPointerArray(columns, column_ptrs);
  out_config.columns = column_ptrs.empty() ? nullptr : column_ptrs.data();
  out_config.columns_len = column_ptrs.size();

  if (cfg.IsDirectory()) {
    ValidateLanceFfiString(cfg.root, "Lance directory path");
    out_config.namespace_kind = NAMESPACE_KIND_DIRECTORY;
    out_config.root = cfg.root.c_str();
    BuildStorageOptionPointerArrays(cfg.option_keys, cfg.option_values,
                                    option_key_ptrs, option_value_ptrs);
    out_config.option_keys =
        option_key_ptrs.empty() ? nullptr : option_key_ptrs.data();
    out_config.option_values =
        option_value_ptrs.empty() ? nullptr : option_value_ptrs.data();
    out_config.options_len = option_key_ptrs.size();
    return;
  }

  out_config.namespace_kind = NAMESPACE_KIND_REST;
  unordered_map<string, Value> overrides;
  if (!cfg.bearer_token_override.empty()) {
    overrides["bearer_token"] = Value(cfg.bearer_token_override);
  }
  if (!cfg.api_key_override.empty()) {
    overrides["api_key"] = Value(cfg.api_key_override);
  }
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);
  ValidateLanceRestNamespaceStrings(cfg.endpoint, cfg.table_id, bearer_token,
                                    api_key, cfg.delimiter, cfg.headers_tsv);
  out_config.endpoint = cfg.endpoint.c_str();
  out_config.delimiter =
      cfg.delimiter.empty() ? nullptr : cfg.delimiter.c_str();
  out_config.headers_tsv =
      cfg.headers_tsv.empty() ? nullptr : cfg.headers_tsv.c_str();
  out_config.bearer_token =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  out_config.api_key = api_key.empty() ? nullptr : api_key.c_str();
}

string LanceNormalizeS3Scheme(const string &path) {
  if (StringUtil::StartsWith(path, "s3a://")) {
    return "s3://" + path.substr(6);
  }
  if (StringUtil::StartsWith(path, "s3n://")) {
    return "s3://" + path.substr(6);
  }
  return path;
}

string LanceDirectoryNamespaceDatasetUri(const LanceNamespaceTableConfig &cfg) {
  if (!cfg.display_uri.empty()) {
    return LanceNormalizeS3Scheme(cfg.display_uri);
  }

  auto child = cfg.table_id;
  if (!StringUtil::EndsWith(child, ".lance")) {
    child += ".lance";
  }
  string uri;
  if (cfg.root.empty()) {
    uri = std::move(child);
  } else if (cfg.root.back() == '/' || cfg.root.back() == '\\') {
    uri = cfg.root + child;
  } else {
    uri = cfg.root + "/" + child;
  }
  return LanceNormalizeS3Scheme(uri);
}

static string SecretValueToString(const Value &value) {
  if (value.IsNull()) {
    return "";
  }
  return value.ToString();
}

void LanceFillStorageOptionsFromSecrets(ClientContext &context,
                                        const string &path,
                                        vector<string> &out_keys,
                                        vector<string> &out_values) {
  auto &secret_manager = SecretManager::Get(context);
  auto transaction = CatalogTransaction::GetSystemCatalogTransaction(context);
  auto secret_match = secret_manager.LookupSecret(transaction, path, "lance");
  if (!secret_match.HasMatch() || !secret_match.secret_entry ||
      !secret_match.secret_entry->secret) {
    return;
  }

  auto *kv_secret = dynamic_cast<const KeyValueSecret *>(
      secret_match.secret_entry->secret.get());
  if (!kv_secret) {
    return;
  }

  // Resolve the alias when reading so persisted secrets follow the same rule.
  const bool has_timeout = !kv_secret->TryGetValue("timeout").IsNull();

  for (auto &kv : kv_secret->secret_map) {
    if (kv.second.IsNull()) {
      continue;
    }
    if (kv.first == "request_timeout") {
      if (!has_timeout) {
        out_keys.emplace_back("timeout");
        out_values.push_back(kv.second.ToString());
      }
      continue;
    }
    out_keys.push_back(kv.first.GetIdentifierName());
    out_values.push_back(kv.second.ToString());
  }
}

static void FillLanceNamespaceAuthFromSecrets(ClientContext &context,
                                              const string &endpoint,
                                              string &out_bearer_token,
                                              string &out_api_key) {
  out_bearer_token.clear();
  out_api_key.clear();

  auto &secret_manager = SecretManager::Get(context);
  auto transaction = CatalogTransaction::GetSystemCatalogTransaction(context);
  auto secret_match =
      secret_manager.LookupSecret(transaction, endpoint, "lance_namespace");
  if (!secret_match.HasMatch() || !secret_match.secret_entry ||
      !secret_match.secret_entry->secret) {
    return;
  }

  auto *kv_secret = dynamic_cast<const KeyValueSecret *>(
      secret_match.secret_entry->secret.get());
  if (!kv_secret) {
    return;
  }

  out_bearer_token = SecretValueToString(kv_secret->TryGetValue("token"));
  if (out_bearer_token.empty()) {
    out_bearer_token =
        SecretValueToString(kv_secret->TryGetValue("bearer_token"));
  }
  out_api_key = SecretValueToString(kv_secret->TryGetValue("api_key"));
}

static void ApplyAuthOverrideValue(const Value &value, string &out) {
  if (value.IsNull()) {
    return;
  }
  auto s = value.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
  if (!s.empty()) {
    out = std::move(s);
  }
}

void ResolveLanceNamespaceAuth(ClientContext &context, const string &endpoint,
                               const unordered_map<string, Value> &options,
                               string &out_bearer_token, string &out_api_key) {
  FillLanceNamespaceAuthFromSecrets(context, endpoint, out_bearer_token,
                                    out_api_key);
  ResolveLanceNamespaceAuthOverrides(options, out_bearer_token, out_api_key);
  ValidateLanceFfiString(out_bearer_token, "Lance namespace bearer_token");
  ValidateLanceFfiString(out_api_key, "Lance namespace api_key");
}

void ResolveLanceNamespaceAuth(ClientContext &context, const string &endpoint,
                               const named_argument_map_t &options,
                               string &out_bearer_token, string &out_api_key) {
  FillLanceNamespaceAuthFromSecrets(context, endpoint, out_bearer_token,
                                    out_api_key);
  auto token_it = options.find("token");
  if (token_it != options.end()) {
    ApplyAuthOverrideValue(token_it->second, out_bearer_token);
  }
  auto bearer_it = options.find("bearer_token");
  if (bearer_it != options.end()) {
    ApplyAuthOverrideValue(bearer_it->second, out_bearer_token);
  }
  auto key_it = options.find("api_key");
  if (key_it != options.end()) {
    ApplyAuthOverrideValue(key_it->second, out_api_key);
  }
  ValidateLanceFfiString(out_bearer_token, "Lance namespace bearer_token");
  ValidateLanceFfiString(out_api_key, "Lance namespace api_key");
}

void ResolveLanceNamespaceAuthOverrides(
    const unordered_map<string, Value> &options, string &out_bearer_token,
    string &out_api_key) {
  for (auto &kv : options) {
    if (StringUtil::CIEquals(kv.first, "token")) {
      ApplyAuthOverrideValue(kv.second, out_bearer_token);
      continue;
    }
    if (StringUtil::CIEquals(kv.first, "bearer_token")) {
      ApplyAuthOverrideValue(kv.second, out_bearer_token);
      continue;
    }
    if (StringUtil::CIEquals(kv.first, "api_key")) {
      ApplyAuthOverrideValue(kv.second, out_api_key);
      continue;
    }
  }
}

void ResolveLanceStorageOptions(ClientContext &context, const string &path,
                                string &out_open_path, vector<string> &out_keys,
                                vector<string> &out_values) {
  ValidateLanceFfiString(path, "Lance dataset path");
  out_open_path = path;
  out_keys.clear();
  out_values.clear();

  out_open_path = LanceNormalizeS3Scheme(out_open_path);
  LanceFillStorageOptionsFromSecrets(context, out_open_path, out_keys,
                                     out_values);
}

void ResolveLanceDirectoryStorageOptions(ClientContext &context,
                                         const string &path,
                                         string &out_open_path,
                                         vector<string> &out_option_keys,
                                         vector<string> &out_option_values) {
  ValidateLanceFfiString(path, "Lance directory path");
  out_open_path = LanceNormalizeS3Scheme(path);
  out_option_keys.clear();
  out_option_values.clear();

  // A directory namespace root is itself a URI prefix. Secrets that target the
  // root commonly end their scope with '/', so query the secret manager with a
  // trailing separator while keeping the root passed to Lance unchanged.
  auto secret_path = out_open_path;
  if (!secret_path.empty() && secret_path.back() != '/' &&
      secret_path.back() != '\\') {
    secret_path += '/';
  }
  LanceFillStorageOptionsFromSecrets(context, secret_path, out_option_keys,
                                     out_option_values);
}

void AppendStorageOptionPointers(const vector<string> &option_keys,
                                 const vector<string> &option_values,
                                 vector<const char *> &out_key_ptrs,
                                 vector<const char *> &out_value_ptrs) {
  if (option_keys.size() != option_values.size()) {
    throw InternalException(
        "Storage option keys/values size mismatch for Lance");
  }
  for (idx_t i = 0; i < option_keys.size(); i++) {
    ValidateLanceFfiString(option_keys[i], "Lance storage option");
    ValidateLanceFfiString(option_values[i], "Lance storage option");
    out_key_ptrs.push_back(option_keys[i].c_str());
    out_value_ptrs.push_back(option_values[i].c_str());
  }
}

void BuildStorageOptionPointerArrays(const vector<string> &option_keys,
                                     const vector<string> &option_values,
                                     vector<const char *> &out_key_ptrs,
                                     vector<const char *> &out_value_ptrs) {
  out_key_ptrs.clear();
  out_value_ptrs.clear();
  out_key_ptrs.reserve(option_keys.size());
  out_value_ptrs.reserve(option_values.size());
  AppendStorageOptionPointers(option_keys, option_values, out_key_ptrs,
                              out_value_ptrs);
}

bool TryLanceNamespaceListTables(
    ClientContext &context, const string &endpoint, const string &namespace_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, vector<string> &out_tables, string &out_error) {
  out_tables.clear();
  out_error.clear();
  ValidateLanceRestNamespaceStrings(endpoint, namespace_id, bearer_token,
                                    api_key, delimiter, headers_tsv);

  const char *bearer_ptr =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
  const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
  const char *headers_ptr = headers_tsv.empty() ? nullptr : headers_tsv.c_str();

  LanceStringList tables = {};
  auto rc = lance_namespace_list_tables(endpoint.c_str(), namespace_id.c_str(),
                                        bearer_ptr, api_key_ptr, delimiter_ptr,
                                        headers_ptr, &tables);
  if (rc != 0) {
    out_error = LanceConsumeLastError();
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }
  out_tables = LanceConsumeStringList(tables);
  return true;
}

static void ParseStorageOptionsTsv(const char *ptr, vector<string> &out_keys,
                                   vector<string> &out_values) {
  out_keys.clear();
  out_values.clear();
  if (!ptr) {
    return;
  }
  for (auto &line : StringUtil::Split(ptr, '\n')) {
    if (line.empty()) {
      continue;
    }
    auto parts = StringUtil::Split(line, '\t');
    if (parts.size() != 2) {
      continue;
    }
    out_keys.push_back(std::move(parts[0]));
    out_values.push_back(std::move(parts[1]));
  }
}

bool TryLanceNamespaceDescribeTable(
    ClientContext &context, const string &endpoint, const string &table_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, string &out_location,
    vector<string> &out_option_keys, vector<string> &out_option_values,
    string &out_error, const string &expected_managed_uri) {
  (void)context;
  out_location.clear();
  out_option_keys.clear();
  out_option_values.clear();
  out_error.clear();
  ValidateLanceRestNamespaceStrings(endpoint, table_id, bearer_token, api_key,
                                    delimiter, headers_tsv,
                                    expected_managed_uri);

  const char *bearer_ptr =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
  const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
  const char *headers_ptr = headers_tsv.empty() ? nullptr : headers_tsv.c_str();

  const char *location_ptr = nullptr;
  const char *options_ptr = nullptr;
  auto rc = lance_namespace_describe_table(
      endpoint.c_str(), table_id.c_str(), bearer_ptr, api_key_ptr,
      delimiter_ptr, headers_ptr, &location_ptr, &options_ptr,
      expected_managed_uri.empty() ? nullptr : expected_managed_uri.c_str());
  if (rc != 0) {
    out_error = LanceConsumeLastError(
        LanceTakeCheckedError("Failed to describe Lance table"));
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }
  LanceStringOwner location(location_ptr, lance_free_string);
  LanceStringOwner options(options_ptr, lance_free_string);
  if (location) {
    out_location = location.get();
  }
  ParseStorageOptionsTsv(options.get(), out_option_keys, out_option_values);
  return true;
}

bool TryLanceNamespaceDropTable(ClientContext &context, const string &endpoint,
                                const string &table_id,
                                const string &bearer_token,
                                const string &api_key, const string &delimiter,
                                const string &headers_tsv, bool if_exists,
                                string &out_error) {
  (void)context;
  out_error.clear();
  ValidateLanceRestNamespaceStrings(endpoint, table_id, bearer_token, api_key,
                                    delimiter, headers_tsv);

  const char *bearer_ptr =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
  const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
  const char *headers_ptr = headers_tsv.empty() ? nullptr : headers_tsv.c_str();

  auto rc = lance_namespace_drop_table(endpoint.c_str(), table_id.c_str(),
                                       bearer_ptr, api_key_ptr, delimiter_ptr,
                                       headers_ptr, if_exists);
  if (rc != 0) {
    out_error = LanceConsumeLastError();
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }
  return true;
}

bool TryLanceDirNamespaceListTables(ClientContext &context, const string &root,
                                    vector<string> &out_tables,
                                    string &out_error) {
  out_tables.clear();
  out_error.clear();

  string open_root;
  vector<string> option_keys;
  vector<string> option_values;
  ResolveLanceDirectoryStorageOptions(context, root, open_root, option_keys,
                                      option_values);

  vector<const char *> key_ptrs;
  vector<const char *> value_ptrs;
  BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                  value_ptrs);

  LanceStringList tables = {};
  auto rc = lance_dir_namespace_list_tables(
      open_root.c_str(), key_ptrs.empty() ? nullptr : key_ptrs.data(),
      value_ptrs.empty() ? nullptr : value_ptrs.data(), option_keys.size(),
      &tables);
  if (rc != 0) {
    out_error = LanceConsumeLastError();
    if (out_error.empty()) {
      out_error = "unknown error";
    }
    return false;
  }

  out_tables = LanceConsumeStringList(tables);
  return true;
}

void *LanceTakeDatasetWithUri(void *dataset, const char *uri, string &out_uri) {
  LanceDatasetHandle handle(dataset);
  LanceStringOwner location(uri, lance_free_string);
  if (location) {
    out_uri = location.get();
  }
  return handle.release();
}

void *
LanceOpenDatasetInNamespace(ClientContext &context, const string &endpoint,
                            const string &table_id, const string &bearer_token,
                            const string &api_key, const string &delimiter,
                            const string &headers_tsv, string &out_table_uri,
                            optional_idx version, const char *tag) {
  out_table_uri.clear();
  ValidateLanceRestNamespaceStrings(endpoint, table_id, bearer_token, api_key,
                                    delimiter, headers_tsv);
  const char *bearer_ptr =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
  const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
  const char *headers_ptr = headers_tsv.empty() ? nullptr : headers_tsv.c_str();

  const char *uri_ptr = nullptr;
  auto source_resolver = LanceCreateSourceResolver(context);
  auto *dataset = LanceOpenDatasetWithSourceSession(
      context, source_resolver, [&](void *session) {
        return lance_open_namespace_version(
            endpoint.c_str(), table_id.c_str(), bearer_ptr, api_key_ptr,
            delimiter_ptr, headers_ptr, session,
            version.IsValid() ? NumericCast<int64_t>(version.GetIndex()) : 0,
            tag, &uri_ptr);
      });
  return LanceTakeDatasetWithUri(dataset, uri_ptr, out_table_uri);
}

void *LanceOpenDataset(ClientContext &context, const string &path) {
  string open_path;
  vector<string> option_keys;
  vector<string> option_values;
  ResolveLanceStorageOptions(context, path, open_path, option_keys,
                             option_values);
  auto source_resolver = LanceCreateSourceResolver(context);
  return LanceOpenDatasetWithSourceSession(
      context, source_resolver, [&](void *session) {
        if (option_keys.empty()) {
          return lance_open_dataset_with_session(open_path.c_str(), session);
        }

        vector<const char *> key_ptrs;
        vector<const char *> value_ptrs;
        BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                        value_ptrs);
        return lance_open_dataset_with_storage_options_and_session(
            open_path.c_str(), key_ptrs.data(), value_ptrs.data(),
            option_keys.size(), session);
      });
}

static void *OpenResolvedDatasetAtVersion(ClientContext &context,
                                          const string &open_path,
                                          const vector<string> &option_keys,
                                          const vector<string> &option_values,
                                          const optional_idx &version) {
  const uint8_t has_version = version.IsValid() ? 1 : 0;
  const uint64_t version_value =
      version.IsValid() ? NumericCast<uint64_t>(version.GetIndex()) : 0;
  auto source_resolver = LanceCreateSourceResolver(context);
  return LanceOpenDatasetWithSourceSession(
      context, source_resolver, [&](void *session) {
        vector<const char *> key_ptrs;
        vector<const char *> value_ptrs;
        BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                        value_ptrs);
        return lance_open_dataset_with_storage_options_and_version(
            open_path.c_str(), key_ptrs.empty() ? nullptr : key_ptrs.data(),
            value_ptrs.empty() ? nullptr : value_ptrs.data(),
            option_keys.size(), session, has_version, version_value);
      });
}

idx_t LanceParseNumericVersion(const Value &value, const char *selector) {
  if (value.IsNull()) {
    throw BinderException("%s requires a non-NULL value", selector);
  }
  auto version_value = value.DefaultCastAs(LogicalType::BIGINT);
  if (version_value.DefaultCastAs(value.type()) != value) {
    throw BinderException("%s requires an integer value, got %s", selector,
                          value.ToString());
  }
  auto version = version_value.GetValue<int64_t>();
  if (version < 1) {
    throw BinderException("Lance table versions start at 1, got %lld for %s",
                          static_cast<long long>(version), selector);
  }
  return NumericCast<idx_t>(version);
}

void *LanceOpenDatasetAtVersion(ClientContext &context, const string &path,
                                const optional_idx &version) {
  string open_path;
  vector<string> option_keys;
  vector<string> option_values;
  ResolveLanceStorageOptions(context, path, open_path, option_keys,
                             option_values);
  return OpenResolvedDatasetAtVersion(context, open_path, option_keys,
                                      option_values, version);
}

static unordered_map<string, Value>
BuildNamespaceAuthOverrideOptions(const string &bearer_token_override,
                                  const string &api_key_override) {
  unordered_map<string, Value> options;
  if (!bearer_token_override.empty()) {
    options["bearer_token"] = Value(bearer_token_override);
  }
  if (!api_key_override.empty()) {
    options["api_key"] = Value(api_key_override);
  }
  return options;
}

bool TryLanceListManagedTableTags(ClientContext &context,
                                  const LanceNamespaceTableConfig &config,
                                  LanceStringList &tags) {
  auto overrides = BuildNamespaceAuthOverrideOptions(
      config.bearer_token_override, config.api_key_override);
  string token, key;
  ResolveLanceNamespaceAuth(context, config.endpoint, overrides, token, key);
  ValidateLanceRestNamespaceStrings(config.endpoint, config.table_id, token,
                                    key, config.delimiter, config.headers_tsv);
  std::unique_ptr<void, decltype(&lance_close_session)> session(
      LanceCreateSourceSession(context, LanceCreateSourceResolver(context)),
      lance_close_session);
  auto rc = lance_namespace_list_tags(
      config.endpoint.c_str(), config.table_id.c_str(),
      token.empty() ? nullptr : token.c_str(),
      key.empty() ? nullptr : key.c_str(), config.delimiter.c_str(),
      config.headers_tsv.empty() ? nullptr : config.headers_tsv.c_str(),
      session.get(), &tags);
  if (rc < 0) {
    throw IOException("Failed to list tags for Lance namespace table %s%s",
                      config.table_id, LanceFormatErrorSuffix());
  }
  return rc == 0;
}

void *LanceOpenDirectoryDataset(void *session, const string &root,
                                const string &table_id,
                                const vector<string> &option_keys,
                                const vector<string> &option_values,
                                string &out_table_uri, uint64_t version) {
  out_table_uri.clear();
  ValidateLanceFfiString(root, "Lance directory path");
  ValidateLanceFfiString(table_id, "Lance table name");

  vector<const char *> key_ptrs;
  vector<const char *> value_ptrs;
  BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                  value_ptrs);

  const char *uri_ptr = nullptr;
  auto *dataset = lance_open_dataset_in_dir_namespace_with_session(
      root.c_str(), table_id.c_str(),
      key_ptrs.empty() ? nullptr : key_ptrs.data(),
      value_ptrs.empty() ? nullptr : value_ptrs.data(), option_keys.size(),
      session, version, &uri_ptr);
  return LanceTakeDatasetWithUri(dataset, uri_ptr, out_table_uri);
}

void *LanceOpenDatasetForTable(ClientContext &context,
                               const LanceTableEntry &table,
                               string &out_display_uri) {
  out_display_uri = table.DatasetUri();
  if (!table.IsNamespaceBacked()) {
    return LanceOpenDataset(context, table.DatasetUri());
  }

  auto &cfg = table.NamespaceConfig();
  if (cfg.IsDirectory()) {
    auto source_resolver = LanceCreateSourceResolver(context);
    auto *dataset = LanceOpenDatasetWithSourceSession(
        context, source_resolver, [&](void *session) {
          return LanceOpenDirectoryDataset(session, cfg.root, cfg.table_id,
                                           cfg.option_keys, cfg.option_values,
                                           out_display_uri);
        });
    LanceDatasetHandle handle(dataset);
    if (out_display_uri.empty()) {
      out_display_uri = LanceDirectoryNamespaceDatasetUri(cfg);
    }
    return handle.release();
  }

  unordered_map<string, Value> overrides = BuildNamespaceAuthOverrideOptions(
      cfg.bearer_token_override, cfg.api_key_override);
  string bearer_token;
  string api_key;
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);

  LanceDatasetHandle dataset(LanceOpenDatasetInNamespace(
      context, cfg.endpoint, cfg.table_id, bearer_token, api_key, cfg.delimiter,
      cfg.headers_tsv, out_display_uri));
  if (out_display_uri.empty()) {
    out_display_uri = cfg.endpoint + "/" + cfg.table_id;
  }
  return dataset.release();
}

void *LanceOpenDatasetForTableAtVersion(ClientContext &context,
                                        const LanceTableEntry &table,
                                        uint64_t version,
                                        string &out_display_uri,
                                        const string &expected_managed_uri) {
  string open_path;
  vector<string> option_keys;
  vector<string> option_values;
  ResolveLanceStorageOptionsForTable(context, table, open_path, option_keys,
                                     option_values, out_display_uri,
                                     expected_managed_uri);
  return OpenResolvedDatasetAtVersion(
      context, open_path, option_keys, option_values,
      optional_idx(NumericCast<idx_t>(version)));
}

void ResolveLanceStorageOptionsForTable(
    ClientContext &context, const LanceTableEntry &table, string &out_open_path,
    vector<string> &out_option_keys, vector<string> &out_option_values,
    string &out_display_uri, const string &expected_managed_uri) {
  out_display_uri = table.DatasetUri();
  if (!table.IsNamespaceBacked()) {
    ResolveLanceStorageOptions(context, table.DatasetUri(), out_open_path,
                               out_option_keys, out_option_values);
    return;
  }

  auto &cfg = table.NamespaceConfig();
  if (cfg.IsDirectory()) {
    out_display_uri = LanceDirectoryNamespaceDatasetUri(cfg);
    out_open_path = out_display_uri;
    out_option_keys = cfg.option_keys;
    out_option_values = cfg.option_values;
    return;
  }

  unordered_map<string, Value> overrides = BuildNamespaceAuthOverrideOptions(
      cfg.bearer_token_override, cfg.api_key_override);
  string bearer_token;
  string api_key;
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);

  string location;
  string error;
  vector<string> option_keys;
  vector<string> option_values;
  if (!TryLanceNamespaceDescribeTable(
          context, cfg.endpoint, cfg.table_id, bearer_token, api_key,
          cfg.delimiter, cfg.headers_tsv, location, option_keys, option_values,
          error, expected_managed_uri)) {
    throw IOException("Failed to describe Lance table via namespace: " +
                      (error.empty() ? "unknown error" : error));
  }

  out_display_uri =
      location.empty() ? (cfg.endpoint + "/" + cfg.table_id) : location;

  if (!option_keys.empty()) {
    out_open_path = LanceNormalizeS3Scheme(location);
    out_option_keys = std::move(option_keys);
    out_option_values = std::move(option_values);
    return;
  }

  ResolveLanceStorageOptions(context, location, out_open_path, out_option_keys,
                             out_option_values);
}

void ApplyDuckDBFilters(ClientContext &context, TableFilterSet &filters,
                        DataChunk &chunk, SelectionVector &sel) {
  if (chunk.size() == 0) {
    return;
  }
  unique_ptr<Expression> combined;
  for (auto &it : filters) {
    auto scan_col_idx = it.GetIndex();
    if (scan_col_idx >= chunk.ColumnCount()) {
      throw InternalException("Lance filter refers to a missing scan column");
    }
    BoundReferenceExpression col_expr(
        chunk.data[scan_col_idx].GetType(),
        NumericCast<storage_t>(scan_col_idx.GetIndex()));
    auto expr = it.Filter().ToExpression(col_expr);
    if (!combined) {
      combined = std::move(expr);
    } else {
      auto conj = make_uniq<BoundConjunctionExpression>(
          ExpressionType::CONJUNCTION_AND);
      conj->GetChildrenMutable().push_back(std::move(combined));
      conj->GetChildrenMutable().push_back(std::move(expr));
      combined = std::move(conj);
    }
  }
  for (const auto &filter : filters.GetMultiColumnFilters()) {
    const auto &expression_filter =
        ExpressionFilter::GetExpressionFilter(*filter, "Lance residual filter");
    auto expr = expression_filter.expr->Copy();
    std::function<void(Expression &)> remap = [&](Expression &node) {
      if (node.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        auto &ref = node.Cast<BoundReferenceExpression>();
        if (ref.Index() >= expression_filter.column_indexes.size()) {
          throw InternalException(
              "Lance multi-column filter reference is out of bounds");
        }
        auto projection = expression_filter.column_indexes[ref.Index()];
        if (projection >= chunk.ColumnCount()) {
          throw InternalException(
              "Lance multi-column filter refers to a missing scan column");
        }
        ref.IndexMutable() = projection.GetIndex();
      }
      ExpressionIterator::EnumerateChildren(
          node, [&](Expression &child) { remap(child); });
    };
    remap(*expr);
    if (!combined) {
      combined = std::move(expr);
    } else {
      auto conjunction = make_uniq<BoundConjunctionExpression>(
          ExpressionType::CONJUNCTION_AND);
      conjunction->GetChildrenMutable().push_back(std::move(combined));
      conjunction->GetChildrenMutable().push_back(std::move(expr));
      combined = std::move(conjunction);
    }
  }
  if (!combined) {
    return;
  }
  ExpressionExecutor executor(context, *combined);
  auto selected = executor.SelectExpression(chunk, sel);
  if (selected != chunk.size()) {
    chunk.Slice(sel, selected);
  }
}

LanceDmlSpillTarget LanceGetDmlSpillTarget(ClientContext &context) {
  auto &buffer_manager = BufferManager::GetBufferManager(context);
  LanceDmlSpillTarget target{string(), std::numeric_limits<uint64_t>::max()};
  if (buffer_manager.HasTemporaryDirectory() &&
      !Settings::Get<TempFileEncryptionSetting>(context)) {
    target.directory = buffer_manager.GetTemporaryDirectory();
  }
  auto max_swap = DBConfig::GetConfig(context).options.maximum_swap_space;
  if (max_swap != DConstants::INVALID_INDEX) {
    auto used = buffer_manager.GetUsedSwap();
    target.limit = max_swap > used ? max_swap - used : 0;
  }
  return target;
}

} // namespace duckdb
