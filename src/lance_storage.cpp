#include "duckdb/storage/storage_extension.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_schema_entry.hpp"
#include "duckdb/catalog/catalog_entry/view_catalog_entry.hpp"
#include "duckdb/catalog/catalog_transaction.hpp"
#include "duckdb/catalog/default/default_generator.hpp"
#include "duckdb/catalog/default/default_schemas.hpp"
#include "duckdb/catalog/duck_catalog.hpp"
#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/exception/catalog_exception.hpp"
#include "duckdb/common/exception/transaction_exception.hpp"
#include "duckdb/common/exception_format_value.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/operator/scan/physical_empty_result.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/parsed_data/alter_table_info.hpp"
#include "duckdb/parser/parsed_data/attach_info.hpp"
#include "duckdb/parser/parsed_data/copy_info.hpp"
#include "duckdb/parser/parsed_data/create_schema_info.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/parser/parsed_data/create_view_info.hpp"
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_delete.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_merge_into.hpp"
#include "duckdb/planner/operator/logical_update.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/duck_transaction_manager.hpp"
#include "duckdb/transaction/transaction.hpp"

#include "lance_arrow_compat.hpp"
#include "lance_blob.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_delete.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_merge.hpp"
#include "lance_resolver.hpp"
#include "lance_session_state.hpp"
#include "lance_storage.hpp"
#include "lance_table_entry.hpp"
#include "lance_update.hpp"
#include "lance_write.hpp"
#include "lance_write_fence.hpp"

#include <cstring>
#include <exception>
#include <memory>

#include <algorithm>

namespace duckdb {

void RequireLanceTableDDLAutocommit(ClientContext &context) {
  if (!context.transaction.IsAutoCommit()) {
    throw NotImplementedException(
        "Lance table DDL does not support explicit transactions");
  }
}

// Mirrored by ErrorCode::NamespaceTableNotFound in rust/error.rs.
static constexpr int32_t LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND = 57;
static constexpr int32_t LANCE_FFI_NAMESPACE_PERMISSION_DENIED = 70;

struct LanceDirectoryNamespaceConfig {
  string root;
  string snapshot_root;
  vector<string> option_keys;
  vector<string> option_values;
};

struct LanceRestNamespaceConfig {
  string endpoint;
  string namespace_id;
  string delimiter;
  string bearer_token_override;
  string api_key_override;
  string headers_tsv; // Tab-separated key\tvalue pairs for custom headers

  void ResolveAuth(ClientContext &context, string &bearer_token,
                   string &api_key) const {
    unordered_map<string, Value> overrides;
    if (!bearer_token_override.empty()) {
      overrides["bearer_token"] = Value(bearer_token_override);
    }
    if (!api_key_override.empty()) {
      overrides["api_key"] = Value(api_key_override);
    }
    ResolveLanceNamespaceAuth(context, endpoint, overrides, bearer_token,
                              api_key);
  }
};

static string GetLanceNamespaceEndpoint(const AttachInfo &info) {
  for (auto &kv : info.options) {
    if (!StringUtil::CIEquals(kv.first, "endpoint") || kv.second.IsNull()) {
      continue;
    }
    auto endpoint =
        kv.second.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
    if (!endpoint.empty()) {
      return endpoint;
    }
    break;
  }
  return "";
}

static string GetLanceNamespaceDelimiter(const AttachInfo &info) {
  for (auto &kv : info.options) {
    if (!StringUtil::CIEquals(kv.first, "delimiter") || kv.second.IsNull()) {
      continue;
    }
    auto delimiter =
        kv.second.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
    return delimiter;
  }
  return "";
}

// Parse HEADER options from ATTACH command
// Options like HEADER 'x-lancedb-database=lance_ns;x-api-key=sk_123' are parsed
// Multiple headers can be separated by semicolons within a single HEADER option
// Returns a TSV string with key\tvalue pairs separated by newlines
static string GetLanceNamespaceHeaders(const AttachInfo &info) {
  string headers_tsv;
  for (auto &kv : info.options) {
    // Handle 'HEADER' option with 'key=value' format
    if (StringUtil::CIEquals(kv.first, "header") && !kv.second.IsNull()) {
      auto header_str =
          kv.second.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
      // Split by semicolon to support multiple headers
      vector<string> header_parts;
      idx_t pos = 0;
      auto header_str_size = NumericCast<idx_t>(header_str.size());
      while (pos < header_str_size) {
        auto next_semi =
            header_str.find(';', NumericCast<string::size_type>(pos));
        if (next_semi == string::npos) {
          header_parts.push_back(
              header_str.substr(NumericCast<string::size_type>(pos)));
          break;
        }
        auto next_semi_idx = NumericCast<idx_t>(next_semi);
        header_parts.push_back(header_str.substr(
            NumericCast<string::size_type>(pos),
            NumericCast<string::size_type>(next_semi_idx - pos)));
        pos = next_semi_idx + 1;
      }
      for (auto &part : header_parts) {
        // Trim whitespace
        while (!part.empty() && isspace(part.front())) {
          part.erase(part.begin());
        }
        while (!part.empty() && isspace(part.back())) {
          part.pop_back();
        }
        auto eq_pos = part.find('=');
        if (eq_pos != string::npos && eq_pos > 0) {
          auto key = part.substr(0, eq_pos);
          auto value = part.substr(eq_pos + 1);
          if (!headers_tsv.empty()) {
            headers_tsv += "\n";
          }
          headers_tsv += key + "\t" + value;
        }
      }
    }
  }
  return headers_tsv;
}

static string JoinNamespacePath(const string &root, const string &child) {
  if (root.empty()) {
    return child;
  }
  if (root.back() == '/' || root.back() == '\\') {
    return root + child;
  }
  return root + "/" + child;
}

static string GetDatasetDirName(const string &table_name);
static bool IsSafeDatasetTableName(const string &name);

static vector<string>
ListDirectoryNamespaceTables(const LanceDirectoryNamespaceConfig &ns) {
  vector<const char *> key_ptrs;
  vector<const char *> value_ptrs;
  BuildStorageOptionPointerArrays(ns.option_keys, ns.option_values, key_ptrs,
                                  value_ptrs);

  LanceStringList tables = {};
  auto rc = lance_dir_namespace_list_tables(
      ns.root.c_str(), key_ptrs.empty() ? nullptr : key_ptrs.data(),
      value_ptrs.empty() ? nullptr : value_ptrs.data(), ns.option_keys.size(),
      &tables);
  if (rc != 0) {
    throw IOException("Failed to list tables from Lance directory namespace: " +
                      ns.root + LanceFormatErrorSuffix());
  }
  return LanceConsumeStringList(tables);
}

static vector<string>
ListRestNamespaceTables(const string &endpoint, const string &namespace_id,
                        const string &bearer_token, const string &api_key,
                        const string &delimiter, const string &headers_tsv) {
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
    throw IOException("Failed to list tables from Lance namespace: " +
                      endpoint + "/" + namespace_id + LanceFormatErrorSuffix());
  }
  return LanceConsumeStringList(tables);
}

static vector<string> SplitRestNamespaceId(const string &id,
                                           const string &delimiter) {
  if (id.empty() || id == delimiter) {
    return {};
  }
  // Preserve empty components, matching Rust split_id. StringUtil::Split drops
  // them.
  vector<string> result;
  idx_t start = 0;
  while (true) {
    auto next = id.find(delimiter, start);
    if (next == string::npos) {
      result.push_back(id.substr(start));
      return result;
    }
    result.push_back(id.substr(start, next - start));
    start = next + delimiter.size();
  }
}

static string AppendRestNamespaceId(const string &namespace_id,
                                    const string &table_name,
                                    const string &delimiter) {
  auto separator = delimiter.empty() ? "$" : delimiter;
  if (table_name.empty()) {
    throw InvalidInputException(
        "Lance REST identifier segments must be non-empty");
  }
  if (table_name.find(separator) != string::npos) {
    throw InvalidInputException("Lance REST identifier segment '%s' contains "
                                "the configured delimiter '%s'",
                                table_name, separator);
  }
  if (namespace_id.empty() || namespace_id == separator) {
    return table_name;
  }
  auto expected = SplitRestNamespaceId(namespace_id, separator);
  expected.push_back(table_name);
  auto joined = namespace_id + separator + table_name;
  if (SplitRestNamespaceId(joined, separator) != expected) {
    throw InvalidInputException("Lance REST identifier cannot round-trip with "
                                "the configured delimiter '%s'",
                                separator);
  }
  return joined;
}

static bool FindRestNamespaceTableId(const string &namespace_id,
                                     const string &table_name,
                                     const string &delimiter,
                                     const vector<string> &listed_names,
                                     string &out_table_id) {
  out_table_id = AppendRestNamespaceId(namespace_id, table_name, delimiter);
  const string *matched = nullptr;
  for (const auto &name : listed_names) {
    if (!StringUtil::CIEquals(name, table_name)) {
      continue;
    }
    if (matched && *matched != name) {
      throw CatalogException(
          "Ambiguous Lance namespace table names '%s' and '%s'", *matched,
          name);
    }
    matched = &name;
  }
  if (!matched) {
    return false;
  }
  out_table_id = AppendRestNamespaceId(namespace_id, *matched, delimiter);
  return true;
}

static string
FindDirectoryNamespaceTable(const LanceDirectoryNamespaceConfig &ns,
                            const string &table_name,
                            const string &preferred = {}) {
  if (!IsSafeDatasetTableName(table_name)) {
    throw InvalidInputException(
        "Unsafe Lance dataset name for directory namespace: " + table_name);
  }
  auto tables = ListDirectoryNamespaceTables(ns);
  if (!preferred.empty() &&
      std::find(tables.begin(), tables.end(), preferred) != tables.end()) {
    return preferred;
  }
  const Identifier requested(table_name);
  string matched;
  for (auto &t : tables) {
    if (Identifier(t) == requested) {
      if (!matched.empty()) {
        throw CatalogException(
            "Ambiguous Lance directory table names '%s' and '%s' in '%s'",
            matched, t, ns.root);
      }
      matched = t;
    }
  }
  return matched;
}

struct UnreadableDirectorySchema : public std::exception {};

// Directory enumeration can skip an unreadable table. Limit that recovery to
// importing its schema, so failures opening storage or running the catalog
// callback retain their own behavior.
static LanceTableSchema ReadDirectoryInventorySchema(ClientContext &context,
                                                     void *dataset) {
  try {
    return LanceTableSchema::FromDataset(context, dataset);
  } catch (const Exception &ex) {
    switch (ErrorData(ex).Type()) {
    case ExceptionType::NOT_IMPLEMENTED:
    case ExceptionType::INVALID_INPUT:
    case ExceptionType::PARSER:
    case ExceptionType::BINDER:
    case ExceptionType::CONVERSION:
    case ExceptionType::SERIALIZATION:
    case ExceptionType::IO:
      throw UnreadableDirectorySchema{};
    default:
      throw;
    }
  }
}

// Namespace enumeration needs the current context for credential resolution.
// DuckDB's DefaultGenerator only supports context-free enumeration.
class LanceTableGenerator {
public:
  explicit LanceTableGenerator(Catalog &catalog) : catalog(catalog) {}
  virtual ~LanceTableGenerator() = default;

  virtual unique_ptr<CatalogEntry> CreateDefaultEntry(
      ClientContext &context, const Identifier &entry_name,
      LanceTableSchema::Reader read_schema = LanceTableSchema::FromDataset) = 0;
  virtual vector<Identifier> GetDefaultEntries(ClientContext &context) = 0;

protected:
  Catalog &catalog;
};

class LanceDirectoryDefaultGenerator : public LanceTableGenerator {
public:
  LanceDirectoryDefaultGenerator(Catalog &catalog, SchemaCatalogEntry &schema,
                                 shared_ptr<LanceDirectoryNamespaceConfig> ns)
      : LanceTableGenerator(catalog), schema(schema), ns(std::move(ns)) {}

  unique_ptr<CatalogEntry>
  CreateDefaultEntry(ClientContext &context, const Identifier &entry_name_p,
                     LanceTableSchema::Reader read_schema) override {
    if (!ns) {
      throw InternalException("Lance directory namespace config is missing");
    }
    return CreateEntry(context, schema, *ns, entry_name_p, {}, {}, nullptr,
                       false, read_schema);
  }

  static unique_ptr<CatalogEntry> CreateEntry(
      ClientContext &context, SchemaCatalogEntry &schema,
      const LanceDirectoryNamespaceConfig &ns, const Identifier &entry_name_p,
      const string &binding_key, const string &resolved_root,
      const BoundAtClause *at, bool pinned_only = false,
      LanceTableSchema::Reader read_schema = LanceTableSchema::FromDataset) {
    const auto &entry_name = entry_name_p.GetIdentifierName();
    if (!IsSafeDatasetTableName(entry_name)) {
      throw InvalidInputException(
          "Unsafe Lance dataset name for directory namespace: " + entry_name);
    }

    LanceNamespaceTableConfig cfg;
    cfg.kind = LanceNamespaceKind::Directory;
    cfg.root = ns.root;
    cfg.table_id = entry_name;
    cfg.option_keys = ns.option_keys;
    cfg.option_values = ns.option_values;
    shared_ptr<LanceDatasetCacheEntry> pinned;
    std::unique_ptr<void, decltype(&lance_close_dataset)> latest(
        nullptr, lance_close_dataset);
    if (at) {
      pinned = LanceGetDirectorySnapshot(context, cfg, binding_key,
                                         resolved_root, *at, pinned_only);
      if (pinned_only && !pinned) {
        return nullptr;
      }
      if (pinned) {
        cfg.root = resolved_root;
        cfg.display_uri = pinned->DisplayUri();
      }
    } else {
      latest.reset(LanceOpenDirectoryDataset(nullptr, ns.root, entry_name,
                                             ns.option_keys, ns.option_values,
                                             cfg.display_uri));
    }
    auto *dataset = pinned ? pinned->Handle() : latest.get();
    if (!dataset) {
      if (at &&
          lance_last_error_code() != LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND) {
        throw IOException("Failed to open version " +
                          at->GetValue().ToString() +
                          " of Lance directory table " + entry_name +
                          LanceFormatErrorSuffix());
      }
      return nullptr;
    }

    CreateTableInfo info(schema, Identifier(entry_name));
    info.internal = true;
    info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;
    auto live = read_schema(context, dataset);
    live.LoadTableComment(dataset);
    info.columns = std::move(live.columns);
    info.constraints = std::move(live.constraints);
    info.comment = live.comment;
    if (cfg.display_uri.empty()) {
      cfg.display_uri = LanceDirectoryNamespaceDatasetUri(cfg);
    }
    auto entry = make_uniq<LanceTableEntry>(schema.catalog, schema, info,
                                            std::move(cfg), std::move(pinned));
    entry->SetCoercedColumnNames(std::move(live.coerced_columns));
    entry->SetPhysicalColumnNames(std::move(live.physical_names));
    entry->SetJsonColumnNames(std::move(live.json_columns));
    entry->SetBlobColumns(std::move(live.blob_columns));
    entry->SetWritableBlobV2Columns(std::move(live.writable_blob_v2_columns));
    return unique_ptr_cast<LanceTableEntry, CatalogEntry>(std::move(entry));
  }

  vector<Identifier> GetDefaultEntries(ClientContext &) override {
    if (!ns) {
      return {};
    }
    auto all = ListDirectoryNamespaceTables(*ns);
    identifier_set_t physical_names;
    for (auto &name : all) {
      auto inserted = physical_names.emplace(name);
      if (!inserted.second) {
        throw CatalogException(
            "Ambiguous Lance directory table names '%s' and '%s' in '%s'",
            inserted.first->GetIdentifierName(), name, ns->root);
      }
    }
    // Catalog scans require every listed table to produce an entry. Filter
    // unreadable datasets here, while point lookup can still return nullptr
    // for a dataset that CTAS has not written yet.
    vector<Identifier> valid;
    vector<const char *> key_ptrs;
    vector<const char *> value_ptrs;
    BuildStorageOptionPointerArrays(ns->option_keys, ns->option_values,
                                    key_ptrs, value_ptrs);
    for (auto &name : all) {
      const char *uri_ptr = nullptr;
      auto *ds = lance_open_dataset_in_dir_namespace(
          ns->root.c_str(), name.c_str(),
          key_ptrs.empty() ? nullptr : key_ptrs.data(),
          value_ptrs.empty() ? nullptr : value_ptrs.data(),
          ns->option_keys.size(), &uri_ptr);
      if (uri_ptr) {
        lance_free_string(uri_ptr);
      }
      if (ds) {
        lance_close_dataset(ds);
        valid.emplace_back(std::move(name));
      }
    }
    return valid;
  }

private:
  SchemaCatalogEntry &schema;
  shared_ptr<LanceDirectoryNamespaceConfig> ns;
};

static LanceTableSchema LanceTableSchemaFromJson(ClientContext &context,
                                                 const string &schema_json) {
  ArrowSchemaWrapper root;
  root.arrow_schema = {};
  if (lance_json_arrow_schema_to_c(schema_json.c_str(), &root.arrow_schema) !=
      0) {
    throw IOException(
        "Failed to convert JSON Arrow schema to C Data Interface" +
        LanceFormatErrorSuffix());
  }
  ArrowTableSchema arrow_table;
  return LanceTableSchema::FromArrow(context, root.arrow_schema, arrow_table);
}

static shared_ptr<LanceRestReadBinding>
DescribeRestTable(ClientContext &context, const LanceNamespaceTableConfig &cfg,
                  bool with_schema = true);

class LanceRestNamespaceDefaultGenerator : public LanceTableGenerator {
public:
  LanceRestNamespaceDefaultGenerator(
      Catalog &catalog, SchemaCatalogEntry &schema, string endpoint,
      string namespace_id, string delimiter, string bearer_token_override,
      string api_key_override, string headers_tsv)
      : LanceTableGenerator(catalog), schema(schema),
        endpoint(std::move(endpoint)), namespace_id(std::move(namespace_id)),
        delimiter(std::move(delimiter)),
        bearer_token_override(std::move(bearer_token_override)),
        api_key_override(std::move(api_key_override)),
        headers_tsv(std::move(headers_tsv)) {}

  unique_ptr<CatalogEntry>
  CreateDefaultEntry(ClientContext &context, const Identifier &entry_name_p,
                     LanceTableSchema::Reader read_schema) override {
    const auto &entry_name = entry_name_p.GetIdentifierName();
    auto table_id = AppendRestNamespaceId(namespace_id, entry_name, delimiter);
    auto cfg = TableConfig(table_id);
    auto binding = DescribeRestTable(context, cfg, read_schema != nullptr);
    if (!binding) {
      return nullptr;
    }
    if (!read_schema) {
      return MakeNamespaceEntry(entry_name, table_id, LanceTableSchema());
    }
    if (!binding->schema_json.empty()) {
      return MakeNamespaceEntry(
          entry_name, table_id,
          LanceTableSchemaFromJson(context, binding->schema_json));
    }
    if (binding->managed && LanceNamespaceQueryTableEnabled(context)) {
      cfg.read_binding = binding;
      auto dataset = LanceOpenManagedRead(context, cfg);
      auto live = read_schema(context, dataset->Handle());
      live.LoadTableComment(dataset->Handle());
      return MakeNamespaceEntry(entry_name, table_id, std::move(live));
    }

    string table_uri;
    std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
        LanceOpenDatasetInNamespace(context, binding->endpoint,
                                    binding->table_id, binding->bearer_token,
                                    binding->api_key, binding->delimiter,
                                    binding->headers_tsv, table_uri),
        lance_close_dataset);
    if (!dataset) {
      auto code = lance_last_error_code();
      auto error = LanceFormatErrorSuffix();
      if (code == LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND) {
        return nullptr;
      }
      throw IOException("Failed to open Lance namespace table: " + table_id +
                        error);
    }
    auto live = read_schema(context, dataset.get());
    live.LoadTableComment(dataset.get());
    return MakeNamespaceEntry(entry_name, table_id, std::move(live));
  }

  unique_ptr<CatalogEntry> CreateVersionEntry(ClientContext &context,
                                              const Identifier &name,
                                              optional_idx version,
                                              const string *reference,
                                              string &managed_uri) {
    const auto &entry_name = name.GetIdentifierName();
    auto table_id = AppendRestNamespaceId(namespace_id, entry_name, delimiter);
    string bearer_token, api_key;
    ResolveAuth(context, bearer_token, api_key);
    std::unique_ptr<const char, decltype(&lance_free_string)> identity(
        lance_namespace_request_identity(
            endpoint.c_str(), table_id.c_str(), bearer_token.c_str(),
            api_key.c_str(), delimiter.c_str(), headers_tsv.c_str()),
        lance_free_string);
    if (!identity) {
      throw IOException("Could not identify the Lance REST table" +
                        LanceFormatErrorSuffix());
    }
    const string selector =
        reference ? *reference : to_string(version.GetIndex());
    if (selector.find('\0') != string::npos) {
      throw BinderException(
          "Lance snapshot references cannot contain a NUL byte");
    }
    auto key = LanceRestVersionKey(context, identity.get(), selector);
    auto pin = LanceGetPinnedSnapshot(context, key);
    if (!pin) {
      string uri;
      std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
          LanceOpenDatasetInNamespace(
              context, endpoint, table_id, bearer_token, api_key, delimiter,
              headers_tsv, uri, version,
              reference ? reference->c_str() + 4 : nullptr),
          lance_close_dataset);
      if (!dataset) {
        if (!uri.empty()) {
          managed_uri = std::move(uri);
          return nullptr;
        }
        if (lance_last_error_code() == LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND) {
          return nullptr;
        }
        throw IOException(
            "Failed to open version %s of Lance namespace table %s%s", selector,
            table_id, LanceFormatErrorSuffix());
      }
      pin = make_shared_ptr<LanceDatasetCacheEntry>(dataset.get(),
                                                    std::move(uri));
      dataset.release();
      LancePinSnapshot(context, key, pin);
    }
    auto live = LanceTableSchema::FromDataset(context, pin->Handle());
    live.LoadTableComment(pin->Handle());
    return MakeNamespaceEntry(entry_name, table_id, std::move(live),
                              std::move(pin));
  }

  vector<Identifier> GetDefaultEntries(ClientContext &context) override {
    string bearer_token;
    string api_key;
    ResolveAuth(context, bearer_token, api_key);
    auto names = ListRestNamespaceTables(endpoint, namespace_id, bearer_token,
                                         api_key, delimiter, headers_tsv);
    return vector<Identifier>(names.begin(), names.end());
  }

private:
  void ResolveAuth(ClientContext &context, string &bearer_token,
                   string &api_key) const {
    unordered_map<string, Value> overrides;
    if (!bearer_token_override.empty()) {
      overrides["bearer_token"] = Value(bearer_token_override);
    }
    if (!api_key_override.empty()) {
      overrides["api_key"] = Value(api_key_override);
    }
    ResolveLanceNamespaceAuth(context, endpoint, overrides, bearer_token,
                              api_key);
  }

  LanceNamespaceTableConfig TableConfig(const string &table_id) const {
    LanceNamespaceTableConfig cfg;
    cfg.kind = LanceNamespaceKind::Rest;
    cfg.endpoint = endpoint;
    cfg.table_id = table_id;
    cfg.delimiter = delimiter;
    cfg.bearer_token_override = bearer_token_override;
    cfg.api_key_override = api_key_override;
    cfg.headers_tsv = headers_tsv;
    return cfg;
  }

  unique_ptr<CatalogEntry>
  MakeNamespaceEntry(const string &entry_name, const string &table_id,
                     LanceTableSchema live,
                     shared_ptr<LanceDatasetCacheEntry> snapshot = nullptr) {
    CreateTableInfo info(schema, Identifier(entry_name));
    info.internal = true;
    info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;
    info.columns = std::move(live.columns);
    info.constraints = std::move(live.constraints);
    info.comment = live.comment;
    auto entry = make_uniq<LanceTableEntry>(
        catalog, schema, info, TableConfig(table_id), std::move(snapshot));
    entry->SetCoercedColumnNames(std::move(live.coerced_columns));
    entry->SetPhysicalColumnNames(std::move(live.physical_names));
    entry->SetJsonColumnNames(std::move(live.json_columns));
    entry->SetBlobColumns(std::move(live.blob_columns));
    entry->SetWritableBlobV2Columns(std::move(live.writable_blob_v2_columns));
    return unique_ptr_cast<LanceTableEntry, CatalogEntry>(std::move(entry));
  }

  SchemaCatalogEntry &schema;
  string endpoint;
  string namespace_id;
  string delimiter;
  string bearer_token_override;
  string api_key_override;
  string headers_tsv;
};

static string GetDatasetDirName(const string &table_name) {
  return table_name + ".lance";
}

static bool IsSafeDatasetTableName(const string &name) {
  if (name.empty()) {
    return false;
  }
  if (name == "." || name == "..") {
    return false;
  }
  if (name.find('/') != string::npos || name.find('\\') != string::npos) {
    return false;
  }
  return true;
}

static string CreateTableModeFromConflict(OnCreateConflict on_conflict) {
  switch (on_conflict) {
  case OnCreateConflict::ERROR_ON_CONFLICT:
  case OnCreateConflict::IGNORE_ON_CONFLICT:
    return "create";
  case OnCreateConflict::REPLACE_ON_CONFLICT:
    return "overwrite";
  case OnCreateConflict::ALTER_ON_CONFLICT:
    break;
  default:
    break;
  }
  return "overwrite";
}

static string
GetCreateTableDataStorageVersionOption(const CreateTableInfo &create_info) {
  auto it = create_info.options.find("data_storage_version");
  if (it == create_info.options.end()) {
    return LANCE_DEFAULT_DATA_STORAGE_VERSION;
  }
  if (!it->second) {
    throw BinderException("data_storage_version option cannot be NULL");
  }
  auto &expr = *it->second;
  if (expr.GetExpressionClass() != ExpressionClass::CONSTANT) {
    throw BinderException(
        "data_storage_version option must be a constant string");
  }
  auto &constant = expr.Cast<ConstantExpression>();
  if (constant.GetLiteral().ToValue().IsNull()) {
    throw BinderException("data_storage_version option cannot be NULL");
  }
  auto value = constant.GetLiteral()
                   .ToValue()
                   .DefaultCastAs(LogicalType::VARCHAR)
                   .GetValue<string>();
  StringUtil::Trim(value);
  if (value.empty()) {
    throw BinderException("data_storage_version option cannot be empty");
  }
  return value;
}

// `WITH (enable_stable_row_ids = <bool>)`; without it the setting is left to
// the dataset.
static int8_t
GetCreateTableStableRowIdsOption(const CreateTableInfo &create_info) {
  auto it = create_info.options.find("enable_stable_row_ids");
  if (it == create_info.options.end()) {
    return LANCE_STABLE_ROW_IDS_UNSPECIFIED;
  }
  if (!it->second ||
      it->second->GetExpressionClass() != ExpressionClass::CONSTANT) {
    throw BinderException(
        "enable_stable_row_ids option must be a constant boolean");
  }
  auto value = it->second->Cast<ConstantExpression>().GetLiteral().ToValue();
  if (value.IsNull()) {
    throw BinderException("enable_stable_row_ids option cannot be NULL");
  }
  try {
    return value.DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>() ? 1 : 0;
  } catch (std::exception &) {
    throw BinderException("enable_stable_row_ids option must be a boolean");
  }
}

// CREATE TABLE options Lance applies. CREATE TABLE AS plans without
// SupportsCreateTable, so both paths check them: an ignored option such as a
// misspelled `enable_stable_row_ids` must fail, not create the wrong table.
static void CheckCreateTableOptions(const CreateTableInfo &create_info) {
  for (auto &entry : create_info.options) {
    if (!StringUtil::CIEquals(entry.first, "data_storage_version") &&
        !StringUtil::CIEquals(entry.first, "enable_stable_row_ids")) {
      throw CatalogException("Only data_storage_version and "
                             "enable_stable_row_ids are supported in WITH "
                             "clause for Lance tables");
    }
  }
}

// Rejects a schema Lance cannot write. REST namespaces change the catalog
// before the writer opens (CREATE OR REPLACE drops the old table first), so
// this runs on the exact Arrow schema the writer will receive, before that.
static void CheckLanceWriteSchema(const ArrowSchema &schema) {
  if (lance_validate_write_schema(&schema) != 0) {
    throw InvalidInputException("Invalid Lance table schema%s",
                                LanceFormatErrorSuffix());
  }
}

static void CheckLanceTableColumns(ClientContext &context,
                                   const ColumnList &columns) {
  // DuckDB excludes virtual generated columns from the physical column list.
  if (columns.LogicalColumnCount() != columns.PhysicalColumnCount()) {
    throw CatalogException("Lance tables do not support generated columns");
  }
  vector<string> names;
  vector<LogicalType> types;
  for (auto &col : columns.Logical()) {
    names.push_back(col.Name().GetIdentifierName());
    types.push_back(col.Type());
  }
  ArrowSchemaWrapper schema_root;
  memset(&schema_root.arrow_schema, 0, sizeof(schema_root.arrow_schema));
  auto props = context.GetClientProperties();
  ArrowConverter::ToArrowSchema(&schema_root.arrow_schema, types, names, props);
  LanceNormalizeArrowListFieldNames(&schema_root.arrow_schema);
  CheckLanceWriteSchema(schema_root.arrow_schema);
}

static string ResolveSnapshotPath(const string &path, bool resolve_links) {
  std::unique_ptr<const char, decltype(&lance_free_string)> value(
      lance_directory_snapshot_root(path.c_str(), resolve_links),
      lance_free_string);
  if (!value) {
    throw IOException("Failed to resolve Lance snapshot path%s",
                      LanceFormatErrorSuffix());
  }
  return value.get();
}

// The namespace is authoritative; these entries are an in-memory metadata
// cache, not DuckDB native storage. Queries pin every generation they bind so a
// refresh, ALTER or DROP cannot destroy an entry still used by another
// executing plan.
class LanceCatalogQueryState final : public ClientContextState {
public:
  struct DirectoryNames {
    string discovered;
    unordered_map<SchemaCatalogEntry *, string> by_attachment;

    string OnlyBoundName() const {
      if (by_attachment.empty()) {
        return {};
      }
      const auto &first = by_attachment.begin()->second;
      for (const auto &entry : by_attachment) {
        if (entry.second != first) {
          return {};
        }
      }
      return first;
    }
  };

  void BeginSnapshotBinding(ClientContext &context) {
    auto query_id = context.transaction.GetActiveQuery();
    if (query_id != snapshot_query_id) {
      directory_names.clear();
      directory_roots.clear();
      rest_names.clear();
      snapshot_query_id = query_id;
    }
  }

  string SnapshotPath(ClientContext &context, const string &root) {
    BeginSnapshotBinding(context);
    auto found = directory_roots.find(root);
    if (found == directory_roots.end()) {
      // Hold the target of a local directory symlink for the whole statement.
      found =
          directory_roots.emplace(root, ResolveSnapshotPath(root, true)).first;
    }
    return found->second;
  }

  DirectoryNames &DirectoryName(const string &binding_key,
                                const Identifier &name) {
    return directory_names[binding_key][name];
  }

  identifier_map_t<Identifier> &RestNames(ClientContext &context,
                                          SchemaCatalogEntry &schema) {
    BeginSnapshotBinding(context);
    return rest_names[&schema];
  }

  shared_ptr<LanceRestReadBinding> RestDescription(ClientContext &context,
                                                   const string &key) {
    lock_guard<mutex> guard(rest_lock);
    auto query_id = context.transaction.GetActiveQuery();
    if (rest_query_id != query_id) {
      rest_descriptions.clear();
      rest_query_id = query_id;
    }
    auto &slot = rest_descriptions[key];
    if (!slot) {
      slot = make_shared_ptr<LanceRestReadBinding>();
    }
    return slot;
  }

  void Pin(const shared_ptr<CatalogEntry> &entry) {
    entries.emplace(entry.get(), entry);
  }
  void QueryEnd() override {
    entries.clear();
    directory_names.clear();
    directory_roots.clear();
    rest_names.clear();
    lock_guard<mutex> guard(rest_lock);
    rest_descriptions.clear();
  }

private:
  mutex rest_lock;
  idx_t rest_query_id = DConstants::INVALID_INDEX;
  unordered_map<string, shared_ptr<LanceRestReadBinding>> rest_descriptions;
  unordered_map<string, string> directory_roots;
  unordered_map<CatalogEntry *, shared_ptr<CatalogEntry>> entries;
  idx_t snapshot_query_id = DConstants::INVALID_INDEX;
  unordered_map<string, identifier_map_t<DirectoryNames>> directory_names;
  unordered_map<SchemaCatalogEntry *, identifier_map_t<Identifier>> rest_names;
};

// Catalog resolution is synchronous, but other pipelines can initialize their
// scans concurrently on this connection.
static thread_local const ClientContext *metadata_lookup_context = nullptr;

LanceResolvedDataset ResolveLanceTagTarget(ClientContext &context,
                                           const Value &input,
                                           LanceResolvePolicy policy) {
  struct Restore {
    const ClientContext *previous;
    ~Restore() { metadata_lookup_context = previous; }
  } restore{metadata_lookup_context};
  metadata_lookup_context = &context;
  return ResolveLanceDataset(context, input, policy, "lance_tags");
}

static bool ReadRestDescription(LanceRestReadBinding &binding, bool select_head,
                                bool with_schema) {
  LanceNamespaceTableTarget target{
      binding.endpoint.c_str(),     binding.table_id.c_str(),
      binding.bearer_token.c_str(), binding.api_key.c_str(),
      binding.delimiter.c_str(),    binding.headers_tsv.c_str()};
  const char *schema_ptr = nullptr;
  const char *uri_ptr = nullptr;
  bool managed = false;
  int64_t version = 0;
  auto rc = lance_namespace_describe_table_with_schema(
      &target, select_head, with_schema, &schema_ptr, &uri_ptr, &managed,
      &version);
  std::unique_ptr<const char, decltype(&lance_free_string)> schema(
      schema_ptr, lance_free_string),
      uri(uri_ptr, lance_free_string);
  if (rc != 0) {
    auto code = lance_last_error_code();
    auto error = LanceFormatErrorSuffix();
    if (code == LANCE_FFI_NAMESPACE_PERMISSION_DENIED) {
      throw PermissionException("Failed to describe Lance namespace table: " +
                                binding.table_id + error);
    }
    if (code == LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND && !select_head) {
      return false;
    }
    throw IOException("Failed to describe Lance namespace table: " +
                      binding.table_id + error);
  }
  if (select_head &&
      ((!binding.schema_json.empty() && !schema) ||
       (uri && !binding.uri.empty() && binding.uri != uri.get()))) {
    throw IOException(
        "Namespace table changed while binding its registered version");
  }
  if (select_head) {
    binding.version_schema_json = schema ? schema.get() : "";
  } else {
    binding.uri = uri ? uri.get() : "";
    binding.schema_json = schema ? schema.get() : "";
    binding.managed = managed;
  }
  binding.version = managed ? version : 0;
  return true;
}

static shared_ptr<LanceRestReadBinding>
DescribeRestTable(ClientContext &context, const LanceNamespaceTableConfig &cfg,
                  bool with_schema) {
  string bearer_token, api_key;
  unordered_map<string, Value> overrides;
  if (!cfg.bearer_token_override.empty()) {
    overrides["bearer_token"] = Value(cfg.bearer_token_override);
  }
  if (!cfg.api_key_override.empty()) {
    overrides["api_key"] = Value(cfg.api_key_override);
  }
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);
  std::unique_ptr<const char, decltype(&lance_free_string)> identity(
      lance_namespace_request_identity(
          cfg.endpoint.c_str(), cfg.table_id.c_str(), bearer_token.c_str(),
          api_key.c_str(), cfg.delimiter.c_str(), cfg.headers_tsv.c_str()),
      lance_free_string);
  if (!identity) {
    throw IOException("Could not identify the Lance REST table" +
                      LanceFormatErrorSuffix());
  }
  auto state = context.registered_state->GetOrCreate<LanceCatalogQueryState>(
      "lance_catalog_entries");
  auto binding = state->RestDescription(context, string(identity.get()) +
                                                     (with_schema ? "s" : "t"));
  std::call_once(binding->describe_once, [&] {
    binding->endpoint = cfg.endpoint;
    binding->table_id = cfg.table_id;
    binding->delimiter = cfg.delimiter;
    binding->headers_tsv = cfg.headers_tsv;
    binding->bearer_token = std::move(bearer_token);
    binding->api_key = std::move(api_key);
    binding->exists = ReadRestDescription(*binding, false, with_schema);
  });
  return binding->exists ? binding : nullptr;
}

static void BindManagedVersion(const LanceNamespaceTableConfig &cfg) {
  auto &binding = *cfg.read_binding;
  std::call_once(binding.version_once, [&] {
    if (!binding.version) {
      ReadRestDescription(binding, true, !binding.schema_json.empty());
    }
  });
}

LanceNamespaceTableConfig LanceBindNamespaceRead(ClientContext &context,
                                                 const LanceTableEntry &table,
                                                 bool may_delegate) {
  auto cfg = table.NamespaceConfig();
  if (cfg.IsRest()) {
    cfg.read_binding = DescribeRestTable(context, cfg);
    if (!cfg.read_binding) {
      throw CatalogException("Lance namespace table no longer exists: " +
                             cfg.table_id);
    }
    auto &binding = *cfg.read_binding;
    if (binding.managed) {
      if (!may_delegate) {
        return cfg;
      }
      {
        lock_guard<mutex> guard(binding.native_lock);
        if (binding.current_search) {
          throw TransactionException(
              "Lance native search started before a delegated read was bound");
        }
        binding.may_delegate = true;
      }
      BindManagedVersion(cfg);
      const auto &schema = binding.version_schema_json.empty()
                               ? binding.schema_json
                               : binding.version_schema_json;
      auto live =
          schema.empty()
              ? LanceTableSchema::FromDataset(
                    context, LanceOpenManagedRead(context, cfg)->Handle())
              : LanceTableSchemaFromJson(context, schema);
      if (!table.MatchesLiveSchemaState(live)) {
        throw CatalogException(
            "Lance table schema changed while binding its registered version");
      }
    }
  }
  return cfg;
}

shared_ptr<LanceDatasetCacheEntry>
LanceOpenManagedRead(ClientContext &context,
                     const LanceNamespaceTableConfig &cfg,
                     const shared_ptr<LanceDatasetCacheEntry> &write_pin) {
  auto &binding = *cfg.read_binding;
  lock_guard<mutex> guard(binding.native_lock);
  BindManagedVersion(cfg);
  if (!binding.native_dataset) {
    if (binding.uri.empty()) {
      throw IOException("Missing managed table URI for native Lance read");
    }
    string uri;
    std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
        LanceOpenDatasetInNamespace(
            context, binding.endpoint, binding.table_id, binding.bearer_token,
            binding.api_key, binding.delimiter, binding.headers_tsv, uri,
            NumericCast<idx_t>(binding.version), nullptr, binding.uri.c_str()),
        lance_close_dataset);
    if (!dataset) {
      if (!uri.empty()) {
        throw IOException("Managed snapshot has no final registered manifest");
      }
      throw IOException("Failed to open registered Lance snapshot: " +
                        cfg.table_id + LanceFormatErrorSuffix());
    }
    binding.native_dataset =
        make_shared_ptr<LanceDatasetCacheEntry>(dataset.get(), std::move(uri));
    dataset.release();
  }
  if (write_pin && !lance_dataset_matches_managed_snapshot(
                       write_pin->Handle(), binding.native_dataset->Handle())) {
    throw TransactionException("Lance write target changed while binding the "
                               "managed read; retry the statement");
  }
  return binding.native_dataset;
}

string LanceStatementSnapshotPath(ClientContext &context, const string &path) {
  auto locator = ResolveSnapshotPath(path, false);
  auto &fs = FileSystem::GetFileSystem(context);
  if (!fs.IsPathAbsolute(locator)) {
    return locator;
  }
  auto state = context.registered_state->GetOrCreate<LanceCatalogQueryState>(
      "lance_catalog_entries");
  // Share the parent with a directory attachment even if a symlink changes
  // between binding the path search and the attached scan.
  auto name = fs.ExtractName(locator);
  if (!name.empty()) {
    auto parent = ResolveSnapshotPath(
        locator.substr(0, locator.size() - name.size()), false);
    locator = fs.JoinPath(state->SnapshotPath(context, parent), name);
  }
  return state->SnapshotPath(context, locator);
}

static optional_ptr<CatalogEntry>
PinLanceCatalogEntry(ClientContext &context,
                     const shared_ptr<CatalogEntry> &entry) {
  context.registered_state
      ->GetOrCreate<LanceCatalogQueryState>("lance_catalog_entries")
      ->Pin(entry);
  return entry.get();
}

class LanceSchemaEntry final : public DuckSchemaEntry {
public:
  LanceSchemaEntry(Catalog &catalog, CreateSchemaInfo &info,
                   shared_ptr<LanceDirectoryNamespaceConfig> directory_ns,
                   shared_ptr<LanceRestNamespaceConfig> rest_ns)
      : DuckSchemaEntry(catalog, info), directory_ns(std::move(directory_ns)),
        rest_ns(std::move(rest_ns)) {
    if (this->rest_ns) {
      const auto &ns = *this->rest_ns;
      table_default_generator = make_uniq<LanceRestNamespaceDefaultGenerator>(
          catalog, *this, ns.endpoint, ns.namespace_id, ns.delimiter,
          ns.bearer_token_override, ns.api_key_override, ns.headers_tsv);
    } else {
      table_default_generator = make_uniq<LanceDirectoryDefaultGenerator>(
          catalog, *this, this->directory_ns);
    }
  }

  optional_ptr<const LanceRestNamespaceConfig> RestNamespace() const {
    return rest_ns.get();
  }

  void MutateTag(ClientContext &context, const LanceTableEntry &table,
                 const string &tag, const int64_t *version) {
    lock_guard<mutex> guard(table_lock);
    LanceInterruptScope interrupt_scope(context);
    auto current = tables.find(table.name);
    if (current == tables.end() || current->second.get() != &table) {
      throw TransactionException(
          "Lance table changed concurrently; retry tag operation");
    }
    // A second physical table differing only in case can appear after binding.
    auto physical = FindDirectoryNamespaceTable(*directory_ns,
                                                table.name.GetIdentifierName());
    if (physical != table.NamespaceConfig().table_id) {
      throw CatalogException("Lance directory listing does not match the "
                             "bound table '%s'",
                             table.NamespaceConfig().table_id);
    }
    string uri;
    std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
        LanceOpenDatasetForTable(context, table, uri), lance_close_dataset);
    if (!dataset) {
      context.BlockingInterruptCheck();
      throw IOException("Failed to open Lance dataset: " + uri +
                        LanceFormatErrorSuffix());
    }
    context.BlockingInterruptCheck();
    if (lance_dataset_mutate_tag(dataset.get(), tag.c_str(), version) != 0) {
      context.BlockingInterruptCheck();
      throw IOException(string("Failed to ") + (version ? "create" : "drop") +
                        " Lance tag" + LanceFormatErrorSuffix());
    }
  }

  vector<string> CachedDatasetKeys(ClientContext &context) {
    lock_guard<mutex> guard(table_lock);
    vector<string> keys;
    for (const auto &entry : tables) {
      keys.push_back(LanceBuildDatasetCacheKeyForTable(
          context, entry.second->Cast<LanceTableEntry>()));
    }
    return keys;
  }

  void Alter(CatalogTransaction transaction, AlterInfo &info) override {
    auto entry = GetEntry(transaction, info.GetCatalogType(),
                          info.GetQualifiedName().Name());
    auto *lance_entry =
        entry ? dynamic_cast<LanceTableEntry *>(entry.get()) : nullptr;

    if (!lance_entry) {
      DuckSchemaEntry::Alter(transaction, info);
      return;
    }

    auto &context = transaction.GetContext();
    if (!context.transaction.IsAutoCommit()) {
      throw NotImplementedException(
          "Lance DDL does not support explicit transactions yet");
    }

    lock_guard<mutex> guard(table_lock);
    auto current = tables.find(lance_entry->name);
    if (current == tables.end() || current->second.get() != lance_entry) {
      throw TransactionException(
          "Lance table changed concurrently; retry ALTER");
    }

    if (info.type == AlterType::SET_COMMENT) {
      auto &comment = info.Cast<SetCommentInfo>();
      const char *comment_ptr = nullptr;
      string comment_str;
      if (!comment.comment_value.IsNull()) {
        comment_str = comment.comment_value.DefaultCastAs(LogicalType::VARCHAR)
                          .GetValue<string>();
        comment_ptr = comment_str.c_str();
      }

      string display_uri;
      void *dataset =
          LanceOpenDatasetForTable(context, *lance_entry, display_uri);
      if (!dataset) {
        throw IOException("Failed to open Lance dataset: " + display_uri +
                          LanceFormatErrorSuffix());
      }
      auto rc =
          lance_dataset_update_table_metadata(dataset, "comment", comment_ptr);
      lance_close_dataset(dataset);
      if (rc != 0) {
        throw IOException("Failed to update table comment in Lance dataset: " +
                          display_uri + LanceFormatErrorSuffix());
      }
      LanceInvalidateDatasetCacheForTable(context, *lance_entry);
    }

    auto updated = info.type == AlterType::SET_COMMENT
                       ? lance_entry->Rebuild(context)
                       : lance_entry->AlterEntry(context, info);
    if (updated) {
      current->second = shared_ptr<CatalogEntry>(std::move(updated));
    }
  }

  optional_ptr<CatalogEntry>
  LookupEntry(CatalogTransaction transaction,
              const EntryLookupInfo &lookup_info) override {
    return LookupEntryInternal(transaction, lookup_info);
  }

  CatalogSet::EntryLookup
  LookupEntryDetailed(CatalogTransaction transaction,
                      const EntryLookupInfo &info) override {
    return SchemaCatalogEntry::LookupEntryDetailed(transaction, info);
  }

  SimilarCatalogEntry GetSimilarEntry(CatalogTransaction transaction,
                                      const EntryLookupInfo &info) override {
    return SchemaCatalogEntry::GetSimilarEntry(transaction, info);
  }

  // Keep the native context-free scan used by DuckDB checkpoints.
  using DuckSchemaEntry::Scan;

  void Scan(CatalogTransaction transaction, CatalogType type,
            const std::function<void(CatalogEntry &)> &callback) override {
    DuckSchemaEntry::Scan(transaction, type, callback);
    if (type != CatalogType::TABLE_ENTRY || !transaction.context) {
      return;
    }
    vector<Identifier> names;
    {
      lock_guard<mutex> guard(table_lock);
      names = table_default_generator->GetDefaultEntries(*transaction.context);
    }
    for (auto &name : names) {
      optional_ptr<CatalogEntry> entry;
      try {
        entry = LookupEntryInternal(transaction,
                                    EntryLookupInfo(type, QualifiedName(name)),
                                    directory_ns ? &name : nullptr);
      } catch (const UnreadableDirectorySchema &) {
        continue;
      }
      if (entry && dynamic_cast<LanceTableEntry *>(entry.get())) {
        callback(*entry);
      }
    }
  }

  optional_ptr<CatalogEntry> CreateView(CatalogTransaction transaction,
                                        CreateViewInfo &info) override {
    auto entry =
        GetEntry(transaction, CatalogType::TABLE_ENTRY, info.GetViewName());
    if (entry && dynamic_cast<LanceTableEntry *>(entry.get())) {
      if (info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT) {
        return nullptr;
      }
      throw CatalogException("Cannot replace a Lance table with a view");
    }
    if (transaction.context &&
        Settings::Get<EnableViewDependenciesSetting>(*transaction.context)) {
      vector<SchemaCatalogEntry *> source_schemas;
      for (const auto &dependency : info.dependencies.Set()) {
        if (dependency.catalog != catalog.GetName() ||
            dependency.entry.type != CatalogType::TABLE_ENTRY) {
          continue;
        }
        auto qualified = QualifiedName::FromCatalogSchema(
            dependency.catalog, dependency.entry.schema_path,
            dependency.entry.name);
        auto source = Catalog::GetEntry(
            *transaction.context,
            EntryLookupInfo(CatalogType::TABLE_ENTRY, std::move(qualified)),
            OnEntryNotFound::RETURN_NULL);
        if (source && dynamic_cast<LanceTableEntry *>(source.get())) {
          source_schemas.push_back(&source->ParentSchema());
        }
      }
      // The custom table map has no native table-to-schema containment edge.
      // Add source schema dependencies after iterating the dependency set.
      for (auto *source_schema : source_schemas) {
        info.dependencies.AddDependency(*source_schema);
      }
    }
    return DuckSchemaEntry::CreateView(transaction, info);
  }

  void DropEntry(ClientContext &context, DropInfo &info) override {
    if (info.type != CatalogType::TABLE_ENTRY) {
      DuckSchemaEntry::DropEntry(context, info);
      return;
    }

    // DuckDB stores TABLE and VIEW entries in the same catalog set (see
    // DuckSchemaEntry::GetCatalogSet), so we need to resolve the existing entry
    // type explicitly before attempting to drop anything.
    auto transaction = GetCatalogTransaction(context);
    auto existing_entry =
        GetEntry(transaction, info.type, info.GetQualifiedName().Name());
    if (!existing_entry) {
      throw InternalException(
          "Failed to drop entry \"%s\" - entry could not be found",
          info.GetQualifiedName().Name());
    }
    auto *lance_entry = dynamic_cast<LanceTableEntry *>(existing_entry.get());
    if (!lance_entry) {
      DuckSchemaEntry::DropEntry(context, info);
      return;
    }
    RequireLanceTableDDLAutocommit(context);
    auto cache_key = LanceBuildDatasetCacheKeyForTable(context, *lance_entry);
    lock_guard<mutex> guard(table_lock);
    auto current = tables.find(lance_entry->name);
    if (current == tables.end() || current->second.get() != lance_entry) {
      throw TransactionException(
          "Lance table changed concurrently; retry DROP");
    }

    if (rest_ns) {
      unordered_map<string, Value> overrides;
      if (!rest_ns->bearer_token_override.empty()) {
        overrides["bearer_token"] = Value(rest_ns->bearer_token_override);
      }
      if (!rest_ns->api_key_override.empty()) {
        overrides["api_key"] = Value(rest_ns->api_key_override);
      }

      string bearer_token;
      string api_key;
      ResolveLanceNamespaceAuth(context, rest_ns->endpoint, overrides,
                                bearer_token, api_key);

      const auto &table_id_for_ops = lance_entry->NamespaceConfig().table_id;

      string drop_error;
      if (!TryLanceNamespaceDropTable(
              context, rest_ns->endpoint, table_id_for_ops, bearer_token,
              api_key, rest_ns->delimiter, rest_ns->headers_tsv, drop_error)) {
        throw IOException("Failed to drop Lance table via namespace: " +
                          (drop_error.empty() ? "unknown error" : drop_error));
      }
    } else {
      if (!IsSafeDatasetTableName(
              info.GetQualifiedName().Name().GetIdentifierName())) {
        throw InvalidInputException(
            "Unsafe Lance dataset name for DROP TABLE: " +
            info.GetQualifiedName().Name());
      }

      if (!directory_ns || directory_ns->root.empty()) {
        throw InternalException("Lance directory namespace root is empty");
      }
      auto root = directory_ns->root;

      vector<string> option_keys;
      vector<string> option_values;
      option_keys = directory_ns->option_keys;
      option_values = directory_ns->option_values;

      vector<const char *> key_ptrs;
      vector<const char *> value_ptrs;
      BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                      value_ptrs);

      auto rc = lance_dir_namespace_drop_table(
          root.c_str(), lance_entry->NamespaceConfig().table_id.c_str(),
          key_ptrs.empty() ? nullptr : key_ptrs.data(),
          value_ptrs.empty() ? nullptr : value_ptrs.data(), option_keys.size());
      if (rc != 0) {
        throw IOException(
            "Failed to drop Lance dataset: " + root + "/" +
            GetDatasetDirName(lance_entry->NamespaceConfig().table_id) +
            LanceFormatErrorSuffix());
      }
    }

    historical_names.erase(lance_entry->name);
    tables.erase(current);
    LanceInvalidateDatasetCache(context, cache_key);
  }

  optional_ptr<CatalogEntry> CreateTable(CatalogTransaction transaction,
                                         BoundCreateTableInfo &info) override {
    auto &create_info = info.Base();
    if (create_info.temporary) {
      throw NotImplementedException(
          "Lance ATTACH TYPE LANCE does not support TEMPORARY tables");
    }
    if (!info.constraints.empty() || !create_info.constraints.empty()) {
      throw NotImplementedException(
          "Lance CREATE TABLE does not support constraints");
    }
    auto &context = transaction.GetContext();
    RequireLanceTableDDLAutocommit(context);
    auto data_storage_version =
        GetCreateTableDataStorageVersionOption(create_info);
    auto enable_stable_row_ids = GetCreateTableStableRowIdsOption(create_info);
    string dataset_path;
    string bearer_token, api_key, table_id_for_ops;
    LanceNamespaceTableTarget create_target{};
    vector<string> option_keys;
    vector<string> option_values;
    // For REST namespaces the ticket is taken before any DROP/declaration and
    // retained until the empty writer publishes. Its physical location is
    // unknown until the namespace describes the table, so it is deliberately
    // an unknown-identity, path-derived reservation that fails closed.
    LanceWriteTicketPtr write_ticket;

    if (rest_ns) {
      unordered_map<string, Value> overrides;
      if (!rest_ns->bearer_token_override.empty()) {
        overrides["bearer_token"] = Value(rest_ns->bearer_token_override);
      }
      if (!rest_ns->api_key_override.empty()) {
        overrides["api_key"] = Value(rest_ns->api_key_override);
      }

      ResolveLanceNamespaceAuth(context, rest_ns->endpoint, overrides,
                                bearer_token, api_key);

      vector<string> discovered;
      string list_error;
      if (!TryLanceNamespaceListTables(
              context, rest_ns->endpoint, rest_ns->namespace_id, bearer_token,
              api_key, rest_ns->delimiter, rest_ns->headers_tsv, discovered,
              list_error)) {
        throw IOException("Failed to list tables from Lance namespace: " +
                          (list_error.empty() ? "unknown error" : list_error));
      }
      auto exists = FindRestNamespaceTableId(
          rest_ns->namespace_id, create_info.GetTableName().GetIdentifierName(),
          rest_ns->delimiter, discovered, table_id_for_ops);
      if (create_info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT &&
          exists) {
        InvalidateTableEntry(create_info.GetTableName());
        return nullptr;
      }
      if (create_info.on_conflict == OnCreateConflict::ERROR_ON_CONFLICT &&
          exists) {
        throw IOException("Lance table already exists: " + table_id_for_ops);
      }
      CheckLanceTableColumns(context, create_info.columns);
      write_ticket = LanceAcquireWriteTicket(
          context, "namespace|" + rest_ns->endpoint + "|" + table_id_for_ops,
          false, "");
      if (create_info.on_conflict == OnCreateConflict::REPLACE_ON_CONFLICT &&
          exists) {
        string drop_error;
        if (!TryLanceNamespaceDropTable(context, rest_ns->endpoint,
                                        table_id_for_ops, bearer_token, api_key,
                                        rest_ns->delimiter,
                                        rest_ns->headers_tsv, drop_error)) {
          throw IOException(
              "Failed to drop Lance table via namespace: " +
              (drop_error.empty() ? "unknown error" : drop_error));
        }
      }

      create_target = {
          rest_ns->endpoint.c_str(),  table_id_for_ops.c_str(),
          bearer_token.c_str(),       api_key.c_str(),
          rest_ns->delimiter.c_str(), rest_ns->headers_tsv.c_str()};
    } else {
      if (!IsSafeDatasetTableName(
              create_info.GetTableName().GetIdentifierName())) {
        throw InvalidInputException(
            "Unsafe Lance dataset name for CREATE TABLE: " +
            create_info.GetTableName().GetIdentifierName());
      }
      if (!directory_ns || directory_ns->root.empty()) {
        throw InternalException("Lance directory namespace root is empty");
      }

      auto physical_table = FindDirectoryNamespaceTable(
          *directory_ns, create_info.GetTableName().GetIdentifierName());
      auto exists = !physical_table.empty();
      if (!exists) {
        physical_table = create_info.GetTableName().GetIdentifierName();
      }
      dataset_path = JoinNamespacePath(directory_ns->root,
                                       GetDatasetDirName(physical_table));
      if (create_info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT &&
          exists) {
        InvalidateTableEntry(create_info.GetTableName());
        return nullptr;
      }
      if (create_info.on_conflict == OnCreateConflict::ERROR_ON_CONFLICT &&
          exists) {
        throw IOException("Lance dataset already exists: " + dataset_path);
      }
      CheckLanceTableColumns(context, create_info.columns);
      option_keys = directory_ns->option_keys;
      option_values = directory_ns->option_values;
    }

    vector<string> names;
    vector<LogicalType> types;
    names.reserve(create_info.columns.LogicalColumnCount());
    types.reserve(create_info.columns.LogicalColumnCount());
    for (auto &col : create_info.columns.Logical()) {
      names.push_back(col.Name().GetIdentifierName());
      types.push_back(col.Type());
    }

    ArrowSchemaWrapper schema_root;
    memset(&schema_root.arrow_schema, 0, sizeof(schema_root.arrow_schema));
    auto props = context.GetClientProperties();
    ArrowConverter::ToArrowSchema(&schema_root.arrow_schema, types, names,
                                  props);
    LanceNormalizeArrowListFieldNames(&schema_root.arrow_schema);

    // The initial writer commit is the only publication: carry stored defaults
    // on the exported Arrow fields so catalog discovery restores them from the
    // same schema that created the dataset.
    LanceArrowFieldMetadataOverride metadata_override;
    idx_t column_idx = 0;
    for (auto &col : create_info.columns.Logical()) {
      if (col.HasDefaultValue()) {
        metadata_override.Set(*schema_root.arrow_schema.children[column_idx],
                              "duckdb_default_expr",
                              col.DefaultValue().ToString());
      }
      column_idx++;
    }

    auto mode = CreateTableModeFromConflict(create_info.on_conflict);
    vector<const char *> key_ptrs;
    vector<const char *> value_ptrs;
    BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                    value_ptrs);
    const char *data_storage_version_ptr =
        data_storage_version.empty() ? nullptr : data_storage_version.c_str();
    auto blob_flags = LanceBlobFlagsForTypes(types);

    // The empty writer creates data files before publishing the new manifest,
    // so destructive cleanup must not interleave with CREATE TABLE either.
    // The target has no catalog entry yet, so use the resolved path identity
    // and let cleanup fail closed on path-derived writers.
    if (!write_ticket) {
      write_ticket = LanceAcquireWriteTicket(
          context,
          LanceBuildResolvedPathDatasetCacheKey(dataset_path, option_keys,
                                                option_values),
          false, LanceFencePhysicalUriForPath(context, dataset_path));
    }

    auto *writer = lance_open_writer_with_storage_options(
        rest_ns ? &create_target : nullptr, dataset_path.c_str(), mode.c_str(),
        key_ptrs.empty() ? nullptr : key_ptrs.data(),
        value_ptrs.empty() ? nullptr : value_ptrs.data(), option_keys.size(),
        LANCE_DEFAULT_MAX_ROWS_PER_FILE, LANCE_DEFAULT_MAX_ROWS_PER_GROUP,
        LANCE_DEFAULT_MAX_BYTES_PER_FILE, data_storage_version_ptr,
        enable_stable_row_ids, LanceGetSessionHandle(context),
        &schema_root.arrow_schema,
        blob_flags.empty() ? nullptr : blob_flags.data(), blob_flags.size(),
        LanceBlobIngestBatchBudget(context));
    if (!writer) {
      throw IOException("Failed to open Lance writer: " +
                        (rest_ns ? table_id_for_ops : dataset_path) +
                        LanceFormatErrorSuffix());
    }
    auto rc = lance_writer_finish(writer);
    lance_close_writer(writer);
    if (rc != 0) {
      throw IOException("Failed to finalize Lance dataset write" +
                        LanceFormatErrorSuffix());
    }

    InvalidateTableEntry(create_info.GetTableName());
    return nullptr;
  }

  bool ReplaceStaleTableEntry(CatalogTransaction transaction,
                              LanceTableEntry &table) {
    if (!transaction.context) {
      return false;
    }
    lock_guard<mutex> guard(table_lock);
    auto found = tables.find(table.name);
    if (found == tables.end() || found->second.get() != &table) {
      return false;
    }
    try {
      found->second =
          shared_ptr<CatalogEntry>(table.Rebuild(*transaction.context));
    } catch (IOException &) {
      return false;
    }
    return true;
  }

private:
  optional_ptr<CatalogEntry>
  LookupDirectoryVersion(ClientContext &context, const Identifier &name,
                         const BoundAtClause &at,
                         optional_ptr<CatalogEntry> cached) {
    auto state = context.registered_state->GetOrCreate<LanceCatalogQueryState>(
        "lance_catalog_entries");
    auto ns = *directory_ns;
    ns.root = state->SnapshotPath(context, ns.snapshot_root);
    // The namespace appends the table name before Lance parses the URL.
    auto binding_key = LanceBuildSnapshotDatasetCacheKey(
        ns.root + "/" + StringUtil::Lower(name.GetIdentifierName()) + ".lance",
        ns.option_keys, ns.option_values);
    auto &names = state->DirectoryName(binding_key, name);
    const bool named = LanceTableEntry::NamedAtReference(at) != nullptr;
    auto bind = [&](const string &physical_name,
                    bool pinned_only = false) -> optional_ptr<CatalogEntry> {
      auto view = LanceDirectoryDefaultGenerator::CreateEntry(
          context, *this, *directory_ns, Identifier(physical_name), binding_key,
          ns.root, &at, pinned_only);
      if (!view) {
        return nullptr;
      }
      names.by_attachment.emplace(this, physical_name);
      if (named) {
        historical_names.insert_or_assign(name, Identifier(physical_name));
      }
      shared_ptr<CatalogEntry> pinned(std::move(view));
      state->Pin(pinned);
      return pinned.get();
    };
    auto previous = names.by_attachment.find(this);
    if (previous != names.by_attachment.end()) {
      return bind(previous->second);
    }
    auto known = historical_names.find(name);
    if (cached || known != historical_names.end()) {
      // Each attachment retains its exact physical spelling, including when
      // a different attachment has cached a case-equivalent directory.
      auto physical_name = cached ? cached->name : known->second;
      if (auto entry = bind(physical_name.GetIdentifierName())) {
        return entry;
      }
      tables.erase(name); // Only a missing physical table permits rediscovery.
      historical_names.erase(name);
    }
    if (names.discovered.empty()) {
      // A warm hit cannot establish uniqueness for a cold attachment.
      names.discovered =
          FindDirectoryNamespaceTable(ns, name.GetIdentifierName());
      if (names.discovered.empty()) {
        // A concurrent DROP can remove the name after an earlier binding.
        // Only reuse an unambiguous snapshot already pinned at this version.
        auto previous_name = names.OnlyBoundName();
        return previous_name.empty() ? nullptr : bind(previous_name, true);
      }
    }
    return bind(names.discovered);
  }

  optional_ptr<CatalogEntry>
  LookupEntryInternal(CatalogTransaction transaction,
                      const EntryLookupInfo &lookup_info,
                      optional_ptr<const Identifier> physical_name = nullptr) {
    auto native = DuckSchemaEntry::LookupEntry(transaction, lookup_info);
    if (native || lookup_info.GetCatalogType() != CatalogType::TABLE_ENTRY) {
      return native;
    }
    lock_guard<mutex> guard(table_lock);
    auto &name = lookup_info.GetEntryIdentifier();
    auto found = tables.find(name);
    if (!transaction.context) {
      // Native dependency commit checks have no query context. Keep cached
      // tables visible without opening datasets or resolving credentials.
      return found == tables.end() ? nullptr : found->second.get();
    }
    auto at_clause = lookup_info.GetAtClause();
    if (directory_ns && at_clause &&
        StringUtil::CIEquals(at_clause->Unit().GetIdentifierName(),
                             "VERSION")) {
      return LookupDirectoryVersion(
          *transaction.context, name, *at_clause,
          found == tables.end() ? nullptr : found->second.get());
    }
    Identifier backend_name = name;
    string managed_uri;
    if (rest_ns) {
      auto known = historical_names.find(name);
      if (found != tables.end()) {
        backend_name = found->second->name;
      } else if (known != historical_names.end()) {
        backend_name = known->second;
      }
      if (metadata_lookup_context == transaction.context.get() && !at_clause) {
        auto entry = table_default_generator->CreateDefaultEntry(
            *transaction.context, backend_name, nullptr);
        if (!entry &&
            backend_name.GetIdentifierName() != name.GetIdentifierName()) {
          entry = table_default_generator->CreateDefaultEntry(
              *transaction.context, name, nullptr);
        }
        return entry ? PinLanceCatalogEntry(
                           *transaction.context,
                           shared_ptr<CatalogEntry>(std::move(entry)))
                     : nullptr;
      }
      if (at_clause) {
        optional_idx version;
        auto reference = LanceTableEntry::NamedAtReference(*at_clause);
        if (LanceTableEntry::IsNumericAtVersion(*at_clause)) {
          try {
            version = LanceTableEntry::ParseNumericAtVersion(*at_clause);
          } catch (const Exception &) {
            // Let normal lookup diagnose a missing table before the AT binder
            // reports an invalid selector.
          }
        }
        if (version.IsValid() ||
            (reference && StringUtil::StartsWith(*reference, "tag:"))) {
          auto &context = *transaction.context;
          auto state =
              context.registered_state->GetOrCreate<LanceCatalogQueryState>(
                  "lance_catalog_entries");
          auto &statement_names = state->RestNames(context, *this);
          auto bound = statement_names.find(name);
          if (bound != statement_names.end()) {
            backend_name = bound->second;
          }
          auto &generator = static_cast<LanceRestNamespaceDefaultGenerator &>(
              *table_default_generator);
          auto view =
              generator.CreateVersionEntry(*transaction.context, backend_name,
                                           version, reference, managed_uri);
          if (!view && managed_uri.empty() && bound == statement_names.end()) {
            // The exact cached spelling disappeared. A different case-sensitive
            // REST ID can now occupy this case-insensitive DuckDB name.
            tables.erase(name);
            found = tables.end();
            historical_names.erase(name);
            if (backend_name.GetIdentifierName() != name.GetIdentifierName()) {
              backend_name = name;
              view = generator.CreateVersionEntry(*transaction.context,
                                                  backend_name, version,
                                                  reference, managed_uri);
            }
          }
          if (view) {
            if (bound == statement_names.end()) {
              statement_names.emplace(name, backend_name);
              historical_names.insert_or_assign(name, backend_name);
            }
            return PinLanceCatalogEntry(
                *transaction.context,
                shared_ptr<CatalogEntry>(std::move(view)));
          }
          if (managed_uri.empty()) {
            return nullptr;
          }
        }
      }
    }
    auto read_schema = physical_name ? ReadDirectoryInventorySchema
                                     : LanceTableSchema::FromDataset;
    if (found == tables.end()) {
      if (directory_ns) {
        if (physical_name) {
          backend_name = *physical_name;
        } else {
          auto known = historical_names.find(name);
          auto matched = FindDirectoryNamespaceTable(
              *directory_ns, name.GetIdentifierName(),
              known == historical_names.end()
                  ? string()
                  : known->second.GetIdentifierName());
          if (matched.empty()) {
            return nullptr;
          }
          backend_name = Identifier(std::move(matched));
        }
      }
      auto entry = table_default_generator->CreateDefaultEntry(
          *transaction.context, backend_name, read_schema);
      if (!entry && rest_ns &&
          backend_name.GetIdentifierName() != name.GetIdentifierName()) {
        historical_names.erase(name);
        entry = table_default_generator->CreateDefaultEntry(
            *transaction.context, name);
      }
      if (!entry) {
        return nullptr;
      }
      found = tables.emplace(name, shared_ptr<CatalogEntry>(std::move(entry)))
                  .first;
    }
    {
      auto &table = found->second->Cast<LanceTableEntry>();
      try {
        auto &context = *transaction.context;
        if (rest_ns && !at_clause && LanceNamespaceQueryTableEnabled(context)) {
          auto cfg = table.NamespaceConfig();
          auto binding = DescribeRestTable(context, cfg);
          if (!binding) {
            return nullptr;
          }
          // A query-only service can supply all binding metadata without
          // granting storage access. DML checks its target separately.
          if (!binding->schema_json.empty() &&
              (binding->managed || binding->uri.empty())) {
            if (!table.MatchesLiveSchemaState(
                    LanceTableSchemaFromJson(context, binding->schema_json))) {
              found->second = shared_ptr<CatalogEntry>(
                  table_default_generator->CreateDefaultEntry(
                      context, backend_name, read_schema));
            }
          } else if (binding->managed) {
            cfg.read_binding = binding;
            auto dataset = LanceOpenManagedRead(context, cfg);
            if (!table.MatchesLiveSchemaState(
                    read_schema(context, dataset->Handle()))) {
              found->second = shared_ptr<CatalogEntry>(
                  table_default_generator->CreateDefaultEntry(
                      context, backend_name, read_schema));
            }
          } else if (table.IsSchemaStale(context, read_schema)) {
            found->second =
                shared_ptr<CatalogEntry>(table.Rebuild(context, read_schema));
          }
        } else if (table.IsSchemaStale(*transaction.context, read_schema)) {
          found->second = shared_ptr<CatalogEntry>(
              table.Rebuild(*transaction.context, read_schema));
        }
      } catch (IOException &) {
        // Preserve metadata access and DROP when storage is unavailable.
        // Scan and DML binding still validate the live schema and fail closed.
      }
    }
    auto latest = PinLanceCatalogEntry(*transaction.context, found->second);
    if (!at_clause) {
      return latest;
    }
    // Resolved against the latest entry so a missing table fails the same way;
    // the view is per lookup and never cached. The query pins it.
    auto view = latest->Cast<LanceTableEntry>().AtClause(
        *transaction.context, *at_clause, managed_uri);
    return PinLanceCatalogEntry(*transaction.context,
                                shared_ptr<CatalogEntry>(std::move(view)));
  }

  void InvalidateTableEntry(const Identifier &name) {
    lock_guard<mutex> guard(table_lock);
    tables.erase(name);
    historical_names.erase(name);
  }

  shared_ptr<LanceDirectoryNamespaceConfig> directory_ns;
  shared_ptr<LanceRestNamespaceConfig> rest_ns;
  unique_ptr<LanceTableGenerator> table_default_generator;
  mutex table_lock;
  identifier_map_t<shared_ptr<CatalogEntry>> tables;
  // A historical entry must not publish its columns as the live schema. Keep
  // only the exact spelling originally resolved by this DuckDB attachment.
  identifier_map_t<Identifier> historical_names;
};

static bool IsProtectedLanceSchema(const Identifier &name) {
  return name == DEFAULT_SCHEMA ||
         DefaultSchemaGenerator::IsDefaultSchema(name);
}

// Native CatalogSet owns schema entries and calls GetDefaultEntries without a
// context. ScanSchemas preloads the snapshot; point creation loads it itself.
class LanceSchemaDefaultGenerator final : public DefaultGenerator {
public:
  LanceSchemaDefaultGenerator(Catalog &catalog,
                              shared_ptr<LanceRestNamespaceConfig> ns)
      : DefaultGenerator(catalog), ns(std::move(ns)) {}

  void EnsureLoaded(ClientContext &context) {
    if (!TryEnsureLoaded(context)) {
      throw NotImplementedException(
          "Child namespace discovery is not supported" + unsupported_error);
    }
  }

  bool TryEnsureLoaded(ClientContext &context) {
    lock_guard<mutex> guard(snapshot_lock);
    if (state == DiscoveryState::Loaded) {
      return true;
    }
    if (state == DiscoveryState::Unsupported) {
      return false;
    }
    string bearer_token;
    string api_key;
    ns->ResolveAuth(context, bearer_token, api_key);
    LanceStringList result = {};
    auto rc = lance_namespace_list_namespaces(
        ns->endpoint.c_str(), ns->namespace_id.c_str(), bearer_token.c_str(),
        api_key.c_str(), ns->delimiter.c_str(), ns->headers_tsv.c_str(),
        &result);
    if (rc != 0) {
      auto code = lance_last_error_code();
      auto error = LanceFormatErrorSuffix();
      if (code == NAMESPACE_UNSUPPORTED) {
        state = DiscoveryState::Unsupported;
        unsupported_error = std::move(error);
        return false;
      }
      throw IOException(
          "Failed to list Lance child namespaces: " + ns->namespace_id + error);
    }
    auto listed = LanceConsumeStringList(result);
    identifier_map_t<string> validated;
    for (const auto &name : listed) {
      auto identifier = Identifier(name);
      if (IsProtectedLanceSchema(identifier)) {
        throw CatalogException(
            "Lance child namespace '%s' conflicts with a reserved schema",
            name);
      }
      (void)AppendRestNamespaceId(ns->namespace_id, name, ns->delimiter);
      auto inserted = validated.emplace(identifier, name);
      if (!inserted.second) {
        throw CatalogException(
            "Ambiguous Lance child namespace names '%s' and '%s'",
            inserted.first->second, name);
      }
    }
    names = std::move(validated);
    state = DiscoveryState::Loaded;
    return true;
  }

  shared_ptr<LanceRestNamespaceConfig> ChildConfig(const string &name) const {
    auto child = make_shared_ptr<LanceRestNamespaceConfig>(*ns);
    child->namespace_id =
        AppendRestNamespaceId(ns->namespace_id, name, ns->delimiter);
    return child;
  }

  unique_ptr<CatalogEntry> CreateDefaultEntry(CatalogTransaction transaction,
                                              const Identifier &name) override {
    if (DefaultSchemaGenerator::IsDefaultSchema(name)) {
      DefaultSchemaGenerator defaults(catalog);
      return defaults.CreateDefaultEntry(transaction, name);
    }
    if (name == DEFAULT_SCHEMA || !transaction.context) {
      return nullptr;
    }
    auto &context = *transaction.context;
    EnsureLoaded(context);
    string physical_name;
    {
      lock_guard<mutex> guard(snapshot_lock);
      auto found = names.find(name);
      if (found == names.end()) {
        return nullptr;
      }
      physical_name = found->second;
    }
    CreateSchemaInfo info;
    info.SetSchema(Identifier(physical_name));
    auto entry = make_uniq<LanceSchemaEntry>(catalog, info, nullptr,
                                             ChildConfig(physical_name));
    return unique_ptr_cast<LanceSchemaEntry, CatalogEntry>(std::move(entry));
  }

  vector<Identifier> GetDefaultEntries() override {
    lock_guard<mutex> guard(snapshot_lock);
    if (state == DiscoveryState::Unsupported) {
      throw NotImplementedException(
          "Child namespace discovery is not supported" + unsupported_error);
    }
    if (state != DiscoveryState::Loaded) {
      throw InternalException(
          "Lance schema enumeration requires a query context");
    }
    DefaultSchemaGenerator defaults(catalog);
    auto result = defaults.GetDefaultEntries();
    for (const auto &name : names) {
      result.push_back(name.first);
    }
    return result;
  }

  void Remember(const Identifier &name) {
    lock_guard<mutex> guard(snapshot_lock);
    names[name] = name.GetIdentifierName();
  }

  void Forget(const Identifier &name) {
    lock_guard<mutex> guard(snapshot_lock);
    names.erase(name);
  }

private:
  shared_ptr<LanceRestNamespaceConfig> ns;
  mutex snapshot_lock;
  enum class DiscoveryState : uint8_t { Uninitialized, Loaded, Unsupported };
  DiscoveryState state = DiscoveryState::Uninitialized;
  string unsupported_error;
  // Mirrored by ErrorCode::NamespaceUnsupported in rust/error.rs.
  static constexpr int32_t NAMESPACE_UNSUPPORTED = 64;
  identifier_map_t<string> names;
};

void LanceTableEntry::MutateTag(ClientContext &context, const string &tag,
                                const int64_t *version) const {
  auto &owner = dynamic_cast<LanceSchemaEntry &>(schema);
  owner.MutateTag(context, *this, tag, version);
}

bool LanceTryReplaceStaleTableEntry(ClientContext &context,
                                    LanceTableEntry &table) {
  auto *lance_schema = dynamic_cast<LanceSchemaEntry *>(&table.schema);
  if (!lance_schema) {
    return false;
  }
  auto transaction = table.ParentCatalog().GetCatalogTransaction(context);
  return lance_schema->ReplaceStaleTableEntry(transaction, table);
}

class LanceDuckCatalog final : public DuckCatalog {
public:
  using DuckCatalog::PlanDelete;
  using DuckCatalog::PlanMergeInto;

  LanceDuckCatalog(AttachedDatabase &db,
                   shared_ptr<LanceDirectoryNamespaceConfig> directory_ns,
                   shared_ptr<LanceRestNamespaceConfig> rest_ns)
      : DuckCatalog(db), directory_ns(std::move(directory_ns)),
        rest_ns(std::move(rest_ns)) {
    if (this->rest_ns) {
      auto generator =
          make_uniq<LanceSchemaDefaultGenerator>(*this, this->rest_ns);
      schema_generator = generator.get();
      GetSchemaCatalogSet().SetDefaultGenerator(std::move(generator));
    }
  }

  bool SupportsNestedSchemas() const override { return false; }

  // Lance tables are versioned datasets: AT (VERSION | TIMESTAMP => ...) binds
  // a read-only view of one version (see
  // LanceSchemaEntry::LookupEntryInternal).
  bool SupportsTimeTravel() const override { return true; }

  bool IsDirectory() const { return directory_ns != nullptr; }

  bool SupportsMultipleDMLCTEs() const override { return false; }

  ErrorData SupportsCreateSchema(CreateSchemaInfo &info) override {
    if (info.IsNested()) {
      return ErrorData(ExceptionType::NOT_IMPLEMENTED,
                       "Nested schemas are not supported by Lance attachments");
    }
    if (info.internal || IsProtectedLanceSchema(info.SchemaName())) {
      return ErrorData();
    }
    if (!rest_ns) {
      return ErrorData(
          ExceptionType::NOT_IMPLEMENTED,
          "CREATE SCHEMA is not supported for legacy Lance directory "
          "namespaces because manifest mode is disabled");
    }
    if (!info.options.empty()) {
      return ErrorData(ExceptionType::NOT_IMPLEMENTED,
                       "Lance schema options are not supported");
    }
    return ErrorData();
  }

  optional_ptr<CatalogEntry> CreateSchema(CatalogTransaction transaction,
                                          CreateSchemaInfo &info) override {
    if (info.internal) {
      return DuckCatalog::CreateSchema(transaction, info);
    }
    auto supported = SupportsCreateSchema(info);
    if (supported.HasError()) {
      supported.Throw();
    }
    auto &context = transaction.GetContext();
    if (!context.transaction.IsAutoCommit()) {
      throw NotImplementedException(
          "Lance schema DDL does not support explicit transactions");
    }
    if (info.on_conflict == OnCreateConflict::REPLACE_ON_CONFLICT) {
      throw NotImplementedException(
          "CREATE OR REPLACE SCHEMA is not supported for Lance namespaces");
    }
    if (IsProtectedLanceSchema(info.SchemaName())) {
      return DuckCatalog::CreateSchema(transaction, info);
    }
    schema_generator->EnsureLoaded(context);
    auto child =
        schema_generator->ChildConfig(info.SchemaName().GetIdentifierName());
    auto entry = make_uniq<LanceSchemaEntry>(*this, info, nullptr, child);
    auto *created = entry.get();
    LogicalDependencyList dependencies;
    if (!GetSchemaCatalogSet().CreateEntry(transaction, info.SchemaName(),
                                           std::move(entry), dependencies)) {
      (void)info.ShouldReplaceOnConflict();
      return nullptr;
    }
    string bearer_token;
    string api_key;
    child->ResolveAuth(context, bearer_token, api_key);
    auto rc = lance_namespace_create_namespace(
        child->endpoint.c_str(), child->namespace_id.c_str(),
        bearer_token.c_str(), api_key.c_str(), child->delimiter.c_str(),
        child->headers_tsv.c_str(),
        info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT);
    if (rc != 0) {
      throw IOException("Failed to create Lance namespace: " +
                        child->namespace_id + LanceFormatErrorSuffix());
    }
    schema_generator->Remember(info.SchemaName());
    return created;
  }

  using DuckCatalog::ScanSchemas;

  void
  ScanSchemas(ClientContext &context,
              std::function<void(SchemaCatalogEntry &)> callback) override {
    if (schema_generator && !schema_generator->TryEnsureLoaded(context)) {
      // DuckDB's system tables scan every schema before applying SQL filters.
      // An unsupported discovery operation can still expose known native
      // entries without marking the default generator complete. Named child
      // lookup continues to report the capability error.
      DuckCatalog::ScanSchemas(std::move(callback));
      return;
    }
    DuckCatalog::ScanSchemas(context, std::move(callback));
  }

  void DropSchema(ClientContext &context, DropInfo &info) override {
    if (info.GetQualifiedName().Path().size() > 2) {
      throw NotImplementedException(
          "Nested schemas are not supported by Lance attachments");
    }
    if (!context.transaction.IsAutoCommit()) {
      throw NotImplementedException(
          "Lance schema DDL does not support explicit transactions");
    }
    auto transaction = GetCatalogTransaction(context);
    auto schema = LookupSchema(
        transaction,
        EntryLookupInfo(CatalogType::SCHEMA_ENTRY, info.GetQualifiedName()),
        info.if_not_found);
    if (!schema) {
      return;
    }
    if (schema->internal || IsProtectedLanceSchema(schema->name)) {
      throw CatalogException("Cannot drop protected Lance schema '%s'",
                             schema->name);
    }
    auto *lance_schema = dynamic_cast<LanceSchemaEntry *>(schema.get());
    if (!rest_ns || !lance_schema) {
      throw NotImplementedException(
          "DROP SCHEMA is not supported for this Lance schema");
    }
    const auto name = schema->name;
    auto child = schema_generator->ChildConfig(name.GetIdentifierName());
    auto keys = lance_schema->CachedDatasetKeys(context);
    if (!GetSchemaCatalogSet().DropEntry(transaction, name, info.cascade,
                                         info.allow_drop_internal)) {
      if (info.if_not_found == OnEntryNotFound::THROW_EXCEPTION) {
        throw CatalogException("Lance schema '%s' does not exist", name);
      }
      return;
    }
    string bearer_token;
    string api_key;
    child->ResolveAuth(context, bearer_token, api_key);
    auto rc = lance_namespace_drop_namespace(
        child->endpoint.c_str(), child->namespace_id.c_str(),
        bearer_token.c_str(), api_key.c_str(), child->delimiter.c_str(),
        child->headers_tsv.c_str(),
        info.if_not_found == OnEntryNotFound::RETURN_NULL, info.cascade);
    if (rc != 0) {
      // Throwing rolls back the native schema, view and dependency tombstones.
      throw IOException("Failed to drop Lance namespace: " +
                        child->namespace_id + LanceFormatErrorSuffix());
    }
    schema_generator->Forget(name);
    for (const auto &key : keys) {
      LanceInvalidateDatasetCache(context, key);
    }
  }

  using DuckCatalog::PlanUpdate;

  // Lance table entries mirror external datasets whose commits never bump any
  // DuckDB catalog version, so a "current" version number would vouch for
  // state this catalog cannot actually track. Returning an invalid version
  // opts the catalog out of catalog-version identity checks - the documented
  // escape hatch in CheckCatalogIdentity (prepared_statement_data.cpp) for
  // catalogs that don't support catalog versions - which forces every EXECUTE
  // of a prepared statement that reads or writes this catalog to rebind and
  // observe the same latest state as ad-hoc statements. Scans already force
  // this through LanceScanBindData::SupportStatementCache() returning false,
  // but target-only DML (INSERT/UPDATE/DELETE/MERGE without a scan of the
  // target, e.g. INSERT ... VALUES) binds no scan: its cached physical plan
  // pins a LanceTableEntry reference that would outlive a catalog-entry
  // replacement and bypass all bind-time freshness checks.
  optional_idx GetCatalogVersion(ClientContext &) override {
    return optional_idx();
  }

  ErrorData SupportsCreateTable(BoundCreateTableInfo &info) override {
    auto &base = info.Base().Cast<CreateTableInfo>();
    if (!base.partition_keys.empty()) {
      return ErrorData(ExceptionType::CATALOG,
                       StringUtil::Format("PARTITIONED BY is not supported "
                                          "for tables in a %s catalog",
                                          GetCatalogType()));
    }
    if (!base.sort_keys.empty()) {
      return ErrorData(
          ExceptionType::CATALOG,
          StringUtil::Format("SORTED BY is not supported for tables in a %s "
                             "catalog",
                             GetCatalogType()));
    }
    try {
      CheckCreateTableOptions(base);
    } catch (CatalogException &ex) {
      return ErrorData(ex);
    }
    return ErrorData();
  }

  PhysicalOperator &PlanUpdate(ClientContext &context,
                               PhysicalPlanGenerator &planner,
                               LogicalUpdate &op,
                               PhysicalOperator &plan) override {
    if (dynamic_cast<LanceTableEntry *>(&op.table)) {
      return PlanLanceUpdateOverwrite(context, planner, op, plan);
    }
    return DuckCatalog::PlanUpdate(context, planner, op, plan);
  }

  PhysicalOperator &PlanInsert(ClientContext &context,
                               PhysicalPlanGenerator &planner,
                               LogicalInsert &op,
                               optional_ptr<PhysicalOperator> plan) override {
    if (dynamic_cast<LanceTableEntry *>(&op.table)) {
      return PlanLanceInsertAppend(context, planner, op, plan);
    }
    return DuckCatalog::PlanInsert(context, planner, op, plan);
  }

  PhysicalOperator &PlanDelete(ClientContext &context,
                               PhysicalPlanGenerator &planner,
                               LogicalDelete &op,
                               PhysicalOperator &plan) override;

  PhysicalOperator &PlanMergeInto(ClientContext &context,
                                  PhysicalPlanGenerator &planner,
                                  LogicalMergeInto &op,
                                  PhysicalOperator &plan) override {
    if (dynamic_cast<LanceTableEntry *>(&op.table)) {
      return PlanLanceMergeInto(context, planner, op, plan);
    }
    return DuckCatalog::PlanMergeInto(context, planner, op, plan);
  }

  PhysicalOperator &PlanCreateTableAs(ClientContext &context,
                                      PhysicalPlanGenerator &planner,
                                      LogicalCreateTable &op,
                                      PhysicalOperator &plan) override {
    auto &create_info = op.info->Base();
    if (rest_ns) {
      RequireLanceTableDDLAutocommit(context);
    }
    CheckCreateTableOptions(create_info);
    auto data_storage_version =
        GetCreateTableDataStorageVersionOption(create_info);
    auto enable_stable_row_ids = GetCreateTableStableRowIdsOption(create_info);
    if (create_info.temporary) {
      throw NotImplementedException(
          "Lance ATTACH TYPE LANCE does not support TEMPORARY tables");
    }
    if (rest_ns) {
      auto *schema = dynamic_cast<LanceSchemaEntry *>(&op.schema);
      auto target_ns = schema ? schema->RestNamespace() : nullptr;
      if (!target_ns) {
        throw BinderException("CREATE TABLE AS requires a Lance schema");
      }
      class PhysicalLanceCreateTableAs final : public PhysicalOperator {
      public:
        PhysicalLanceCreateTableAs(
            PhysicalPlan &physical_plan, vector<LogicalType> types_p,
            string endpoint, string namespace_id, string delimiter,
            string bearer_token_override, string api_key_override,
            string headers_tsv, string table_name, string writer_mode,
            string data_storage_version, int8_t enable_stable_row_ids_p,
            vector<string> column_names_p, vector<LogicalType> column_types_p,
            idx_t estimated_cardinality)
            : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                               std::move(types_p), estimated_cardinality),
              endpoint(std::move(endpoint)),
              namespace_id(std::move(namespace_id)),
              delimiter(std::move(delimiter)),
              bearer_token_override(std::move(bearer_token_override)),
              api_key_override(std::move(api_key_override)),
              headers_tsv(std::move(headers_tsv)),
              table_name(std::move(table_name)),
              writer_mode(std::move(writer_mode)),
              data_storage_version(std::move(data_storage_version)),
              enable_stable_row_ids(enable_stable_row_ids_p),
              column_names(std::move(column_names_p)),
              column_types(std::move(column_types_p)) {}

        bool IsSink() const override { return true; }
        bool IsSource() const override { return true; }
        bool ParallelSink() const override { return false; }
        bool SinkOrderDependent() const override { return false; }

        struct GlobalState final : public GlobalSinkState {
          mutex lock;

          string endpoint;
          string namespace_id;
          string delimiter;
          string bearer_token_override;
          string api_key_override;
          string headers_tsv;
          string table_name;
          string writer_mode;
          string data_storage_version;
          int8_t enable_stable_row_ids = LANCE_STABLE_ROW_IDS_UNSPECIFIED;

          string table_id;

          vector<string> column_names;
          vector<LogicalType> column_types;

          idx_t insert_count = 0;
          void *writer = nullptr;
          // Held from the writer's first file write until Finalize publishes
          // the manifest, so cleanup cannot interleave with the CTAS write.
          LanceWriteTicketPtr write_ticket;
          ArrowSchemaWrapper schema_root;

          explicit GlobalState(string endpoint_p, string namespace_id_p,
                               string delimiter_p, string bearer_override_p,
                               string api_override_p, string headers_tsv_p,
                               string table_name_p, string writer_mode_p,
                               string data_storage_version_p,
                               int8_t enable_stable_row_ids_p,
                               vector<string> col_names_p,
                               vector<LogicalType> col_types_p)
              : endpoint(std::move(endpoint_p)),
                namespace_id(std::move(namespace_id_p)),
                delimiter(std::move(delimiter_p)),
                bearer_token_override(std::move(bearer_override_p)),
                api_key_override(std::move(api_override_p)),
                headers_tsv(std::move(headers_tsv_p)),
                table_name(std::move(table_name_p)),
                writer_mode(std::move(writer_mode_p)),
                data_storage_version(std::move(data_storage_version_p)),
                enable_stable_row_ids(enable_stable_row_ids_p),
                column_names(std::move(col_names_p)),
                column_types(std::move(col_types_p)) {}

          ~GlobalState() override {
            if (writer) {
              lance_close_writer(writer);
              writer = nullptr;
            }
          }
        };

        unique_ptr<GlobalSinkState>
        GetGlobalSinkState(ClientContext &context) const override {
          auto state = make_uniq<GlobalState>(
              endpoint, namespace_id, delimiter, bearer_token_override,
              api_key_override, headers_tsv, table_name, writer_mode,
              data_storage_version, enable_stable_row_ids, column_names,
              column_types);

          auto props = context.GetClientProperties();
          memset(&state->schema_root.arrow_schema, 0,
                 sizeof(state->schema_root.arrow_schema));
          ArrowConverter::ToArrowSchema(&state->schema_root.arrow_schema,
                                        state->column_types,
                                        state->column_names, props);
          LanceNormalizeArrowListFieldNames(&state->schema_root.arrow_schema);
          // Reject before the overwrite below drops the REST table. The
          // namespace DROP/declaration is irreversible for DuckDB rollback,
          // so admit the writer side of the fence before either happens.
          CheckLanceWriteSchema(state->schema_root.arrow_schema);
          state->write_ticket = LanceAcquireWriteTicket(
              context,
              "namespace|" + state->endpoint + "|" + state->namespace_id + "|" +
                  state->table_name,
              false, "");

          unordered_map<string, Value> overrides;
          if (!state->bearer_token_override.empty()) {
            overrides["bearer_token"] = Value(state->bearer_token_override);
          }
          if (!state->api_key_override.empty()) {
            overrides["api_key"] = Value(state->api_key_override);
          }

          string bearer_token;
          string api_key;
          ResolveLanceNamespaceAuth(context, state->endpoint, overrides,
                                    bearer_token, api_key);

          vector<string> discovered;
          string list_error;
          if (!TryLanceNamespaceListTables(
                  context, state->endpoint, state->namespace_id, bearer_token,
                  api_key, state->delimiter, state->headers_tsv, discovered,
                  list_error)) {
            throw IOException(
                "Failed to list tables from Lance namespace: " +
                (list_error.empty() ? "unknown error" : list_error));
          }
          FindRestNamespaceTableId(state->namespace_id, state->table_name,
                                   state->delimiter, discovered,
                                   state->table_id);

          // REST namespace metadata changes (DROP + CREATE empty table) happen
          // before the writer starts and are not part of the Lance data
          // transaction. A failed write therefore publishes no Lance data
          // version, but an overwrite cannot roll the namespace catalog entry
          // back; this is the existing REST service boundary, not a
          // distributed namespace transaction.
          if (state->writer_mode == "overwrite") {
            string drop_error;
            if (!TryLanceNamespaceDropTable(context, state->endpoint,
                                            state->table_id, bearer_token,
                                            api_key, state->delimiter,
                                            state->headers_tsv, drop_error)) {
              throw IOException(
                  "Failed to drop Lance table via namespace: " +
                  (drop_error.empty() ? "unknown error" : drop_error));
            }
          }

          LanceNamespaceTableTarget create_target{
              state->endpoint.c_str(),  state->table_id.c_str(),
              bearer_token.c_str(),     api_key.c_str(),
              state->delimiter.c_str(), state->headers_tsv.c_str()};

          const char *data_storage_version_ptr =
              state->data_storage_version.empty()
                  ? nullptr
                  : state->data_storage_version.c_str();
          auto blob_flags = LanceBlobFlagsForTypes(state->column_types);
          // The writer is opened in GetGlobalSinkState and finished in
          // Finalize; the global state owns the ticket across both.
          state->writer = lance_open_writer_with_storage_options(
              &create_target, nullptr, state->writer_mode.c_str(), nullptr,
              nullptr, 0, LANCE_DEFAULT_MAX_ROWS_PER_FILE,
              LANCE_DEFAULT_MAX_ROWS_PER_GROUP,
              LANCE_DEFAULT_MAX_BYTES_PER_FILE, data_storage_version_ptr,
              state->enable_stable_row_ids, LanceGetSessionHandle(context),
              &state->schema_root.arrow_schema,
              blob_flags.empty() ? nullptr : blob_flags.data(),
              blob_flags.size(), LanceBlobIngestBatchBudget(context));
          if (!state->writer) {
            throw IOException("Failed to open Lance writer: " +
                              state->table_id + LanceFormatErrorSuffix());
          }

          return std::move(state);
        }

        struct LocalState final : public LocalSinkState {};
        unique_ptr<LocalSinkState>
        GetLocalSinkState(ExecutionContext &) const override {
          return make_uniq<LocalState>();
        }

        SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                            OperatorSinkInput &input) const override {
          if (chunk.size() == 0) {
            return SinkResultType::NEED_MORE_INPUT;
          }

          auto &gstate = input.global_state.Cast<GlobalState>();
          lock_guard<mutex> guard(gstate.lock);

          unordered_map<idx_t, const shared_ptr<ArrowTypeExtensionData>>
              extension_type_cast;
          auto props = context.client.GetClientProperties();

          // Resolve and validate source access before exporting the Arrow
          // array so a policy/secret failure cannot leak it.
          LanceBatchSourceOptions source_options;
          LanceCollectIngestSourceOptions(context.client, chunk,
                                          source_options);

          LanceValidateUhugeintValues(context.client, chunk);
          ArrowArray array;
          memset(&array, 0, sizeof(array));
          ArrowConverter::ToArrowArray(chunk, &array, props,
                                       extension_type_cast);

          auto rc = LanceWriteBlobBatch(gstate.writer, &array, source_options);
          if (array.release) {
            array.release(&array);
          }
          if (rc != 0) {
            throw IOException("Failed to write to Lance dataset" +
                              LanceFormatErrorSuffix());
          }
          gstate.insert_count += chunk.size();
          return SinkResultType::NEED_MORE_INPUT;
        }

        SinkCombineResultType
        Combine(ExecutionContext &, OperatorSinkCombineInput &) const override {
          return SinkCombineResultType::FINISHED;
        }

        SinkFinalizeType
        Finalize(Pipeline &, Event &, ClientContext &context,
                 OperatorSinkFinalizeInput &input) const override {
          (void)context;
          auto &gstate = input.global_state.Cast<GlobalState>();

          {
            lock_guard<mutex> guard(gstate.lock);
            auto rc = lance_writer_finish(gstate.writer);
            lance_close_writer(gstate.writer);
            gstate.writer = nullptr;
            if (rc != 0) {
              throw IOException("Failed to finalize Lance CTAS write" +
                                LanceFormatErrorSuffix());
            }
          }

          return SinkFinalizeType::READY;
        }

        class SourceState : public GlobalSourceState {
        public:
          bool emitted = false;
        };

        unique_ptr<GlobalSourceState>
        GetGlobalSourceState(ClientContext &) const override {
          return make_uniq<SourceState>();
        }

        SourceResultType
        GetDataInternal(ExecutionContext &, DataChunk &chunk,
                        OperatorSourceInput &input) const override {
          auto &state = input.global_state.Cast<SourceState>();
          if (state.emitted) {
            return SourceResultType::FINISHED;
          }
          state.emitted = true;

          auto &gstate = sink_state->Cast<GlobalState>();
          chunk.data[0].Append(
              Value::BIGINT(NumericCast<int64_t>(gstate.insert_count)));
          return SourceResultType::FINISHED;
        }

        string GetName() const override { return "LanceCreateTableAs"; }

      private:
        string endpoint;
        string namespace_id;
        string delimiter;
        string bearer_token_override;
        string api_key_override;
        string headers_tsv;
        string table_name;
        string writer_mode;
        string data_storage_version;
        int8_t enable_stable_row_ids;
        vector<string> column_names;
        vector<LogicalType> column_types;
      };

      // Use LIST TABLES to implement conflict behavior in a side-effect-free
      // way.
      unordered_map<string, Value> overrides;
      if (!target_ns->bearer_token_override.empty()) {
        overrides["bearer_token"] = Value(target_ns->bearer_token_override);
      }
      if (!target_ns->api_key_override.empty()) {
        overrides["api_key"] = Value(target_ns->api_key_override);
      }
      string bearer_token;
      string api_key;
      ResolveLanceNamespaceAuth(context, target_ns->endpoint, overrides,
                                bearer_token, api_key);

      vector<string> discovered;
      string list_error;
      if (!TryLanceNamespaceListTables(
              context, target_ns->endpoint, target_ns->namespace_id,
              bearer_token, api_key, target_ns->delimiter,
              target_ns->headers_tsv, discovered, list_error)) {
        throw IOException("Failed to list tables from Lance namespace: " +
                          (list_error.empty() ? "unknown error" : list_error));
      }

      string existing_id;
      auto exists = FindRestNamespaceTableId(
          target_ns->namespace_id,
          create_info.GetTableName().GetIdentifierName(), target_ns->delimiter,
          discovered, existing_id);

      if (create_info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT &&
          exists) {
        return planner.Make<PhysicalEmptyResult>(op.types,
                                                 op.estimated_cardinality);
      }
      if (create_info.on_conflict == OnCreateConflict::ERROR_ON_CONFLICT &&
          exists) {
        throw IOException("Lance table already exists: " + existing_id);
      }

      auto names = create_info.columns.GetColumnNames();
      auto types = create_info.columns.GetColumnTypes();
      string mode = CreateTableModeFromConflict(create_info.on_conflict);
      auto &create_as = planner.Make<PhysicalLanceCreateTableAs>(
          op.types, target_ns->endpoint, target_ns->namespace_id,
          target_ns->delimiter, target_ns->bearer_token_override,
          target_ns->api_key_override, target_ns->headers_tsv,
          create_info.GetTableName().GetIdentifierName(), mode,
          data_storage_version, enable_stable_row_ids, std::move(names),
          std::move(types), op.estimated_cardinality);
      create_as.children.push_back(plan);
      return create_as;
    }

    if (!IsSafeDatasetTableName(
            create_info.GetTableName().GetIdentifierName())) {
      throw InvalidInputException(
          "Unsafe Lance dataset name for CREATE TABLE: " +
          create_info.GetTableName().GetIdentifierName());
    }
    if (!directory_ns || directory_ns->root.empty()) {
      throw InternalException("Lance directory namespace root is empty");
    }

    auto physical_table = FindDirectoryNamespaceTable(
        *directory_ns, create_info.GetTableName().GetIdentifierName());
    auto exists = !physical_table.empty();
    if (!exists) {
      physical_table = create_info.GetTableName().GetIdentifierName();
    }
    auto dataset_path = JoinNamespacePath(directory_ns->root,
                                          GetDatasetDirName(physical_table));

    if (create_info.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT &&
        exists) {
      return planner.Make<PhysicalEmptyResult>(op.types,
                                               op.estimated_cardinality);
    }
    if (create_info.on_conflict == OnCreateConflict::ERROR_ON_CONFLICT &&
        exists) {
      throw IOException("Lance dataset already exists: " + dataset_path);
    }

    auto mode = CreateTableModeFromConflict(create_info.on_conflict);

    CopyInfo copy_info;
    copy_info.is_from = false;
    copy_info.format = "lance";
    copy_info.file_path = dataset_path;
    copy_info.options["mode"] = {Value(mode)};
    if (!data_storage_version.empty()) {
      copy_info.options["data_storage_version"] = {Value(data_storage_version)};
    }
    if (enable_stable_row_ids != LANCE_STABLE_ROW_IDS_UNSPECIFIED) {
      copy_info.options["enable_stable_row_ids"] = {
          Value::BOOLEAN(enable_stable_row_ids == 1)};
    }

    return PlanLanceDirectoryCTAS(
        context, planner, copy_info,
        StringsToIdentifiers(create_info.columns.GetColumnNames()),
        create_info.columns.GetColumnTypes(), plan);
  }

  // Lance plans DELETE before the child plan exists, so a plain
  // `DELETE FROM t` can drop whole fragments instead of scanning every row id.
  PhysicalOperator &PlanDelete(ClientContext &context,
                               PhysicalPlanGenerator &planner,
                               LogicalDelete &op) override {
    if (dynamic_cast<LanceTableEntry *>(&op.table)) {
      return PlanLanceDelete(context, planner, op, nullptr);
    }
    return Catalog::PlanDelete(context, planner, op);
  }

  void ReplaceDefaultSchemaWithLanceSchema(CatalogTransaction transaction) {
    auto &schemas = GetSchemaCatalogSet();
    (void)schemas.DropEntry(transaction, DEFAULT_SCHEMA, true, true);

    CreateSchemaInfo info;
    info.SetSchema(DEFAULT_SCHEMA);
    info.internal = true;
    info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;

    LogicalDependencyList dependencies;
    auto entry =
        make_uniq<LanceSchemaEntry>(*this, info, directory_ns, rest_ns);
    if (!schemas.CreateEntry(transaction, info.SchemaName(), std::move(entry),
                             dependencies)) {
      throw InternalException("Failed to replace Lance schema entry");
    }
  }

private:
  shared_ptr<LanceDirectoryNamespaceConfig> directory_ns;
  shared_ptr<LanceRestNamespaceConfig> rest_ns;
  optional_ptr<LanceSchemaDefaultGenerator> schema_generator;
};

bool IsLanceCatalog(Catalog &catalog) {
  return dynamic_cast<LanceDuckCatalog *>(&catalog) != nullptr;
}

bool IsLanceDirectoryCatalog(Catalog &catalog) {
  auto *lance = dynamic_cast<LanceDuckCatalog *>(&catalog);
  return lance && lance->IsDirectory();
}

PhysicalOperator &LanceDuckCatalog::PlanDelete(ClientContext &context,
                                               PhysicalPlanGenerator &planner,
                                               LogicalDelete &op,
                                               PhysicalOperator &plan) {
  auto *lance_table = dynamic_cast<LanceTableEntry *>(&op.table);
  if (!lance_table) {
    return DuckCatalog::PlanDelete(context, planner, op, plan);
  }
  return PlanLanceDelete(context, planner, op, &plan);
}

static unique_ptr<Catalog>
LanceStorageAttach(optional_ptr<StorageExtensionInfo>, ClientContext &context,
                   AttachedDatabase &db, const string &name, AttachInfo &info,
                   AttachOptions &attach_options) {
  // Consume Lance-specific options from attach_options.options so that
  // DuckDB doesn't complain about unrecognized options when creating storage.
  attach_options.options.erase("endpoint");
  attach_options.options.erase("delimiter");
  attach_options.options.erase("header");
  attach_options.options.erase("bearer_token");
  attach_options.options.erase("api_key");

  auto attach_path = info.path;
  auto endpoint = GetLanceNamespaceEndpoint(info);
  auto delimiter = GetLanceNamespaceDelimiter(info);
  auto headers_tsv = GetLanceNamespaceHeaders(info);

  shared_ptr<LanceDirectoryNamespaceConfig> directory_ns;
  shared_ptr<LanceRestNamespaceConfig> rest_ns;

  auto is_rest_namespace = !endpoint.empty();
  string namespace_id;
  string bearer_token_override;
  string api_key_override;

  if (!is_rest_namespace) {
    auto root = FileSystem::GetFileSystem(context).ExpandPath(attach_path);
    vector<string> option_keys;
    vector<string> option_values;
    string open_root;
    ResolveLanceDirectoryStorageOptions(context, root, open_root, option_keys,
                                        option_values);

    string list_error;
    vector<string> discovered_tables;
    // Validate the namespace during ATTACH.
    if (!TryLanceDirNamespaceListTables(context, open_root, discovered_tables,
                                        list_error)) {
      throw IOException(
          "Failed to list tables from Lance directory namespace: " +
          list_error);
    }
    directory_ns = make_shared_ptr<LanceDirectoryNamespaceConfig>();
    // Bind a relative historical locator at ATTACH. Resolve symlinks when
    // binding each statement and retain the original URI for catalog output.
    directory_ns->snapshot_root = ResolveSnapshotPath(open_root, false);
    directory_ns->root = std::move(open_root);
    directory_ns->option_keys = std::move(option_keys);
    directory_ns->option_values = std::move(option_values);
  } else {
    namespace_id = attach_path;
    if (namespace_id.empty()) {
      throw InvalidInputException(
          "ATTACH TYPE LANCE with ENDPOINT requires a non-empty namespace id");
    }
    ResolveLanceNamespaceAuthOverrides(info.options, bearer_token_override,
                                       api_key_override);
    rest_ns = make_shared_ptr<LanceRestNamespaceConfig>();
    rest_ns->endpoint = endpoint;
    rest_ns->namespace_id = namespace_id;
    rest_ns->delimiter = delimiter;
    rest_ns->bearer_token_override = bearer_token_override;
    rest_ns->api_key_override = api_key_override;
    rest_ns->headers_tsv = headers_tsv;
  }

  // Back the attached catalog by an in-memory DuckCatalog that lazily
  // materializes per-table entries mapping to internal scan / namespace scan,
  // scan, and supports CREATE TABLE for directory namespaces.
  info.path = ":memory:";
  auto catalog = make_uniq<LanceDuckCatalog>(db, directory_ns, rest_ns);
  catalog->Initialize(false);

  auto system_transaction =
      CatalogTransaction::GetSystemTransaction(db.GetDatabase());
  catalog->ReplaceDefaultSchemaWithLanceSchema(system_transaction);

  (void)name;
  return std::move(catalog);
}

struct LancePendingAppend {
  string index_table;
  string path;
  vector<string> option_keys;
  vector<string> option_values;
  string cache_key;
  std::unique_ptr<void, decltype(&lance_free_transaction)> transaction{
      nullptr, lance_free_transaction};
  shared_ptr<LanceDatasetCacheEntry> pinned_dataset;
  // Held from the writer's first external file write until the manifest is
  // published (or the transaction rolls back), so cleanup cannot interleave.
  LanceWriteTicketPtr write_ticket;
  LanceWriteKind kind = LanceWriteKind::APPEND;
};

class LanceTransactionManager final : public DuckTransactionManager {
public:
  explicit LanceTransactionManager(AttachedDatabase &db)
      : DuckTransactionManager(db) {}

  void RegisterPendingAppend(Transaction &transaction_p,
                             LancePendingAppend pending) {
    auto &transaction = transaction_p.Cast<DuckTransaction>();
    lock_guard<mutex> guard(pending_lock);
    auto &writes = pending_appends[transaction.GetTransactionId()];
    CheckIndexWriteCombination(writes, pending.kind);
    writes.push_back(std::move(pending));
  }

  bool HasConflictingWrite(Transaction &transaction_p, const string &cache_key,
                           LanceWriteKind kind) {
    auto &transaction = transaction_p.Cast<DuckTransaction>();
    lock_guard<mutex> guard(pending_lock);
    auto it = pending_appends.find(transaction.GetTransactionId());
    if (it == pending_appends.end()) {
      return false;
    }
    CheckIndexWriteCombination(it->second, kind);
    if (kind == LanceWriteKind::APPEND) {
      return false;
    }
    for (auto &pending : it->second) {
      if (pending.cache_key != cache_key) {
        continue;
      }
      if (kind == LanceWriteKind::REWRITE ||
          pending.kind != LanceWriteKind::DELETE) {
        return true;
      }
    }
    return false;
  }

  void *GetPendingIndex(Transaction &txn, const string &key,
                        shared_ptr<LanceDatasetCacheEntry> &dataset) {
    lock_guard<mutex> guard(pending_lock);
    auto it =
        pending_appends.find(txn.Cast<DuckTransaction>().GetTransactionId());
    if (it != pending_appends.end() && !it->second.empty()) {
      auto &write = it->second.front();
      if (write.kind == LanceWriteKind::INDEX && write.index_table == key) {
        dataset = write.pinned_dataset;
        return write.transaction.get();
      }
    }
    return nullptr;
  }

  ErrorData CommitTransaction(ClientContext &context,
                              Transaction &transaction_p) override {
    auto &transaction = transaction_p.Cast<DuckTransaction>();
    vector<LancePendingAppend> appends;
    {
      lock_guard<mutex> guard(pending_lock);
      auto it = pending_appends.find(transaction.GetTransactionId());
      if (it != pending_appends.end()) {
        appends = std::move(it->second);
        pending_appends.erase(it);
      }
    }

    // Window between removing pending state and publishing the manifest: the
    // ticket now lives in `appends`, so cleanup must be kept out until the
    // commit calls below have returned.
    if (!appends.empty()) {
      LanceFenceTestWriterWindow(context, appends.front().path);
    }

    for (auto &pending : appends) {
      vector<const char *> key_ptrs;
      vector<const char *> value_ptrs;
      BuildStorageOptionPointerArrays(
          pending.option_keys, pending.option_values, key_ptrs, value_ptrs);

      auto rc =
          pending.pinned_dataset
              ? lance_commit_transaction_to_dataset(
                    pending.pinned_dataset->Handle(),
                    pending.transaction.release())
              : lance_commit_transaction_with_storage_options(
                    pending.path.c_str(),
                    key_ptrs.empty() ? nullptr : key_ptrs.data(),
                    value_ptrs.empty() ? nullptr : value_ptrs.data(),
                    pending.option_keys.size(), LanceGetSessionHandle(context),
                    pending.transaction.release());
      if (rc != 0) {
        DuckTransactionManager::RollbackTransaction(transaction_p);
        return ErrorData(ExceptionType::TRANSACTION,
                         "Failed to commit Lance transaction for '" +
                             pending.path + "'" + LanceFormatErrorSuffix());
      }
    }

    auto result =
        DuckTransactionManager::CommitTransaction(context, transaction_p);
    if (!result.HasError() && !appends.empty()) {
      for (auto &pending : appends) {
        LanceInvalidateDatasetCache(context, pending.cache_key);
      }
    }
    return result;
  }

  void RollbackTransaction(Transaction &transaction_p) override {
    auto &transaction = transaction_p.Cast<DuckTransaction>();
    vector<LancePendingAppend> appends;
    {
      lock_guard<mutex> guard(pending_lock);
      auto it = pending_appends.find(transaction.GetTransactionId());
      if (it != pending_appends.end()) {
        appends = std::move(it->second);
        pending_appends.erase(it);
      }
    }
    DuckTransactionManager::RollbackTransaction(transaction_p);
  }

private:
  static void
  CheckIndexWriteCombination(const vector<LancePendingAppend> &writes,
                             LanceWriteKind next) {
    if (!writes.empty() && (next == LanceWriteKind::INDEX ||
                            writes.front().kind == LanceWriteKind::INDEX)) {
      throw NotImplementedException("An explicit Lance transaction with index "
                                    "DDL supports only one write");
    }
  }
  mutex pending_lock;
  unordered_map<transaction_t, vector<LancePendingAppend>> pending_appends;
};

static unique_ptr<TransactionManager>
LanceStorageTransactionManager(optional_ptr<StorageExtensionInfo>,
                               AttachedDatabase &db, Catalog &) {
  return make_uniq<LanceTransactionManager>(db);
}

void RegisterLanceStorage(DBConfig &config) {
  auto ext = make_uniq<StorageExtension>();
  ext->attach = LanceStorageAttach;
  ext->create_transaction_manager = LanceStorageTransactionManager;
  StorageExtension::Register(config, "lance", std::move(ext));
}

static void RegisterPendingWrite(ClientContext &context, Catalog &catalog,
                                 LancePendingAppend pending) {
  auto &txn = Transaction::Get(context, catalog);
  txn.manager.Cast<LanceTransactionManager>().RegisterPendingAppend(
      txn, std::move(pending));
}

void RegisterLancePendingAppend(ClientContext &context, LanceTableEntry &table,
                                string dataset_uri, vector<string> option_keys,
                                vector<string> option_values,
                                void *lance_transaction,
                                LanceWriteTicketPtr write_ticket) {
  LancePendingAppend pending;
  pending.transaction.reset(lance_transaction);
  pending.path = std::move(dataset_uri);
  pending.option_keys = std::move(option_keys);
  pending.option_values = std::move(option_values);
  pending.cache_key = LanceBuildDatasetCacheKeyForTable(context, table);
  pending.write_ticket = std::move(write_ticket);
  RegisterPendingWrite(context, table.catalog, std::move(pending));
}

void RegisterLancePinnedTransaction(ClientContext &context,
                                    LanceTableEntry &table,
                                    shared_ptr<LanceDatasetCacheEntry> dataset,
                                    void *lance_transaction,
                                    LanceWriteKind kind,
                                    LanceWriteTicketPtr write_ticket) {
  LancePendingAppend pending;
  pending.transaction.reset(lance_transaction);
  pending.kind = kind;
  if (kind == LanceWriteKind::INDEX) {
    pending.index_table = table.schema.GetQualifiedName(table.name).ToString();
  }
  pending.cache_key = LanceBuildDatasetCacheKeyForTable(context, table);
  pending.path = dataset->DisplayUri();
  // Commit with the statement's store, credentials and namespace authority.
  pending.pinned_dataset = std::move(dataset);
  pending.write_ticket = std::move(write_ticket);
  RegisterPendingWrite(context, table.catalog, std::move(pending));
}

void LanceRejectWriteAfterPendingWrite(ClientContext &context,
                                       LanceTableEntry &table,
                                       LanceWriteKind kind) {
  auto &txn = Transaction::Get(context, table.catalog);
  auto *tm = dynamic_cast<LanceTransactionManager *>(&txn.manager);
  auto key = kind == LanceWriteKind::DELETE || kind == LanceWriteKind::REWRITE
                 ? LanceBuildDatasetCacheKeyForTable(context, table)
                 : string();
  if (!tm || !tm->HasConflictingWrite(txn, key, kind)) {
    return;
  }
  throw NotImplementedException(
      "Lance table '" + table.name +
      "' already has an uncommitted write in this transaction. This "
      "statement cannot follow it: each statement reads the last committed "
      "version, so it cannot see the earlier write, and the transaction would "
      "lose a change or fail part-way through COMMIT. Only INSERT, and DELETE "
      "after DELETE, may follow an earlier write to the same Lance table. "
      "Commit the transaction first, or run this statement in its own "
      "transaction");
}

void *LanceGetPendingIndex(ClientContext &context, Catalog &catalog,
                           const string &qualified_table,
                           shared_ptr<LanceDatasetCacheEntry> &dataset) {
  auto &txn = Transaction::Get(context, catalog);
  return txn.manager.Cast<LanceTransactionManager>().GetPendingIndex(
      txn, qualified_table, dataset);
}

} // namespace duckdb
