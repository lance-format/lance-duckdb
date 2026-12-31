#include "lance_resolver.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_storage.hpp"
#include "lance_table_entry.hpp"

namespace duckdb {

static bool HasUnquotedPathSeparator(const string &input) {
  bool quoted = false;
  for (auto c : input) {
    if (c == '"') {
      quoted = !quoted;
    } else if (!quoted && (c == '/' || c == '\\')) {
      return true;
    }
  }
  return false;
}

enum class LanceVersionScope : uint8_t { DIRECTORY, ALL_NAMESPACES };

static bool CanResolveVersionedTable(ClientContext &context,
                                     const QualifiedName &name,
                                     LanceVersionScope scope) {
  auto accepts_catalog = scope == LanceVersionScope::ALL_NAMESPACES
                             ? IsLanceCatalog
                             : IsLanceDirectoryCatalog;
  auto supports_version = [&](const Identifier &catalog_name) {
    auto catalog = Catalog::GetCatalogEntry(context, catalog_name);
    return catalog && accepts_catalog(*catalog);
  };
  if (!name.Catalog().empty()) {
    return supports_version(name.Catalog());
  }
  if (name.Path().size() == 1) {
    // DuckDB also resolves a bare catalog name to its ATTACH DEFAULT_TABLE.
    auto catalog = Catalog::GetCatalogEntry(context, name.Name());
    if (catalog && catalog->HasDefaultTable() && accepts_catalog(*catalog)) {
      return true;
    }
  }
  auto &search_path = *ClientData::Get(context).catalog_search_path;
  for (const auto &entry : search_path.Get()) {
    if ((name.Schema().empty() || entry.GetSchema() == name.Schema()) &&
        supports_version(entry.GetCatalog())) {
      return true;
    }
  }
  return supports_version(search_path.ResolveCatalog(name.Schema()));
}

static optional_ptr<CatalogEntry>
LookupDatasetEntry(ClientContext &context, const QualifiedName &name,
                   optional_ptr<BoundAtClause> version,
                   LanceVersionScope scope) {
  // Other catalogs can reject AT even when a missing name is a relative path.
  if (version && CanResolveVersionedTable(context, name, scope)) {
    EntryLookupInfo lookup(CatalogType::TABLE_ENTRY, name, version,
                           QueryErrorContext());
    return Catalog::GetEntry(context, lookup, OnEntryNotFound::RETURN_NULL);
  }
  EntryLookupInfo lookup(CatalogType::TABLE_ENTRY, name);
  return Catalog::GetEntry(context, lookup, OnEntryNotFound::RETURN_NULL);
}

static optional_ptr<CatalogEntry>
LookupDatasetTable(ClientContext &context, QualifiedName &name,
                   optional_ptr<BoundAtClause> version,
                   LanceVersionScope scope) {
  // A two-part string can name an attached table or a relative dataset path.
  // Apply DuckDB's ambiguity check only when the attachment contains a match.
  if (name.Path().size() == 2) {
    auto catalog = Catalog::GetCatalogEntry(context, name.Schema());
    if (catalog && IsLanceCatalog(*catalog)) {
      QualifiedName qualified(name.Schema(), Identifier(), name.Name());
      auto entry = LookupDatasetEntry(context, qualified, version, scope);
      if (entry) {
        Binder::BindSchemaOrCatalog(context, name);
        return entry;
      }
    }
  }
  return LookupDatasetEntry(context, name, version, scope);
}

LanceResolvedDataset ResolveLanceDataset(ClientContext &context,
                                         const Value &input,
                                         LanceResolvePolicy policy,
                                         const string &function_name,
                                         optional_ptr<BoundAtClause> version) {
  if (input.IsNull()) {
    throw InvalidInputException(
        function_name + " requires a non-null dataset path or table name");
  }
  auto input_str = input.GetValue<string>();
  if (input_str.empty()) {
    throw InvalidInputException(
        function_name + " requires a non-empty dataset path or table name");
  }
  if (input_str.find('\0') != string::npos) {
    throw InvalidInputException(
        function_name +
        " dataset path or table name cannot contain a NUL byte");
  }

  // QualifiedName accepts filesystem separators as identifier characters.
  // Do not send paths to catalog discovery; quoted identifiers may contain
  // the same separators and must still be resolved as table names.
  if (policy == LanceResolvePolicy::FALLBACK_TO_PATH &&
      HasUnquotedPathSeparator(input_str)) {
    return {std::move(input_str), nullptr};
  }

  QualifiedName name;
  string error;
  if (QualifiedName::TryParse(input_str, name, error)) {
    // Only a missing/non-Lance entry falls back to a path. Namespace and
    // storage failures must propagate instead of being retried as path opens.
    auto scope = version && LanceTableEntry::IsNumericAtVersion(*version)
                     ? LanceVersionScope::ALL_NAMESPACES
                     : LanceVersionScope::DIRECTORY;
    auto entry = LookupDatasetTable(context, name, version, scope);
    if (entry) {
      auto *table = dynamic_cast<LanceTableEntry *>(entry.get());
      if (table) {
        if (version && scope == LanceVersionScope::DIRECTORY &&
            (!table->IsNamespaceBacked() ||
             !table->NamespaceConfig().IsDirectory() ||
             !table->IsHistorical())) {
          throw BinderException("Named versions require a dataset path, "
                                "URI or directory-attached Lance table");
        }
        if (version && !table->IsHistorical()) {
          throw BinderException(
              function_name +
              ": could not bind table at the requested version");
        }
        return {string(), table};
      }
      error = "Table '" + input_str + "' exists but is not a Lance table";
    } else {
      error = "Table '" + input_str + "' not found in catalog";
    }
  } else {
    error = "Failed to resolve table '" + input_str + "': " + error;
  }
  if (policy == LanceResolvePolicy::STRICT) {
    throw BinderException(function_name + ": " + error);
  }
  return {std::move(input_str), nullptr};
}

LanceDatasetReference LanceResolvedDataset::Reference() const {
  if (table) {
    return {table->schema.GetQualifiedName(table->name).ToString(), true};
  }
  return {path, false};
}

LanceResolvedDataset
LanceDatasetReference::Resolve(ClientContext &context) const {
  if (!is_table) {
    return {identifier, nullptr};
  }
  // A bound table cannot silently become a path if it disappears or the
  // connection's search path changes before execution.
  return ResolveLanceDataset(context, Value(identifier),
                             LanceResolvePolicy::STRICT, "Lance dataset");
}

void *LanceResolvedDataset::Open(ClientContext &context,
                                 string &display_uri) const {
  if (table) {
    return LanceOpenDatasetForTable(context, *table, display_uri);
  }
  display_uri = path;
  return LanceOpenDataset(context, path);
}

shared_ptr<LanceDatasetCacheEntry> LanceResolvedDataset::GetOrOpenSnapshot(
    ClientContext &context, optional_ptr<BoundAtClause> version,
    string &display_uri, bool *cache_hit) const {
  if (table) {
    return LanceGetOrOpenDatasetEntryForTable(context, *table, display_uri,
                                              cache_hit);
  }
  display_uri = path;
  if (version) {
    if (auto reference = LanceTableEntry::NamedAtReference(*version)) {
      return LanceGetNamedSnapshotForPath(context, path, *reference);
    }
    auto number = LanceTableEntry::ParseNumericAtVersion(*version);
    LanceDatasetHandle handle(LanceOpenDatasetAtVersion(context, path, number));
    if (!handle) {
      throw IOException("Failed to open version %llu of Lance dataset %s%s",
                        static_cast<unsigned long long>(number), path,
                        LanceFormatErrorSuffix());
    }
    return make_shared_ptr<LanceDatasetCacheEntry>(std::move(handle), path);
  }
  auto entry = LanceGetOrOpenDatasetEntry(context, path, cache_hit);
  if (entry) {
    display_uri = entry->DisplayUri();
  }
  return entry;
}

} // namespace duckdb
