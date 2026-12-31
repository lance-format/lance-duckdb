#pragma once

#include "duckdb.hpp"

namespace duckdb {

class BoundAtClause;
class LanceTableEntry;
class LanceDatasetCacheEntry;
struct LanceResolvedDataset;

enum class LanceResolvePolicy : uint8_t {
  STRICT,
  FALLBACK_TO_PATH,
};

// A matched directory table that fails to open must not redirect DDL to
// the next table on DuckDB's search path. Reject non-Lance entries (such as
// native tables or views, which TABLE_ENTRY lookups can also return) at the
// lookup boundary.
LanceTableEntry &LookupLanceDDLTarget(ClientContext &context,
                                      const QualifiedName &name,
                                      const char *non_lance_error);

// Maintenance strings historically accept attached table names as well as
// paths. Stop at a matched directory table even if opening it fails.
LanceResolvedDataset ResolveLanceMaintenanceString(ClientContext &context,
                                                   const Value &input,
                                                   const string &function_name);

LanceTableEntry &LookupLanceRefTarget(ClientContext &context,
                                      const QualifiedName &name,
                                      const char *non_lance_error);

// Tag discovery needs DuckDB's table identity and attachment, while its result
// schema is independent of the underlying dataset.
LanceResolvedDataset ResolveLanceTagTarget(ClientContext &context,
                                           const Value &input,
                                           LanceResolvePolicy policy);

// Bind data retains identity, not catalog entry pointers or credentials.
struct LanceDatasetReference {
  string identifier;
  bool is_table;

  LanceResolvedDataset Resolve(ClientContext &context) const;
  bool operator==(const LanceDatasetReference &other) const {
    return is_table == other.is_table && identifier == other.identifier;
  }
};

// A catalog pointer is valid only in the current query. Use Reference() when
// carrying a target from binding into execution or a prepared statement.
struct LanceResolvedDataset {
  string path;
  optional_ptr<LanceTableEntry> table;

  LanceDatasetReference Reference() const;
  void *Open(ClientContext &context, string &display_uri) const;
  shared_ptr<LanceDatasetCacheEntry>
  GetOrOpenSnapshot(ClientContext &context, optional_ptr<BoundAtClause> version,
                    string &display_uri, bool *cache_hit) const;
};

LanceResolvedDataset ResolveLanceDDLTarget(ClientContext &context,
                                           const LanceDatasetReference &target);

LanceResolvedDataset
ResolveLanceDataset(ClientContext &context, const Value &input,
                    LanceResolvePolicy policy, const string &function_name,
                    optional_ptr<BoundAtClause> version = nullptr);

} // namespace duckdb
