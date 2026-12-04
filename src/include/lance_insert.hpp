#pragma once

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/physical_operator.hpp"

namespace duckdb {

class LanceTableEntry;
class LogicalInsert;
class PhysicalPlanGenerator;
class LanceDatasetCacheEntry;

// What a staged Lance transaction does to its table.
enum class LanceWriteKind : uint8_t {
  APPEND,  // INSERT
  DELETE,  // DELETE: marks rows deleted, rebases over deletes of other rows
  REWRITE, // UPDATE or MERGE: rewrites fragments
  INDEX,
};

PhysicalOperator &PlanLanceInsertAppend(ClientContext &context,
                                        PhysicalPlanGenerator &planner,
                                        LogicalInsert &op,
                                        optional_ptr<PhysicalOperator> plan);

void RegisterLancePendingAppend(ClientContext &context, LanceTableEntry &table,
                                string dataset_uri, vector<string> option_keys,
                                vector<string> option_values,
                                void *lance_transaction);

// Hands a staged DELETE, UPDATE, MERGE or index transaction to the DuckDB
// transaction, which commits or frees it. The transaction was built on
// `dataset`, the version the statement's scans read; the commit goes to that
// handle, so Lance checks it against every commit made since.
void RegisterLancePinnedTransaction(ClientContext &context,
                                    LanceTableEntry &table,
                                    shared_ptr<LanceDatasetCacheEntry> dataset,
                                    void *lance_transaction,
                                    LanceWriteKind kind);

// An index mutation must be the only staged write. For ordinary DML on one
// table, appends and consecutive deletes can rebase over earlier writes.
void LanceRejectWriteAfterPendingWrite(ClientContext &context,
                                       LanceTableEntry &table,
                                       LanceWriteKind kind);

// The executing statement may borrow its transaction for a writer-visible
// SHOW INDEXES. The native stream owns its result before this borrow ends.
void *LanceGetPendingIndex(ClientContext &context, Catalog &catalog,
                           const string &qualified_table,
                           shared_ptr<LanceDatasetCacheEntry> &dataset);

// Whether a transaction in this database instance holds Lance writes
// registered above and not yet handed to its commit or rollback. Their files
// exist, but no manifest references them.
bool LanceHasUncommittedWrites(ClientContext &context);

} // namespace duckdb
