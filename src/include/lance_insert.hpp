#pragma once

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "lance_write_fence.hpp"

namespace duckdb {

class LanceTableEntry;
class LogicalInsert;
class PhysicalPlanGenerator;
class LanceDatasetCacheEntry;

struct LanceTransactionDeleter {
  void operator()(void *transaction) const;
};
using LanceTransaction = std::unique_ptr<void, LanceTransactionDeleter>;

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

// `write_ticket` was acquired before the writer's first external file write;
// the staged transaction keeps it alive until COMMIT publishes the manifest.
void RegisterLancePendingAppend(ClientContext &context, LanceTableEntry &table,
                                string dataset_uri, vector<string> option_keys,
                                vector<string> option_values,
                                LanceTransaction lance_transaction,
                                LanceWriteTicketPtr write_ticket);

// Retains the dataset used to build the staged write. At commit, Lance uses
// that handle's storage and namespace context and resolves any conflicts with
// versions committed since the write was staged.
void RegisterLancePinnedTransaction(ClientContext &context,
                                    LanceTableEntry &table,
                                    shared_ptr<LanceDatasetCacheEntry> dataset,
                                    LanceTransaction lance_transaction,
                                    LanceWriteKind kind,
                                    LanceWriteTicketPtr write_ticket);

// An index mutation must be the only staged write. For ordinary DML on one
// table, appends and consecutive deletes of different rows can rebase over
// earlier writes.
void LanceRejectWriteAfterPendingWrite(ClientContext &context,
                                       LanceTableEntry &table,
                                       LanceWriteKind kind);

// The executing statement may borrow its transaction for a writer-visible
// SHOW INDEXES. The native stream owns its result before this borrow ends.
void *LanceGetPendingIndex(ClientContext &context, Catalog &catalog,
                           const string &qualified_table,
                           shared_ptr<LanceDatasetCacheEntry> &dataset);

} // namespace duckdb
