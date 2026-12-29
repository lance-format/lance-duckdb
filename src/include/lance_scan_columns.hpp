#pragma once

#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"

namespace duckdb {

bool IsLanceScanTableFunction(const BoundTableFunction &fn);

// The `lance_deferred_materialization` setting.
bool LanceDeferredMaterializationEnabled(ClientContext &context);

// Average on-disk bytes a row of the requested fields (all when `paths` is
// empty), by top-level name. Fields without statistics are left out. Returns
// false for a dataset without rows.
bool LanceAverageFieldBytes(void *dataset, const vector<string> &paths,
                            unordered_map<string, uint64_t> &sizes);

} // namespace duckdb
