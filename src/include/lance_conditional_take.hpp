#pragma once

#include "duckdb/optimizer/optimizer_extension.hpp"

namespace duckdb {

// Reads the wide columns of an aggregated Lance scan only for the rows whose
// values can change the result.
//
// In `count(*) FILTER (WHERE status = 'ok' AND payload IS NOT NULL)` the value
// of `payload` matters only where `status = 'ok'` holds. When every use of a
// wide column sits behind such a condition on narrow columns, this pass hands
// the condition to the scan. Lance then reads the column late, for the rows
// that pass, and the scan emits NULL for the others.
void LanceConditionalTakeOptimizer(OptimizerExtensionInput &input,
                                   unique_ptr<LogicalOperator> &plan);

} // namespace duckdb
