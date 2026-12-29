#pragma once

#include "duckdb/optimizer/optimizer_extension.hpp"

namespace duckdb {

// Reads the wide columns of an aggregated Lance scan only for the rows whose
// values can change the result.
//
// In `count(*) FILTER (WHERE status = 'ok' AND payload IS NOT NULL)` the value
// of `payload` matters only where `status = 'ok'` holds. When every use of a
// wide column sits behind such a condition on narrow columns, the scan stops
// reading the column (it emits NULLs) and a take above it fetches the values of
// the rows that pass the condition, many rows per request.
void LanceConditionalTakeOptimizer(OptimizerExtensionInput &input,
                                   unique_ptr<LogicalOperator> &plan);

} // namespace duckdb
