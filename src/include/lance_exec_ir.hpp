#pragma once

#include "duckdb.hpp"
#include "duckdb/function/function_set.hpp"

#include <cstdint>
#include <string>

namespace duckdb {

class ClientContext;
class LogicalAggregate;
class LogicalGet;
struct LanceScanBindData;

// One aggregate of a pushed LogicalAggregate. The exec plan computes it over
// parts of the input: per group, one row for each part (a DataFusion
// partition, or the groups emitted early under memory pressure). DuckDB
// combines the rows of a group with its own aggregate, which holds the groups
// within memory_limit and spills them to the temp directory, and finishes the
// result (BuildLanceExecCombine, BuildLanceExecFinish).
struct LanceExecIRAggregate {
  enum class Kind : uint8_t {
    // SUM over DOUBLE or DECIMAL(p <= 18), MIN, MAX: one column of the result
    // type, combined with the same function.
    SUM,
    MIN,
    MAX,
    // COUNT, COUNT(*): one BIGINT column, combined with SUM.
    COUNT,
    // SUM over SMALLINT, INTEGER or BIGINT. Lance sums in DECIMAL(38, 0)
    // (DataFusion's integer SUM wraps on overflow), one column, and DuckDB
    // returns the combined sum as a HUGEINT.
    INTEGER_SUM,
    // AVG: two columns, the sum and the count. Over SMALLINT, INTEGER, BIGINT
    // or DECIMAL(p <= 18) the sum is exact, in DECIMAL(38, s): DataFusion's avg
    // rounds a DECIMAL(p, s) mean to s + 4 digits and sums integers in Float64.
    // DuckDB divides the combined sum and count as its AVG's finalize does.
    AVG,
  };
  Kind kind;
  // The type of the aggregate's argument; INVALID for COUNT(*).
  LogicalType input_type;
  // The exec plan's columns for this aggregate: one, or the sum and the count
  // of an AVG.
  vector<LogicalType> partial_types;
};

// ExecIR is an internal, versioned binary message used by the optimizer
// rewrite to describe a small, pushdownable logical subtree executed in Rust.
//
// Magic: "LEX1"
//
// Version 5 scope:
// - scan_projection (by physical column name)
// - filter_ir bytes (reuses existing FilterIR message)
// - group keys: ColumnRef only, no FLOAT/DOUBLE keys
// - aggregates: sum/min/max/avg/count/count(*) (no DISTINCT, FILTER, ORDER
// BY-in-agg, no SUM/AVG over DECIMAL(p > 18), whose sum can overflow, and
// integer SUM/AVG only over plain columns, since DataFusion's integer
// arithmetic wraps). The plan returns partial aggregates (see
// LanceExecIRAggregate); an AVG is encoded as a SUM and a COUNT.
// - expressions: ColumnRef, Constant, Binary(+,-,*,/), Cast(type_hint, expr)
//
// `out_aggregates` describes the aggregates of `aggregate`, in order.
bool TryEncodeLanceExecIRv1(
    ClientContext &context, const LogicalGet &scan_get,
    const LanceScanBindData &scan_bind, const string &filter_ir_msg,
    const vector<idx_t> &extra_scan_col_ids,
    const vector<const vector<unique_ptr<Expression>> *> &projection_stack,
    const LogicalAggregate &aggregate, string &out_exec_ir,
    vector<LanceExecIRAggregate> &out_aggregates);

// The DuckDB aggregates that combine the partial columns of `aggregate`, one
// per column. `partials` refers to those columns.
vector<unique_ptr<Expression>>
BuildLanceExecCombine(ClientContext &context,
                      const LanceExecIRAggregate &aggregate,
                      vector<unique_ptr<Expression>> partials);

// The internal functions that finish pushed aggregates, registered so that
// plans holding them can be deserialized.
ScalarFunctionSet GetLanceExecFunctions();

// The aggregate's result, of `result_type`, from its combined columns.
unique_ptr<Expression> BuildLanceExecFinish(
    ClientContext &context, const LanceExecIRAggregate &aggregate,
    vector<unique_ptr<Expression>> combined, const LogicalType &result_type);

} // namespace duckdb
