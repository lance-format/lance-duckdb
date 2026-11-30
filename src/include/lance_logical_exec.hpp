#pragma once

#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"

namespace duckdb {

// LogicalLanceExec is an internal-only logical operator that replaces a grouped
// aggregate pushed to Lance. Its child combines the partial aggregates of the
// internal __lance_exec table function in a DuckDB aggregate, and its
// `expressions` compute the replaced aggregate's results from the child's
// columns (for example an AVG from the combined SUM and COUNT), under the
// replaced aggregate's group and aggregate bindings.
class LogicalLanceExec final : public LogicalExtensionOperator {
public:
  LogicalLanceExec(TableIndex group_index, TableIndex aggregate_index,
                   idx_t group_count, vector<LogicalType> output_types,
                   unique_ptr<LogicalOperator> child,
                   vector<unique_ptr<Expression>> outputs);

  PhysicalOperator &CreatePlan(ClientContext &context,
                               PhysicalPlanGenerator &planner) override;

  vector<ColumnBinding> GetColumnBindings() override;
  vector<TableIndex> GetTableIndex() const override;

  string GetName() const override;
  InsertionOrderPreservingMap<string> ParamsToString() const override;

  string GetExtensionName() const override;

protected:
  void ResolveTypes() override;

private:
  TableIndex group_index_;
  TableIndex aggregate_index_;
  idx_t group_count_;
  vector<LogicalType> output_types_;
};

} // namespace duckdb
