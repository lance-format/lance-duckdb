#include "lance_logical_exec.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/operator/projection/physical_projection.hpp"

namespace duckdb {

LogicalLanceExec::LogicalLanceExec(TableIndex group_index,
                                   TableIndex aggregate_index,
                                   idx_t group_count,
                                   vector<LogicalType> output_types,
                                   unique_ptr<LogicalOperator> child,
                                   vector<unique_ptr<Expression>> outputs)
    : LogicalExtensionOperator(std::move(outputs)), group_index_(group_index),
      aggregate_index_(aggregate_index), group_count_(group_count),
      output_types_(std::move(output_types)) {
  D_ASSERT(expressions.size() == output_types_.size());
  children.push_back(std::move(child));
}

PhysicalOperator &LogicalLanceExec::CreatePlan(ClientContext &,
                                               PhysicalPlanGenerator &planner) {
  D_ASSERT(children.size() == 1);
  auto &child = planner.CreatePlan(*children[0]);
  // The column binding resolver has turned the expressions into references to
  // the child's columns.
  vector<unique_ptr<Expression>> projections;
  projections.reserve(expressions.size());
  for (auto &expr : expressions) {
    projections.push_back(expr->Copy());
  }
  auto &projection = planner.Make<PhysicalProjection>(
      output_types_, std::move(projections), estimated_cardinality);
  projection.children.push_back(child);
  return projection;
}

vector<ColumnBinding> LogicalLanceExec::GetColumnBindings() {
  vector<ColumnBinding> bindings;
  bindings.reserve(output_types_.size());
  for (idx_t i = 0; i < output_types_.size(); i++) {
    if (i < group_count_) {
      bindings.emplace_back(group_index_, ProjectionIndex(i));
    } else {
      bindings.emplace_back(aggregate_index_,
                            ProjectionIndex(i - group_count_));
    }
  }
  return bindings;
}

vector<TableIndex> LogicalLanceExec::GetTableIndex() const {
  if (group_count_ == 0) {
    return vector<TableIndex>{aggregate_index_};
  }
  return vector<TableIndex>{group_index_, aggregate_index_};
}

string LogicalLanceExec::GetName() const { return "__LANCE_EXEC"; }

InsertionOrderPreservingMap<string> LogicalLanceExec::ParamsToString() const {
  InsertionOrderPreservingMap<string> result;
  SetParamsEstimatedCardinality(result);
  return result;
}

string LogicalLanceExec::GetExtensionName() const { return "lance"; }

void LogicalLanceExec::ResolveTypes() { types = output_types_; }

} // namespace duckdb
