#pragma once

#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/parser/parsed_data/copy_info.hpp"

namespace duckdb {
bool IsLanceCopy(LogicalOperator &op);
optional_ptr<const Identifier>
LanceMaintenanceWriteCatalog(const LogicalGet &get);

PhysicalOperator &PlanLanceDirectoryCTAS(ClientContext &context,
                                         PhysicalPlanGenerator &planner,
                                         CopyInfo &info,
                                         const vector<Identifier> &names,
                                         const vector<LogicalType> &types,
                                         PhysicalOperator &child);
} // namespace duckdb
