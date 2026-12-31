#pragma once

#include "duckdb.hpp"

namespace duckdb {

struct LanceResolvedDataset;

vector<pair<string, string>>
LanceReadConfig(ClientContext &context, const LanceResolvedDataset &target);

} // namespace duckdb
