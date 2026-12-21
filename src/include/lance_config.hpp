#pragma once

#include "duckdb.hpp"

namespace duckdb {

struct LanceDatasetReference;

vector<pair<string, string>>
LanceReadConfig(ClientContext &context,
                const LanceDatasetReference &dataset_ref);

} // namespace duckdb
