#pragma once

#include "duckdb/common/string.hpp"

namespace duckdb {
class Catalog;
class ClientContext;

string LanceStatementSnapshotPath(ClientContext &context, const string &path);
bool IsLanceCatalog(Catalog &catalog);
bool IsLanceDirectoryCatalog(Catalog &catalog);
void RequireLanceTableDDLAutocommit(ClientContext &context);
} // namespace duckdb
