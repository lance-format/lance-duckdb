#pragma once

#include "duckdb/common/string.hpp"

namespace duckdb {
class Catalog;
class ClientContext;
class LogicalOperator;

string LanceStatementSnapshotPath(ClientContext &context, const string &path);
bool IsLanceCatalog(Catalog &catalog);
bool IsLanceDirectoryCatalog(Catalog &catalog);
void RequireLanceTableDDLAutocommit(ClientContext &context);
void ValidateLanceCatalogDDL(ClientContext &context, LogicalOperator &plan);
void ValidateLanceWriteTargets(ClientContext &context, LogicalOperator &plan);
} // namespace duckdb
