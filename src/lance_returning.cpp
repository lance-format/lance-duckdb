#include "lance_returning.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/query_node/list.hpp"
#include "duckdb/parser/statement/copy_statement.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/delete_statement.hpp"
#include "duckdb/parser/statement/explain_statement.hpp"
#include "duckdb/parser/statement/insert_statement.hpp"
#include "duckdb/parser/statement/merge_into_statement.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/statement/update_statement.hpp"
#include "duckdb/parser/tableref/list.hpp"
#include "duckdb/planner/column_binding_map.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_create.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_delete.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_merge_into.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_update.hpp"
#include "duckdb/planner/planner_extension.hpp"
#include "lance_scan_bind_data.hpp"

#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "lance_arrow_compat.hpp"
#include "lance_blob.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_session_state.hpp"
#include "lance_storage.hpp"
#include "lance_table_entry.hpp"
#include "lance_write.hpp"

namespace duckdb {

LanceReturningSourceState::LanceReturningSourceState(
    optional_ptr<ColumnDataCollection> rows_p)
    : rows(rows_p) {
  if (rows) {
    rows->InitializeScan(scan);
  }
}

SourceResultType LanceReturningSourceState::Scan(DataChunk &chunk) {
  rows->Scan(scan, chunk);
  return chunk.size() ? SourceResultType::HAVE_MORE_OUTPUT
                      : SourceResultType::FINISHED;
}

static void ConvertReturningValues(ClientContext &context, DataChunk &values,
                                   const vector<string> &names,
                                   const vector<LogicalType> &types,
                                   DataChunk &out) {
  bool needs_conversion = false;
  for (auto &type : values.GetTypes()) {
    needs_conversion |= LanceIsBlobInput(type);
  }
  if (!needs_conversion) {
    out.Initialize(context, types);
    out.Reference(values);
    return;
  }

  LanceBatchSourceOptions source_options;
  LanceCollectMaterializedBlobSourceOptions(context, values, source_options);
  LanceBlobSourceOptionArrays options;
  BuildLanceBlobSourceOptionArrays(source_options, options);
  auto props = context.GetClientProperties();
  ArrowSchemaWrapper input_schema;
  input_schema.arrow_schema = {};
  ArrowConverter::ToArrowSchema(&input_schema.arrow_schema, values.GetTypes(),
                                names, props);
  ArrowArrayWrapper input_array;
  input_array.arrow_array = {};
  unordered_map<idx_t, const shared_ptr<ArrowTypeExtensionData>> extensions;
  ArrowConverter::ToArrowArray(values, &input_array.arrow_array, props,
                               extensions);
  ArrowSchemaWrapper output_schema;
  output_schema.arrow_schema = {};
  ArrowArrayWrapper output_array;
  output_array.arrow_array = {};
  auto rc = lance_blob_inputs_to_binary(
      &input_schema.arrow_schema, &input_array.arrow_array, options.Uris(),
      options.KeyOffsets(), options.ValueOffsets(), options.Counts(),
      options.counts.size(),
      NumericCast<uint64_t>(LanceBlobIngestBatchBudget(context)),
      LanceGetSessionHandle(context), &output_schema.arrow_schema,
      &output_array.arrow_array);
  if (rc != 0) {
    throw IOException("Failed to materialize Blob input values for RETURNING" +
                      LanceFormatErrorSuffix());
  }
  LanceImportArrowChunk(context, output_array, output_schema.arrow_schema, out,
                        types);
}

void LanceAppendReturningRows(ClientContext &context,
                              ColumnDataCollection &collection,
                              const TableCatalogEntry &table,
                              const vector<bool> &needed, DataChunk &values,
                              const vector<idx_t> &assigned_columns,
                              optional_ptr<LanceDatasetCacheEntry> dataset,
                              const vector<uint64_t> &row_ids,
                              const string &action) {
  const auto &lance_table = table.Cast<LanceTableEntry>();
  auto table_types = table.GetTypes();
  vector<idx_t> assigned_to_table;
  vector<idx_t> assigned_to_input;
  vector<string> assigned_names;
  vector<LogicalType> assigned_types;
  vector<LogicalType> input_types;
  vector<bool> assigned(table_types.size(), false);
  for (idx_t i = 0; i < assigned_columns.size(); i++) {
    auto column = assigned_columns[i];
    assigned[column] = true;
    if (!needed[column]) {
      continue;
    }
    assigned_to_table.push_back(column);
    assigned_to_input.push_back(i);
    assigned_names.push_back(lance_table.PhysicalColumnName(column));
    assigned_types.push_back(table_types[column]);
    input_types.push_back(values.data[i].GetType());
  }
  DataChunk selected;
  selected.Initialize(context, input_types);
  selected.SetChildCardinality(values.size());
  for (idx_t i = 0; i < assigned_to_input.size(); i++) {
    selected.data[i].Reference(values.data[assigned_to_input[i]]);
  }
  DataChunk converted;
  ConvertReturningValues(context, selected, assigned_names, assigned_types,
                         converted);

  vector<string> taken_names;
  vector<LogicalType> taken_types;
  vector<idx_t> taken_to_table;
  for (idx_t i = 0; i < table_types.size(); i++) {
    if (needed[i] && !assigned[i]) {
      taken_to_table.push_back(i);
      taken_names.push_back(lance_table.PhysicalColumnName(i));
      taken_types.push_back(table_types[i]);
    }
  }
  auto output_types = table_types;
  if (!action.empty()) {
    output_types.push_back(LogicalType::VARCHAR);
  }
  auto append = [&](optional_ptr<DataChunk> taken, idx_t offset, idx_t count) {
    DataChunk output;
    output.Initialize(context, output_types);
    output.SetChildCardinality(count);
    for (idx_t i = 0; i < table_types.size(); i++) {
      output.data[i].Reference(Value(table_types[i]), count_t(count));
    }
    for (idx_t i = 0; i < taken_to_table.size(); i++) {
      output.data[taken_to_table[i]].Reference(taken->data[i]);
    }
    for (idx_t i = 0; i < assigned_to_table.size(); i++) {
      output.data[assigned_to_table[i]].Slice(converted.data[i], offset,
                                              offset + count);
    }
    if (!action.empty()) {
      output.data[table_types.size()].Reference(Value(action), count_t(count));
    }
    collection.Append(output);
  };
  if (taken_names.empty()) {
    append(nullptr, 0, dataset ? row_ids.size() : values.size());
    return;
  }
  if (!dataset) {
    throw InternalException(
        "Lance RETURNING has unassigned columns without a dataset");
  }
  vector<const char *> name_ptrs;
  for (const auto &name : taken_names) {
    name_ptrs.push_back(name.c_str());
  }
  auto *stream = lance_create_dataset_take_stream_unfiltered(
      dataset->Handle(), row_ids.data(), row_ids.size(), name_ptrs.data(),
      name_ptrs.size());
  if (!stream) {
    throw IOException("Failed to create Lance take stream for RETURNING" +
                      LanceFormatErrorSuffix());
  }
  std::unique_ptr<void, decltype(&lance_close_stream)> owner(
      stream, lance_close_stream);
  idx_t offset = 0;
  while (true) {
    void *batch = nullptr;
    auto rc = lance_stream_next(stream, &batch);
    if (rc == 1) {
      break;
    }
    if (rc != 0) {
      throw IOException("Failed to read Lance take stream for RETURNING" +
                        LanceFormatErrorSuffix());
    }
    LanceArrowBatch exported(batch, "Failed to export Lance RETURNING batch");
    auto &schema = exported.schema.arrow_schema;
    LanceCoerceArrowSchemaForDuckDB(&schema);
    DataChunk taken;
    LanceImportArrowChunk(context, *exported.array, schema, taken, taken_types);
    if (taken.size() > row_ids.size() - offset) {
      throw IOException("Lance RETURNING take returned too many rows");
    }
    append(taken, offset, taken.size());
    offset += taken.size();
  }
  if (offset != row_ids.size()) {
    throw IOException("Lance RETURNING take returned an unexpected row count");
  }
}

namespace {

static LogicalGet *FindGetByTableIndex(LogicalOperator &op,
                                       TableIndex table_index) {
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto &get = op.Cast<LogicalGet>();
    if (get.table_index == table_index) {
      return &get;
    }
  }
  for (auto &child : op.children) {
    if (child) {
      auto result = FindGetByTableIndex(*child, table_index);
      if (result) {
        return result;
      }
    }
  }
  return nullptr;
}

static void AddExpressionBindings(const Expression &expression,
                                  column_binding_set_t &required,
                                  vector<ColumnBinding> &worklist) {
  ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
      expression, [&](const BoundColumnRefExpression &ref) {
        if (required.insert(ref.Binding()).second) {
          worklist.push_back(ref.Binding());
        }
      });
}

static void CollectProjectionDefinitions(
    LogicalOperator &op,
    column_binding_map_t<const Expression *> &definitions) {
  if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
    auto &projection = op.Cast<LogicalProjection>();
    for (idx_t i = 0; i < projection.expressions.size(); i++) {
      auto &expression = projection.expressions[i];
      if (expression) {
        definitions.emplace(
            ColumnBinding(projection.table_index, ProjectionIndex(i)),
            expression.get());
      }
    }
  }
  for (auto &child : op.children) {
    if (child) {
      CollectProjectionDefinitions(*child, definitions);
    }
  }
}

static void CollectDmlSeedBindings(LogicalOperator &op,
                                   column_binding_set_t &required,
                                   vector<ColumnBinding> &worklist) {
  // Follow projections only from consumed expressions. MERGE's generic child
  // projection also contains fields that its actions and RETURNING never read.
  if (op.type != LogicalOperatorType::LOGICAL_PROJECTION) {
    LogicalOperatorVisitor::EnumerateExpressions(
        op, [&](unique_ptr<Expression> *expression) {
          if (*expression) {
            AddExpressionBindings(**expression, required, worklist);
          }
        });
  }
  for (auto &child : op.children) {
    if (child) {
      CollectDmlSeedBindings(*child, required, worklist);
    }
  }
}

static column_binding_set_t RequiredDmlBindings(LogicalOperator &op) {
  column_binding_map_t<const Expression *> projection_definitions;
  CollectProjectionDefinitions(op, projection_definitions);

  column_binding_set_t required;
  vector<ColumnBinding> worklist;
  CollectDmlSeedBindings(op, required, worklist);

  for (idx_t i = 0; i < worklist.size(); i++) {
    auto definition = projection_definitions.find(worklist[i]);
    if (definition != projection_definitions.end()) {
      AddExpressionBindings(*definition->second, required, worklist);
    }
  }
  return required;
}

static optional_ptr<LogicalGet>
FindLanceMergeTargetGet(LogicalMergeInto &merge) {
  if (merge.children.empty() || !merge.children[0] ||
      merge.children[0]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
    return nullptr;
  }
  auto &child = merge.children[0]->Cast<LogicalProjection>();
  if (merge.row_id_start >= child.expressions.size()) {
    return nullptr;
  }

  column_binding_map_t<const Expression *> projection_definitions;
  CollectProjectionDefinitions(*merge.children[0], projection_definitions);

  ColumnBinding binding(child.table_index, ProjectionIndex(merge.row_id_start));
  column_binding_set_t visited;
  while (visited.insert(binding).second) {
    auto definition = projection_definitions.find(binding);
    if (definition != projection_definitions.end()) {
      vector<ColumnBinding> references;
      ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
          *definition->second, [&](const BoundColumnRefExpression &ref) {
            references.push_back(ref.Binding());
          });
      if (references.size() != 1) {
        return nullptr;
      }
      binding = references[0];
      continue;
    }
    auto *get = FindGetByTableIndex(*merge.children[0], binding.table_index);
    if (!get || get->GetTable().get() != &merge.table) {
      return nullptr;
    }
    return get;
  }
  return nullptr;
}

// DuckDB marks every child column of a DML RETURNING operator as required, so
// a target scan would otherwise read unrelated heavy BLOB columns even when
// neither the mutation nor RETURNING reads them. Preserve all consumed scan
// bindings and replace only unused outputs with typed NULLs.
static void MaskUnusedLanceTargetColumns(LogicalOperator &op, LogicalGet &get,
                                         TableCatalogEntry &table) {
  auto &bind_data = get.bind_data->Cast<LanceScanBindData>();
  auto old_bindings = get.GetColumnBindings();
  auto required = RequiredDmlBindings(op);

  for (idx_t i = 0; i < old_bindings.size(); i++) {
    auto &column_index = get.GetColumnIndex(ProjectionIndex(i));
    auto is_physical_column = column_index.HasPrimaryIndex() &&
                              column_index.GetPrimaryIndex() <
                                  table.GetColumns().PhysicalColumnCount();
    if (is_physical_column && required.count(old_bindings[i]) == 0) {
      bind_data.forced_null_columns.insert(
          NumericCast<column_t>(column_index.GetPrimaryIndex()));
    }
  }
}

struct DeleteReturningHint {
  struct Item {
    bool is_star = false;
    vector<string> candidates;
    case_insensitive_set_t exclude_columns;
    case_insensitive_map_t<vector<string>> replace_candidates;
  };

  string table_name_lower;
  vector<Item> items;
  bool consumed = false;
};

struct LanceReturningPlannerState final : public PlannerExtensionInfo {
  mutex lock;
  unordered_map<const Binder *, vector<DeleteReturningHint>>
      delete_returning_hints;
};

static bool IsKnownLanceVirtualColumnName(const string &name_lower) {
  return name_lower == "rowid" || name_lower == LANCE_ROW_ID_COLUMN_NAME ||
         name_lower == LANCE_ROW_ADDR_COLUMN_NAME ||
         name_lower == LANCE_ROW_CREATED_AT_VERSION_COLUMN_NAME ||
         name_lower == LANCE_ROW_LAST_UPDATED_AT_VERSION_COLUMN_NAME;
}

static bool IsLanceLineageVirtualColumnId(column_t col_id) {
  return col_id == LANCE_COLUMN_IDENTIFIER_ROW_ADDR ||
         col_id == LANCE_COLUMN_IDENTIFIER_ROW_CREATED_AT_VERSION ||
         col_id == LANCE_COLUMN_IDENTIFIER_ROW_LAST_UPDATED_AT_VERSION;
}

static void CollectDeleteHintsFromQueryNode(const QueryNode &node,
                                            vector<DeleteReturningHint> &out);

static void CollectDeleteHintsFromExpr(const ParsedExpression &expr,
                                       vector<DeleteReturningHint> &out) {
  if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
    const auto &subquery = expr.Cast<SubqueryExpression>();
    if (subquery.Subquery() && subquery.Subquery()->node) {
      CollectDeleteHintsFromQueryNode(*subquery.Subquery()->node, out);
    }
    return;
  }
  ParsedExpressionIterator::EnumerateChildren(
      expr, [&](const ParsedExpression &child) {
        CollectDeleteHintsFromExpr(child, out);
      });
}

static void CollectDeleteHintsFromTableRef(const TableRef &ref,
                                           vector<DeleteReturningHint> &out) {
  switch (ref.type) {
  case TableReferenceType::SUBQUERY: {
    const auto &sq_ref = ref.Cast<SubqueryRef>();
    if (sq_ref.subquery && sq_ref.subquery->node) {
      CollectDeleteHintsFromQueryNode(*sq_ref.subquery->node, out);
    }
    break;
  }
  case TableReferenceType::JOIN: {
    const auto &j_ref = ref.Cast<JoinRef>();
    if (j_ref.left) {
      CollectDeleteHintsFromTableRef(*j_ref.left, out);
    }
    if (j_ref.right) {
      CollectDeleteHintsFromTableRef(*j_ref.right, out);
    }
    if (j_ref.condition) {
      CollectDeleteHintsFromExpr(*j_ref.condition, out);
    }
    break;
  }
  case TableReferenceType::PIVOT: {
    const auto &p_ref = ref.Cast<PivotRef>();
    if (p_ref.source) {
      CollectDeleteHintsFromTableRef(*p_ref.source, out);
    }
    for (const auto &aggr : p_ref.aggregates) {
      if (aggr) {
        CollectDeleteHintsFromExpr(*aggr, out);
      }
    }
    break;
  }
  case TableReferenceType::TABLE_FUNCTION: {
    const auto &tf_ref = ref.Cast<TableFunctionRef>();
    if (tf_ref.function) {
      CollectDeleteHintsFromExpr(*tf_ref.function, out);
    }
    break;
  }
  case TableReferenceType::EXPRESSION_LIST: {
    const auto &el_ref = ref.Cast<ExpressionListRef>();
    for (const auto &row : el_ref.values) {
      for (const auto &val : row) {
        if (val) {
          CollectDeleteHintsFromExpr(*val, out);
        }
      }
    }
    break;
  }
  case TableReferenceType::SHOW_REF: {
    const auto &show_ref = ref.Cast<ShowRef>();
    if (show_ref.query) {
      CollectDeleteHintsFromQueryNode(*show_ref.query, out);
    }
    break;
  }
  default:
    break;
  }
}

static void CollectVirtualColumnCandidates(const ParsedExpression &expr,
                                           vector<string> &out) {
  if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
    const auto &colref = expr.Cast<ColumnRefExpression>();
    auto name_lower =
        StringUtil::Lower(colref.GetColumnName().GetIdentifierName());
    if (IsKnownLanceVirtualColumnName(name_lower)) {
      out.push_back(std::move(name_lower));
    }
    return;
  }
  ParsedExpressionIterator::EnumerateChildren(
      expr, [&](const ParsedExpression &child) {
        CollectVirtualColumnCandidates(child, out);
      });
}

static void CollectDeleteHintsFromQueryNode(const QueryNode &node,
                                            vector<DeleteReturningHint> &out) {
  for (const auto &kv : node.cte_map.map) {
    if (kv.second && kv.second->query_node) {
      CollectDeleteHintsFromQueryNode(*kv.second->query_node, out);
    }
  }
  switch (node.type) {
  case QueryNodeType::RECURSIVE_CTE_NODE: {
    const auto &rcte = node.Cast<RecursiveCTENode>();
    if (rcte.left) {
      CollectDeleteHintsFromQueryNode(*rcte.left, out);
    }
    if (rcte.right) {
      CollectDeleteHintsFromQueryNode(*rcte.right, out);
    }
    break;
  }
  case QueryNodeType::SELECT_NODE: {
    const auto &sel = node.Cast<SelectNode>();
    for (const auto &expr : sel.select_list) {
      if (expr) {
        CollectDeleteHintsFromExpr(*expr, out);
      }
    }
    for (const auto &expr : sel.groups.group_expressions) {
      if (expr) {
        CollectDeleteHintsFromExpr(*expr, out);
      }
    }
    if (sel.where_clause) {
      CollectDeleteHintsFromExpr(*sel.where_clause, out);
    }
    if (sel.having) {
      CollectDeleteHintsFromExpr(*sel.having, out);
    }
    if (sel.qualify) {
      CollectDeleteHintsFromExpr(*sel.qualify, out);
    }
    if (sel.from_table) {
      CollectDeleteHintsFromTableRef(*sel.from_table, out);
    }
    break;
  }
  case QueryNodeType::SET_OPERATION_NODE: {
    const auto &setop = node.Cast<SetOperationNode>();
    for (const auto &child : setop.children) {
      if (child) {
        CollectDeleteHintsFromQueryNode(*child, out);
      }
    }
    break;
  }
  case QueryNodeType::DELETE_QUERY_NODE: {
    const auto &del = node.Cast<DeleteQueryNode>();
    for (const auto &using_clause : del.using_clauses) {
      if (using_clause) {
        CollectDeleteHintsFromTableRef(*using_clause, out);
      }
    }
    if (del.condition) {
      CollectDeleteHintsFromExpr(*del.condition, out);
    }
    if (!del.returning_list.empty()) {
      DeleteReturningHint hint;
      if (del.table && del.table->type == TableReferenceType::BASE_TABLE) {
        const auto &base_ref = del.table->Cast<BaseTableRef>();
        hint.table_name_lower = StringUtil::Lower(
            base_ref.GetQualifiedName().Name().GetIdentifierName());
      }
      for (const auto &expr : del.returning_list) {
        if (!expr) {
          continue;
        }
        DeleteReturningHint::Item item;
        if (expr->GetExpressionClass() == ExpressionClass::STAR) {
          const auto &star = expr->Cast<StarExpression>();
          item.is_star = true;
          for (const auto &excl : star.ExcludeList()) {
            item.exclude_columns.insert(excl.column.GetIdentifierName());
          }
          for (const auto &rep : star.ReplaceList()) {
            if (!rep.second) {
              continue;
            }
            vector<string> candidates;
            CollectVirtualColumnCandidates(*rep.second, candidates);
            if (!candidates.empty()) {
              item.replace_candidates.emplace(rep.first.GetIdentifierName(),
                                              std::move(candidates));
            }
          }
          if (star.Expression()) {
            CollectVirtualColumnCandidates(*star.Expression(), item.candidates);
          }
        } else {
          CollectVirtualColumnCandidates(*expr, item.candidates);
        }
        hint.items.push_back(std::move(item));
      }
      out.push_back(std::move(hint));
    }
    break;
  }
  case QueryNodeType::INSERT_QUERY_NODE: {
    const auto &ins = node.Cast<InsertQueryNode>();
    if (ins.select_statement && ins.select_statement->node) {
      CollectDeleteHintsFromQueryNode(*ins.select_statement->node, out);
    }
    if (ins.table_ref) {
      CollectDeleteHintsFromTableRef(*ins.table_ref, out);
    }
    break;
  }
  case QueryNodeType::UPDATE_QUERY_NODE: {
    const auto &upd = node.Cast<UpdateQueryNode>();
    if (upd.from_table) {
      CollectDeleteHintsFromTableRef(*upd.from_table, out);
    }
    if (upd.set_info) {
      for (const auto &expr : upd.set_info->expressions) {
        if (expr) {
          CollectDeleteHintsFromExpr(*expr, out);
        }
      }
      if (upd.set_info->condition) {
        CollectDeleteHintsFromExpr(*upd.set_info->condition, out);
      }
    }
    break;
  }
  case QueryNodeType::MERGE_QUERY_NODE: {
    const auto &merge = node.Cast<MergeQueryNode>();
    if (merge.source) {
      CollectDeleteHintsFromTableRef(*merge.source, out);
    }
    if (merge.join_condition) {
      CollectDeleteHintsFromExpr(*merge.join_condition, out);
    }
    break;
  }
  case QueryNodeType::COPY_QUERY_NODE: {
    const auto &copy = node.Cast<CopyQueryNode>();
    if (copy.info && copy.info->select_statement) {
      CollectDeleteHintsFromQueryNode(*copy.info->select_statement, out);
    }
    break;
  }
  default:
    break;
  }
}

static void CollectDeleteHintsFromStatement(const SQLStatement &statement,
                                            vector<DeleteReturningHint> &out) {
  switch (statement.type) {
  case StatementType::DELETE_STATEMENT: {
    const auto &del = statement.Cast<DeleteStatement>();
    if (del.node) {
      CollectDeleteHintsFromQueryNode(*del.node, out);
    }
    break;
  }
  case StatementType::SELECT_STATEMENT: {
    const auto &sel = statement.Cast<SelectStatement>();
    if (sel.node) {
      CollectDeleteHintsFromQueryNode(*sel.node, out);
    }
    break;
  }
  case StatementType::INSERT_STATEMENT: {
    const auto &ins = statement.Cast<InsertStatement>();
    if (ins.node) {
      CollectDeleteHintsFromQueryNode(*ins.node, out);
    }
    break;
  }
  case StatementType::UPDATE_STATEMENT: {
    const auto &upd = statement.Cast<UpdateStatement>();
    if (upd.node) {
      CollectDeleteHintsFromQueryNode(*upd.node, out);
    }
    break;
  }
  case StatementType::MERGE_INTO_STATEMENT: {
    const auto &merge = statement.Cast<MergeIntoStatement>();
    if (merge.node) {
      CollectDeleteHintsFromQueryNode(*merge.node, out);
    }
    break;
  }
  case StatementType::COPY_STATEMENT: {
    const auto &copy = statement.Cast<CopyStatement>();
    if (copy.info && copy.info->select_statement) {
      CollectDeleteHintsFromQueryNode(*copy.info->select_statement, out);
    }
    break;
  }
  case StatementType::CREATE_STATEMENT: {
    const auto &create = statement.Cast<CreateStatement>();
    if (create.info && create.info->type == CatalogType::TABLE_ENTRY) {
      const auto &table_info = create.info->Cast<CreateTableInfo>();
      if (table_info.query && table_info.query->node) {
        CollectDeleteHintsFromQueryNode(*table_info.query->node, out);
      }
    }
    break;
  }
  case StatementType::EXPLAIN_STATEMENT: {
    const auto &explain = statement.Cast<ExplainStatement>();
    if (explain.stmt) {
      CollectDeleteHintsFromStatement(*explain.stmt, out);
    }
    break;
  }
  default:
    break;
  }
}

// A pass-through logical carrier placed between the SQL RETURNING projection
// and the DML operator. It keeps the full-width row image schema while
// telling the sink which columns the projection references.
class LanceReturningCarrier final : public LogicalExtensionOperator {
public:
  LanceReturningCarrier(unique_ptr<LogicalOperator> child,
                        vector<bool> returning_needed_p,
                        vector<idx_t> virtual_expr_indices_p = {})
      : returning_needed(std::move(returning_needed_p)),
        virtual_expr_indices(std::move(virtual_expr_indices_p)) {
    children.push_back(std::move(child));
  }

  vector<ColumnBinding> GetColumnBindings() override {
    return children[0]->GetColumnBindings();
  }

  void ResolveTypes() override { types = children[0]->types; }

  vector<TableIndex> GetTableIndex() const override {
    return children[0]->GetTableIndex();
  }

  unique_ptr<LogicalOperator> Copy(ClientContext &context) const override {
    return make_uniq<LanceReturningCarrier>(
        children[0]->Copy(context), returning_needed, virtual_expr_indices);
  }

  PhysicalOperator &CreatePlan(ClientContext &context,
                               PhysicalPlanGenerator &planner) override {
    auto &plan = planner.CreatePlan(*children[0]);
    auto *physical = dynamic_cast<LanceReturningOperator *>(&plan);
    if (!physical) {
      throw InternalException(
          "Lance RETURNING wrapper did not plan a Lance DML operator");
    }
    physical->SetReturningNeeded(returning_needed);
    if (!virtual_expr_indices.empty()) {
      physical->SetVirtualReturnColumns(virtual_expr_indices);
    }
    (void)context;
    return plan;
  }

  optional_ptr<const string>
  GetTypeBindingVerificationIdentifier() const noexcept override {
    return identifier;
  }

  bool SupportSerialization() const override { return false; }

  string GetExtensionName() const override { return "lance_returning"; }

private:
  const string identifier = "lance_returning";
  vector<bool> returning_needed;
  vector<idx_t> virtual_expr_indices;
};

} // namespace

// External DELETE initially maps table columns to GET positions. Bind the
// requested values as expressions so native join/projection rewrites resolve
// their final sink positions just as they resolve the target row identity.
static vector<idx_t> BindLanceDeleteReturning(LogicalDelete &del,
                                              const vector<bool> &needed) {
  auto &row_id = del.expressions[0]->Cast<BoundColumnRefExpression>();
  auto *get =
      FindGetByTableIndex(*del.children[0], row_id.Binding().table_index);
  if (!get || get->GetTable().get() != &del.table) {
    throw InternalException(
        "Lance DELETE RETURNING could not find the target scan");
  }
  for (idx_t i = 0; i < del.return_columns.size(); i++) {
    auto scan_index = del.return_columns[i];
    del.return_columns[i] = DConstants::INVALID_INDEX;
    if (needed[i]) {
      del.return_columns[i] = del.expressions.size();
      del.expressions.push_back(make_uniq<BoundColumnRefExpression>(
          del.table.GetColumns().GetColumn(PhysicalIndex(i)).Type(),
          ColumnBinding(get->table_index, ProjectionIndex(scan_index))));
    }
  }
  auto virtual_columns = del.table.GetVirtualColumns();
  vector<idx_t> virtual_expr_indices(virtual_columns.size(),
                                     DConstants::INVALID_INDEX);
  bool added_virtual_column = false;
  idx_t virtual_offset = 0;
  for (const auto &entry : virtual_columns) {
    auto output_idx = del.return_columns.size() + virtual_offset;
    if (output_idx < needed.size() && needed[output_idx] &&
        IsLanceLineageVirtualColumnId(entry.first)) {
      auto scan_proj_idx = get->TryGetProjectionIndex(entry.first);
      if (!scan_proj_idx.IsValid()) {
        scan_proj_idx = get->AddColumnId(entry.first);
        added_virtual_column = true;
      }
      virtual_expr_indices[virtual_offset] = del.expressions.size();
      del.expressions.push_back(make_uniq<BoundColumnRefExpression>(
          entry.second.type, ColumnBinding(get->table_index, scan_proj_idx)));
    }
    virtual_offset++;
  }
  if (added_virtual_column && !del.children.empty() && del.children[0]) {
    del.children[0]->ResolveOperatorTypes();
  }
  MaskUnusedLanceTargetColumns(del, *get, del.table);
  return virtual_expr_indices;
}

static const DeleteReturningHint *
ClaimDeleteReturningHint(vector<DeleteReturningHint> &hints,
                         const TableCatalogEntry &table) {
  auto table_name_lower = StringUtil::Lower(table.name.GetIdentifierName());
  for (auto &hint : hints) {
    if (!hint.consumed && !hint.table_name_lower.empty() &&
        hint.table_name_lower == table_name_lower) {
      hint.consumed = true;
      return &hint;
    }
  }
  for (auto &hint : hints) {
    if (!hint.consumed && hint.table_name_lower.empty()) {
      hint.consumed = true;
      return &hint;
    }
  }
  return nullptr;
}

// Remap DELETE RETURNING virtual column references to match LogicalDelete's
// map-key output order before VerifyPlan checks types.
static void
RemapDeleteReturningVirtualColumns(LogicalOperator &proj, LogicalDelete &del,
                                   const DeleteReturningHint *hint) {
  auto col_count = del.table.GetTypes().size();
  auto virtual_columns = del.table.GetVirtualColumns();
  if (virtual_columns.empty()) {
    return;
  }
  optional_idx rowid_offset;
  vector<LogicalType> virtual_types;
  virtual_types.reserve(virtual_columns.size());
  unordered_map<string, idx_t> name_to_offset;
  idx_t offset = 0;
  for (const auto &entry : virtual_columns) {
    if (entry.first == COLUMN_IDENTIFIER_ROW_ID) {
      rowid_offset = offset;
    }
    virtual_types.push_back(entry.second.type);
    if (!entry.second.name.empty()) {
      name_to_offset.emplace(
          StringUtil::Lower(entry.second.name.GetIdentifierName()), offset);
    }
    offset++;
  }

  vector<idx_t> ordered_virtual_offsets;
  if (hint) {
    unordered_set<idx_t> seen_offsets;
    auto push_candidate = [&](const string &name_lower) {
      if (del.table.ColumnExists(Identifier(name_lower))) {
        return;
      }
      auto it = name_to_offset.find(name_lower);
      if (it == name_to_offset.end()) {
        return;
      }
      if (seen_offsets.insert(it->second).second) {
        ordered_virtual_offsets.push_back(it->second);
      }
    };
    for (const auto &item : hint->items) {
      if (item.is_star) {
        for (const auto &col : del.table.GetColumns().Logical()) {
          const auto &col_name = col.Name().GetIdentifierName();
          if (item.exclude_columns.count(col_name)) {
            continue;
          }
          auto rep_it = item.replace_candidates.find(col_name);
          if (rep_it != item.replace_candidates.end()) {
            for (const auto &candidate : rep_it->second) {
              push_candidate(candidate);
            }
          }
        }
        for (const auto &candidate : item.candidates) {
          push_candidate(candidate);
        }
      } else {
        for (const auto &candidate : item.candidates) {
          push_candidate(candidate);
        }
      }
    }
  }

  for (auto &expression : proj.expressions) {
    ExpressionIterator::VisitExpressionMutable<BoundColumnRefExpression>(
        expression,
        [&](BoundColumnRefExpression &ref, unique_ptr<Expression> &) {
          if (ref.Binding().table_index != del.table_index ||
              ref.Binding().column_index < col_count) {
            return;
          }
          if (ref.GetReturnType() == LogicalType::ROW_TYPE &&
              rowid_offset.IsValid()) {
            ref.BindingMutable().column_index =
                ProjectionIndex(col_count + rowid_offset.GetIndex());
            return;
          }
          auto virtual_bind_order = ref.Binding().column_index - col_count;
          if (virtual_bind_order < ordered_virtual_offsets.size()) {
            auto mapped_offset = ordered_virtual_offsets[virtual_bind_order];
            if (virtual_types[mapped_offset] == ref.GetReturnType()) {
              ref.BindingMutable().column_index =
                  ProjectionIndex(col_count + mapped_offset);
              return;
            }
          }
          auto it = name_to_offset.find(
              StringUtil::Lower(ref.GetName().GetIdentifierName()));
          if (it != name_to_offset.end() &&
              virtual_types[it->second] == ref.GetReturnType()) {
            ref.BindingMutable().column_index =
                ProjectionIndex(col_count + it->second);
          }
        });
  }
}

static void WrapReturningOperator(LogicalOperator &plan,
                                  vector<DeleteReturningHint> &hints) {
  for (auto &child : plan.children) {
    if (child) {
      WrapReturningOperator(*child, hints);
    }
  }
  if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION &&
      !plan.children.empty() && plan.children[0]) {
    auto &child = *plan.children[0];
    TableCatalogEntry *table = nullptr;
    TableIndex table_index;
    bool returns = false;
    switch (child.type) {
    case LogicalOperatorType::LOGICAL_INSERT: {
      auto &op = child.Cast<LogicalInsert>();
      table = &op.table;
      table_index = op.table_index;
      returns = op.return_chunk;
      break;
    }
    case LogicalOperatorType::LOGICAL_UPDATE: {
      auto &op = child.Cast<LogicalUpdate>();
      table = &op.table;
      table_index = op.table_index;
      returns = op.return_chunk;
      break;
    }
    case LogicalOperatorType::LOGICAL_DELETE: {
      auto &op = child.Cast<LogicalDelete>();
      table = &op.table;
      table_index = op.table_index;
      returns = op.return_chunk;
      break;
    }
    case LogicalOperatorType::LOGICAL_MERGE_INTO: {
      auto &op = child.Cast<LogicalMergeInto>();
      table = &op.table;
      table_index = op.table_index;
      returns = op.return_chunk;
      break;
    }
    default:
      break;
    }
    if (returns && dynamic_cast<LanceTableEntry *>(table)) {
      if (child.type == LogicalOperatorType::LOGICAL_DELETE) {
        auto &del = child.Cast<LogicalDelete>();
        const auto *hint = ClaimDeleteReturningHint(hints, del.table);
        RemapDeleteReturningVirtualColumns(plan, del, hint);
      }
      vector<bool> needed(child.GetColumnBindings().size(), false);
      for (auto &expression : plan.expressions) {
        ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
            *expression, [&](const BoundColumnRefExpression &ref) {
              if (ref.Binding().table_index == table_index) {
                needed.at(ref.Binding().column_index) = true;
              }
            });
      }
      vector<idx_t> virtual_expr_indices;
      if (child.type == LogicalOperatorType::LOGICAL_DELETE) {
        virtual_expr_indices =
            BindLanceDeleteReturning(child.Cast<LogicalDelete>(), needed);
      } else if (child.type == LogicalOperatorType::LOGICAL_MERGE_INTO) {
        auto &merge = child.Cast<LogicalMergeInto>();
        auto get = FindLanceMergeTargetGet(merge);
        if (get) {
          MaskUnusedLanceTargetColumns(merge, *get, *table);
        }
      }
      plan.children[0] = make_uniq<LanceReturningCarrier>(
          std::move(plan.children[0]), std::move(needed),
          std::move(virtual_expr_indices));
    }
  }
}

static void CountWriteOperators(LogicalOperator &plan, idx_t &count,
                                bool &writes_lance, bool &has_modifying_cte) {
  TableCatalogEntry *table = nullptr;
  switch (plan.type) {
  case LogicalOperatorType::LOGICAL_INSERT:
    table = &plan.Cast<LogicalInsert>().table;
    break;
  case LogicalOperatorType::LOGICAL_UPDATE:
    table = &plan.Cast<LogicalUpdate>().table;
    break;
  case LogicalOperatorType::LOGICAL_DELETE:
    table = &plan.Cast<LogicalDelete>().table;
    break;
  case LogicalOperatorType::LOGICAL_MERGE_INTO:
    table = &plan.Cast<LogicalMergeInto>().table;
    break;
  case LogicalOperatorType::LOGICAL_CREATE_TABLE:
    if (!plan.children.empty()) {
      count++;
      writes_lance |=
          IsLanceCatalog(plan.Cast<LogicalCreateTable>().schema.catalog);
    }
    break;
  case LogicalOperatorType::LOGICAL_CREATE_TYPE:
    if (!plan.children.empty()) {
      count++;
      auto schema = plan.Cast<LogicalCreate>().schema;
      writes_lance |= schema && IsLanceCatalog(schema->catalog);
    }
    break;
  case LogicalOperatorType::LOGICAL_COPY_TO_FILE:
    count++;
    break;
  case LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR:
    if (IsLanceCopy(plan)) {
      count++;
      writes_lance = true;
    }
    break;
  default:
    break;
  }
  if (table) {
    count++;
    writes_lance |= dynamic_cast<LanceTableEntry *>(table) != nullptr;
  }
  for (idx_t i = 0; i < plan.children.size(); i++) {
    idx_t child_count = 0;
    CountWriteOperators(*plan.children[i], child_count, writes_lance,
                        has_modifying_cte);
    // DuckDB keeps every modifying CTE as a materialized producer at bind
    // time, including unreferenced and NOT MATERIALIZED CTEs.
    if (plan.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE && i == 0 &&
        child_count > 0) {
      has_modifying_cte = true;
    }
    count += child_count;
  }
}

shared_ptr<PlannerExtensionInfo> LanceMakeReturningPlannerInfo() {
  return make_shared_ptr<LanceReturningPlannerState>();
}

void LancePreBindReturning(PlannerExtensionInput &input,
                           SQLStatement &statement) {
  auto *state = dynamic_cast<LanceReturningPlannerState *>(input.info.get());
  if (!state) {
    return;
  }
  vector<DeleteReturningHint> hints;
  CollectDeleteHintsFromStatement(statement, hints);
  lock_guard<mutex> guard(state->lock);
  if (hints.empty()) {
    state->delete_returning_hints.erase(&input.binder);
  } else {
    state->delete_returning_hints[&input.binder] = std::move(hints);
  }
}

void LanceClearReturningHints(PlannerExtensionInput &input) {
  auto *state = dynamic_cast<LanceReturningPlannerState *>(input.info.get());
  if (!state) {
    return;
  }
  lock_guard<mutex> guard(state->lock);
  state->delete_returning_hints.erase(&input.binder);
}

void LanceWrapReturningOperator(PlannerExtensionInput &input,
                                LogicalOperator &plan) {
  vector<DeleteReturningHint> hints;
  if (auto *state =
          dynamic_cast<LanceReturningPlannerState *>(input.info.get())) {
    lock_guard<mutex> guard(state->lock);
    auto it = state->delete_returning_hints.find(&input.binder);
    if (it != state->delete_returning_hints.end()) {
      hints = std::move(it->second);
      state->delete_returning_hints.erase(it);
    }
  }
  idx_t count = 0;
  bool writes_lance = false;
  bool has_modifying_cte = false;
  CountWriteOperators(plan, count, writes_lance, has_modifying_cte);
  // DuckDB's CTE capability check does not count an outer write consumer.
  // Reject the complete statement before any operator can stage a write.
  // Generated multi-table plans such as COPY DATABASE have no modifying CTE.
  if (has_modifying_cte && writes_lance && count > 1) {
    throw NotImplementedException(
        "Multiple writes in a single query involving Lance are not "
        "supported");
  }
  WrapReturningOperator(plan, hints);
}

} // namespace duckdb
