#include "duckdb.hpp"

#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/arrow/arrow_wrapper.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/execution/row_id_deduplicator.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_update.hpp"

#include "lance_blob.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_returning.hpp"
#include "lance_rowid.hpp"
#include "lance_session_state.hpp"
#include "lance_table_entry.hpp"
#include "lance_update.hpp"
#include "lance_write_fence.hpp"

#include <cstdint>

namespace duckdb {

namespace {

idx_t ResolveUpdateSetChunkIndex(LogicalUpdate &op,
                                 const LogicalProjection *projection,
                                 idx_t expression_idx) {
  auto &expr = *op.expressions[expression_idx];
  switch (expr.GetExpressionClass()) {
  case ExpressionClass::BOUND_REF:
    return expr.Cast<BoundReferenceExpression>().Index();
  case ExpressionClass::BOUND_COLUMN_REF: {
    auto &ref = expr.Cast<BoundColumnRefExpression>();
    if (!projection || ref.Binding().table_index != projection->table_index) {
      throw NotImplementedException(
          "Lance UPDATE does not support UPDATE with joins or FROM");
    }
    return ref.Binding().column_index;
  }
  default:
    throw NotImplementedException(
        "Lance UPDATE does not support SET expression of class %s",
        ExpressionClassToString(expr.GetExpressionClass()));
  }
}

class LanceUpdateValueGlobalState : public GlobalSinkState {
public:
  explicit LanceUpdateValueGlobalState(ClientContext &context,
                                       const LanceTableEntry &table_p,
                                       const LogicalType &rowid_type,
                                       bool return_chunk)
      : table(&table_p) {
    if (return_chunk) {
      returning = make_uniq<ColumnDataCollection>(context, table_p.GetTypes());
    }
    // Every Lance UPDATE is a rewrite: the fragment rewriter joins the new
    // values on the row id, so it takes exactly one value per affected row.
    // UPDATE ... FROM can match one target row through several source rows;
    // keep the first match that reaches this operator and drop the rest.
    assigned_row_ids =
        make_uniq<RowIdDeduplicator>(context, vector<LogicalType>{rowid_type});
  }

  unique_ptr<ColumnDataCollection> returning;
  unique_ptr<RowIdDeduplicator> assigned_row_ids;

  const LanceTableEntry *table = nullptr;
  void *update_handle = nullptr;
  idx_t rows_updated = 0;
  mutex lock;
  LanceWriteTicketPtr write_ticket;

  ~LanceUpdateValueGlobalState() override {
    if (update_handle) {
      lance_update_abort(update_handle);
      update_handle = nullptr;
    }
  }
};

class LanceUpdateValueLocalState : public LocalSinkState {};

class PhysicalLanceUpdateValue final : public PhysicalOperator,
                                       public LanceReturningOperator {
public:
  static constexpr const PhysicalOperatorType TYPE =
      PhysicalOperatorType::EXTENSION;

  PhysicalLanceUpdateValue(
      PhysicalPlan &physical_plan, vector<LogicalType> types_p,
      LanceTableEntry &table_p, shared_ptr<LanceDatasetCacheEntry> dataset_p,
      vector<string> set_columns_p, vector<LogicalType> set_types_p,
      vector<idx_t> set_chunk_indices_p, idx_t rowid_chunk_index_p,
      LogicalType rowid_type_p, vector<idx_t> assigned_columns_p,
      bool return_chunk_p, idx_t estimated_cardinality)
      : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                         std::move(types_p), estimated_cardinality),
        LanceReturningOperator(
            return_chunk_p ? table_p.GetColumns().PhysicalColumnCount() : 0),
        table(table_p), dataset(std::move(dataset_p)),
        set_columns(std::move(set_columns_p)),
        set_types(std::move(set_types_p)),
        set_chunk_indices(std::move(set_chunk_indices_p)),
        rowid_chunk_index(rowid_chunk_index_p),
        assigned_columns(std::move(assigned_columns_p)),
        return_chunk(return_chunk_p) {
    if (set_columns.size() != set_types.size() ||
        set_columns.size() != set_chunk_indices.size()) {
      throw InternalException(
          "Lance UPDATE value plan has mismatched SET columns");
    }
    value_chunk_types = set_types;
    value_chunk_types.push_back(std::move(rowid_type_p));
  }

  bool IsSink() const override { return true; }
  bool IsSource() const override { return true; }
  bool ParallelSink() const override { return false; }
  bool SinkOrderDependent() const override { return false; }

  unique_ptr<GlobalSinkState>
  GetGlobalSinkState(ClientContext &context) const override {
    return make_uniq<LanceUpdateValueGlobalState>(
        context, table, value_chunk_types.back(), return_chunk);
  }

  unique_ptr<LocalSinkState>
  GetLocalSinkState(ExecutionContext &) const override {
    return make_uniq<LanceUpdateValueLocalState>();
  }

  SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                      OperatorSinkInput &input) const override {
    if (chunk.size() == 0) {
      return SinkResultType::NEED_MORE_INPUT;
    }

    auto &gstate = input.global_state.Cast<LanceUpdateValueGlobalState>();
    lock_guard<mutex> guard(gstate.lock);

    SelectionVector selection(chunk.size());
    auto count = gstate.assigned_row_ids->Register(
        chunk.data[rowid_chunk_index], chunk.size(), selection);
    if (count != chunk.size()) {
      chunk.Slice(selection, count);
      if (count == 0) {
        return SinkResultType::NEED_MORE_INPUT;
      }
    }

    if (!gstate.update_handle) {
      gstate.write_ticket = LanceAcquireWriteTicket(
          context.client,
          LanceBuildDatasetCacheKeyForTable(context.client, table), true,
          LanceFencePhysicalUriForTable(context.client, table));
      auto spill = LanceGetDmlSpillTarget(context.client);
      auto rc = lance_update_begin(
          dataset->Handle(),
          NumericCast<uint64_t>(LanceBlobIngestBatchBudget(context.client)),
          spill.directory.empty() ? nullptr : spill.directory.c_str(),
          spill.limit, &gstate.update_handle);
      if (rc != 0 || !gstate.update_handle) {
        throw IOException("Failed to start Lance UPDATE transaction for '" +
                          dataset->DisplayUri() + "'" +
                          LanceFormatErrorSuffix());
      }
    }

    chunk.Flatten();

    DataChunk value_chunk;
    value_chunk.Initialize(context.client, value_chunk_types);
    value_chunk.SetChildCardinality(chunk.size());
    for (idx_t i = 0; i < set_chunk_indices.size(); i++) {
      value_chunk.data[i].Reference(chunk.data[set_chunk_indices[i]]);
    }
    value_chunk.data[set_chunk_indices.size()].Reference(
        chunk.data[rowid_chunk_index]);
    LanceForEachIngestBatch(context.client, value_chunk,
                            [&](DataChunk &batch, idx_t) {
                              AddValueBatch(context, gstate, batch);
                            });
    gstate.rows_updated += chunk.size();
    return SinkResultType::NEED_MORE_INPUT;
  }

  void AddValueBatch(ExecutionContext &context,
                     LanceUpdateValueGlobalState &gstate,
                     DataChunk &value_chunk) const {

    if (return_chunk) {
      vector<uint64_t> row_ids;
      string rowid_detail;
      if (LanceTryExtractRowIds(value_chunk.data[set_chunk_indices.size()],
                                value_chunk.size(), row_ids,
                                rowid_detail) != LanceRowIdExtractStatus::Ok) {
        throw InternalException("Lance UPDATE received an invalid row id: " +
                                rowid_detail);
      }
      LanceAppendReturningRows(context.client, *gstate.returning, table,
                               returning_needed, value_chunk, assigned_columns,
                               dataset.get(), row_ids);
    }

    auto props = context.client.GetClientProperties();
    unordered_map<idx_t, const shared_ptr<ArrowTypeExtensionData>>
        extension_type_cast;

    ArrowArray array;
    memset(&array, 0, sizeof(array));
    ArrowConverter::ToArrowArray(value_chunk, &array, props,
                                 extension_type_cast);

    vector<string> value_names = set_columns;
    value_names.push_back("_rowid");
    ArrowSchemaWrapper schema;
    schema.arrow_schema = {};
    ArrowConverter::ToArrowSchema(&schema.arrow_schema, value_chunk.GetTypes(),
                                  value_names, props);

    // Resolve ingest source credentials before exporting the Arrow array; a
    // secret/policy failure must not leak an unreleased array.
    LanceBatchSourceOptions source_options;
    LanceCollectIngestSourceOptions(context.client, value_chunk,
                                    source_options);
    LanceBlobSourceOptionArrays option_arrays;
    BuildLanceBlobSourceOptionArrays(source_options, option_arrays);

    auto rc = lance_update_add_value_batch(
        gstate.update_handle, &schema.arrow_schema, &array,
        option_arrays.Uris(), option_arrays.KeyOffsets(),
        option_arrays.ValueOffsets(), option_arrays.Counts(),
        option_arrays.counts.size());
    if (array.release) {
      array.release(&array);
    }
    if (rc != 0) {
      throw IOException("Failed to add Lance UPDATE value batch" +
                        LanceFormatErrorSuffix());
    }
  }

  SinkCombineResultType Combine(ExecutionContext &,
                                OperatorSinkCombineInput &) const override {
    return SinkCombineResultType::FINISHED;
  }

  SinkFinalizeType Finalize(Pipeline &, Event &, ClientContext &context,
                            OperatorSinkFinalizeInput &input) const override {
    auto &gstate = input.global_state.Cast<LanceUpdateValueGlobalState>();
    lock_guard<mutex> guard(gstate.lock);
    if (!gstate.update_handle) {
      return SinkFinalizeType::READY;
    }

    void *txn = nullptr;
    auto rc = lance_update_finish_uncommitted(gstate.update_handle, &txn);
    // finish takes ownership of the handle and releases it either way.
    gstate.update_handle = nullptr;
    if (rc != 0) {
      throw IOException("Failed to finish Lance UPDATE transaction for '" +
                        dataset->DisplayUri() + "'" + LanceFormatErrorSuffix());
    }
    if (!txn) {
      return SinkFinalizeType::READY;
    }

    RegisterLancePinnedTransaction(context, table, dataset, txn,
                                   LanceWriteKind::REWRITE,
                                   std::move(gstate.write_ticket));
    return SinkFinalizeType::READY;
  }

  class LanceUpdateValueSourceState : public LanceReturningSourceState {
  public:
    explicit LanceUpdateValueSourceState(
        optional_ptr<ColumnDataCollection> rows)
        : LanceReturningSourceState(rows) {}
    bool emitted = false;
  };

  unique_ptr<GlobalSourceState>
  GetGlobalSourceState(ClientContext &) const override {
    return make_uniq<LanceUpdateValueSourceState>(
        sink_state->Cast<LanceUpdateValueGlobalState>().returning.get());
  }

  SourceResultType GetDataInternal(ExecutionContext &, DataChunk &chunk,
                                   OperatorSourceInput &input) const override {
    auto &state = input.global_state.Cast<LanceUpdateValueSourceState>();
    if (return_chunk) {
      return state.Scan(chunk);
    }
    if (state.emitted) {
      return SourceResultType::FINISHED;
    }
    state.emitted = true;

    auto &gstate = sink_state->Cast<LanceUpdateValueGlobalState>();
    chunk.data[0].Append(
        Value::BIGINT(NumericCast<int64_t>(gstate.rows_updated)));
    return SourceResultType::FINISHED;
  }

  string GetName() const override { return "LanceUpdateValue"; }

  InsertionOrderPreservingMap<string> ParamsToString() const override {
    InsertionOrderPreservingMap<string> result;
    result["SET Columns"] = StringUtil::Join(set_columns, "\n");
    result["SET Chunk Indices"] =
        StringUtil::Join(set_chunk_indices, "\n",
                         [](const idx_t &index) { return to_string(index); });
    result["Row ID Chunk Index"] = to_string(rowid_chunk_index);
    return result;
  }

private:
  LanceTableEntry &table;
  shared_ptr<LanceDatasetCacheEntry> dataset;
  vector<string> set_columns;
  vector<LogicalType> set_types;
  vector<idx_t> set_chunk_indices;
  idx_t rowid_chunk_index;
  vector<LogicalType> value_chunk_types;
  vector<idx_t> assigned_columns;
  bool return_chunk;
};

} // namespace

PhysicalOperator &PlanLanceUpdateOverwrite(ClientContext &context,
                                           PhysicalPlanGenerator &planner,
                                           LogicalUpdate &op,
                                           PhysicalOperator &plan) {
  auto *lance_table = dynamic_cast<LanceTableEntry *>(&op.table);
  if (!lance_table) {
    throw InternalException(
        "PlanLanceUpdateOverwrite called for non-Lance table");
  }
  if (op.expressions.size() != op.columns.size()) {
    throw InternalException(
        "Lance UPDATE has mismatched SET columns/expressions");
  }
  if (op.children.empty() || !op.children[0]) {
    throw InternalException("Lance UPDATE expects a child plan");
  }
  auto *projection = dynamic_cast<LogicalProjection *>(op.children[0].get());
  if (!projection &&
      op.children[0]->type != LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
    throw NotImplementedException(
        "Lance UPDATE only supports the standard UPDATE planning path");
  }
  if (plan.types.empty()) {
    throw InternalException("Lance UPDATE child plan has no output columns");
  }
  idx_t rowid_chunk_index = plan.types.size() - 1;

  vector<string> set_columns;
  vector<LogicalType> set_types;
  vector<idx_t> set_chunk_indices;
  vector<idx_t> assigned_columns;
  set_columns.reserve(op.columns.size());
  set_types.reserve(op.columns.size());
  set_chunk_indices.reserve(op.columns.size());

  for (idx_t i = 0; i < op.columns.size(); i++) {
    if (op.return_chunk) {
      assigned_columns.push_back(op.columns[i].index);
    }
    const auto &target_name =
        lance_table->PhysicalColumnName(op.columns[i].index);
    if (lance_table->IsCoercedColumn(target_name)) {
      throw NotImplementedException(
          "UPDATE on Lance table '" + lance_table->name +
          "' is not supported: column(s) [" + target_name +
          "] have Arrow types DuckDB cannot represent natively, so the "
          "catalog exposes a coerced type. Writing in the coerced type would "
          "silently change the on-disk storage.");
    }
    if (lance_table->IsJsonColumn(target_name)) {
      throw NotImplementedException(
          "UPDATE on Lance table '" + lance_table->name +
          "' is not supported because it writes JSON column(s) [" +
          target_name + "]");
    }
    set_columns.push_back(target_name);
    if (!op.expressions[i]) {
      throw InternalException("Lance UPDATE has null SET expression");
    }
    auto chunk_index = ResolveUpdateSetChunkIndex(op, projection, i);
    if (chunk_index >= plan.types.size() - 1) {
      throw InternalException(
          "Lance UPDATE SET expression resolved past the row-id column");
    }
    set_types.push_back(op.expressions[i]->GetReturnType());
    set_chunk_indices.push_back(chunk_index);
  }

  // The statement-scoped dataset cache returns the handle that native scans of
  // the target bound, so their row ids and the Lance transaction share one
  // version.
  string display_uri;
  auto dataset =
      LanceGetOrOpenDatasetEntryForTable(context, *lance_table, display_uri);
  if (!dataset || !dataset->Handle()) {
    throw IOException("Failed to open Lance dataset for UPDATE: " +
                      display_uri + LanceFormatErrorSuffix());
  }
  LanceRejectWriteAfterPendingWrite(context, *lance_table,
                                    LanceWriteKind::REWRITE);
  LancePinDatasetForWrite(context, *lance_table, dataset);

  auto &update = planner.Make<PhysicalLanceUpdateValue>(
      op.types, *lance_table, std::move(dataset), std::move(set_columns),
      std::move(set_types), std::move(set_chunk_indices), rowid_chunk_index,
      plan.types[rowid_chunk_index], std::move(assigned_columns),
      op.return_chunk, op.estimated_cardinality);
  update.children.push_back(plan);
  return update;
}

} // namespace duckdb
