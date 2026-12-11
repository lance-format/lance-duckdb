#include "duckdb.hpp"
#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/arrow/arrow_wrapper.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"

#include "lance_arrow_compat.hpp"
#include "lance_blob.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_returning.hpp"
#include "lance_session_state.hpp"
#include "lance_table_entry.hpp"
#include "lance_write_fence.hpp"

#include <cstdint>

namespace duckdb {

struct LanceInsertGlobalState : public GlobalSinkState {
  explicit LanceInsertGlobalState(ClientContext &context,
                                  vector<string> column_names_p,
                                  vector<LogicalType> column_types_p,
                                  bool return_chunk)
      : column_names(std::move(column_names_p)),
        column_types(std::move(column_types_p)) {
    if (return_chunk) {
      returning = make_uniq<ColumnDataCollection>(context, column_types);
    }
  }

  unique_ptr<ColumnDataCollection> returning;

  mutex lock;

  shared_ptr<LanceDatasetCacheEntry> dataset;
  string open_path;
  vector<string> option_keys;
  vector<string> option_values;

  vector<string> column_names;
  vector<LogicalType> column_types;

  idx_t insert_count = 0;

  void *writer = nullptr;
  ArrowSchemaWrapper schema_root;
  LanceWriteTicketPtr write_ticket;

  ~LanceInsertGlobalState() override {
    if (writer) {
      lance_close_writer(writer);
      writer = nullptr;
    }
  }
};

struct LanceInsertLocalState : public LocalSinkState {};

class PhysicalLanceInsert final : public PhysicalOperator,
                                  public LanceReturningOperator {
public:
  static constexpr const PhysicalOperatorType TYPE =
      PhysicalOperatorType::EXTENSION;

  PhysicalLanceInsert(PhysicalPlan &physical_plan, vector<LogicalType> types_p,
                      LanceTableEntry &table_p, vector<string> column_names_p,
                      vector<LogicalType> column_types_p, bool return_chunk_p,
                      idx_t estimated_cardinality)
      : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                         std::move(types_p), estimated_cardinality),
        LanceReturningOperator(return_chunk_p ? column_types_p.size() : 0),
        table(table_p), column_names(std::move(column_names_p)),
        column_types(std::move(column_types_p)), return_chunk(return_chunk_p) {}

  bool IsSink() const override { return true; }
  bool IsSource() const override { return true; }
  bool ParallelSink() const override { return false; }
  bool SinkOrderDependent() const override { return false; }

  unique_ptr<GlobalSinkState>
  GetGlobalSinkState(ClientContext &context) const override {
    if (!context.transaction.IsAutoCommit()) {
      LanceRejectWriteAfterPendingWrite(context, table, LanceWriteKind::APPEND);
    }
    return make_uniq<LanceInsertGlobalState>(context, column_names,
                                             column_types, return_chunk);
  }

  unique_ptr<LocalSinkState>
  GetLocalSinkState(ExecutionContext &) const override {
    return make_uniq<LanceInsertLocalState>();
  }

  SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                      OperatorSinkInput &input) const override {
    if (chunk.size() == 0) {
      return SinkResultType::NEED_MORE_INPUT;
    }

    auto &gstate = input.global_state.Cast<LanceInsertGlobalState>();
    lock_guard<mutex> guard(gstate.lock);

    if (return_chunk) {
      LanceForEachIngestBatch(context.client, chunk,
                              [&](DataChunk &batch, idx_t) {
                                AppendBatch(context, gstate, batch);
                              });
    } else {
      AppendBatch(context, gstate, chunk);
    }
    return SinkResultType::NEED_MORE_INPUT;
  }

  void AppendBatch(ExecutionContext &context, LanceInsertGlobalState &gstate,
                   DataChunk &chunk) const {
    if (return_chunk) {
      vector<idx_t> assigned_columns;
      for (idx_t i = 0; i < column_types.size(); i++) {
        assigned_columns.push_back(i);
      }
      LanceAppendReturningRows(context.client, *gstate.returning, table,
                               returning_needed, chunk, assigned_columns,
                               nullptr, {});
    }

    if (!gstate.writer) {
      // The chunk carries each column's evaluated type (BLOB or the
      // LANCE_BLOB_INPUT union); the writer's import schema must match.
      auto chunk_types = chunk.GetTypes();
      auto props = context.client.GetClientProperties();
      memset(&gstate.schema_root.arrow_schema, 0,
             sizeof(gstate.schema_root.arrow_schema));
      ArrowConverter::ToArrowSchema(&gstate.schema_root.arrow_schema,
                                    chunk_types, gstate.column_names, props);
      LanceNormalizeArrowListFieldNames(&gstate.schema_root.arrow_schema);

      if (table.IsNamespaceBacked() && table.NamespaceConfig().IsRest()) {
        // Stage and commit on the same namespace-opened dataset so the
        // commit retains its namespace authority and storage credentials.
        gstate.dataset = LanceGetOrOpenDatasetEntryForTable(
            context.client, table, gstate.open_path);
        if (!gstate.dataset) {
          throw IOException("Failed to open Lance dataset for INSERT: " +
                            table.name + LanceFormatErrorSuffix());
        }
      } else {
        string display_uri;
        ResolveLanceStorageOptionsForTable(context.client, table,
                                           gstate.open_path, gstate.option_keys,
                                           gstate.option_values, display_uri);
      }

      gstate.write_ticket = LanceAcquireWriteTicket(
          context.client,
          LanceBuildDatasetCacheKeyForTable(context.client, table), true,
          LanceFencePhysicalUriForTable(context.client, table));

      vector<const char *> key_ptrs;
      vector<const char *> value_ptrs;
      BuildStorageOptionPointerArrays(gstate.option_keys, gstate.option_values,
                                      key_ptrs, value_ptrs);
      auto blob_flags = LanceBlobFlagsForTypes(chunk_types);

      gstate.writer = lance_open_uncommitted_writer_with_storage_options(
          gstate.dataset ? gstate.dataset->Handle() : nullptr,
          gstate.open_path.c_str(), "append",
          key_ptrs.empty() ? nullptr : key_ptrs.data(),
          value_ptrs.empty() ? nullptr : value_ptrs.data(),
          gstate.option_keys.size(), LANCE_DEFAULT_MAX_ROWS_PER_FILE,
          LANCE_DEFAULT_MAX_ROWS_PER_GROUP, LANCE_DEFAULT_MAX_BYTES_PER_FILE,
          nullptr, LANCE_STABLE_ROW_IDS_UNSPECIFIED,
          LanceGetSessionHandle(context.client),
          &gstate.schema_root.arrow_schema,
          blob_flags.empty() ? nullptr : blob_flags.data(), blob_flags.size(),
          LanceBlobIngestBatchBudget(context.client));
      if (!gstate.writer) {
        throw IOException("Failed to open Lance writer: " + gstate.open_path +
                          LanceFormatErrorSuffix());
      }
    }

    unordered_map<idx_t, const shared_ptr<ArrowTypeExtensionData>>
        extension_type_cast;
    auto props = context.client.GetClientProperties();

    // Resolve and validate source access before exporting the Arrow array: a
    // policy or secret lookup failure must not leak an unreleased array.
    LanceBatchSourceOptions source_options;
    LanceCollectIngestSourceOptions(context.client, chunk, source_options);

    ArrowArray array;
    memset(&array, 0, sizeof(array));
    ArrowConverter::ToArrowArray(chunk, &array, props, extension_type_cast);

    auto rc = LanceWriteBlobBatch(gstate.writer, &array, source_options);
    if (array.release) {
      array.release(&array);
    }
    if (rc != 0) {
      throw IOException("Failed to write to Lance dataset" +
                        LanceFormatErrorSuffix());
    }
    gstate.insert_count += chunk.size();
  }

  SinkCombineResultType Combine(ExecutionContext &,
                                OperatorSinkCombineInput &) const override {
    return SinkCombineResultType::FINISHED;
  }

  SinkFinalizeType Finalize(Pipeline &, Event &, ClientContext &context,
                            OperatorSinkFinalizeInput &input) const override {
    auto &gstate = input.global_state.Cast<LanceInsertGlobalState>();
    void *txn = nullptr;

    {
      lock_guard<mutex> guard(gstate.lock);
      if (!gstate.writer) {
        return SinkFinalizeType::READY;
      }
      auto rc = lance_writer_finish_uncommitted(gstate.writer, &txn);
      lance_close_writer(gstate.writer);
      gstate.writer = nullptr;
      if (rc != 0 || !txn) {
        throw IOException("Failed to finalize Lance append transaction" +
                          LanceFormatErrorSuffix());
      }
    }

    // Keep cleanup fenced until the pending transaction takes the write ticket.
    LanceFenceTestWriterWindow(context, gstate.open_path);

    if (gstate.dataset) {
      RegisterLancePinnedTransaction(context, table, std::move(gstate.dataset),
                                     txn, LanceWriteKind::APPEND,
                                     std::move(gstate.write_ticket));
    } else {
      RegisterLancePendingAppend(context, table, std::move(gstate.open_path),
                                 std::move(gstate.option_keys),
                                 std::move(gstate.option_values), txn,
                                 std::move(gstate.write_ticket));
    }
    return SinkFinalizeType::READY;
  }

  class LanceInsertSourceState : public LanceReturningSourceState {
  public:
    explicit LanceInsertSourceState(optional_ptr<ColumnDataCollection> rows)
        : LanceReturningSourceState(rows) {}
    bool emitted = false;
  };

  unique_ptr<GlobalSourceState>
  GetGlobalSourceState(ClientContext &) const override {
    return make_uniq<LanceInsertSourceState>(
        sink_state->Cast<LanceInsertGlobalState>().returning.get());
  }

  SourceResultType GetDataInternal(ExecutionContext &, DataChunk &chunk,
                                   OperatorSourceInput &input) const override {
    auto &state = input.global_state.Cast<LanceInsertSourceState>();
    if (return_chunk) {
      return state.Scan(chunk);
    }
    if (state.emitted) {
      return SourceResultType::FINISHED;
    }
    state.emitted = true;

    auto &gstate = sink_state->Cast<LanceInsertGlobalState>();
    chunk.data[0].Append(
        Value::BIGINT(NumericCast<int64_t>(gstate.insert_count)));
    return SourceResultType::FINISHED;
  }

  string GetName() const override { return "LanceInsert"; }

private:
  LanceTableEntry &table;
  vector<string> column_names;
  vector<LogicalType> column_types;
  bool return_chunk;
};

PhysicalOperator &PlanLanceInsertAppend(ClientContext &context,
                                        PhysicalPlanGenerator &planner,
                                        LogicalInsert &op,
                                        optional_ptr<PhysicalOperator> plan) {
  if (op.on_conflict_info.action_type != OnConflictAction::THROW) {
    throw NotImplementedException("Lance INSERT does not support ON CONFLICT");
  }
  if (!plan) {
    throw InternalException("Lance INSERT requires a child plan");
  }

  if (!op.column_index_map.empty()) {
    plan = planner.ResolveDefaultsProjection(op, *plan);
  }

  auto *lance_table = dynamic_cast<LanceTableEntry *>(&op.table);
  if (!lance_table) {
    throw InternalException("PlanLanceInsertAppend called for non-Lance table");
  }
  // Plain INSERT does not bind a scan of the target, so the scan-bind
  // freshness check never runs for it; validate here so a stale entry (e.g.
  // a coerced-column list outdated by an external type evolution) fails
  // closed instead of gating the write on stale state. Throws and replaces
  // the entry on mismatch. This is defense-in-depth rather than the only
  // guard for prepared INSERT: LanceDuckCatalog::GetCatalogVersion opts the
  // catalog out of prepared-plan reuse, so every EXECUTE rebinds and reaches
  // this check with a freshly resolved entry instead of a cached plan.
  lance_table->VerifySchemaFreshness(context);
  if (lance_table->HasCoercedColumns()) {
    throw NotImplementedException(
        "INSERT into Lance table '" + lance_table->name +
        "' is not supported: column(s) [" +
        StringUtil::Join(lance_table->CoercedColumnNames(), ", ") +
        "] have Arrow types DuckDB cannot represent natively, so the "
        "catalog exposes a coerced type. Writing in the coerced type would "
        "silently change the on-disk storage.");
  }

  vector<string> column_names;
  vector<LogicalType> column_types;
  for (auto &col : op.table.GetColumns().Physical()) {
    column_names.push_back(lance_table->PhysicalColumnName(col.StorageOid()));
    column_types.push_back(col.Type());
  }

  auto &insert = planner.Make<PhysicalLanceInsert>(
      op.types, *lance_table, std::move(column_names), std::move(column_types),
      op.return_chunk, op.estimated_cardinality);
  insert.children.push_back(*plan);
  return insert;
}

} // namespace duckdb
