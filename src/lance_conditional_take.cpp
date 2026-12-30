#include "lance_conditional_take.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include "lance_arrow_compat.hpp"
#include "lance_common.hpp"
#include "lance_ffi.hpp"
#include "lance_filter_ir.hpp"
#include "lance_scan_bind_data.hpp"
#include "lance_scan_columns.hpp"

#include <algorithm>
#include <deque>

namespace duckdb {

// Average size on disk, compressed and with NULLs counted, from which a column
// is worth reading for fewer rows.
static constexpr uint64_t WIDE_COLUMN_BYTES = 256;
// The size of a take, by the average width of its columns.
static constexpr idx_t TAKE_TARGET_BYTES = 4ULL << 20;
static constexpr idx_t TAKE_MAX_ROWS = 1024;
// Takes a thread has running while it scans on. They hold wide values.
static constexpr idx_t MAX_RUNNING_TAKES = 16;
// Inlining projections repeats shared subexpressions.
static constexpr idx_t MAX_INLINED_NODES = 10000;

namespace {

struct TakenColumn {
  // Position in the child's output.
  idx_t output_index;
  string name;
  LogicalType type;
};

// Rows that need their wide values, and the take that reads them.
struct RowBatch {
  RowBatch(ClientContext &context, const vector<LogicalType> &types)
      : rows(context, types), take(nullptr, lance_close_stream) {
    rows.InitializeAppend(append);
  }

  ColumnDataCollection rows;
  ColumnDataAppendState append;
  std::unique_ptr<void, decltype(&lance_close_stream)> take;
};

class ConditionalTakeState : public OperatorState {
public:
  ConditionalTakeState(ExecutionContext &context, const Expression &condition,
                       const vector<LogicalType> &types)
      : executor(context.client, condition), pass(STANDARD_VECTOR_SIZE),
        rest(STANDARD_VECTOR_SIZE),
        filling(make_uniq<RowBatch>(context.client, types)),
        taken(make_uniq<ArrowArrayWrapper>(), context.client) {
    selected.Initialize(context.client, types);
  }

  ExpressionExecutor executor;
  SelectionVector pass;
  SelectionVector rest;
  // How much of the rows of the current input that pass is in a batch.
  idx_t pass_count = 0;
  idx_t pass_offset = 0;
  DataChunk selected;
  unique_ptr<RowBatch> filling;
  std::deque<unique_ptr<RowBatch>> running;
  // The batch whose rows are being returned, with its wide values. They are
  // converted one chunk at a time. The last chunk refers to the batch, so it
  // lives until the next one takes its place.
  unique_ptr<RowBatch> batch;
  bool emitting = false;
  ColumnDataScanState scan;
  ArrowScanLocalState taken;
  ArrowTableSchema taken_schema;
  DataChunk taken_chunk;
};

class PhysicalLanceConditionalTake final : public PhysicalOperator {
public:
  PhysicalLanceConditionalTake(PhysicalPlan &physical_plan,
                               vector<LogicalType> types,
                               shared_ptr<LanceDatasetCacheEntry> dataset_p,
                               unique_ptr<Expression> condition_p,
                               vector<TakenColumn> columns_p, idx_t rowid_p,
                               idx_t batch_rows_p, idx_t estimated_cardinality)
      : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                         std::move(types), estimated_cardinality),
        dataset(std::move(dataset_p)), condition(std::move(condition_p)),
        columns(std::move(columns_p)), rowid_index(rowid_p),
        batch_rows(batch_rows_p) {}

  shared_ptr<LanceDatasetCacheEntry> dataset;
  unique_ptr<Expression> condition;
  vector<TakenColumn> columns;
  idx_t rowid_index;
  idx_t batch_rows;

  string GetName() const override { return "LANCE_CONDITIONAL_TAKE"; }

  InsertionOrderPreservingMap<string> ParamsToString() const override {
    InsertionOrderPreservingMap<string> result;
    result["Lance Columns"] =
        StringUtil::Join(columns, columns.size(), ", ",
                         [](const TakenColumn &column) { return column.name; });
    result["Lance Condition"] = condition->ToString();
    SetEstimatedCardinality(result, estimated_cardinality);
    return result;
  }

  bool ParallelOperator() const override { return true; }
  bool RequiresFinalExecute() const override { return true; }
  OrderPreservationType OperatorOrder() const override {
    return OrderPreservationType::NO_ORDER;
  }

  unique_ptr<OperatorState>
  GetOperatorState(ExecutionContext &context) const override {
    return make_uniq<ConditionalTakeState>(context, *condition, types);
  }

  OperatorResultType Execute(ExecutionContext &context, DataChunk &input,
                             DataChunk &chunk, GlobalOperatorState &,
                             OperatorState &state_p) const override {
    auto &state = state_p.Cast<ConditionalTakeState>();
    if (state.emitting) {
      Emit(state, chunk);
      return OperatorResultType::HAVE_MORE_OUTPUT;
    }
    if (state.pass_offset == state.pass_count) {
      auto count = input.size();
      state.pass_offset = 0;
      state.pass_count = state.executor.SelectExpression(
          input, state.pass, state.rest, nullptr, count);
      if (state.pass_count == 0) {
        chunk.Reference(input);
        return OperatorResultType::NEED_MORE_INPUT;
      }
      if (state.pass_count < count) {
        chunk.Slice(input, state.rest, count - state.pass_count);
      }
    }
    while (state.pass_offset < state.pass_count) {
      if (state.running.size() >= MAX_RUNNING_TAKES) {
        // Come back to this input once the rows of the oldest take are out.
        Finish(context.client, state);
        return OperatorResultType::HAVE_MORE_OUTPUT;
      }
      auto count = MinValue(batch_rows - state.filling->rows.Count(),
                            state.pass_count - state.pass_offset);
      SelectionVector next(state.pass.data() + state.pass_offset, count);
      state.selected.Reset();
      state.selected.Slice(input, next, count);
      state.filling->rows.Append(state.filling->append, state.selected);
      state.pass_offset += count;
      if (state.filling->rows.Count() == batch_rows) {
        Start(context.client, state);
      }
    }
    return OperatorResultType::NEED_MORE_INPUT;
  }

  OperatorFinalizeResultType
  FinalExecute(ExecutionContext &context, DataChunk &chunk,
               GlobalOperatorState &, OperatorState &state_p) const override {
    auto &state = state_p.Cast<ConditionalTakeState>();
    if (!state.emitting) {
      if (state.filling->rows.Count() > 0) {
        Start(context.client, state);
      }
      if (state.running.empty()) {
        return OperatorFinalizeResultType::FINISHED;
      }
      Finish(context.client, state);
    }
    Emit(state, chunk);
    return state.emitting || !state.running.empty()
               ? OperatorFinalizeResultType::HAVE_MORE_OUTPUT
               : OperatorFinalizeResultType::FINISHED;
  }

private:
  // Starts the take of the batch being filled and begins a new one.
  void Start(ClientContext &context, ConditionalTakeState &state) const {
    auto &batch = *state.filling;
    vector<uint64_t> row_ids;
    row_ids.reserve(batch.rows.Count());
    for (auto &rows : batch.rows.Chunks({NumericCast<column_t>(rowid_index)})) {
      auto data = FlatVector::GetData<uint64_t>(rows.data[0]);
      row_ids.insert(row_ids.end(), data, data + rows.size());
    }
    vector<const char *> names;
    for (auto &column : columns) {
      names.push_back(column.name.c_str());
    }
    batch.take.reset(lance_start_dataset_take(dataset->Handle(), row_ids.data(),
                                              row_ids.size(), names.data(),
                                              names.size()));
    if (!batch.take) {
      throw IOException("Failed to take Lance columns" +
                        LanceFormatErrorSuffix());
    }
    state.running.push_back(std::move(state.filling));
    state.filling = make_uniq<RowBatch>(context, types);
  }

  // Waits for the oldest take and starts to return its rows.
  void Finish(ClientContext &context, ConditionalTakeState &state) const {
    state.batch = std::move(state.running.front());
    state.running.pop_front();
    auto &rows = state.batch->rows;
    auto stream = state.batch->take.get();
    vector<LogicalType> take_types;
    for (auto &column : columns) {
      take_types.push_back(column.type);
    }
    // A take returns its rows as one batch.
    void *batch = nullptr;
    if (LanceStreamNext(context, stream, &batch) != 0 || !batch) {
      throw IOException("Failed to read taken Lance columns" +
                        LanceFormatErrorSuffix());
    }
    LanceArrowBatch exported(batch, "Failed to export taken Lance columns");
    auto &schema = exported.schema.arrow_schema;
    LanceCoerceArrowSchemaForDuckDB(&schema);
    if (NumericCast<idx_t>(exported.array->arrow_array.length) !=
        rows.Count()) {
      throw IOException("Lance take returned an unexpected row count");
    }
    state.taken_schema = ArrowTableSchema();
    ArrowTableFunction::PopulateArrowTableSchema(context, state.taken_schema,
                                                 schema);
    if (state.taken_schema.GetTypes() != take_types) {
      throw IOException("Lance take returned unexpected column types");
    }
    if (state.taken_chunk.ColumnCount() == 0) {
      state.taken_chunk.Initialize(context, take_types);
    }
    state.taken.Reset();
    state.taken.chunk = exported.array;
    state.taken.chunk_offset = 0;
    rows.InitializeScan(state.scan);
    state.emitting = true;
  }

  void Emit(ConditionalTakeState &state, DataChunk &chunk) const {
    state.batch->rows.Scan(state.scan, chunk);
    auto count = chunk.size();
    state.taken_chunk.Reset();
    state.taken_chunk.SetChildCardinality(count);
    ArrowTableFunction::ArrowToDuckDB(
        state.taken, state.taken_schema.GetColumns(), state.taken_chunk);
    for (idx_t i = 0; i < columns.size(); i++) {
      chunk.data[columns[i].output_index].Reference(state.taken_chunk.data[i]);
    }
    state.taken.chunk_offset += count;
    state.emitting = state.taken.chunk_offset < state.batch->rows.Count();
  }
};

// Passes the scan's columns through under the scan's bindings.
class LogicalLanceConditionalTake final : public LogicalExtensionOperator {
public:
  LogicalLanceConditionalTake(unique_ptr<LogicalOperator> scan,
                              unique_ptr<Expression> condition,
                              shared_ptr<LanceDatasetCacheEntry> dataset_p,
                              vector<TakenColumn> columns_p, idx_t rowid_p,
                              idx_t batch_rows_p)
      : dataset(std::move(dataset_p)), columns(std::move(columns_p)),
        rowid_index(rowid_p), batch_rows(batch_rows_p) {
    expressions.push_back(std::move(condition));
    estimated_cardinality = scan->estimated_cardinality;
    has_estimated_cardinality = scan->has_estimated_cardinality;
    children.push_back(std::move(scan));
  }

  vector<ColumnBinding> GetColumnBindings() override {
    return children[0]->GetColumnBindings();
  }
  vector<TableIndex> GetTableIndex() const override {
    return children[0]->GetTableIndex();
  }
  string GetName() const override { return "LANCE_CONDITIONAL_TAKE"; }
  string GetExtensionName() const override { return "lance"; }
  bool SupportSerialization() const override { return false; }

  PhysicalOperator &CreatePlan(ClientContext &,
                               PhysicalPlanGenerator &planner) override {
    auto &child = planner.CreatePlan(*children[0]);
    auto &take = planner.Make<PhysicalLanceConditionalTake>(
        types, dataset, expressions[0]->Copy(), columns, rowid_index,
        batch_rows, estimated_cardinality);
    take.children.push_back(child);
    return take;
  }

protected:
  void ResolveTypes() override { types = children[0]->types; }

private:
  shared_ptr<LanceDatasetCacheEntry> dataset;
  vector<TakenColumn> columns;
  idx_t rowid_index;
  idx_t batch_rows;
};

// The wide columns under consideration, as positions in the scan's column ids.
using WideColumns = unordered_set<idx_t>;

// An aggregate over filters and projections over one Lance scan, with every
// expression rewritten to the scan's columns.
struct AggregatedScan {
  LogicalGet *get = nullptr;
  // The operator that owns the scan.
  unique_ptr<LogicalOperator> *scan_slot = nullptr;
  // Conjuncts of the filters between the aggregate and the scan.
  vector<unique_ptr<Expression>> filters;
  // The scan's own filters by scan column.
  map<idx_t, unique_ptr<Expression>> scan_filters;
  // Values the aggregate needs for every row that passes the filters.
  vector<unique_ptr<Expression>> values;
  // Values it needs only where a FILTER holds: (filter, arguments).
  vector<pair<unique_ptr<Expression>, vector<unique_ptr<Expression>>>> filtered;
  // Whether an expression can throw on a row that a filter later drops.
  bool filter_can_throw = false;
};

class ConditionalTakeRewriter {
public:
  static void Visit(ClientContext &context, LogicalOperator &op) {
    for (auto &child : op.children) {
      Visit(context, *child);
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
      Rewrite(context, op.Cast<LogicalAggregate>());
    }
  }

private:
  static bool References(const Expression &expr, const WideColumns &wide) {
    bool found = false;
    ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
        expr, [&](const BoundColumnRefExpression &ref) {
          found |= wide.count(ref.Binding().column_index) != 0;
        });
    return found;
  }

  static void RemoveReferenced(const Expression &expr, WideColumns &wide) {
    ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
        expr, [&](const BoundColumnRefExpression &ref) {
          wide.erase(ref.Binding().column_index);
        });
  }

  static bool Inline(unique_ptr<Expression> &expr,
                     const LogicalProjection &projection, idx_t &nodes) {
    if (++nodes > MAX_INLINED_NODES) {
      return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
      auto &ref = expr->Cast<BoundColumnRefExpression>();
      if (ref.Depth() != 0 ||
          ref.Binding().table_index != projection.table_index) {
        return false;
      }
      expr = projection.expressions[ref.Binding().column_index]->Copy();
      return true;
    }
    bool valid = true;
    ExpressionIterator::EnumerateChildren(
        *expr, [&](unique_ptr<Expression> &child) {
          valid = valid && Inline(child, projection, nodes);
        });
    return valid;
  }

  // The take emits rows in another order, which a volatile expression such as
  // nextval can observe even if it reads no wide column.
  static bool AnyVolatile(const vector<unique_ptr<Expression>> &exprs) {
    return std::any_of(
        exprs.begin(), exprs.end(),
        [](const unique_ptr<Expression> &expr) { return expr->IsVolatile(); });
  }

  static bool AnyCanThrow(const vector<unique_ptr<Expression>> &exprs) {
    return std::any_of(
        exprs.begin(), exprs.end(),
        [](const unique_ptr<Expression> &expr) { return expr->CanThrow(); });
  }

  static bool Collect(LogicalAggregate &aggregate, AggregatedScan &result) {
    if (aggregate.children.size() != 1 || AnyVolatile(aggregate.groups) ||
        AnyVolatile(aggregate.expressions)) {
      return false;
    }
    for (auto &group : aggregate.groups) {
      result.values.push_back(group->Copy());
    }
    for (auto &expr : aggregate.expressions) {
      if (expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
      }
      auto &function = expr->Cast<BoundAggregateExpression>();
      // The take emits rows in another order.
      if (function.GetOrderBys() ||
          function.Function().GetOrderDependent() !=
              AggregateOrderDependent::NOT_ORDER_DEPENDENT) {
        return false;
      }
      vector<unique_ptr<Expression>> arguments;
      for (auto &argument : function.GetChildren()) {
        arguments.push_back(argument->Copy());
      }
      if (function.GetFilter()) {
        result.filtered.emplace_back(function.GetFilter()->Copy(),
                                     std::move(arguments));
      } else {
        for (auto &argument : arguments) {
          result.values.push_back(std::move(argument));
        }
      }
    }

    idx_t nodes = 0;
    auto *slot = &aggregate.children[0];
    while ((*slot)->type != LogicalOperatorType::LOGICAL_GET) {
      auto &op = **slot;
      if (op.children.size() != 1 || AnyVolatile(op.expressions)) {
        return false;
      }
      // A projection above every filter sees only the rows that pass them all.
      if (op.type == LogicalOperatorType::LOGICAL_FILTER ||
          !result.filters.empty()) {
        result.filter_can_throw |= AnyCanThrow(op.expressions);
      }
      if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
        for (auto &expr : op.expressions) {
          result.filters.push_back(expr->Copy());
        }
      } else if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
        auto &projection = op.Cast<LogicalProjection>();
        bool valid = true;
        auto inline_all = [&](vector<unique_ptr<Expression>> &exprs) {
          for (auto &expr : exprs) {
            valid = valid && Inline(expr, projection, nodes);
          }
        };
        inline_all(result.filters);
        inline_all(result.values);
        for (auto &entry : result.filtered) {
          valid = valid && Inline(entry.first, projection, nodes);
          inline_all(entry.second);
        }
        if (!valid) {
          return false;
        }
      } else {
        return false;
      }
      slot = &op.children[0];
    }
    LogicalFilter::SplitPredicates(result.filters);
    result.scan_slot = slot;
    result.get = &(*slot)->Cast<LogicalGet>();
    return true;
  }

  // The rows on which wide values are needed.
  struct Need {
    bool always = false;
    // Disjuncts; empty when no row needs a wide value.
    vector<unique_ptr<Expression>> any_of;
  };

  // Which rows need wide values to decide whether `expr` is true. AND and OR
  // are monotone in "is true", so a row on which another operand of an AND is
  // not true needs none.
  static Need NeededBy(const Expression &expr, const WideColumns &wide) {
    Need result;
    if (!References(expr, wide)) {
      return result;
    }
    auto type = expr.GetExpressionType();
    if (type != ExpressionType::CONJUNCTION_AND &&
        type != ExpressionType::CONJUNCTION_OR) {
      result.always = true;
      return result;
    }
    for (auto &child : expr.Cast<BoundConjunctionExpression>().GetChildren()) {
      auto need = NeededBy(*child, wide);
      result.always |= need.always;
      for (auto &disjunct : need.any_of) {
        result.any_of.push_back(std::move(disjunct));
      }
    }
    if (type == ExpressionType::CONJUNCTION_AND) {
      Restrict(result, NarrowConjuncts(expr, wide));
    }
    return result;
  }

  // The conjuncts of `expr` that can be evaluated ahead of wide values.
  static vector<unique_ptr<Expression>>
  NarrowConjuncts(const Expression &expr, const WideColumns &wide) {
    vector<unique_ptr<Expression>> conjuncts;
    conjuncts.push_back(expr.Copy());
    LogicalFilter::SplitPredicates(conjuncts);
    vector<unique_ptr<Expression>> result;
    for (auto &conjunct : conjuncts) {
      if (!References(*conjunct, wide) && !conjunct->CanThrow()) {
        result.push_back(std::move(conjunct));
      }
    }
    return result;
  }

  // Restricts `need` to the rows on which all of `conjuncts` are true.
  static void Restrict(Need &need, vector<unique_ptr<Expression>> conjuncts) {
    if (conjuncts.empty() || (!need.always && need.any_of.empty())) {
      return;
    }
    if (!need.always) {
      conjuncts.push_back(BoundConjunctionExpression::Create(
          ExpressionType::CONJUNCTION_OR, std::move(need.any_of)));
    }
    need.always = false;
    need.any_of.clear();
    need.any_of.push_back(BoundConjunctionExpression::Create(
        ExpressionType::CONJUNCTION_AND, std::move(conjuncts)));
  }

  // Scan columns whose values a take can replace.
  static WideColumns TakeableColumns(const AggregatedScan &scan) {
    auto &get = *scan.get;
    auto &bind = get.bind_data->Cast<LanceScanBindData>();
    auto &column_ids = get.GetColumnIds();
    unordered_map<column_t, idx_t> slots;
    for (auto &column : column_ids) {
      slots[column.GetPrimaryIndex()]++;
    }
    WideColumns result;
    for (idx_t i = 0; i < column_ids.size(); i++) {
      auto &column = column_ids[i];
      auto id = column.GetPrimaryIndex();
      if (id < bind.types.size() && slots[id] == 1 && !column.HasChildren() &&
          bind.types[id].InternalType() != PhysicalType::BOOL &&
          !bind.types[id].IsNumeric() && !bind.types[id].IsTemporal() &&
          !bind.blob_columns[id] && !bind.forced_null_columns.count(id) &&
          bind.names[id].find_first_of(".`") == string::npos &&
          get.GetColumnType(column) == bind.types[id]) {
        result.insert(i);
      }
    }
    for (auto &filter : get.table_filters.GetMultiColumnFilters()) {
      for (auto column : ExpressionFilter::GetExpressionFilter(
                             *filter, "Lance conditional take")
                             .column_indexes) {
        result.erase(column);
      }
    }
    for (auto &entry : get.table_filters) {
      if (ExpressionFilter::IsOptionalFilter(entry.Filter())) {
        result.erase(entry.GetIndex());
      }
    }
    // A wide value that an expression can throw on stays in the scan.
    auto check = [&](const unique_ptr<Expression> &expr) {
      if (expr->CanThrow()) {
        RemoveReferenced(*expr, result);
      }
    };
    auto check_all = [&](const vector<unique_ptr<Expression>> &exprs) {
      std::for_each(exprs.begin(), exprs.end(), check);
    };
    check_all(scan.filters);
    check_all(scan.values);
    for (auto &entry : scan.scan_filters) {
      check(entry.second);
    }
    for (auto &entry : scan.filtered) {
      check(entry.first);
      check_all(entry.second);
    }
    return result;
  }

  // Whether a filter below the aggregate reads a wide column.
  static bool FiltersOn(const AggregatedScan &scan, const WideColumns &wide) {
    return std::any_of(scan.filters.begin(), scan.filters.end(),
                       [&](const unique_ptr<Expression> &filter) {
                         return References(*filter, wide);
                       }) ||
           std::any_of(wide.begin(), wide.end(), [&](idx_t column) {
             return scan.scan_filters.count(column) != 0;
           });
  }

  // The condition a row must meet for its wide values to matter. Removes the
  // columns every row needs from `wide`, and returns null once none is left.
  static unique_ptr<Expression> Condition(const AggregatedScan &scan,
                                          WideColumns &wide) {
    while (!wide.empty()) {
      vector<unique_ptr<Expression>> narrow;
      for (auto &filter : scan.filters) {
        for (auto &conjunct : NarrowConjuncts(*filter, wide)) {
          narrow.push_back(std::move(conjunct));
        }
      }
      if (FiltersOn(scan, wide)) {
        return FilterCondition(scan, wide, std::move(narrow));
      }
      Need need;
      auto before = wide.size();
      for (auto &value : scan.values) {
        RemoveReferenced(*value, wide);
      }
      for (auto &entry : scan.filtered) {
        auto filter_need = NeededBy(*entry.first, wide);
        if (std::any_of(entry.second.begin(), entry.second.end(),
                        [&](const unique_ptr<Expression> &argument) {
                          return References(*argument, wide);
                        })) {
          filter_need.always = true;
          filter_need.any_of.clear();
          Restrict(filter_need, NarrowConjuncts(*entry.first, wide));
        }
        if (filter_need.always) {
          RemoveReferenced(*entry.first, wide);
          for (auto &argument : entry.second) {
            RemoveReferenced(*argument, wide);
          }
        }
        for (auto &disjunct : filter_need.any_of) {
          need.any_of.push_back(std::move(disjunct));
        }
      }
      if (wide.size() != before) {
        // Expressions on the removed columns became narrow.
        continue;
      }
      if (need.any_of.empty()) {
        return make_uniq<BoundConstantExpression>(Value::BOOLEAN(false));
      }
      Restrict(need, std::move(narrow));
      return BoundConjunctionExpression::Create(ExpressionType::CONJUNCTION_OR,
                                                std::move(need.any_of));
    }
    return nullptr;
  }

  // A filter on a wide column needs its values on the rows that pass the
  // filters on narrow columns.
  static unique_ptr<Expression>
  FilterCondition(const AggregatedScan &scan, WideColumns &wide,
                  vector<unique_ptr<Expression>> narrow) {
    auto leave = [&]() {
      wide.clear();
      return nullptr;
    };
    // Rows without a take pass or fail the filters on wide columns by their
    // placeholder NULL. The narrow filters drop them, but an expression that
    // can throw could see them first.
    if (scan.filter_can_throw) {
      return leave();
    }
    bool narrow_scan_filter = scan.get->table_filters.HasMultiColumnFilters();
    WideColumns filtered;
    for (auto &entry : scan.scan_filters) {
      if (wide.count(entry.first)) {
        filtered.insert(entry.first);
      } else {
        narrow_scan_filter = true;
      }
    }
    if (narrow.empty() && !narrow_scan_filter) {
      return leave();
    }
    for (auto &filter : scan.filters) {
      ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
          *filter, [&](const BoundColumnRefExpression &ref) {
            if (wide.count(ref.Binding().column_index)) {
              filtered.insert(ref.Binding().column_index);
            }
          });
    }
    // Lance reads the other wide columns only for the rows that pass every
    // filter. It could not do that without the filters on wide columns.
    if (filtered.size() != wide.size()) {
      return leave();
    }
    if (narrow.empty()) {
      return make_uniq<BoundConstantExpression>(Value::BOOLEAN(true));
    }
    return BoundConjunctionExpression::Create(ExpressionType::CONJUNCTION_AND,
                                              std::move(narrow));
  }

  static void Rewrite(ClientContext &context, LogicalAggregate &aggregate) {
    AggregatedScan scan;
    if (!Collect(aggregate, scan)) {
      return;
    }
    auto &get = *scan.get;
    if (!IsLanceScanTableFunction(get.function) || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options ||
        !get.children.empty()) {
      return;
    }
    auto &bind = get.bind_data->Cast<LanceScanBindData>();
    if (bind.UsesNamespaceQuery() || !bind.dataset_entry ||
        !bind.take_row_ids.empty() || bind.limit_offset_pushed_down) {
      return;
    }
    for (auto &entry : get.table_filters) {
      auto column = entry.GetIndex();
      BoundColumnRefExpression ref(
          get.GetColumnType(get.GetColumnIds()[column]),
          ColumnBinding(get.table_index, column));
      auto filter = entry.Filter().ToExpression(ref);
      scan.filter_can_throw |= filter->CanThrow();
      scan.scan_filters[column] = std::move(filter);
    }
    for (auto &filter : get.table_filters.GetMultiColumnFilters()) {
      scan.filter_can_throw |= ExpressionFilter::GetExpressionFilter(
                                   *filter, "Lance conditional take")
                                   .expr->CanThrow();
    }
    LogicalFilter::SplitPredicates(scan.filters);

    auto wide = TakeableColumns(scan);
    // Reading the column sizes may need I/O. Skip it when no column could be
    // taken even if it were the only wide one.
    WideColumns possible;
    for (auto column : wide) {
      WideColumns single{column};
      if (Condition(scan, single)) {
        possible.insert(column);
      }
    }
    if (possible.empty()) {
      return;
    }
    vector<string> names;
    for (auto column : wide) {
      names.push_back(bind.names[get.GetColumnIds()[column].GetPrimaryIndex()]);
    }
    unordered_map<string, uint64_t> sizes;
    {
      LanceInterruptScope interrupt_scope(context);
      LanceAverageFieldBytes(bind.dataset, names, sizes);
    }
    if (sizes.empty()) {
      LanceThrowIfInterrupted(context, "Failed to read Lance field sizes");
      return;
    }
    idx_t row_bytes = 0;
    for (auto it = wide.begin(); it != wide.end();) {
      auto entry =
          sizes.find(bind.names[get.GetColumnIds()[*it].GetPrimaryIndex()]);
      if (entry == sizes.end() || entry->second <= WIDE_COLUMN_BYTES) {
        it = wide.erase(it);
      } else {
        row_bytes += entry->second;
        ++it;
      }
    }
    auto condition = Condition(scan, wide);
    if (!condition) {
      return;
    }
    auto batch_rows = MaxValue<idx_t>(
        1, MinValue<idx_t>(TAKE_MAX_ROWS, TAKE_TARGET_BYTES / row_bytes));
    Apply(scan, wide, std::move(condition), batch_rows);
  }

  static void Apply(AggregatedScan &scan, const WideColumns &wide,
                    unique_ptr<Expression> condition, idx_t batch_rows) {
    auto &get = *scan.get;
    auto &bind = get.bind_data->Cast<LanceScanBindData>();

    if (FiltersOn(scan, wide)) {
      // Lance would read a wide column of its filter for every row.
      bind.lance_pushed_filter_ir_parts.clear();
      bind.duckdb_pushed_filter_sql_parts.clear();
      for (auto &filter : scan.filters) {
        string ir;
        if (!References(*filter, wide) && !filter->HasParameter() &&
            TryBuildLanceExprFilterIR(get, bind.names, bind.types,
                                      bind.json_columns,
                                      {LanceFilterLayout::Scan}, *filter, ir)) {
          bind.lance_pushed_filter_ir_parts.push_back(std::move(ir));
        }
      }
    }

    auto output = [&](ProjectionIndex column) {
      auto &projection = get.projection_ids;
      if (projection.empty()) {
        return idx_t(column);
      }
      auto entry = std::find(projection.begin(), projection.end(), column);
      if (entry == projection.end()) {
        projection.push_back(column);
        return projection.size() - 1;
      }
      return NumericCast<idx_t>(entry - projection.begin());
    };
    vector<TakenColumn> columns;
    vector<unique_ptr<Expression>> wide_filters;
    for (idx_t i = 0; i < get.GetColumnIds().size(); i++) {
      if (!wide.count(i)) {
        continue;
      }
      ProjectionIndex column(i);
      auto id = get.GetColumnIds()[i].GetPrimaryIndex();
      bind.forced_null_columns.insert(id);
      columns.push_back({output(column), bind.names[id], bind.types[id]});
      auto filter = scan.scan_filters.find(i);
      if (filter != scan.scan_filters.end()) {
        wide_filters.push_back(std::move(filter->second));
        get.table_filters.RemoveFilterByColumnIndex(column);
      }
    }
    auto rowid = get.TryGetProjectionIndex(LANCE_COLUMN_IDENTIFIER_ROW_ID);
    if (!rowid.IsValid()) {
      rowid = get.AddColumnId(LANCE_COLUMN_IDENTIFIER_ROW_ID);
    }
    auto rowid_output = output(rowid);

    unique_ptr<LogicalOperator> plan = make_uniq<LogicalLanceConditionalTake>(
        std::move(*scan.scan_slot), std::move(condition), bind.dataset_entry,
        std::move(columns), rowid_output, batch_rows);
    if (!wide_filters.empty()) {
      auto filter = make_uniq<LogicalFilter>();
      filter->expressions = std::move(wide_filters);
      filter->children.push_back(std::move(plan));
      plan = std::move(filter);
    }
    *scan.scan_slot = std::move(plan);
  }
};

} // namespace

void LanceConditionalTakeOptimizer(OptimizerExtensionInput &input,
                                   unique_ptr<LogicalOperator> &plan) {
  if (!LanceDeferredMaterializationEnabled(input.context)) {
    return;
  }
  plan->ResolveOperatorTypes();
  ConditionalTakeRewriter::Visit(input.context, *plan);
  plan->ResolveOperatorTypes();
}

} // namespace duckdb
