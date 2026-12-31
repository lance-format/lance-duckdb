#include "lance_conditional_take.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include "lance_common.hpp"
#include "lance_ffi.hpp"
#include "lance_filter_ir.hpp"
#include "lance_scan_bind_data.hpp"
#include "lance_scan_columns.hpp"

#include <algorithm>

namespace duckdb {

// Average size on disk, compressed and with NULLs counted, from which a column
// is worth reading for fewer rows.
static constexpr uint64_t WIDE_COLUMN_BYTES = 256;
// Inlining projections repeats shared subexpressions.
static constexpr idx_t MAX_INLINED_NODES = 10000;

namespace {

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

  // The scan emits rows in another order, which a volatile expression such as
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
      // The scan emits rows in another order.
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
  static Need NeededBy(const AggregatedScan &scan, const Expression &expr,
                       const WideColumns &wide) {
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
      auto need = NeededBy(scan, *child, wide);
      result.always |= need.always;
      for (auto &disjunct : need.any_of) {
        result.any_of.push_back(std::move(disjunct));
      }
    }
    if (type == ExpressionType::CONJUNCTION_AND) {
      Restrict(result, NarrowConjuncts(scan, expr, wide));
    }
    return result;
  }

  // Whether Lance surely evaluates `expr` as DuckDB does. The filter IR also
  // takes functions such as regexp_matches, whose engines differ in details. A
  // row on which they disagree would lose its wide values.
  static bool HasSameSemantics(const LogicalGet &get, const Expression &expr) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CONSTANT:
      return !expr.Cast<BoundConstantExpression>().GetValue().IsNull() &&
             HasSameSemantics(expr.GetReturnType());
    case ExpressionClass::BOUND_COLUMN_REF: {
      auto &ref = expr.Cast<BoundColumnRefExpression>();
      auto &column_ids = get.GetColumnIds();
      // A column with children stands for a part of a struct.
      return ref.Depth() == 0 && ref.Binding().table_index == get.table_index &&
             ref.Binding().column_index < column_ids.size() &&
             !column_ids[ref.Binding().column_index].HasChildren() &&
             HasSameSemantics(expr.GetReturnType());
    }
    default:
      break;
    }
    switch (expr.GetExpressionType()) {
    case ExpressionType::CONJUNCTION_AND:
    case ExpressionType::CONJUNCTION_OR:
    case ExpressionType::OPERATOR_NOT:
    case ExpressionType::OPERATOR_IS_NULL:
    case ExpressionType::OPERATOR_IS_NOT_NULL:
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_LESSTHAN:
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
    case ExpressionType::COMPARE_GREATERTHAN:
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
    case ExpressionType::COMPARE_BETWEEN:
    case ExpressionType::COMPARE_IN:
    case ExpressionType::COMPARE_NOT_IN:
      break;
    default:
      return false;
    }
    bool same = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
      same = same && HasSameSemantics(get, child);
    });
    return same;
  }

  static bool HasSameSemantics(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
      return true;
    default:
      return false;
    }
  }

  static bool Encode(const LogicalGet &get, const Expression &expr,
                     string &ir) {
    auto &bind = get.bind_data->Cast<LanceScanBindData>();
    return !expr.HasParameter() && HasSameSemantics(get, expr) &&
           TryBuildLanceExprFilterIR(get, bind.names, bind.types,
                                     bind.json_columns,
                                     {LanceFilterLayout::Scan}, expr, ir);
  }

  static bool IsTrue(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
      return false;
    }
    auto &value = expr.Cast<BoundConstantExpression>().GetValue();
    return !value.IsNull() && value.type().id() == LogicalTypeId::BOOLEAN &&
           BooleanValue::Get(value);
  }

  // The conjuncts of `expr` that Lance can evaluate ahead of wide values.
  // Leaving a conjunct out only adds rows that get wide values.
  static vector<unique_ptr<Expression>>
  NarrowConjuncts(const AggregatedScan &scan, const Expression &expr,
                  const WideColumns &wide) {
    vector<unique_ptr<Expression>> conjuncts;
    conjuncts.push_back(expr.Copy());
    LogicalFilter::SplitPredicates(conjuncts);
    vector<unique_ptr<Expression>> result;
    for (auto &conjunct : conjuncts) {
      string ir;
      if (!IsTrue(*conjunct) && !References(*conjunct, wide) &&
          !conjunct->CanThrow() && Encode(*scan.get, *conjunct, ir)) {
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

  // Scan columns that the scan may read for fewer rows.
  static WideColumns SkippableColumns(const AggregatedScan &scan) {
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
        for (auto &conjunct : NarrowConjuncts(scan, *filter, wide)) {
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
        auto filter_need = NeededBy(scan, *entry.first, wide);
        if (std::any_of(entry.second.begin(), entry.second.end(),
                        [&](const unique_ptr<Expression> &argument) {
                          return References(*argument, wide);
                        })) {
          filter_need.always = true;
          filter_need.any_of.clear();
          Restrict(filter_need, NarrowConjuncts(scan, *entry.first, wide));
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
    // Lance no longer applies the filters on wide columns, so an expression
    // that can throw could see rows that they used to drop.
    if (scan.filter_can_throw) {
      return leave();
    }
    bool narrow_scan_filter = false;
    WideColumns filtered;
    for (auto &entry : scan.scan_filters) {
      if (wide.count(entry.first)) {
        filtered.insert(entry.first);
      } else {
        string ir;
        narrow_scan_filter |= Encode(*scan.get, *entry.second, ir);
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

    auto wide = SkippableColumns(scan);
    // Reading the column sizes may need I/O. Skip it when no column could be
    // skipped even if it were the only wide one.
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
    for (auto it = wide.begin(); it != wide.end();) {
      auto entry =
          sizes.find(bind.names[get.GetColumnIds()[*it].GetPrimaryIndex()]);
      if (entry == sizes.end() || entry->second <= WIDE_COLUMN_BYTES) {
        it = wide.erase(it);
      } else {
        ++it;
      }
    }
    auto condition = Condition(scan, wide);
    if (!condition) {
      return;
    }
    Apply(scan, wide, *condition);
  }

  static void Apply(AggregatedScan &scan, const WideColumns &wide,
                    const Expression &condition) {
    auto &get = *scan.get;
    auto &bind = get.bind_data->Cast<LanceScanBindData>();
    vector<column_t> ids;
    vector<string> names;
    for (auto column : wide) {
      ids.push_back(get.GetColumnIds()[column].GetPrimaryIndex());
      names.push_back(bind.names[ids.back()]);
    }
    std::sort(names.begin(), names.end());

    if (!FiltersOn(scan, wide)) {
      if (condition.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        // No row needs the values.
        bind.forced_null_columns.insert(ids.begin(), ids.end());
        return;
      }
      string part;
      string message;
      if (Encode(get, condition, part) &&
          TryEncodeLanceFilterIRMessage({part}, message)) {
        bind.conditional_columns = std::move(names);
        bind.lance_condition_ir = std::move(message);
      }
      return;
    }

    // Lance reads the columns of its filter for every row, and other wide ones
    // only for the rows that pass. Leave the filters on wide columns to DuckDB.
    bind.conditional_columns = std::move(names);
    bind.lance_pushed_filter_ir_parts.clear();
    bind.duckdb_pushed_filter_sql_parts.clear();
    for (auto &filter : scan.filters) {
      string ir;
      if (!References(*filter, wide) && Encode(get, *filter, ir)) {
        bind.lance_pushed_filter_ir_parts.push_back(std::move(ir));
      }
    }
    vector<unique_ptr<Expression>> wide_filters;
    for (auto column : wide) {
      auto filter = scan.scan_filters.find(column);
      if (filter == scan.scan_filters.end()) {
        continue;
      }
      wide_filters.push_back(std::move(filter->second));
      get.table_filters.RemoveFilterByColumnIndex(ProjectionIndex(column));
      auto &projection = get.projection_ids;
      if (!projection.empty() &&
          std::find(projection.begin(), projection.end(),
                    ProjectionIndex(column)) == projection.end()) {
        projection.push_back(ProjectionIndex(column));
      }
    }
    if (!wide_filters.empty()) {
      auto filter = make_uniq<LogicalFilter>();
      filter->expressions = std::move(wide_filters);
      filter->children.push_back(std::move(*scan.scan_slot));
      *scan.scan_slot = std::move(filter);
    }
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
