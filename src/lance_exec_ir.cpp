#include "lance_exec_ir.hpp"

#include "lance_filter_ir.hpp"
#include "lance_scan_bind_data.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/deserializer.hpp"
#include "duckdb/common/serializer/serializer.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/vector_operations/binary_executor.hpp"
#include "duckdb/function/builtin_function_lookup.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <unordered_set>

namespace duckdb {

static bool ExecIrFailfast() {
  return std::getenv("LANCE_EXEC_PUSHDOWN_FAILFAST") != nullptr;
}

static bool IsJsonExecColumn(const LanceScanBindData &scan_bind,
                             const string &name) {
  for (const auto &json_column : scan_bind.json_columns) {
    if (StringUtil::CIEquals(json_column, name)) {
      return true;
    }
  }
  return false;
}

static void WriteU8(string &out, uint8_t v) {
  out.push_back(static_cast<char>(v));
}

static void WriteU32(string &out, uint32_t v) {
  for (idx_t byte_idx = 0; byte_idx < 4; byte_idx++) {
    out.push_back(static_cast<char>((v >> (byte_idx * 8)) & 0xFF));
  }
}

static void WriteI64(string &out, int64_t v) {
  auto u = static_cast<uint64_t>(v);
  for (idx_t byte_idx = 0; byte_idx < 8; byte_idx++) {
    out.push_back(static_cast<char>((u >> (byte_idx * 8)) & 0xFF));
  }
}

static void WriteF64(string &out, double v) {
  static_assert(sizeof(double) == sizeof(uint64_t),
                "double must be 64-bit IEEE754");
  uint64_t bits;
  memcpy(&bits, &v, sizeof(bits));
  for (idx_t byte_idx = 0; byte_idx < 8; byte_idx++) {
    out.push_back(static_cast<char>((bits >> (byte_idx * 8)) & 0xFF));
  }
}

static void WriteBytes(string &out, const_data_ptr_t ptr, idx_t len) {
  out.append(reinterpret_cast<const char *>(ptr), NumericCast<size_t>(len));
}

static void WriteHugeint(string &out, hugeint_t v) {
  uint64_t lower = v.lower;
  int64_t upper = v.upper;
  for (idx_t byte_idx = 0; byte_idx < 8; byte_idx++) {
    out.push_back(static_cast<char>((lower >> (byte_idx * 8)) & 0xFF));
  }
  auto upper_u = static_cast<uint64_t>(upper);
  for (idx_t byte_idx = 0; byte_idx < 8; byte_idx++) {
    out.push_back(static_cast<char>((upper_u >> (byte_idx * 8)) & 0xFF));
  }
}

static void WriteString(string &out, const string &s) {
  auto string_size = NumericCast<idx_t>(s.size());
  if (string_size > NumericCast<idx_t>(NumericLimits<uint32_t>::Maximum())) {
    throw InvalidInputException("ExecIR string too large");
  }
  WriteU32(out, NumericCast<uint32_t>(string_size));
  WriteBytes(out, reinterpret_cast<const_data_ptr_t>(s.data()), string_size);
}

enum class ExecIrAggFunc : uint8_t {
  SUM = 1,
  COUNT = 2,
  COUNT_STAR = 3,
  MIN = 4,
  MAX = 5,
  // Never encoded: an AVG is sent as a SUM and a COUNT.
  AVG = 6,
};

enum class ExecIrExprTag : uint8_t {
  COLUMN_REF = 1,
  LITERAL = 2,
  BINARY = 3,
  CAST = 4,
};

enum class ExecIrLiteralTag : uint8_t {
  NULL_ = 0,
  INT64 = 1,
  DOUBLE = 2,
  BOOL = 3,
  STRING = 4,
  DECIMAL128 = 5,
};

enum class ExecIrBinaryOp : uint8_t {
  ADD = 1,
  SUB = 2,
  MUL = 3,
  DIV = 4,
};

enum class ExecIrOutputTypeTag : uint8_t {
  BOOL = 1,
  INT64 = 2,
  DOUBLE = 3,
  DATE = 4,
  TIMESTAMP_US = 5,
  VARCHAR = 6,
  DECIMAL = 7,
};

static bool TryEncodeOutputTypeHint(const LogicalType &type, string &out) {
  out.clear();
  switch (type.id()) {
  case LogicalTypeId::BOOLEAN:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::BOOL));
    return true;
  case LogicalTypeId::BIGINT:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::INT64));
    return true;
  case LogicalTypeId::DOUBLE:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::DOUBLE));
    return true;
  case LogicalTypeId::DATE:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::DATE));
    return true;
  case LogicalTypeId::TIMESTAMP:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::TIMESTAMP_US));
    return true;
  case LogicalTypeId::VARCHAR:
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::VARCHAR));
    return true;
  case LogicalTypeId::DECIMAL: {
    auto width = DecimalType::GetWidth(type);
    auto scale = DecimalType::GetScale(type);
    if (width < 0 || width > NumericLimits<uint8_t>::Maximum() || scale < 0 ||
        scale > NumericLimits<uint8_t>::Maximum()) {
      return false;
    }
    WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::DECIMAL));
    WriteU8(out, NumericCast<uint8_t>(width));
    WriteU8(out, NumericCast<uint8_t>(scale));
    return true;
  }
  default:
    return false;
  }
}

static bool TryMapAggFunc(const BoundAggregateExpression &agg,
                          ExecIrAggFunc &out) {
  auto name = StringUtil::Lower(agg.Function().GetName().GetIdentifierName());
  if (name == "sum") {
    out = ExecIrAggFunc::SUM;
    return true;
  }
  if (name == "count_star") {
    out = ExecIrAggFunc::COUNT_STAR;
    return true;
  }
  if (name == "count") {
    if (agg.GetChildren().empty()) {
      out = ExecIrAggFunc::COUNT_STAR;
      return true;
    }
    if (agg.GetChildren().size() == 1) {
      out = ExecIrAggFunc::COUNT;
      return true;
    }
    return false;
  }
  if (name == "min") {
    out = ExecIrAggFunc::MIN;
    return true;
  }
  if (name == "max") {
    out = ExecIrAggFunc::MAX;
    return true;
  }
  if (name == "avg" || name == "average") {
    out = ExecIrAggFunc::AVG;
    return true;
  }
  return false;
}

static bool IsExecIntegerSumInput(const LogicalType &type) {
  return type.id() == LogicalTypeId::SMALLINT ||
         type.id() == LogicalTypeId::INTEGER ||
         type.id() == LogicalTypeId::BIGINT;
}

// A DECIMAL whose sums can leave DECIMAL(38): DataFusion's SUM wraps there,
// where DuckDB raises an error. Sums of values with at most 18 digits cannot.
static bool IsExecWideDecimal(const LogicalType &type) {
  return type.id() == LogicalTypeId::DECIMAL &&
         DecimalType::GetWidth(type) > Decimal::MAX_WIDTH_INT64;
}

static void WriteExecDecimalTypeHint(string &out, uint8_t width,
                                     uint8_t scale) {
  WriteU8(out, static_cast<uint8_t>(ExecIrOutputTypeTag::DECIMAL));
  WriteU8(out, width);
  WriteU8(out, scale);
}

static string ExecAvgSumName(idx_t agg_idx) {
  return "__lance_avg_sum_" + to_string(agg_idx);
}

static string ExecAvgCountName(idx_t agg_idx) {
  return "__lance_avg_count_" + to_string(agg_idx);
}

static bool TryMapBinaryOp(ClientContext &context,
                           const BoundFunctionExpression &fn,
                           ExecIrBinaryOp &out) {
  if (fn.GetChildren().size() != 2) {
    return false;
  }
  auto name = StringUtil::Lower(fn.Function().GetName().GetIdentifierName());
  if (name == "+" || name == "add") {
    out = ExecIrBinaryOp::ADD;
    return true;
  }
  if (name == "-" || name == "subtract") {
    out = ExecIrBinaryOp::SUB;
    return true;
  }
  if (name == "*" || name == "multiply") {
    out = ExecIrBinaryOp::MUL;
    return true;
  }
  if (name == "/") {
    // Exec IR uses IEEE division. DuckDB can bind / to return NULL or throw
    // on zero, and divide() is an alias for //.
    if (!fn.GetReturnType().IsFloating() ||
        !Settings::Get<IeeeFloatingPointOpsSetting>(context) ||
        fn.Function().GetErrorMode() != FunctionErrors::CANNOT_ERROR) {
      return false;
    }
    out = ExecIrBinaryOp::DIV;
    return true;
  }
  return false;
}

static bool TryEncodeExecExpr(
    ClientContext &context, const LogicalGet &scan_get,
    const LanceScanBindData &scan_bind,
    const vector<const vector<unique_ptr<Expression>> *> &projection_stack,
    idx_t projection_stack_offset, const Expression &expr, string &out,
    unordered_set<idx_t> &out_col_idxs);

// The literal operand of a binary operator over `decimal_type`. DuckDB's
// decimal arithmetic keeps each operand's own scale (`d * 1.125` multiplies
// by 1.125 whatever the scale of d), and DataFusion's decimal arithmetic does
// too, so a DECIMAL literal is sent as it is. Casting it to the other
// operand's type would round it (1.125 to 1.13 for a DECIMAL(15, 2) d).
static Value ExecDecimalOperand(const Value &value,
                                const LogicalType &decimal_type) {
  if (value.type().id() == LogicalTypeId::DECIMAL) {
    return value;
  }
  return value.DefaultCastAs(decimal_type);
}

// DataFusion's integer arithmetic wraps on overflow, while DuckDB's raises an
// error, so `avg(a * b)` would return a wrong value instead of failing.
// Integer arithmetic stays in DuckDB.
static bool IsWrappingExecArithmetic(const LogicalType &result_type) {
  return result_type.IsIntegral();
}

static bool TryEncodeLiteral(const Value &v, string &out) {
  WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::LITERAL));
  if (v.IsNull()) {
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::NULL_));
    return true;
  }
  switch (v.type().id()) {
  case LogicalTypeId::BIGINT:
  case LogicalTypeId::INTEGER:
  case LogicalTypeId::SMALLINT:
  case LogicalTypeId::TINYINT:
  case LogicalTypeId::UBIGINT:
  case LogicalTypeId::UINTEGER:
  case LogicalTypeId::USMALLINT:
  case LogicalTypeId::UTINYINT: {
    auto i64 = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::INT64));
    WriteI64(out, i64);
    return true;
  }
  case LogicalTypeId::DOUBLE:
  case LogicalTypeId::FLOAT: {
    auto f64 = v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::DOUBLE));
    WriteF64(out, f64);
    return true;
  }
  case LogicalTypeId::BOOLEAN: {
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::BOOL));
    WriteU8(out, v.GetValue<bool>() ? 1 : 0);
    return true;
  }
  case LogicalTypeId::VARCHAR: {
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::STRING));
    WriteString(out, v.GetValue<string>());
    return true;
  }
  case LogicalTypeId::DECIMAL: {
    auto width = DecimalType::GetWidth(v.type());
    auto scale = DecimalType::GetScale(v.type());
    if (width < 0 || width > NumericLimits<uint8_t>::Maximum() || scale < 0 ||
        scale > NumericLimits<uint8_t>::Maximum()) {
      return false;
    }
    WriteU8(out, static_cast<uint8_t>(ExecIrLiteralTag::DECIMAL128));
    WriteU8(out, NumericCast<uint8_t>(width));
    WriteU8(out, NumericCast<uint8_t>(scale));
    hugeint_t dec;
    switch (v.type().InternalType()) {
    case PhysicalType::INT16:
      dec = Hugeint::Convert(v.GetValueUnsafe<int16_t>());
      break;
    case PhysicalType::INT32:
      dec = Hugeint::Convert(v.GetValueUnsafe<int32_t>());
      break;
    case PhysicalType::INT64:
      dec = Hugeint::Convert(v.GetValueUnsafe<int64_t>());
      break;
    case PhysicalType::INT128:
      dec = v.GetValueUnsafe<hugeint_t>();
      break;
    default:
      return false;
    }
    WriteHugeint(out, dec);
    return true;
  }
  default:
    return false;
  }
}

static bool IsExecIrSafeCast(const LogicalType &from, const LogicalType &to) {
  if (from == to) {
    return true;
  }

  // Safe widening decimal cast: allow only if target width is at least the
  // source width. Narrowing may overflow.
  if (from.id() == LogicalTypeId::DECIMAL &&
      to.id() == LogicalTypeId::DECIMAL) {
    auto from_width = DecimalType::GetWidth(from);
    auto to_width = DecimalType::GetWidth(to);
    return to_width >= from_width;
  }

  // Safe integer widening (signed only): allow upcast to BIGINT.
  if (to.id() == LogicalTypeId::BIGINT) {
    switch (from.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
      return true;
    default:
      break;
    }
  }

  // Numeric to DOUBLE is safe.
  if (to.id() == LogicalTypeId::DOUBLE) {
    switch (from.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
      return true;
    default:
      break;
    }
  }

  return false;
}

static bool IsExecIrPushdownableExpr(const Expression &expr) {
  if (expr.HasParameter() || expr.IsVolatile()) {
    return false;
  }
  if (BoundCastExpression::IsCast(expr)) {
    auto &cast = expr.Cast<BoundFunctionExpression>();
    if (BoundCastExpression::IsTryCast(cast)) {
      return false;
    }
  }
  if (!expr.CanThrow()) {
    return true;
  }
  if (!BoundCastExpression::IsCast(expr)) {
    return false;
  }
  auto &cast = expr.Cast<BoundFunctionExpression>();
  if (!cast.GetChildren()[0]) {
    return false;
  }
  if (!IsExecIrSafeCast(cast.GetChildren()[0]->GetReturnType(),
                        cast.GetReturnType())) {
    return false;
  }
  return IsExecIrPushdownableExpr(*cast.GetChildren()[0]);
}

static bool TryEncodeExecExpr(
    ClientContext &context, const LogicalGet &scan_get,
    const LanceScanBindData &scan_bind,
    const vector<const vector<unique_ptr<Expression>> *> &projection_stack,
    idx_t projection_stack_offset, const Expression &expr, string &out,
    unordered_set<idx_t> &out_col_idxs) {
  auto projection_exprs = projection_stack_offset < projection_stack.size()
                              ? projection_stack[projection_stack_offset]
                              : nullptr;
  if (BoundCastExpression::IsCast(expr)) {
    if (!IsExecIrPushdownableExpr(expr)) {
      return false;
    }
    auto &cast = expr.Cast<BoundFunctionExpression>();
    if (!cast.GetChildren()[0]) {
      return false;
    }
    if (cast.GetChildren()[0]->GetExpressionClass() ==
        ExpressionClass::BOUND_CONSTANT) {
      auto &c = cast.GetChildren()[0]->Cast<BoundConstantExpression>();
      Value v;
      try {
        v = c.GetValue().DefaultCastAs(cast.GetReturnType());
      } catch (...) {
        return false;
      }
      return TryEncodeLiteral(v, out);
    }
    // Arrow casts do not preserve DuckDB's infinity sentinels or temporal
    // text format, even when DuckDB considers the cast non-throwing.
    const auto &from = cast.GetChildren()[0]->GetReturnType();
    if ((from.id() == LogicalTypeId::DATE ||
         from.id() == LogicalTypeId::TIMESTAMP) &&
        from != cast.GetReturnType()) {
      return false;
    }
    string type_hint;
    if (!TryEncodeOutputTypeHint(cast.GetReturnType(), type_hint)) {
      return false;
    }
    WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::CAST));
    WriteBytes(out, reinterpret_cast<const_data_ptr_t>(type_hint.data()),
               type_hint.size());
    return TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack,
                             projection_stack_offset, *cast.GetChildren()[0],
                             out, out_col_idxs);
  }
  switch (expr.GetExpressionClass()) {
  case ExpressionClass::BOUND_COLUMN_REF: {
    auto &colref = expr.Cast<BoundColumnRefExpression>();
    if (colref.Binding().table_index != scan_get.table_index) {
      if (!projection_exprs ||
          colref.Binding().column_index >= projection_exprs->size() ||
          !(*projection_exprs)[colref.Binding().column_index]) {
        return false;
      }
      return TryEncodeExecExpr(
          context, scan_get, scan_bind, projection_stack,
          projection_stack_offset + 1,
          *(*projection_exprs)[colref.Binding().column_index], out,
          out_col_idxs);
    }
    auto &column_ids = scan_get.GetColumnIds();
    if (colref.Binding().column_index >= column_ids.size()) {
      return false;
    }
    auto &col_index = column_ids[colref.Binding().column_index];
    if (col_index.IsVirtualColumn()) {
      return false;
    }
    auto col_id = col_index.GetPrimaryIndex();
    if (col_id >= scan_bind.names.size()) {
      return false;
    }
    auto &name = scan_bind.names[col_id];
    if (name.empty() || IsJsonExecColumn(scan_bind, name)) {
      return false;
    }
    out_col_idxs.emplace(col_id);
    WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::COLUMN_REF));
    WriteString(out, name);
    return true;
  }
  case ExpressionClass::BOUND_CONSTANT: {
    auto &c = expr.Cast<BoundConstantExpression>();
    return TryEncodeLiteral(c.GetValue(), out);
  }

  case ExpressionClass::BOUND_REF: {
    auto &ref = expr.Cast<BoundReferenceExpression>();
    if (projection_exprs && ref.Index() < projection_exprs->size() &&
        (*projection_exprs)[ref.Index()] &&
        (*projection_exprs)[ref.Index()].get() != &expr) {
      return TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack,
                               projection_stack_offset + 1,
                               *(*projection_exprs)[ref.Index()], out,
                               out_col_idxs);
    }

    auto &column_ids = scan_get.GetColumnIds();
    if (ref.Index() >= column_ids.size()) {
      return false;
    }
    auto &col_index = column_ids[ref.Index()];
    if (col_index.IsVirtualColumn()) {
      return false;
    }
    auto col_id = col_index.GetPrimaryIndex();
    if (col_id >= scan_bind.names.size()) {
      return false;
    }
    auto &name = scan_bind.names[col_id];
    if (name.empty() || IsJsonExecColumn(scan_bind, name)) {
      return false;
    }
    out_col_idxs.emplace(col_id);
    WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::COLUMN_REF));
    WriteString(out, name);
    return true;
  }
  case ExpressionClass::BOUND_FUNCTION: {
    auto &fn = expr.Cast<BoundFunctionExpression>();
    ExecIrBinaryOp bop;
    if (!TryMapBinaryOp(context, fn, bop) ||
        IsWrappingExecArithmetic(expr.GetReturnType())) {
      return false;
    }
    WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::BINARY));
    WriteU8(out, static_cast<uint8_t>(bop));

    const LogicalType *decimal_type = nullptr;
    if (fn.GetChildren().size() == 2 && fn.GetChildren()[0] &&
        fn.GetChildren()[0]->GetReturnType().id() == LogicalTypeId::DECIMAL) {
      decimal_type = &fn.GetChildren()[0]->GetReturnType();
    } else if (fn.GetChildren().size() == 2 && fn.GetChildren()[1] &&
               fn.GetChildren()[1]->GetReturnType().id() ==
                   LogicalTypeId::DECIMAL) {
      decimal_type = &fn.GetChildren()[1]->GetReturnType();
    } else if (expr.GetReturnType().id() == LogicalTypeId::DECIMAL) {
      decimal_type = &expr.GetReturnType();
    }

    auto encode_child = [&](const unique_ptr<Expression> &child_expr) -> bool {
      if (!child_expr) {
        return false;
      }
      if (decimal_type &&
          child_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &c = child_expr->Cast<BoundConstantExpression>();
        Value v;
        try {
          v = ExecDecimalOperand(c.GetValue(), *decimal_type);
        } catch (...) {
          return false;
        }
        return TryEncodeLiteral(v, out);
      }
      return TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack,
                               projection_stack_offset, *child_expr, out,
                               out_col_idxs);
    };

    if (!encode_child(fn.GetChildren()[0])) {
      return false;
    }
    if (!encode_child(fn.GetChildren()[1])) {
      return false;
    }
    return true;
  }
  case ExpressionClass::BOUND_OPERATOR: {
    auto &op = expr.Cast<BoundOperatorExpression>();
    if (op.GetChildren().size() != 2 || !op.GetChildren()[0] ||
        !op.GetChildren()[1]) {
      return false;
    }
    auto op_str = ExpressionTypeToOperator(expr.GetExpressionType());
    ExecIrBinaryOp bop;
    if (op_str == "+") {
      bop = ExecIrBinaryOp::ADD;
    } else if (op_str == "-") {
      bop = ExecIrBinaryOp::SUB;
    } else if (op_str == "*") {
      bop = ExecIrBinaryOp::MUL;
    } else {
      return false;
    }
    WriteU8(out, static_cast<uint8_t>(ExecIrExprTag::BINARY));
    WriteU8(out, static_cast<uint8_t>(bop));

    const LogicalType *decimal_type = nullptr;
    if (op.GetChildren()[0] &&
        op.GetChildren()[0]->GetReturnType().id() == LogicalTypeId::DECIMAL) {
      decimal_type = &op.GetChildren()[0]->GetReturnType();
    } else if (op.GetChildren()[1] &&
               op.GetChildren()[1]->GetReturnType().id() ==
                   LogicalTypeId::DECIMAL) {
      decimal_type = &op.GetChildren()[1]->GetReturnType();
    } else if (expr.GetReturnType().id() == LogicalTypeId::DECIMAL) {
      decimal_type = &expr.GetReturnType();
    }

    auto encode_child = [&](const unique_ptr<Expression> &child_expr) -> bool {
      if (!child_expr) {
        return false;
      }
      if (decimal_type &&
          child_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &c = child_expr->Cast<BoundConstantExpression>();
        Value v;
        try {
          v = ExecDecimalOperand(c.GetValue(), *decimal_type);
        } catch (...) {
          return false;
        }
        return TryEncodeLiteral(v, out);
      }
      return TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack,
                               projection_stack_offset, *child_expr, out,
                               out_col_idxs);
    };

    if (!encode_child(op.GetChildren()[0])) {
      return false;
    }
    if (!encode_child(op.GetChildren()[1])) {
      return false;
    }
    return true;
  }
  default:
    return false;
  }
}

bool TryEncodeLanceExecIRv1(
    ClientContext &context, const LogicalGet &scan_get,
    const LanceScanBindData &scan_bind, const string &filter_ir_msg,
    const vector<idx_t> &extra_scan_col_ids,
    const vector<const vector<unique_ptr<Expression>> *> &projection_stack,
    const LogicalAggregate &aggregate, string &out_exec_ir,
    vector<LanceExecIRAggregate> &out_aggregates) {
  out_aggregates.clear();
  if (!aggregate.grouping_functions.empty()) {
    if (ExecIrFailfast()) {
      throw IOException("ExecIR grouping functions not supported");
    }
    return false;
  }
  if (!aggregate.grouping_sets.empty()) {
    if (aggregate.grouping_sets.size() != 1) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR multiple grouping sets not supported");
      }
      return false;
    }
    auto &set = aggregate.grouping_sets[0];
    if (set.size() != aggregate.groups.size()) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR partial grouping set not supported");
      }
      return false;
    }
    for (idx_t i = 0; i < aggregate.groups.size(); i++) {
      if (set.count(ProjectionIndex(i)) == 0) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR reordered grouping set not supported");
        }
        return false;
      }
    }
  }
  if (aggregate.children.size() != 1 || !aggregate.children[0]) {
    return false;
  }
  if (scan_bind.names.size() != scan_bind.types.size()) {
    return false;
  }

  unordered_set<idx_t> col_idxs;
  col_idxs.reserve(16);
  for (auto idx : extra_scan_col_ids) {
    col_idxs.emplace(idx);
  }

  struct EncodedGroup {
    string output_name;
    string encoded_expr;
    string output_type_hint;
  };

  struct EncodedAgg {
    ExecIrAggFunc func;
    string output_name;
    string encoded_args;
    string output_type_hint;
    uint32_t arg_count;
    // An AVG, encoded as SUM(sum_args) and COUNT(x): sum_args is
    // CAST(x AS DECIMAL(38, s)) for integer and DECIMAL inputs, else x.
    bool avg = false;
    string sum_args;
    string sum_type_hint;
  };

  std::function<bool(const Expression &)> is_supported_group_expr;
  is_supported_group_expr = [&](const Expression &expr) -> bool {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
      return true;
    }
    if (!BoundCastExpression::IsCast(expr)) {
      return false;
    }
    auto &cast = expr.Cast<BoundFunctionExpression>();
    if (!cast.GetChildren()[0]) {
      return false;
    }
    // Allow nested CASTs but require the leaf to be a direct column reference.
    return is_supported_group_expr(*cast.GetChildren()[0]);
  };

  vector<EncodedGroup> groups;
  groups.reserve(aggregate.groups.size());
  for (auto &expr : aggregate.groups) {
    if (!expr || !IsExecIrPushdownableExpr(*expr)) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR group expression is not pushdownable");
      }
      return false;
    }
    if (!is_supported_group_expr(*expr)) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR group expression not supported: " +
                          expr->ToString());
      }
      return false;
    }
    // DuckDB groups -0.0 with 0.0, while DataFusion keeps them apart.
    auto group_type = expr->GetReturnType().id();
    if (group_type == LogicalTypeId::FLOAT ||
        group_type == LogicalTypeId::DOUBLE) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR floating-point group key not supported: " +
                          expr->ToString());
      }
      return false;
    }
    string expr_buf;
    unordered_set<idx_t> tmp_idxs;
    tmp_idxs.reserve(4);
    if (!TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack, 0,
                           *expr, expr_buf, tmp_idxs)) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR group expr encode failed: " +
                          expr->ToString());
      }
      return false;
    }

    EncodedGroup g;
    g.output_name = expr->GetName().GetIdentifierName();
    g.encoded_expr = std::move(expr_buf);
    if (!TryEncodeOutputTypeHint(expr->GetReturnType(), g.output_type_hint)) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR group output type unsupported: " +
                          expr->GetReturnType().ToString());
      }
      return false;
    }
    for (auto idx : tmp_idxs) {
      col_idxs.emplace(idx);
    }
    groups.push_back(std::move(g));
  }

  vector<EncodedAgg> aggs;
  aggs.reserve(aggregate.expressions.size());

  for (idx_t agg_idx = 0; agg_idx < aggregate.expressions.size(); agg_idx++) {
    auto &expr = aggregate.expressions[agg_idx];
    if (!expr) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR aggregate expression is null");
      }
      return false;
    }
    ExecIrAggFunc func;
    const Expression *arg_expr = nullptr;
    bool count_star = false;

    if (expr->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
      auto &agg = expr->Cast<BoundAggregateExpression>();
      if (agg.IsDistinct() || agg.GetFilter() || agg.GetOrderBys()) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR aggregate has DISTINCT/FILTER/ORDER BY");
        }
        return false;
      }
      if (!TryMapAggFunc(agg, func)) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR unsupported aggregate: " +
                            agg.Function().GetName().GetIdentifierName());
        }
        return false;
      }
      if (func == ExecIrAggFunc::COUNT_STAR) {
        if (!agg.GetChildren().empty()) {
          if (ExecIrFailfast()) {
            throw IOException("ExecIR count_star has args");
          }
          return false;
        }
        count_star = true;
      } else {
        if (agg.GetChildren().size() != 1) {
          if (ExecIrFailfast()) {
            throw IOException("ExecIR aggregate arg count != 1");
          }
          return false;
        }
        arg_expr = agg.GetChildren()[0].get();
      }
    } else if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
      auto &fn = expr->Cast<BoundFunctionExpression>();
      auto name =
          StringUtil::Lower(fn.Function().GetName().GetIdentifierName());
      if (name == "sum") {
        func = ExecIrAggFunc::SUM;
      } else if (name == "count") {
        func = fn.GetChildren().empty() ? ExecIrAggFunc::COUNT_STAR
                                        : ExecIrAggFunc::COUNT;
      } else if (name == "min") {
        func = ExecIrAggFunc::MIN;
      } else if (name == "max") {
        func = ExecIrAggFunc::MAX;
      } else if (name == "avg" || name == "average") {
        func = ExecIrAggFunc::AVG;
      } else {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR unsupported aggregate function: " +
                            fn.Function().GetName().GetIdentifierName());
        }
        return false;
      }
      if (func == ExecIrAggFunc::COUNT_STAR) {
        if (!fn.GetChildren().empty()) {
          if (ExecIrFailfast()) {
            throw IOException("ExecIR count_star has args");
          }
          return false;
        }
        count_star = true;
      } else {
        if (fn.GetChildren().size() != 1) {
          if (ExecIrFailfast()) {
            throw IOException("ExecIR aggregate arg count != 1");
          }
          return false;
        }
        arg_expr = fn.GetChildren()[0].get();
      }
    } else {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR unsupported aggregate expression class: " +
                          ExpressionClassToString(expr->GetExpressionClass()));
      }
      return false;
    }

    // DuckDB orders every NaN above all other values. DataFusion's global
    // MIN/MAX orders negative NaNs below other values, and its grouped
    // accumulator can replace the state on every NaN comparison. Keep both
    // floating-point types in DuckDB for the same semantics.
    auto is_floating_point =
        arg_expr && (arg_expr->GetReturnType().id() == LogicalTypeId::FLOAT ||
                     arg_expr->GetReturnType().id() == LogicalTypeId::DOUBLE);
    if ((func == ExecIrAggFunc::MIN || func == ExecIrAggFunc::MAX) &&
        is_floating_point) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR min/max of floating point not supported: " +
                          arg_expr->ToString());
      }
      return false;
    }

    EncodedAgg enc;
    enc.func = func;
    enc.output_name = expr->GetName().GetIdentifierName();
    // DuckDB sums integers into a HUGEINT, which the exec plan returns as
    // DECIMAL(38, 0) (LanceExecIRFinish::Kind::INTEGER_SUM).
    auto integer_sum = func == ExecIrAggFunc::SUM && arg_expr &&
                       IsExecIntegerSumInput(arg_expr->GetReturnType());
    if (integer_sum) {
      WriteExecDecimalTypeHint(enc.output_type_hint, Decimal::MAX_WIDTH_INT128,
                               0);
    } else if (!TryEncodeOutputTypeHint(expr->GetReturnType(),
                                        enc.output_type_hint)) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR aggregate output type unsupported: " +
                          expr->GetReturnType().ToString());
      }
      return false;
    }

    string args_buf;
    uint32_t arg_count = 0;
    unordered_set<idx_t> tmp_idxs;
    tmp_idxs.reserve(8);
    if (count_star) {
      arg_count = 0;
    } else {
      if (!arg_expr) {
        return false;
      }
      if (!TryEncodeExecExpr(context, scan_get, scan_bind, projection_stack, 0,
                             *arg_expr, args_buf, tmp_idxs)) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR aggregate arg encode failed: " +
                            arg_expr->ToString());
        }
        return false;
      }
      for (auto idx : tmp_idxs) {
        col_idxs.emplace(idx);
      }
      arg_count = 1;
    }

    enc.arg_count = arg_count;
    enc.encoded_args = std::move(args_buf);

    LanceExecIRAggregate result;
    result.input_type =
        arg_expr ? arg_expr->GetReturnType() : LogicalType::INVALID;
    switch (func) {
    case ExecIrAggFunc::COUNT:
    case ExecIrAggFunc::COUNT_STAR:
      result.kind = LanceExecIRAggregate::Kind::COUNT;
      break;
    case ExecIrAggFunc::MIN:
      result.kind = LanceExecIRAggregate::Kind::MIN;
      break;
    case ExecIrAggFunc::MAX:
      result.kind = LanceExecIRAggregate::Kind::MAX;
      break;
    case ExecIrAggFunc::SUM:
      result.kind = integer_sum ? LanceExecIRAggregate::Kind::INTEGER_SUM
                                : LanceExecIRAggregate::Kind::SUM;
      break;
    case ExecIrAggFunc::AVG:
      result.kind = LanceExecIRAggregate::Kind::AVG;
      break;
    }
    if (arg_expr &&
        (func == ExecIrAggFunc::SUM || func == ExecIrAggFunc::AVG)) {
      auto &input_type = arg_expr->GetReturnType();
      auto is_decimal = input_type.id() == LogicalTypeId::DECIMAL;
      auto scale = is_decimal ? DecimalType::GetScale(input_type) : uint8_t(0);
      if (IsExecWideDecimal(input_type)) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR sum/avg input type not supported: " +
                            input_type.ToString());
        }
        return false;
      }
      // CAST(x AS DECIMAL(38, s)): an exact sum, which cannot overflow for
      // integers and DECIMAL(p <= 18).
      string exact_sum_args;
      WriteU8(exact_sum_args, static_cast<uint8_t>(ExecIrExprTag::CAST));
      WriteExecDecimalTypeHint(exact_sum_args, Decimal::MAX_WIDTH_INT128,
                               scale);
      exact_sum_args += enc.encoded_args;
      // DataFusion's integer arithmetic wraps where DuckDB's raises an
      // error, so integer sums and averages take plain columns only.
      if (IsExecIntegerSumInput(input_type) &&
          (enc.encoded_args.empty() ||
           static_cast<uint8_t>(enc.encoded_args[0]) !=
               static_cast<uint8_t>(ExecIrExprTag::COLUMN_REF))) {
        if (ExecIrFailfast()) {
          throw IOException("ExecIR integer sum/avg argument not a column: " +
                            arg_expr->ToString());
        }
        return false;
      }
      auto exact = is_decimal || IsExecIntegerSumInput(input_type);
      if (func == ExecIrAggFunc::AVG) {
        if (!exact && input_type.id() != LogicalTypeId::DOUBLE) {
          if (ExecIrFailfast()) {
            throw IOException("ExecIR avg input type not supported: " +
                              input_type.ToString());
          }
          return false;
        }
        auto sum_type =
            exact ? LogicalType::DECIMAL(Decimal::MAX_WIDTH_INT128, scale)
                  : LogicalType::DOUBLE;
        enc.avg = true;
        enc.sum_args = exact ? std::move(exact_sum_args) : enc.encoded_args;
        if (!TryEncodeOutputTypeHint(sum_type, enc.sum_type_hint)) {
          return false;
        }
        result.partial_types = {sum_type, LogicalType::BIGINT};
      } else if (integer_sum) {
        enc.encoded_args = std::move(exact_sum_args);
        result.partial_types = {
            LogicalType::DECIMAL(Decimal::MAX_WIDTH_INT128, 0)};
      }
    }
    if (result.partial_types.empty()) {
      result.partial_types = {expr->GetReturnType()};
    }
    out_aggregates.push_back(std::move(result));
    aggs.push_back(std::move(enc));
  }

  vector<string> scan_projection;
  scan_projection.reserve(col_idxs.size());
  vector<idx_t> sorted_idxs;
  sorted_idxs.reserve(col_idxs.size());
  for (auto idx : col_idxs) {
    sorted_idxs.push_back(idx);
  }
  std::sort(sorted_idxs.begin(), sorted_idxs.end());
  for (auto idx : sorted_idxs) {
    if (idx >= scan_bind.names.size()) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR scan projection index out of bounds: " +
                          to_string(idx));
      }
      return false;
    }
    auto &name = scan_bind.names[idx];
    if (name.empty()) {
      if (ExecIrFailfast()) {
        throw IOException("ExecIR scan projection name is empty");
      }
      return false;
    }
    scan_projection.push_back(name);
  }

  out_exec_ir.clear();
  out_exec_ir.reserve(64 + filter_ir_msg.size() + scan_projection.size() * 16 +
                      groups.size() * 16 + aggregate.expressions.size() * 32);

  WriteBytes(out_exec_ir, reinterpret_cast<const_data_ptr_t>("LEX1"), 4);
  WriteU32(out_exec_ir, 5); // version
  WriteU32(out_exec_ir, 0); // reserved flags

  if (NumericCast<idx_t>(filter_ir_msg.size()) >
      NumericCast<idx_t>(NumericLimits<uint32_t>::Maximum())) {
    return false;
  }
  WriteU32(out_exec_ir, NumericCast<uint32_t>(filter_ir_msg.size()));
  WriteBytes(out_exec_ir,
             reinterpret_cast<const_data_ptr_t>(filter_ir_msg.data()),
             NumericCast<idx_t>(filter_ir_msg.size()));

  if (NumericCast<idx_t>(scan_projection.size()) >
      NumericCast<idx_t>(NumericLimits<uint32_t>::Maximum())) {
    return false;
  }
  WriteU32(out_exec_ir, NumericCast<uint32_t>(scan_projection.size()));
  for (auto &name : scan_projection) {
    WriteString(out_exec_ir, name);
  }

  if (NumericCast<idx_t>(groups.size()) >
      NumericCast<idx_t>(NumericLimits<uint32_t>::Maximum())) {
    return false;
  }
  WriteU32(out_exec_ir, NumericCast<uint32_t>(groups.size()));
  for (auto &g : groups) {
    WriteString(out_exec_ir, g.output_name);
    if (!g.encoded_expr.empty()) {
      WriteBytes(out_exec_ir,
                 reinterpret_cast<const_data_ptr_t>(g.encoded_expr.data()),
                 NumericCast<idx_t>(g.encoded_expr.size()));
    }
    if (!g.output_type_hint.empty()) {
      WriteBytes(out_exec_ir,
                 reinterpret_cast<const_data_ptr_t>(g.output_type_hint.data()),
                 NumericCast<idx_t>(g.output_type_hint.size()));
    }
  }

  auto exec_agg_count = aggs.size();
  for (auto &agg : aggs) {
    if (agg.avg) {
      exec_agg_count++;
    }
  }
  if (NumericCast<idx_t>(exec_agg_count) >
      NumericCast<idx_t>(NumericLimits<uint32_t>::Maximum())) {
    return false;
  }
  WriteU32(out_exec_ir, NumericCast<uint32_t>(exec_agg_count));
  auto write_agg = [&](ExecIrAggFunc func, const string &name,
                       uint32_t arg_count, const string &args,
                       const string &type_hint) {
    WriteU8(out_exec_ir, static_cast<uint8_t>(func));
    WriteString(out_exec_ir, name);
    WriteU32(out_exec_ir, arg_count);
    WriteBytes(out_exec_ir, reinterpret_cast<const_data_ptr_t>(args.data()),
               NumericCast<idx_t>(args.size()));
    WriteBytes(out_exec_ir,
               reinterpret_cast<const_data_ptr_t>(type_hint.data()),
               NumericCast<idx_t>(type_hint.size()));
  };
  for (idx_t agg_idx = 0; agg_idx < aggs.size(); agg_idx++) {
    auto &agg = aggs[agg_idx];
    if (!agg.avg) {
      write_agg(agg.func, agg.output_name, agg.arg_count, agg.encoded_args,
                agg.output_type_hint);
      continue;
    }
    string count_type_hint;
    WriteU8(count_type_hint, static_cast<uint8_t>(ExecIrOutputTypeTag::INT64));
    write_agg(ExecIrAggFunc::SUM, ExecAvgSumName(agg_idx), 1, agg.sum_args,
              agg.sum_type_hint);
    write_agg(ExecIrAggFunc::COUNT, ExecAvgCountName(agg_idx), 1,
              agg.encoded_args, count_type_hint);
  }

  return true;
}

namespace {

struct LanceAvgFinalizeData : public FunctionData {
  LanceAvgFinalizeData(bool long_double_p, bool decimal_p, double scale_p)
      : long_double(long_double_p), decimal(decimal_p), scale(scale_p) {}

  // DuckDB divides in long double unless the AVG input is 16-bit.
  bool long_double;
  bool decimal;
  double scale;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceAvgFinalizeData>(long_double, decimal, scale);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceAvgFinalizeData>();
    return long_double == other.long_double && decimal == other.decimal &&
           scale == other.scale;
  }
};

// The Finalize of DuckDB's IntegerAverageOperation (16-bit inputs) and
// IntegerAverageOperationHugeint (extension/core_functions/aggregate/
// algebraic/avg.cpp), applied to the unscaled sum and the count.
void LanceAvgFinalize(DataChunk &args, ExpressionState &state, Vector &result) {
  auto &info = state.expr.Cast<BoundFunctionExpression>()
                   .BindInfo()
                   ->Cast<LanceAvgFinalizeData>();
  BinaryExecutor::Execute<hugeint_t, int64_t, double>(
      args.data[0], args.data[1], result, args.size(),
      [&](hugeint_t sum, int64_t count) -> optional<double> {
        if (count <= 0) {
          return nullopt;
        }
        if (!info.long_double) {
          int64_t value;
          if (!Hugeint::TryCast(sum, value)) {
            throw OutOfRangeException("Lance exec avg: sum %s out of range",
                                      sum.ToString());
          }
          double divident = double(uint64_t(count));
          if (info.decimal) {
            divident *= info.scale;
          }
          return double(value) / divident;
        }
        long double divident = static_cast<long double>(uint64_t(count));
        if (info.decimal) {
          divident *= info.scale;
        }
        return static_cast<double>(Hugeint::Cast<long double>(sum) / divident);
      });
}

void LanceAvgFinalizeSerialize(Serializer &serializer,
                               const optional_ptr<FunctionData> bind_data,
                               const BoundScalarFunction &) {
  auto &data = bind_data->Cast<LanceAvgFinalizeData>();
  serializer.WriteProperty(100, "long_double", data.long_double);
  serializer.WriteProperty(101, "decimal", data.decimal);
  serializer.WriteProperty(102, "scale", data.scale);
}

unique_ptr<FunctionData> LanceAvgFinalizeDeserialize(Deserializer &deserializer,
                                                     BoundScalarFunction &) {
  auto long_double = deserializer.ReadProperty<bool>(100, "long_double");
  auto decimal = deserializer.ReadProperty<bool>(101, "decimal");
  auto scale = deserializer.ReadProperty<double>(102, "scale");
  return make_uniq<LanceAvgFinalizeData>(long_double, decimal, scale);
}

// The finalize depends on the AVG's input type, which its arguments do not
// carry; only the pushdown binds it.
unique_ptr<FunctionData> LanceAvgFinalizeBind(BindScalarFunctionInput &) {
  throw BinderException("__lance_avg_finalize is internal to Lance aggregate "
                        "pushdown and cannot be called directly");
}

} // namespace

// The Finalize of DuckDB's NumericAverageOperation (AVG over DOUBLE), applied
// to the sum and the count.
static void LanceDoubleAvgFinalize(DataChunk &args, ExpressionState &,
                                   Vector &result) {
  BinaryExecutor::Execute<double, int64_t, double>(
      args.data[0], args.data[1], result, args.size(),
      [&](double sum, int64_t count) -> optional<double> {
        if (count <= 0) {
          return nullopt;
        }
        return sum / double(uint64_t(count));
      });
}

// AVG's finalize over a combined sum (`sum_type`) and count. Plans keep it
// in DuckDB's catalog form (GetLanceExecFunctions), so they serialize, verify
// and copy like any plan.
static ScalarFunction LanceAvgFinalizeFunction(const LogicalType &sum_type) {
  if (sum_type.id() == LogicalTypeId::DOUBLE) {
    return ScalarFunction("__lance_avg_finalize",
                          {LogicalType::DOUBLE, LogicalType::BIGINT},
                          LogicalType::DOUBLE, LanceDoubleAvgFinalize);
  }
  ScalarFunction function("__lance_avg_finalize",
                          {sum_type, LogicalType::BIGINT}, LogicalType::DOUBLE,
                          LanceAvgFinalize, LanceAvgFinalizeBind);
  function.SetSerializeCallback(LanceAvgFinalizeSerialize);
  function.SetDeserializeCallback(LanceAvgFinalizeDeserialize);
  // A 16-bit AVG's sum that leaves BIGINT raises an error.
  function.SetFallible();
  return function;
}

ScalarFunctionSet GetLanceExecFunctions() {
  ScalarFunctionSet set("__lance_avg_finalize");
  set.AddFunction(LanceAvgFinalizeFunction(LogicalTypeId::DECIMAL));
  set.AddFunction(LanceAvgFinalizeFunction(LogicalType::DOUBLE));
  return set;
}

static unique_ptr<Expression> BindLanceExecCombine(ClientContext &context,
                                                   const char *name,
                                                   unique_ptr<Expression> arg) {
  auto function =
      GetBuiltinAggregateFunction(context, name, {arg->GetReturnType()});
  vector<unique_ptr<Expression>> children;
  children.push_back(std::move(arg));
  FunctionBinder binder(context);
  return binder.BindAggregateFunction(std::move(function), std::move(children),
                                      nullptr, AggregateType::NON_DISTINCT);
}

vector<unique_ptr<Expression>>
BuildLanceExecCombine(ClientContext &context,
                      const LanceExecIRAggregate &aggregate,
                      vector<unique_ptr<Expression>> partials) {
  D_ASSERT(partials.size() == aggregate.partial_types.size());
  // A part's MIN or MAX combines with the same function; sums and counts of
  // parts add up. Counts add up with sum_no_overflow, whose BIGINT state is
  // half the size of sum's: a count cannot exceed BIGINT.
  const char *name = "sum";
  if (aggregate.kind == LanceExecIRAggregate::Kind::MIN) {
    name = "min";
  } else if (aggregate.kind == LanceExecIRAggregate::Kind::MAX) {
    name = "max";
  }
  vector<unique_ptr<Expression>> result;
  result.reserve(partials.size());
  for (idx_t i = 0; i < partials.size(); i++) {
    auto count = aggregate.kind == LanceExecIRAggregate::Kind::COUNT ||
                 (aggregate.kind == LanceExecIRAggregate::Kind::AVG && i == 1);
    result.push_back(BindLanceExecCombine(
        context, count ? "sum_no_overflow" : name, std::move(partials[i])));
  }
  return result;
}

// The combined sum of the parts' counts, a HUGEINT, as COUNT's BIGINT. Zero
// parts count zero rows.
static unique_ptr<Expression> LanceExecCount(ClientContext &context,
                                             unique_ptr<Expression> combined) {
  auto coalesce = make_uniq<BoundOperatorExpression>(
      ExpressionType::OPERATOR_COALESCE, LogicalType::BIGINT);
  coalesce->GetChildrenMutable().push_back(BoundCastExpression::AddCastToType(
      context, std::move(combined), LogicalType::BIGINT));
  coalesce->GetChildrenMutable().push_back(
      make_uniq<BoundConstantExpression>(Value::BIGINT(0)));
  return std::move(coalesce);
}

unique_ptr<Expression> BuildLanceExecFinish(
    ClientContext &context, const LanceExecIRAggregate &aggregate,
    vector<unique_ptr<Expression>> combined, const LogicalType &result_type) {
  D_ASSERT(combined.size() == aggregate.partial_types.size());
  switch (aggregate.kind) {
  case LanceExecIRAggregate::Kind::SUM:
  case LanceExecIRAggregate::Kind::MIN:
  case LanceExecIRAggregate::Kind::MAX:
    return BoundCastExpression::AddCastToType(context, std::move(combined[0]),
                                              result_type);
  case LanceExecIRAggregate::Kind::COUNT:
    return LanceExecCount(context, std::move(combined[0]));
  case LanceExecIRAggregate::Kind::INTEGER_SUM:
    return BoundCastExpression::AddCastToType(context, std::move(combined[0]),
                                              LogicalType::HUGEINT);
  case LanceExecIRAggregate::Kind::AVG:
    break;
  }
  auto &input_type = aggregate.input_type;
  vector<unique_ptr<Expression>> children;
  children.push_back(std::move(combined[0]));
  children.push_back(LanceExecCount(context, std::move(combined[1])));
  auto finalize = LanceAvgFinalizeFunction(children[0]->GetReturnType());
  if (input_type.id() == LogicalTypeId::DOUBLE) {
    return make_uniq<BoundFunctionExpression>(BoundScalarFunction(finalize),
                                              std::move(children), nullptr);
  }
  auto decimal = input_type.id() == LogicalTypeId::DECIMAL;
  auto scale =
      decimal ? Hugeint::Cast<double>(
                    Hugeint::POWERS_OF_TEN[DecimalType::GetScale(input_type)])
              : 1.0;
  return make_uniq<BoundFunctionExpression>(
      BoundScalarFunction(finalize), std::move(children),
      make_uniq<LanceAvgFinalizeData>(
          input_type.InternalType() != PhysicalType::INT16, decimal, scale));
}

} // namespace duckdb
