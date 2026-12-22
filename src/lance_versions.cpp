#include "duckdb.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"

#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"

#include <algorithm>
#include <limits>

namespace duckdb {

namespace {

Value MicrosToTimestampTz(const string &micros) {
  if (micros.empty()) {
    return Value(LogicalType::TIMESTAMP_TZ);
  }
  return Value::TIMESTAMPTZ(timestamp_tz_t(std::stoll(micros)));
}

enum VersionColumn : column_t {
  VERSION_ID,
  VERSION_TIMESTAMP,
  VERSION_TAGS,
  VERSION_TIMESTAMP_NS = UINT64_C(9223372036854775904)
};

virtual_column_map_t LanceVersionsVirtualColumns(ClientContext &,
                                                 optional_ptr<FunctionData>) {
  return {{VERSION_TIMESTAMP_NS,
           TableColumn("timestamp_ns", LogicalType::TIMESTAMP_TZ_NS)}};
}

Value VersionColumnValue(column_t column, const vector<string> &fields,
                         idx_t pos, idx_t tag_count) {
  switch (column) {
  case VERSION_ID:
    return Value::BIGINT(std::stoll(fields[pos]));
  case VERSION_TIMESTAMP:
    return MicrosToTimestampTz(fields[pos + 1]);
  case VERSION_TIMESTAMP_NS: {
    const auto &nanos = fields[pos + 2];
    if (!nanos.empty()) {
      timestamp_tz_ns_t ts(std::stoll(nanos));
      if (ts.IsFinite()) {
        return Value::TIMESTAMPTZNS(ts);
      }
    }
    return Value(LogicalType::TIMESTAMP_TZ_NS);
  }
  case VERSION_TAGS: {
    vector<Value> tags;
    tags.reserve(tag_count);
    for (idx_t i = 0; i < tag_count; i++) {
      tags.emplace_back(fields[pos + 4 + i]);
    }
    return Value::LIST(LogicalType::VARCHAR, std::move(tags));
  }
  default:
    throw InternalException("Unexpected lance_versions column ID");
  }
}

vector<vector<Value>> LanceTagRows(LanceStringList &tags) {
  auto fields = LanceConsumeStringList(tags);
  if (fields.size() % 5 != 0) {
    throw IOException("Malformed Lance tags row");
  }
  vector<vector<Value>> rows;
  for (idx_t pos = 0; pos < fields.size(); pos += 5) {
    rows.push_back({Value(fields[pos]),
                    Value::BIGINT(std::stoll(fields[pos + 1])),
                    fields[pos + 2].empty() ? Value(LogicalType::VARCHAR)
                                            : Value(fields[pos + 2]),
                    MicrosToTimestampTz(fields[pos + 3]),
                    MicrosToTimestampTz(fields[pos + 4])});
  }
  return rows;
}

// Each branch occupies six stream fields plus a counted key/value tail. Keeping
// fields separate avoids escaping metadata values and nested branch names.
constexpr idx_t BRANCH_FIELDS_PER_ROW = 6;

vector<vector<Value>> LanceBranchRows(void *dataset) {
  LanceStringList branches = {};
  if (lance_dataset_list_branches(dataset, &branches) != 0) {
    throw IOException(string("Failed to read Lance branches") +
                      LanceFormatErrorSuffix());
  }
  auto fields = LanceConsumeStringList(branches);
  vector<vector<Value>> rows;
  idx_t pos = 0;
  while (pos < fields.size()) {
    if (pos + BRANCH_FIELDS_PER_ROW > fields.size()) {
      throw IOException("Malformed Lance branches row");
    }
    auto metadata_count = std::stoull(fields[pos + 5]);
    if (metadata_count > (fields.size() - pos - BRANCH_FIELDS_PER_ROW) / 2) {
      throw IOException("Malformed Lance branches metadata");
    }
    vector<Value> keys, values;
    keys.reserve(metadata_count);
    values.reserve(metadata_count);
    for (idx_t i = 0; i < metadata_count; i++) {
      keys.emplace_back(fields[pos + BRANCH_FIELDS_PER_ROW + 2 * i]);
      values.emplace_back(fields[pos + BRANCH_FIELDS_PER_ROW + 2 * i + 1]);
    }
    rows.push_back({Value(fields[pos]),
                    fields[pos + 1].empty() ? Value(LogicalType::VARCHAR)
                                            : Value(fields[pos + 1]),
                    Value::BIGINT(std::stoll(fields[pos + 2])),
                    MicrosToTimestampTz(fields[pos + 3]),
                    Value::BIGINT(std::stoll(fields[pos + 4])),
                    Value::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR,
                               std::move(keys), std::move(values))});
    pos += BRANCH_FIELDS_PER_ROW + 2 * metadata_count;
  }
  return rows;
}

enum class LanceVersionListKind : uint8_t { VERSIONS, TAGS, BRANCHES };

struct LanceVersionsBindData final : public FunctionData {
  LanceVersionsBindData(LanceDatasetReference dataset_ref_p,
                        LanceVersionListKind kind_p)
      : dataset_ref(std::move(dataset_ref_p)), kind(kind_p) {}

  LanceDatasetReference dataset_ref;
  LanceVersionListKind kind;
  shared_ptr<LanceDatasetCacheEntry> branch_snapshot;
  idx_t recent_count = 0;
  uint64_t requested_version = 0;
  bool has_offset = false;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceVersionsBindData>(*this);
  }

  bool SupportStatementCache() const override { return !branch_snapshot; }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceVersionsBindData>();
    return dataset_ref == other.dataset_ref && kind == other.kind &&
           branch_snapshot == other.branch_snapshot &&
           recent_count == other.recent_count &&
           has_offset == other.has_offset &&
           requested_version == other.requested_version;
  }
};

void LanceVersionsPushdownFilter(ClientContext &, LogicalGet &get,
                                 FunctionData *bind_data,
                                 vector<unique_ptr<Expression>> &filters) {
  if (!bind_data || get.extra_info.sample_options ||
      get.source_ordinality != OrdinalityType::WITHOUT_ORDINALITY) {
    return;
  }
  for (const auto &filter : filters) {
    if (filter->GetExpressionType() != ExpressionType::COMPARE_EQUAL ||
        !BoundComparisonExpression::IsComparison(*filter)) {
      continue;
    }
    auto &cmp = filter->Cast<BoundFunctionExpression>();
    auto *column = &BoundComparisonExpression::Left(cmp);
    auto *constant = &BoundComparisonExpression::Right(cmp);
    if (column->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
      std::swap(column, constant);
    }
    if (column->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        constant->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
      continue;
    }
    auto &ref = column->Cast<BoundColumnRefExpression>();
    auto &value = constant->Cast<BoundConstantExpression>().GetValue();
    if (ref.Depth() != 0 || ref.Binding().table_index != get.table_index ||
        get.GetColumnIndex(ref.Binding()).GetPrimaryIndex() != VERSION_ID ||
        value.IsNull() || value.type().id() != LogicalTypeId::BIGINT ||
        value.GetValue<int64_t>() <= 0) {
      continue;
    }
    // Keep all predicates in DuckDB. This only narrows manifest reads.
    bind_data->Cast<LanceVersionsBindData>().requested_version =
        value.GetValue<int64_t>();
    get.function.verify_serialization = false;
    return;
  }
}

struct LanceVersionsGlobalState final : public GlobalTableFunctionState {
  vector<vector<Value>> rows;
  idx_t offset = 0;
};

unique_ptr<FunctionData>
LanceVersionsBind(ClientContext &context, TableFunctionBindInput &input,
                  vector<LogicalType> &return_types, vector<Identifier> &names,
                  LanceVersionListKind kind, const char *fn_name) {
  unique_ptr<BoundAtClause> at;
  auto branch = input.named_parameters.find("branch");
  if (branch != input.named_parameters.end()) {
    if (branch->second.IsNull()) {
      throw InvalidInputException(
          "Invalid branch name: expected a non-null name");
    }
    const auto &name = StringValue::Get(branch->second);
    // A colon would turn a branch name into a version selector.
    if (name.empty() || name.find(':') != string::npos ||
        name.find('\0') != string::npos) {
      throw InvalidInputException("Invalid branch name for lance_versions");
    }
    if (!input.inputs[0].IsNull() &&
        StringValue::Get(input.inputs[0]).find('\0') != string::npos) {
      throw InvalidInputException("Invalid dataset name for lance_versions");
    }
    at = make_uniq<BoundAtClause>(Identifier("VERSION"),
                                  Value("branch:" + name));
  }
  auto target =
      kind == LanceVersionListKind::TAGS
          ? ResolveLanceTagTarget(context, input.inputs[0],
                                  LanceResolvePolicy::FALLBACK_TO_PATH)
          : ResolveLanceDataset(context, input.inputs[0],
                                LanceResolvePolicy::FALLBACK_TO_PATH, fn_name,
                                at.get());
  auto result = make_uniq<LanceVersionsBindData>(target.Reference(), kind);
  if (at) {
    string display_uri;
    result->branch_snapshot =
        target.GetOrOpenSnapshot(context, at.get(), display_uri, nullptr);
    if (!result->branch_snapshot) {
      throw IOException("Failed to open Lance branch" +
                        LanceFormatErrorSuffix());
    }
  }
  switch (kind) {
  case LanceVersionListKind::TAGS:
    return_types = {LogicalType::VARCHAR, LogicalType::BIGINT,
                    LogicalType::VARCHAR, LogicalType::TIMESTAMP_TZ,
                    LogicalType::TIMESTAMP_TZ};
    names = {"tag", "version", "branch", "created_at", "updated_at"};
    break;
  case LanceVersionListKind::BRANCHES:
    return_types = {
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::BIGINT,
        LogicalType::TIMESTAMP_TZ,
        LogicalType::BIGINT,
        LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR)};
    names = {"branch",     "parent_branch", "parent_version",
             "created_at", "manifest_size", "metadata"};
    break;
  case LanceVersionListKind::VERSIONS:
    return_types = {LogicalType::BIGINT, LogicalType::TIMESTAMP_TZ,
                    LogicalType::LIST(LogicalType::VARCHAR)};
    names = {"version", "timestamp", "tags"};
    break;
  }
  return std::move(result);
}

unique_ptr<FunctionData> LanceListVersionsBind(ClientContext &context,
                                               TableFunctionBindInput &input,
                                               vector<LogicalType> &types,
                                               vector<Identifier> &names) {
  return LanceVersionsBind(context, input, types, names,
                           LanceVersionListKind::VERSIONS, "lance_versions");
}

unique_ptr<FunctionData> LanceListTagsBind(ClientContext &context,
                                           TableFunctionBindInput &input,
                                           vector<LogicalType> &types,
                                           vector<Identifier> &names) {
  return LanceVersionsBind(context, input, types, names,
                           LanceVersionListKind::TAGS, "lance_tags");
}

unique_ptr<FunctionData> LanceListBranchesBind(ClientContext &context,
                                               TableFunctionBindInput &input,
                                               vector<LogicalType> &types,
                                               vector<Identifier> &names) {
  return LanceVersionsBind(context, input, types, names,
                           LanceVersionListKind::BRANCHES, "lance_branches");
}

unique_ptr<GlobalTableFunctionState>
LanceVersionsInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceVersionsBindData>();
  LanceInterruptScope interrupt_scope(context);
  auto state = make_uniq<LanceVersionsGlobalState>();
  LanceStringList tags = {};
  LanceDatasetHandle opened;
  bool rest = false;
  if (!bind_data.branch_snapshot) {
    auto &ref = bind_data.dataset_ref;
    auto target = bind_data.kind == LanceVersionListKind::TAGS && ref.is_table
                      ? ResolveLanceTagTarget(context, Value(ref.identifier),
                                              LanceResolvePolicy::STRICT)
                      : ref.Resolve(context);
    rest = target.table && target.table->IsNamespaceBacked() &&
           target.table->NamespaceConfig().IsRest();
    if (bind_data.kind == LanceVersionListKind::TAGS && rest &&
        TryLanceListManagedTableTags(context, target.table->NamespaceConfig(),
                                     tags)) {
      state->rows = LanceTagRows(tags);
      return std::move(state);
    }
    string display_uri;
    opened.reset(target.Open(context, display_uri));
    if (!opened) {
      throw IOException("Failed to open Lance dataset: " + display_uri +
                        LanceFormatErrorSuffix());
    }
  }
  auto dataset = bind_data.branch_snapshot ? bind_data.branch_snapshot->Handle()
                                           : opened.get();
  if (bind_data.kind == LanceVersionListKind::BRANCHES) {
    state->rows = LanceBranchRows(dataset);
  } else if (bind_data.kind == LanceVersionListKind::TAGS) {
    if (lance_dataset_list_tags(dataset, &tags) != 0) {
      throw IOException("Failed to read Lance tags" + LanceFormatErrorSuffix());
    }
    state->rows = LanceTagRows(tags);
  } else {
    const auto &columns = input.column_ids;
    auto requested = [&](VersionColumn column) {
      return std::find(columns.begin(), columns.end(), column) != columns.end();
    };
    // Keep the existing zero-offset hint on REST tables.
    const auto recent_count =
        rest && bind_data.has_offset ? 0 : bind_data.recent_count;
    LanceStringList versions = {};
    if (lance_dataset_list_versions(
            dataset, requested(VERSION_TIMESTAMP), requested(VERSION_TAGS),
            requested(VERSION_TIMESTAMP_NS), recent_count,
            rest ? 0 : bind_data.requested_version, &versions) != 0) {
      throw IOException("Failed to read Lance versions" +
                        LanceFormatErrorSuffix());
    }
    auto fields = LanceConsumeStringList(versions);
    idx_t pos = 0;
    while (pos < fields.size()) {
      if (fields.size() - pos < 4) {
        throw IOException("Malformed Lance versions row");
      }
      auto tag_count = std::stoull(fields[pos + 3]);
      if (tag_count > fields.size() - pos - 4) {
        throw IOException("Malformed Lance version tag count");
      }
      vector<Value> projected;
      for (auto column : columns) {
        projected.push_back(VersionColumnValue(column, fields, pos, tag_count));
      }
      state->rows.push_back(std::move(projected));
      pos += 4 + tag_count;
    }
  }
  return std::move(state);
}

void LanceVersionsFunc(ClientContext &, TableFunctionInput &data,
                       DataChunk &output) {
  auto &state = data.global_state->Cast<LanceVersionsGlobalState>();
  idx_t count = 0;
  while (state.offset < state.rows.size() && count < STANDARD_VECTOR_SIZE) {
    auto &row = state.rows[state.offset++];
    for (idx_t col = 0; col < row.size(); col++) {
      output.data[col].Append(row[col]);
    }
    count++;
  }
}

} // namespace

void LancePushdownVersionHistoryTopN(LogicalTopN &top) {
  if (top.orders.size() != 1 || top.orders[0].type != OrderType::DESCENDING ||
      top.limit == 0 ||
      top.offset > std::numeric_limits<idx_t>::max() - top.limit) {
    return;
  }
  const bool has_offset = top.offset != 0;
  const Expression *key = top.orders[0].expression.get();
  auto *node = top.children[0].get();
  while (node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    auto &project = node->Cast<LogicalProjection>();
    if (key->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
      return;
    }
    auto &ref = key->Cast<BoundColumnRefExpression>();
    // Preserve the first-page fast path. For later pages, pruning older
    // rows must not hide errors from projections evaluated below TopN.
    if (ref.Depth() != 0 || ref.Binding().table_index != project.table_index ||
        std::any_of(project.expressions.begin(), project.expressions.end(),
                    [has_offset](const auto &expr) {
                      return expr->IsVolatile() ||
                             (has_offset && expr->CanThrow());
                    })) {
      return;
    }
    key = &project.GetExpression(ref.Binding());
    node = node->children[0].get();
  }
  if (node->type != LogicalOperatorType::LOGICAL_GET ||
      key->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
    return;
  }
  auto &get = node->Cast<LogicalGet>();
  auto &ref = key->Cast<BoundColumnRefExpression>();
  if (get.function.bind != LanceListVersionsBind || !get.bind_data ||
      get.table_filters.HasFilters() || get.extra_info.sample_options ||
      get.source_ordinality != OrdinalityType::WITHOUT_ORDINALITY ||
      ref.Depth() != 0 || ref.Binding().table_index != get.table_index ||
      get.GetColumnIndex(ref.Binding()).GetPrimaryIndex() != VERSION_ID) {
    return;
  }
  // DuckDB still orders the prefix and skips the offset itself.
  auto &bind_data = get.bind_data->Cast<LanceVersionsBindData>();
  bind_data.recent_count = top.limit + top.offset;
  bind_data.has_offset = has_offset;
  // Rebinding the original SQL arguments would discard this optimizer hint.
  get.function.verify_serialization = false;
}

void RegisterLanceVersions(ExtensionLoader &loader) {
  TableFunction versions("lance_versions", {LogicalType::VARCHAR},
                         LanceVersionsFunc, LanceListVersionsBind,
                         LanceVersionsInitGlobal);
  versions.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
    options.Add("branch", LogicalType::VARCHAR);
  });
  versions.projection_pushdown = true;
  versions.pushdown_complex_filter = LanceVersionsPushdownFilter;
  versions.get_virtual_columns = LanceVersionsVirtualColumns;
  loader.RegisterFunction(versions);
  loader.RegisterFunction(TableFunction("lance_tags", {LogicalType::VARCHAR},
                                        LanceVersionsFunc, LanceListTagsBind,
                                        LanceVersionsInitGlobal));
  loader.RegisterFunction(
      TableFunction("lance_branches", {LogicalType::VARCHAR}, LanceVersionsFunc,
                    LanceListBranchesBind, LanceVersionsInitGlobal));
}

} // namespace duckdb
