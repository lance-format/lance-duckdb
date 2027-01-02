#include "lance_table_entry.hpp"
#include "lance_arrow_compat.hpp"
#include "lance_blob.hpp"
#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_write_fence.hpp"

#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/arrow/schema_metadata.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/constraints/not_null_constraint.hpp"
#include "duckdb/parser/expression/cast_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parsed_data/comment_on_column_info.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression_binder/constant_binder.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"
#include "duckdb/transaction/transaction_context.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

namespace duckdb {

static string LanceHexEncode(const string &bytes) {
  static constexpr char kHexDigits[] = "0123456789ABCDEF";
  string result;
  result.reserve(bytes.size() * 2);
  for (auto byte : bytes) {
    result.push_back(kHexDigits[(static_cast<uint8_t>(byte) >> 4) & 0x0F]);
    result.push_back(kHexDigits[static_cast<uint8_t>(byte) & 0x0F]);
  }
  return result;
}

static string LanceDefaultValueToSQL(const Value &value) {
  if (value.IsNull()) {
    return "NULL";
  }

  switch (value.type().id()) {
  case LogicalTypeId::DECIMAL:
  case LogicalTypeId::HUGEINT:
  case LogicalTypeId::UHUGEINT:
  case LogicalTypeId::UUID:
  case LogicalTypeId::TIME:
  case LogicalTypeId::TIME_NS:
  case LogicalTypeId::TIME_TZ:
  case LogicalTypeId::TIMESTAMP:
  case LogicalTypeId::TIMESTAMP_SEC:
  case LogicalTypeId::TIMESTAMP_MS:
  case LogicalTypeId::TIMESTAMP_NS:
  case LogicalTypeId::TIMESTAMP_TZ:
  case LogicalTypeId::TIMESTAMP_TZ_NS:
    // These values must reach Lance as text. Numeric literals can be parsed as
    // FLOAT64 and lose precision, while DuckDB type casts are not accepted by
    // every Lance expression parser. The output schema cast restores the
    // evaluated DuckDB type after parsing the exact text.
    return Value(value.ToString()).ToSQLString();
  case LogicalTypeId::LIST:
  case LogicalTypeId::ARRAY:
  case LogicalTypeId::MAP:
  case LogicalTypeId::STRUCT:
  case LogicalTypeId::UNION:
    return Value::NestedToSQLString(value, [](const Value &child) {
      return LanceDefaultValueToSQL(child);
    });
  default:
    return value.ToSQLString();
  }
}

static void RestoreColumnDefault(ClientContext &context,
                                 const ArrowSchema &field,
                                 ColumnDefinition &column) {
  ArrowSchemaMetadata metadata(field.metadata);
  auto sql = metadata.GetOption("duckdb_default_expr");
  if (sql.empty()) {
    return;
  }
  auto expressions = Parser(context).ParseExpressionList(sql);
  if (expressions.size() != 1) {
    throw InvalidInputException(
        "Lance column has an invalid stored DEFAULT expression");
  }
  column.SetDefaultValue(std::move(expressions[0]));
}

// lance_blob_ref and lance_blob_ingest produce a LANCE_BLOB_INPUT union
// resolved at the write boundary. A stored default is reparsed on every
// INSERT/UPDATE, so publishing one would bypass that boundary; docs/sql.md
// reserves URI inputs for DML values. SQL roundtrips rebuild the type as an
// unaliased UNION (possibly a single union_value() member), so the member
// contract is checked rather than the alias. ExpressionIterator stops at
// BOUND_LAMBDA: the lambda body lives in the function's bind data rather than
// in the expression tree, so descend into it the same way DuckDB's own
// bound-function stability checks do.
static void RejectLanceBlobInputInDefault(const Expression &expr) {
  if (LanceIsBlobInputVariant(expr.GetReturnType())) {
    throw InvalidInputException(
        "Lance stored DEFAULT cannot use URI inputs such as "
        "lance_blob_ref or lance_blob_ingest; they are a DML value "
        "contract");
  }
  if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
    const auto &function = expr.Cast<BoundFunctionExpression>();
    if (function.Function().HasBindLambdaCallback() && function.BindInfo()) {
      const auto lambda =
          function.BindInfo()->Cast<LambdaFunctionData>().GetLambdaExpression();
      if (lambda) {
        RejectLanceBlobInputInDefault(*lambda);
      }
    }
  }
  ExpressionIterator::EnumerateChildren(expr, [](const Expression &child) {
    RejectLanceBlobInputInDefault(child);
  });
}

// Stored defaults are reparsed by DuckDB when binding every INSERT, UPDATE and
// MERGE. Validate the exact text before publishing it, so an unbindable default
// cannot make the table unloadable or break subsequent DML.
static void
ValidateLanceStoredDefault(ClientContext &context, const string &catalog_name,
                           const vector<Identifier> &schema_path,
                           Identifier name, const LogicalType &type,
                           const string &default_sql,
                           unique_ptr<Expression> *out_bound = nullptr) {
  auto expressions = Parser(context).ParseExpressionList(default_sql);
  if (expressions.size() != 1 || !expressions[0]) {
    throw InvalidInputException(
        "Lance column has an invalid stored DEFAULT expression");
  }
  ColumnDefinition column(name, type, std::move(expressions[0]),
                          TableColumnType::STANDARD);
  auto default_binder = Binder::CreateBinder(context);
  vector<unique_ptr<Expression>> bound_defaults;
  default_binder->BindDefaultValue(column, bound_defaults, catalog_name,
                                   schema_path);
  if (bound_defaults.size() != 1 || !bound_defaults[0]) {
    throw InternalException(
        "DuckDB default binder returned an unexpected result");
  }
  RejectLanceBlobInputInDefault(*bound_defaults[0]);
  if (out_bound) {
    *out_bound = std::move(bound_defaults[0]);
  }
}

LanceTableSchema LanceTableSchema::FromArrow(ClientContext &context,
                                             ArrowSchema &schema,
                                             ArrowTableSchema &arrow_table) {
  LanceTableSchema result;
  auto coercion = LanceCoerceArrowSchemaForDuckDB(&schema);
  result.coerced_columns = std::move(coercion.storage_coerced_columns);
  result.json_columns = std::move(coercion.json_columns);
  ArrowTableFunction::PopulateArrowTableSchema(context, arrow_table, schema);
  result.physical_names = LanceArrowPhysicalFieldNames(schema);
  const auto names = arrow_table.GetNames();
  const auto types = arrow_table.GetTypes();
  if (names.size() != types.size()) {
    throw InternalException(
        "Arrow table schema returned mismatched names/types sizes");
  }
  for (idx_t i = 0; i < names.size(); i++) {
    auto &field = *schema.children[i];
    ColumnDefinition column(Identifier(names[i]), types[i]);
    RestoreColumnDefault(context, field, column);
    // COMMENT ON COLUMN stores the comment as Lance field metadata.
    auto comment = ArrowSchemaMetadata(field.metadata).GetOption("comment");
    if (!comment.empty()) {
      column.SetComment(Value(comment));
    }
    result.columns.AddColumn(std::move(column));
    result.blob_columns.push_back(LanceArrowFieldContainsBlob(field));
    // Only genuinely Blob v2 fields accept the LANCE_BLOB_INPUT write type.
    // Plain binary, legacy Blob, and Arrow extension-typed BLOB columns keep
    // DuckDB's ordinary BLOB cast path.
    if (types[i].id() == LogicalTypeId::BLOB) {
      ArrowSchemaMetadata metadata(field.metadata);
      auto extension = metadata.GetOption("ARROW:extension:name");
      if (StringUtil::CIEquals(extension, "lance.blob.v2")) {
        result.writable_blob_v2_columns.push_back(names[i]);
      }
    }
    if ((field.flags & ARROW_FLAG_NULLABLE) == 0) {
      result.constraints.push_back(
          make_uniq<NotNullConstraint>(LogicalIndex(i)));
    }
  }
  return result;
}

static void ReadTableArrowSchema(void *dataset, ArrowSchemaWrapper &root) {
  std::unique_ptr<void, decltype(&lance_free_schema)> handle(
      lance_get_schema(dataset), lance_free_schema);
  if (!handle) {
    auto error =
        LanceTakeCheckedError("Failed to get schema from Lance dataset");
    throw IOException("Failed to get schema from Lance dataset" +
                      LanceFormatErrorSuffix(error));
  }
  root.arrow_schema = {};
  if (lance_schema_to_arrow(handle.get(), &root.arrow_schema) != 0) {
    auto error = LanceTakeCheckedError(
        "Failed to export Lance schema to Arrow C Data Interface");
    throw InvalidInputException(
        "Failed to export Lance schema to Arrow C Data Interface" +
        LanceFormatErrorSuffix(error));
  }
}

LanceTableSchema LanceTableSchema::FromDataset(ClientContext &context,
                                               void *dataset) {
  ArrowSchemaWrapper root;
  ReadTableArrowSchema(dataset, root);
  ArrowTableSchema arrow_table;
  return FromArrow(context, root.arrow_schema, arrow_table);
}

// DuckDB may expose a physical field under a deduplicated Arrow name. Resolve
// on the mutation handle so an external schema change cannot shift an ordinal
// between lookup and use.
static string ResolveAlterColumn(ClientContext &context, void *dataset,
                                 Identifier name,
                                 const Identifier *new_name = nullptr,
                                 LogicalType *out_type = nullptr,
                                 bool *out_has_default_or_comment = nullptr) {
  if (out_has_default_or_comment) {
    *out_has_default_or_comment = false;
  }
  ArrowSchemaWrapper root;
  ReadTableArrowSchema(dataset, root);
  ArrowTableSchema arrow_table;
  auto live =
      LanceTableSchema::FromArrow(context, root.arrow_schema, arrow_table);
  auto index = live.columns.GetColumnIndex(name);
  if (index.index >= live.columns.LogicalColumnCount()) {
    // Quoted Lance paths such as "tags.l" are a documented schema-evolution
    // entry point. Keep their native path semantics and diagnostics unless the
    // caller needs a top-level column, in which case a dotted path would reach
    // a nested field whose metadata this extension never restores.
    if (!out_type && name.GetIdentifierName().find('.') != string::npos) {
      return name.GetIdentifierName();
    }
    throw BinderException("Column %s does not exist", name);
  }
  if (new_name) {
    auto destination = *new_name;
    auto existing = live.columns.GetColumnIndex(destination);
    if (existing.index < live.columns.LogicalColumnCount() &&
        existing != index) {
      throw CatalogException("Column with name %s already exists", *new_name);
    }
  }
  if (out_type) {
    *out_type = live.columns.GetColumn(LogicalIndex(index.index)).Type();
  }
  if (out_has_default_or_comment) {
    auto &live_column = live.columns.GetColumn(LogicalIndex(index.index));
    *out_has_default_or_comment =
        live_column.HasDefaultValue() || !live_column.Comment().IsNull();
  }
  string physical = root.arrow_schema.children[index.index]->name;
  if (physical.find_first_of(".`") != string::npos || physical == "*") {
    return KeywordHelper::WriteQuotedAndEscaped(physical, '`');
  }
  return physical;
}

LanceTableEntry::LanceTableEntry(Catalog &catalog, SchemaCatalogEntry &schema,
                                 CreateTableInfo &info, string dataset_uri)
    : TableCatalogEntry(catalog, schema, info),
      columns(std::move(info.columns)), dataset_uri(std::move(dataset_uri)) {
  timestamp = 0;
}

static string
LanceNamespaceDisplayUri(const LanceNamespaceTableConfig &config) {
  if (!config.display_uri.empty()) {
    return config.display_uri;
  }
  if (config.IsDirectory()) {
    return LanceDirectoryNamespaceDatasetUri(config);
  }
  return config.endpoint + "/" + config.table_id;
}

LanceTableEntry::LanceTableEntry(Catalog &catalog, SchemaCatalogEntry &schema,
                                 CreateTableInfo &info,
                                 LanceNamespaceTableConfig config,
                                 shared_ptr<LanceDatasetCacheEntry> historical)
    : TableCatalogEntry(catalog, schema, info),
      columns(std::move(info.columns)),
      dataset_uri(LanceNamespaceDisplayUri(config)),
      namespace_config(make_uniq<LanceNamespaceTableConfig>(std::move(config))),
      historical_dataset(std::move(historical)) {
  timestamp = 0;
}

void LanceTableSchema::LoadTableComment(void *dataset) {
  size_t len = 0;
  auto *value = lance_dataset_get_table_metadata(dataset, "comment", &len);
  if (value) {
    comment = Value(len == 0 ? string() : string(value, len));
    return;
  }
  auto error = LanceTakeCheckedError("Failed to read Lance table comment");
  if (error.code != 0) {
    throw IOException("Failed to read Lance table comment" +
                      LanceFormatErrorSuffix(error));
  }
}

// Interprets `dataset`'s schema as a catalog entry for `base`'s name and
// location. Does not take ownership of the handle.
static unique_ptr<LanceTableEntry> BuildLanceTableEntryFromDataset(
    ClientContext &context, const LanceTableEntry &base, bool internal,
    void *dataset,
    LanceTableSchema::Reader read_schema = LanceTableSchema::FromDataset) {
  auto &catalog = base.catalog;
  auto &schema = base.schema;

  CreateTableInfo create_info(schema, base.name);
  create_info.internal = internal;
  create_info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;

  auto live = read_schema(context, dataset);
  live.LoadTableComment(dataset);
  create_info.comment = live.comment;
  create_info.columns = std::move(live.columns);
  create_info.constraints = std::move(live.constraints);

  unique_ptr<LanceTableEntry> entry;
  if (base.IsNamespaceBacked()) {
    entry = make_uniq<LanceTableEntry>(catalog, schema, create_info,
                                       base.NamespaceConfig());
  } else {
    entry = make_uniq<LanceTableEntry>(catalog, schema, create_info,
                                       base.DatasetUri());
  }
  entry->SetCoercedColumnNames(std::move(live.coerced_columns));
  entry->SetPhysicalColumnNames(std::move(live.physical_names));
  entry->SetJsonColumnNames(std::move(live.json_columns));
  entry->SetBlobColumns(std::move(live.blob_columns));
  entry->SetWritableBlobV2Columns(std::move(live.writable_blob_v2_columns));
  return entry;
}

static unique_ptr<CatalogEntry> BuildUpdatedLanceTableEntry(
    ClientContext &context, const LanceTableEntry &base, bool internal,
    LanceTableSchema::Reader read_schema = LanceTableSchema::FromDataset) {
  string display_uri;
  LanceDatasetHandle dataset(
      LanceOpenDatasetForTable(context, base, display_uri));
  if (!dataset) {
    auto error = LanceTakeCheckedError("Failed to open Lance dataset");
    throw IOException("Failed to open Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix(error));
  }
  auto entry = BuildLanceTableEntryFromDataset(context, base, internal,
                                               dataset.get(), read_schema);
  return unique_ptr_cast<LanceTableEntry, CatalogEntry>(std::move(entry));
}

static void ValidateAlterColumnTypeTarget(const LogicalType &type) {
  switch (type.id()) {
  case LogicalTypeId::BOOLEAN:
  case LogicalTypeId::TINYINT:
  case LogicalTypeId::UTINYINT:
  case LogicalTypeId::SMALLINT:
  case LogicalTypeId::USMALLINT:
  case LogicalTypeId::INTEGER:
  case LogicalTypeId::UINTEGER:
  case LogicalTypeId::BIGINT:
  case LogicalTypeId::UBIGINT:
  case LogicalTypeId::FLOAT:
  case LogicalTypeId::DOUBLE:
  case LogicalTypeId::DATE:
  case LogicalTypeId::TIME:
  case LogicalTypeId::TIMESTAMP:
  case LogicalTypeId::TIMESTAMP_TZ:
  case LogicalTypeId::VARCHAR:
  case LogicalTypeId::BLOB:
  case LogicalTypeId::ARRAY:
    return;
  default:
    break;
  }
  throw NotImplementedException(
      "Lance ALTER COLUMN TYPE only supports a limited set of DuckDB types "
      "(BOOLEAN, integer/floating, DATE/TIME/TIMESTAMP, VARCHAR, BLOB, "
      "ARRAY).");
}

static bool IsImplicitCastUsingExpression(const ParsedExpression &expr,
                                          const string &column_name,
                                          const LogicalType &target_type) {
  if (expr.GetExpressionClass() != ExpressionClass::CAST) {
    return false;
  }
  auto &cast_expr = expr.Cast<CastExpression>();
  if (cast_expr.IsTryCast()) {
    return false;
  }

  LogicalType expression_cast_type;
  try {
    expression_cast_type = UnboundType::TryDefaultBind(cast_expr.TargetType());
  } catch (...) {
    return false;
  }
  if (expression_cast_type != target_type) {
    return false;
  }
  if (cast_expr.Child().GetExpressionClass() != ExpressionClass::COLUMN_REF) {
    return false;
  }
  auto &col_ref = cast_expr.Child().Cast<ColumnRefExpression>();
  if (col_ref.ColumnNames().empty()) {
    return false;
  }
  // Accept qualified references and match the leaf name against target column.
  return col_ref.ColumnNames().back() == column_name;
}

unique_ptr<CatalogEntry>
LanceTableEntry::Rebuild(ClientContext &context,
                         LanceTableSchema::Reader read_schema) const {
  if (IsHistorical()) {
    throw InternalException("A historical Lance table version is read-only");
  }
  return BuildUpdatedLanceTableEntry(context, *this, internal, read_schema);
}

struct TimestampCutoff {
  int64_t micros;
  uint16_t submicro_nanos;
};

static TimestampCutoff GetTimestampCutoff(ClientContext &context,
                                          const Value &value) {
  const auto type = value.type().id();
  if ((type == LogicalTypeId::TIMESTAMP_NS ||
       type == LogicalTypeId::TIMESTAMP_TZ_NS) &&
      timestamp_ns_t(value.GetValueUnsafe<int64_t>()).IsFinite()) {
    const auto nanos = value.GetValueUnsafe<int64_t>();
    auto micros = nanos / Interval::NANOS_PER_MICRO;
    auto remainder = nanos % Interval::NANOS_PER_MICRO;
    if (type == LogicalTypeId::TIMESTAMP_NS) {
      // DuckDB converts the whole local microseconds in the session's zone
      // before adding back the signed nanosecond remainder.
      micros = Value::TIMESTAMP(timestamp_t(micros))
                   .CastAs(context, LogicalType::TIMESTAMP_TZ)
                   .GetValueUnsafe<int64_t>();
    }
    if (remainder < 0) {
      --micros;
      remainder += Interval::NANOS_PER_MICRO;
    }
    return {micros, NumericCast<uint16_t>(remainder)};
  }
  return {value.CastAs(context, LogicalType::TIMESTAMP_TZ)
              .GetValueUnsafe<int64_t>(),
          0};
}

const string *LanceTableEntry::NamedAtReference(const BoundAtClause &at) {
  const auto &value = at.GetValue();
  if (StringUtil::CIEquals(at.Unit().GetIdentifierName(), "VERSION") &&
      !value.IsNull() && value.type().id() == LogicalTypeId::VARCHAR) {
    const auto &reference = StringValue::Get(value);
    if (StringUtil::StartsWith(reference, "tag:") ||
        StringUtil::StartsWith(reference, "branch:")) {
      return &reference;
    }
  }
  return nullptr;
}

bool LanceTableEntry::IsNumericAtVersion(const BoundAtClause &at) {
  return StringUtil::CIEquals(at.Unit().GetIdentifierName(), "VERSION") &&
         !NamedAtReference(at);
}

idx_t LanceTableEntry::ParseNumericAtVersion(const BoundAtClause &at) {
  return LanceParseNumericVersion(at.GetValue(), "AT (VERSION => ...)");
}

// The dataset version an AT clause names. VERSION is a Lance manifest version;
// TIMESTAMP is the newest version committed at or before it. For TIMESTAMP,
// also return the dataset handle whose manifests supplied that version.
static uint64_t ResolveAtClauseVersion(
    ClientContext &context, const LanceTableEntry &table,
    const BoundAtClause &at,
    shared_ptr<LanceDatasetCacheEntry> &out_timestamp_dataset,
    string &out_display_uri) {
  if (LanceTableEntry::IsNumericAtVersion(at)) {
    return LanceTableEntry::ParseNumericAtVersion(at);
  }
  const auto &value = at.GetValue();
  if (!StringUtil::CIEquals(at.Unit().GetIdentifierName(), "TIMESTAMP")) {
    throw BinderException("Lance tables support AT (VERSION => ...) and "
                          "AT (TIMESTAMP => ...), not AT (%s => ...)",
                          at.Unit().GetIdentifierName());
  }
  if (value.IsNull()) {
    throw BinderException("AT (TIMESTAMP => ...) requires a non-NULL value");
  }

  const auto cutoff = GetTimestampCutoff(context, value);
  out_timestamp_dataset =
      LanceGetOrOpenDatasetEntryForTable(context, table, out_display_uri);
  if (!out_timestamp_dataset || !out_timestamp_dataset->Handle()) {
    throw IOException("Failed to open Lance dataset: " + out_display_uri +
                      LanceFormatErrorSuffix());
  }
  uint64_t version = 0;
  const bool directory =
      table.IsNamespaceBacked() && table.NamespaceConfig().IsDirectory();
  auto rc = lance_dataset_version_at_timestamp(
      out_timestamp_dataset->Handle(), cutoff.micros, cutoff.submicro_nanos,
      directory, &version);
  if (rc < 0) {
    throw IOException("Failed to resolve the Lance version at " +
                      value.ToString() + ": " + out_display_uri +
                      LanceFormatErrorSuffix());
  }
  if (rc > 0) {
    throw BinderException(
        "Lance table %s has no version at or before %s: its first version "
        "is newer",
        table.name, value.ToString());
  }
  return version;
}

static shared_ptr<LanceDatasetCacheEntry>
OpenAtClauseDataset(ClientContext &context, const LanceTableEntry &table,
                    const BoundAtClause &at,
                    const string &expected_managed_uri) {
  if (auto reference = LanceTableEntry::NamedAtReference(at)) {
    return LanceGetNamedSnapshotForTable(context, table, *reference);
  }
  shared_ptr<LanceDatasetCacheEntry> timestamp_dataset;
  string display_uri;
  auto version = ResolveAtClauseVersion(context, table, at, timestamp_dataset,
                                        display_uri);
  void *dataset = nullptr;
  if (timestamp_dataset) {
    auto handle = timestamp_dataset->Handle();
    uint64_t bound_version;
    if (lance_dataset_version(handle, &bound_version) < 0) {
      throw IOException("Failed to read the bound Lance version: " +
                        display_uri + LanceFormatErrorSuffix());
    }
    if (version == bound_version) {
      return timestamp_dataset;
    }
    if (lance_dataset_checkout_version(handle, version, &dataset) < 0) {
      dataset = nullptr;
    }
  } else {
    dataset = LanceOpenDatasetForTableAtVersion(
        context, table, version, display_uri, expected_managed_uri);
  }
  if (!dataset) {
    throw IOException("Failed to open version " + to_string(version) +
                      " of Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }
  return make_shared_ptr<LanceDatasetCacheEntry>(LanceDatasetHandle(dataset),
                                                 display_uri);
}

unique_ptr<LanceTableEntry>
LanceTableEntry::AtClause(ClientContext &context, const BoundAtClause &at,
                          const string &expected_managed_uri) const {
  auto pinned = OpenAtClauseDataset(context, *this, at, expected_managed_uri);
  auto entry = BuildLanceTableEntryFromDataset(context, *this, internal,
                                               pinned->Handle());
  entry->historical_dataset = std::move(pinned);
  return entry;
}

unique_ptr<CatalogEntry> LanceTableEntry::AlterEntry(ClientContext &context,
                                                     AlterInfo &info) {
  if (IsHistorical()) {
    throw InternalException("A historical Lance table version is read-only");
  }
  if (!context.transaction.IsAutoCommit()) {
    throw NotImplementedException(
        "Lance DDL does not support explicit transactions yet");
  }
  if (!context.ActiveQueryIsLastStatement() &&
      info.type == AlterType::ALTER_TABLE &&
      info.Cast<AlterTableInfo>().alter_table_type ==
          AlterTableType::ADD_COLUMN) {
    // DuckDB runs expanded statements in one transaction. Lance publishes the
    // added field immediately and cannot roll it back if a later step fails.
    throw NotImplementedException("Lance ADD COLUMN cannot run before another "
                                  "step of the same statement");
  }

  // ADD COLUMN with an expression and ALTER COLUMN TYPE rewrite fragment data
  // files before publishing the new manifest, so destructive cleanup must not
  // interleave with the DDL.
  auto cache_key = LanceBuildDatasetCacheKeyForTable(context, *this);
  auto write_ticket = LanceAcquireWriteTicket(
      context, cache_key, true, LanceFencePhysicalUriForTable(context, *this));

  string display_uri;
  std::unique_ptr<void, decltype(&lance_close_dataset)> dataset(
      LanceOpenDatasetForTable(context, *this, display_uri),
      lance_close_dataset);
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }

  auto finish_alter = [&](int32_t status, const char *operation) {
    auto error = LanceFinishPublication(context, cache_key, status);
    if (!error.empty()) {
      LanceThrowPublicationError(context, operation + display_uri + error);
    }
  };
  switch (info.type) {
  case AlterType::ALTER_TABLE: {
    auto &alter = info.Cast<AlterTableInfo>();
    switch (alter.alter_table_type) {
    case AlterTableType::ADD_COLUMN: {
      auto &add = info.Cast<AddColumnInfo>();
      vector<string> names{add.new_column.Name().GetIdentifierName()};
      vector<LogicalType> types{add.new_column.Type()};

      ArrowSchemaWrapper new_schema_root;
      memset(&new_schema_root.arrow_schema, 0,
             sizeof(new_schema_root.arrow_schema));
      auto props = context.GetClientProperties();
      ArrowConverter::ToArrowSchema(&new_schema_root.arrow_schema, types, names,
                                    props);
      LanceNormalizeArrowListFieldNames(&new_schema_root.arrow_schema);

      vector<string> expressions;
      const bool has_default = add.new_column.HasDefaultValue();
      string default_sql;
      if (has_default) {
        default_sql = add.new_column.DefaultValue().ToString();
        unique_ptr<Expression> validated_default;
        ValidateLanceStoredDefault(
            context, catalog.GetName().GetIdentifierName(),
            schema.GetSchemaPath(), add.new_column.Name(), types[0],
            default_sql, &validated_default);

        if (types[0].id() == LogicalTypeId::BLOB) {
          // Lance's DataFusion planner has no BLOB type. Fold the DuckDB
          // default with the native binder/evaluator, then hand the exact
          // bytes to the existing expression path as a hex literal. Only
          // constant-foldable BLOB defaults are supported: URI ingestion is
          // a DML value contract, not a stored default.
          auto &bound_default = *validated_default;
          if (!bound_default.IsFoldable() || bound_default.IsVolatile()) {
            throw NotImplementedException(
                "ALTER TABLE ADD COLUMN BLOB DEFAULT only supports "
                "constant-foldable values, not columns or volatile "
                "functions");
          }
          Value default_value;
          if (!ExpressionExecutor::TryEvaluateScalar(context, bound_default,
                                                     default_value)) {
            throw NotImplementedException(
                "ALTER TABLE ADD COLUMN BLOB DEFAULT could not be folded to "
                "a constant value");
          }
          if (default_value.IsNull()) {
            expressions.push_back("NULL");
          } else {
            auto bytes = default_value.GetValueUnsafe<string_t>().GetString();
            expressions.push_back("X'" + LanceHexEncode(bytes) + "'");
          }
        } else {
          auto &bound_default = *validated_default;
          if (bound_default.IsFoldable() && !bound_default.IsVolatile()) {
            Value default_value;
            if (!ExpressionExecutor::TryEvaluateScalar(context, bound_default,
                                                       default_value)) {
              throw BinderException(
                  "ALTER TABLE ADD COLUMN DEFAULT could not be folded to "
                  "a constant value");
            }
            // Evaluate constant defaults with DuckDB's target-type binder so
            // backfilled rows use the same value as later INSERT defaults.
            expressions.push_back(LanceDefaultValueToSQL(default_value));
          } else {
            expressions.push_back(default_sql);
          }
        }
      }
      vector<const char *> expr_ptrs;
      expr_ptrs.reserve(expressions.size());
      for (auto &e : expressions) {
        expr_ptrs.push_back(e.c_str());
      }
      auto blob_flags = LanceBlobFlagsForTypes(types);

      // Publish the DuckDB default with the new field itself: the native schema
      // change is the only commit, so no version ever exposes the column
      // without its default. Keep the serialized metadata alive until the FFI
      // call has imported it.
      LanceArrowFieldMetadataOverride metadata_override;
      if (has_default) {
        metadata_override.Set(*new_schema_root.arrow_schema.children[0],
                              "duckdb_default_expr", default_sql);
      }

      auto rc = lance_dataset_add_columns(
          dataset.get(), &new_schema_root.arrow_schema,
          expr_ptrs.empty() ? nullptr : expr_ptrs.data(), expr_ptrs.size(), 0,
          blob_flags.empty() ? nullptr : blob_flags.data(), blob_flags.size());
      finish_alter(rc, "Failed to add column to Lance dataset: ");

      break;
    }
    case AlterTableType::REMOVE_COLUMN: {
      auto &drop = info.Cast<RemoveColumnInfo>();
      if (drop.if_column_exists && !ColumnExists(drop.removed_column)) {
        return nullptr;
      }
      const char *cols[1] = {drop.removed_column.c_str()};
      auto rc = lance_dataset_drop_columns(dataset.get(), cols, 1);
      finish_alter(rc, "Failed to drop column from Lance dataset: ");
      break;
    }
    case AlterTableType::RENAME_COLUMN: {
      auto &rename = info.Cast<RenameColumnInfo>();
      auto column = ResolveAlterColumn(context, dataset.get(), rename.old_name,
                                       &rename.new_name);
      auto rc = lance_dataset_alter_columns_rename(
          dataset.get(), column.c_str(), rename.new_name.c_str());
      finish_alter(rc, "Failed to rename column in Lance dataset: ");
      break;
    }
    case AlterTableType::ALTER_COLUMN_TYPE: {
      auto &cast = info.Cast<ChangeColumnTypeInfo>();
      if (cast.column_path.size() != 1) {
        throw NotImplementedException(
            "Lance ALTER COLUMN does not support nested field paths");
      }
      ValidateAlterColumnTypeTarget(cast.target_type);
      if (!cast.expression ||
          !IsImplicitCastUsingExpression(
              *cast.expression, cast.GetColumnName().GetIdentifierName(),
              cast.target_type)) {
        throw NotImplementedException(
            "Lance ALTER COLUMN TYPE only supports implicit USING (i.e., a "
            "simple CAST of the original column)");
      }

      bool has_default_or_comment = false;
      auto column =
          ResolveAlterColumn(context, dataset.get(), cast.GetColumnName(),
                             nullptr, nullptr, &has_default_or_comment);
      // Lance's cast rebuilds the field with only its primary-key metadata, so
      // the stored DEFAULT and comment would disappear in this publication.
      if (has_default_or_comment) {
        throw NotImplementedException(
            "Lance ALTER COLUMN TYPE cannot preserve the DEFAULT or comment of "
            "column %s; remove them first (ALTER COLUMN ... DROP DEFAULT, "
            "COMMENT ON COLUMN ... IS NULL), change the type, then set them "
            "again",
            cast.GetColumnName());
      }
      ArrowSchemaWrapper new_type_schema;
      memset(&new_type_schema.arrow_schema, 0,
             sizeof(new_type_schema.arrow_schema));
      auto props = context.GetClientProperties();
      ArrowConverter::ToArrowSchema(&new_type_schema.arrow_schema,
                                    {cast.target_type}, {column}, props);
      LanceNormalizeArrowListFieldNames(&new_type_schema.arrow_schema);

      auto rc = lance_dataset_alter_columns_cast(dataset.get(), column.c_str(),
                                                 &new_type_schema.arrow_schema);
      finish_alter(rc, "Failed to change column type in Lance dataset: ");
      break;
    }
    case AlterTableType::SET_NOT_NULL: {
      auto &nn = info.Cast<SetNotNullInfo>();
      if (nn.column_path.size() != 1) {
        throw NotImplementedException(
            "Lance ALTER COLUMN does not support nested field paths");
      }
      auto column =
          ResolveAlterColumn(context, dataset.get(), nn.column_path[0]);
      auto rc = lance_dataset_alter_columns_set_nullable(dataset.get(),
                                                         column.c_str(), 0);
      finish_alter(rc, "Failed to set NOT NULL in Lance dataset: ");
      break;
    }
    case AlterTableType::DROP_NOT_NULL: {
      auto &nn = info.Cast<DropNotNullInfo>();
      if (nn.column_path.size() != 1) {
        throw NotImplementedException(
            "Lance ALTER COLUMN does not support nested field paths");
      }
      auto column =
          ResolveAlterColumn(context, dataset.get(), nn.column_path[0]);
      auto rc = lance_dataset_alter_columns_set_nullable(dataset.get(),
                                                         column.c_str(), 1);
      finish_alter(rc, "Failed to drop NOT NULL in Lance dataset: ");
      break;
    }
    case AlterTableType::SET_DEFAULT: {
      auto &set_default = info.Cast<SetDefaultInfo>();
      if (set_default.column_path.size() != 1) {
        throw NotImplementedException(
            "Lance ALTER COLUMN does not support nested field paths");
      }
      LogicalType column_type;
      auto column =
          ResolveAlterColumn(context, dataset.get(), set_default.column_path[0],
                             nullptr, &column_type);
      string default_sql;
      const char *default_ptr = nullptr;
      if (set_default.expression) {
        default_sql = set_default.expression->ToString();
        ValidateLanceStoredDefault(
            context, catalog.GetName().GetIdentifierName(),
            schema.GetSchemaPath(), set_default.column_path[0], column_type,
            default_sql);
        default_ptr = default_sql.c_str();
      }
      auto rc = lance_dataset_update_field_metadata(
          dataset.get(), column.c_str(), "duckdb_default_expr", default_ptr);
      finish_alter(rc, "Failed to update column default in Lance dataset: ");
      break;
    }
    case AlterTableType::SET_TABLE_OPTIONS: {
      auto &set_options = info.Cast<SetTableOptionsInfo>();
      auto binder = Binder::CreateBinder(context);
      ConstantBinder expr_binder(*binder, context, "ALTER TABLE SET");

      vector<string> owned_keys;
      vector<string> owned_values;
      owned_keys.reserve(set_options.table_options.size());
      owned_values.reserve(set_options.table_options.size());

      for (auto &entry : set_options.table_options) {
        const auto &key = entry.first;
        if (key.empty()) {
          throw InvalidInputException("Table option key cannot be empty");
        }
        if (!entry.second) {
          throw InvalidInputException(
              "Table option '%s' requires a non-NULL value; use ALTER TABLE "
              "... RESET to remove it",
              key);
        }
        if (entry.second->HasParameter()) {
          throw NotImplementedException(
              "Parameters are not supported in ALTER TABLE ... SET (...)");
        }
        auto expr_copy = entry.second->Copy();
        auto bound_expr = expr_binder.Bind(expr_copy);
        if (!bound_expr->IsFoldable() || bound_expr->IsVolatile()) {
          throw BinderException(
              "Table option '%s' must be a constant expression", key);
        }
        auto val = ExpressionExecutor::EvaluateScalar(context, *bound_expr);
        if (val.IsNull()) {
          throw InvalidInputException(
              "Table option '%s' cannot be NULL; use ALTER TABLE ... RESET to "
              "remove it",
              key);
        }
        owned_keys.push_back(key);
        owned_values.push_back(
            StringValue::Get(val.DefaultCastAs(LogicalType::VARCHAR)));
      }

      vector<const char *> key_ptrs;
      vector<size_t> key_lens;
      vector<const char *> val_ptrs;
      vector<size_t> val_lens;
      key_ptrs.reserve(owned_keys.size());
      key_lens.reserve(owned_keys.size());
      val_ptrs.reserve(owned_values.size());
      val_lens.reserve(owned_values.size());
      for (idx_t i = 0; i < owned_keys.size(); i++) {
        key_ptrs.push_back(owned_keys[i].data());
        key_lens.push_back(owned_keys[i].size());
        val_ptrs.push_back(owned_values[i].data());
        val_lens.push_back(owned_values[i].size());
      }

      LanceInterruptScope interrupt_scope(context);
      auto rc = lance_dataset_update_config_batch(
          dataset.get(), key_ptrs.empty() ? nullptr : key_ptrs.data(),
          key_lens.empty() ? nullptr : key_lens.data(),
          val_ptrs.empty() ? nullptr : val_ptrs.data(),
          val_lens.empty() ? nullptr : val_lens.data(), key_ptrs.size());
      finish_alter(rc, "Failed to update Lance dataset config: ");
      break;
    }
    case AlterTableType::RESET_TABLE_OPTIONS: {
      auto &reset_options = info.Cast<ResetTableOptionsInfo>();
      vector<string> owned_keys;
      owned_keys.reserve(reset_options.table_options.size());

      for (const auto &option : reset_options.table_options) {
        const auto &key = option.GetIdentifierName();
        if (key.empty()) {
          throw InvalidInputException("Table option key cannot be empty");
        }
        owned_keys.push_back(key);
      }

      vector<const char *> key_ptrs;
      vector<size_t> key_lens;
      vector<const char *> val_ptrs(owned_keys.size(), nullptr);
      vector<size_t> val_lens(owned_keys.size(), 0);
      key_ptrs.reserve(owned_keys.size());
      key_lens.reserve(owned_keys.size());
      for (const auto &key : owned_keys) {
        key_ptrs.push_back(key.data());
        key_lens.push_back(key.size());
      }

      LanceInterruptScope interrupt_scope(context);
      auto rc = lance_dataset_update_config_batch(
          dataset.get(), key_ptrs.empty() ? nullptr : key_ptrs.data(),
          key_lens.empty() ? nullptr : key_lens.data(),
          val_ptrs.empty() ? nullptr : val_ptrs.data(),
          val_lens.empty() ? nullptr : val_lens.data(), key_ptrs.size());
      finish_alter(rc, "Failed to reset Lance dataset config: ");
      break;
    }
    default:
      throw NotImplementedException(
          "ALTER TABLE operation not supported for Lance tables");
    }
    break;
  }
  case AlterType::SET_COLUMN_COMMENT: {
    auto &comment = info.Cast<SetColumnCommentInfo>();
    const char *comment_ptr = nullptr;
    string comment_str;
    if (!comment.comment_value.IsNull()) {
      comment_str = comment.comment_value.DefaultCastAs(LogicalType::VARCHAR)
                        .GetValue<string>();
      comment_ptr = comment_str.c_str();
    }
    auto column =
        ResolveAlterColumn(context, dataset.get(), comment.column_name);
    auto rc = lance_dataset_update_field_metadata(dataset.get(), column.c_str(),
                                                  "comment", comment_ptr);
    finish_alter(rc, "Failed to update column comment in Lance dataset: ");
    break;
  }
  default:
    throw NotImplementedException("ALTER is not supported for Lance tables");
  }

  dataset.reset();
  return BuildUpdatedLanceTableEntry(context, *this, internal);
}

unique_ptr<CatalogEntry> LanceTableEntry::Copy(ClientContext &context) const {
  (void)context;
  auto &catalog = this->catalog;
  auto &schema = this->schema;
  auto create_info = make_uniq<CreateTableInfo>(schema, name);
  create_info->temporary = temporary;
  create_info->internal = internal;
  create_info->comment = comment;
  create_info->tags = tags;
  create_info->columns = columns.Copy();
  for (auto &c : constraints) {
    create_info->constraints.push_back(c->Copy());
  }
  unique_ptr<LanceTableEntry> copy;
  if (IsNamespaceBacked()) {
    copy = make_uniq<LanceTableEntry>(catalog, schema, *create_info,
                                      NamespaceConfig());
  } else {
    copy =
        make_uniq<LanceTableEntry>(catalog, schema, *create_info, dataset_uri);
  }
  copy->SetCoercedColumnNames(coerced_column_names);
  copy->SetPhysicalColumnNames(physical_column_names);
  copy->SetJsonColumnNames(json_column_names);
  copy->SetBlobColumns(blob_column_flags);
  copy->SetWritableBlobV2Columns(writable_blob_v2_columns);
  copy->historical_dataset = historical_dataset;
  return unique_ptr_cast<LanceTableEntry, CatalogEntry>(std::move(copy));
}

const string &LanceTableEntry::PhysicalColumnName(idx_t index) const {
  if (index >= physical_column_names.size()) {
    throw InternalException("Lance column index %llu has no physical field",
                            static_cast<unsigned long long>(index));
  }
  return physical_column_names[index];
}

bool LanceTableEntry::IsCoercedColumn(const string &name) const {
  for (const auto &coerced_column : coerced_column_names) {
    if (coerced_column == name) {
      return true;
    }
  }
  return false;
}

bool LanceTableEntry::IsJsonColumn(const string &name) const {
  for (const auto &json_column : json_column_names) {
    if (json_column == name) {
      return true;
    }
  }
  return false;
}

bool LanceTableEntry::IsWritableBlobV2Column(
    const ColumnDefinition &column) const {
  if (column.Type().id() != LogicalTypeId::BLOB) {
    return false;
  }
  auto name = column.Name().GetIdentifierName();
  return std::find(writable_blob_v2_columns.begin(),
                   writable_blob_v2_columns.end(),
                   name) != writable_blob_v2_columns.end();
}

LogicalType LanceTableEntry::GetExpectedTypeForInsert(
    const ColumnDefinition &column) const {
  if (IsWritableBlobV2Column(column)) {
    return LanceBlobInputType();
  }
  return TableCatalogEntry::GetExpectedTypeForInsert(column);
}

unique_ptr<Expression> LanceTableEntry::GetDefaultExpressionForColumn(
    ClientContext &context, const LogicalType &input_type,
    const LogicalType &result_type, ColumnBinding binding,
    const Expression &constant_value) const {
  if (result_type.id() == LogicalTypeId::BLOB && LanceIsBlobInput(input_type)) {
    // The value is already the Blob write input; casting it back to the
    // declared BLOB read type would lose bytes/reference/ingest intent on
    // DEFAULT and omitted-column paths.
    return make_uniq<BoundColumnRefExpression>(input_type, binding);
  }
  return TableCatalogEntry::GetDefaultExpressionForColumn(
      context, input_type, result_type, binding, constant_value);
}

// Collect the logical column indexes carrying NOT NULL constraints. Both the
// entry side (constraints built from Arrow flags during discovery/rebuild)
// and the live side (Arrow flags of the coerced schema) are produced by the
// same population pipeline, so the resulting index sets are comparable.
static vector<idx_t> NotNullIndexesFromConstraints(
    const vector<unique_ptr<Constraint>> &constraints) {
  vector<idx_t> indexes;
  for (auto &constraint : constraints) {
    if (constraint->type == ConstraintType::NOT_NULL) {
      indexes.push_back(constraint->Cast<NotNullConstraint>().index.index);
    }
  }
  std::sort(indexes.begin(), indexes.end());
  return indexes;
}

// External writers can evolve the dataset schema behind this catalog entry
// (same-connection ALTERs rebuild the entry via AlterEntry, but external
// commits do not). DuckDB binds column ids against this entry's columns
// while scans and writers resolve state through the live dataset schema;
// serving a mismatched pair would mislabel columns, read the wrong fields,
// or apply stale write gates. Fail closed instead: replace the stale entry
// in the metadata cache, retaining the old generation for executing queries,
// so the next access serves the entry rebuilt from the current schema, and
// surface an explicit error for this statement.
//
// The comparison covers, beyond top-level names/types:
// - the coerced-column state: Arrow types that the reader-boundary layer
//   maps to the same DuckDB type (e.g. float16 and float32 both surface as
//   FLOAT) are indistinguishable by name/type, yet the entry's
//   coerced-column list gates writes (INSERT/UPDATE/MERGE reject coerced
//   columns);
// - the JSON-column list: JSON and plain VARCHAR share the same DuckDB type,
//   while catalog entries and query plan bindings must carry the same logical
//   identity;
// - the nullability state: external ALTER SET/DROP NOT NULL changes only
//   the Arrow flags, which the entry mirrors as NOT NULL constraints;
// - stored defaults, which native INSERT/UPDATE binding reads from this entry.
// All compared states come from the same population pipeline over the
// (entry-build vs live) schema, so the comparison is exact.
bool LanceTableEntry::MatchesLiveSchemaState(
    const LanceTableSchema &live) const {
  if (columns.LogicalColumnCount() != live.columns.LogicalColumnCount() ||
      CoercedColumnNames() != live.coerced_columns ||
      physical_column_names != live.physical_names ||
      json_column_names != live.json_columns ||
      writable_blob_v2_columns != live.writable_blob_v2_columns ||
      NotNullIndexesFromConstraints(constraints) !=
          NotNullIndexesFromConstraints(live.constraints)) {
    return false;
  }
  for (idx_t i = 0; i < columns.LogicalColumnCount(); i++) {
    auto &column = columns.GetColumn(LogicalIndex(i));
    auto &live_column = live.columns.GetColumn(LogicalIndex(i));
    if (column.Name().GetIdentifierName() !=
            live_column.Name().GetIdentifierName() ||
        column.Type() != live_column.Type() ||
        column.HasDefaultValue() != live_column.HasDefaultValue() ||
        (column.HasDefaultValue() &&
         !column.DefaultValue().Equals(live_column.DefaultValue()))) {
      return false;
    }
  }
  return true;
}

void LanceTableEntry::ValidateLiveSchemaOrReplace(ClientContext &context,
                                                  const LanceTableSchema &live,
                                                  const string &display_uri) {
  if (MatchesLiveSchemaState(live)) {
    return;
  }
  // The query pins this generation until QueryEnd, so reading
  // members of `this` for the error message below remains safe. The heal is
  // best-effort (fail-open); the error is thrown regardless so this
  // statement never runs against a mismatched binding.
  (void)LanceTryReplaceStaleTableEntry(context, *this);
  throw CatalogException(
      "Lance table \"%s\" was changed externally: the dataset schema at "
      "'%s' no longer matches the catalog entry. The entry has been "
      "refreshed from the current schema - please re-run the query.",
      name, display_uri);
}

LanceTableSchema
LanceTableEntry::FetchLiveSchema(ClientContext &context,
                                 string &out_display_uri,
                                 LanceTableSchema::Reader read_schema) {
  auto entry =
      LanceGetOrOpenDatasetEntryForTable(context, *this, out_display_uri);
  auto *dataset = entry ? entry->Handle() : nullptr;
  if (!dataset) {
    auto error = LanceTakeCheckedError("Failed to open Lance dataset");
    throw IOException("Failed to open Lance dataset: " + out_display_uri +
                      LanceFormatErrorSuffix(error));
  }
  return read_schema(context, dataset);
}

bool LanceTableEntry::IsSchemaStale(ClientContext &context,
                                    LanceTableSchema::Reader read_schema) {
  string display_uri;
  return !MatchesLiveSchemaState(
      FetchLiveSchema(context, display_uri, read_schema));
}

void LanceTableEntry::VerifySchemaFreshness(ClientContext &context) {
  string display_uri;
  auto live =
      FetchLiveSchema(context, display_uri, LanceTableSchema::FromDataset);
  ValidateLiveSchemaOrReplace(context, live, display_uri);
}

} // namespace duckdb
