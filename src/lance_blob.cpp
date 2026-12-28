#include "lance_blob.hpp"

#include "lance_common.hpp"
#include "lance_arrow_compat.hpp"
#include "duckdb/common/arrow/arrow_converter.hpp"
#include "lance_ffi.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/planner/bound_statement.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_merge_into.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/planner_extension.hpp"

#include "lance_returning.hpp"
#include "lance_session_state.hpp"
#include "lance_storage.hpp"
#include "lance_table_entry.hpp"

#include <algorithm>
#include <functional>
#include <limits>

namespace duckdb {

static constexpr const char *LANCE_BLOB_INPUT_TYPE_NAME = "LANCE_BLOB_INPUT";
static constexpr idx_t LANCE_BLOB_INGEST_BUDGET_FALLBACK =
    512ULL * 1024ULL * 1024ULL;

static LogicalType LanceBlobDescriptorType() {
  return LogicalType::STRUCT({{"uri", LogicalType::VARCHAR},
                              {"position", LogicalType::UBIGINT},
                              {"size", LogicalType::UBIGINT}});
}

static child_list_t<LogicalType> LanceBlobInputMembers() {
  child_list_t<LogicalType> members;
  members.emplace_back("bytes", LogicalType::BLOB);
  members.emplace_back("reference", LanceBlobDescriptorType());
  members.emplace_back("ingest", LanceBlobDescriptorType());
  return members;
}

LogicalType LanceBlobInputType() {
  return LogicalType::UNION(LanceBlobInputMembers())
      .WithAlias(LANCE_BLOB_INPUT_TYPE_NAME);
}

// DuckDB's Identifier equality is case-insensitive (SQL identifier semantics),
// but Arrow preserves the physical spelling of struct fields and the Rust blob
// decoder looks up "uri"/"position"/"size" verbatim. Write admission therefore
// has to compare raw names: admitting a mixed-case descriptor would silently
// lose the requested byte range.
static bool IsExactName(const Identifier &name, const char *expected) {
  return name.GetIdentifierName() == expected;
}

static bool IsStrictBlobDescriptorType(const LogicalType &type) {
  if (type.id() != LogicalTypeId::STRUCT ||
      StructType::GetChildCount(type) != 3) {
    return false;
  }
  return IsExactName(StructType::GetChildName(type, 0), "uri") &&
         StructType::GetChildType(type, 0) == LogicalType::VARCHAR &&
         IsExactName(StructType::GetChildName(type, 1), "position") &&
         StructType::GetChildType(type, 1) == LogicalType::UBIGINT &&
         IsExactName(StructType::GetChildName(type, 2), "size") &&
         StructType::GetChildType(type, 2) == LogicalType::UBIGINT;
}

bool LanceIsBlobInput(const LogicalType &type) {
  // DuckDB expression composition (UNION ALL, COALESCE, temporary tables, ...)
  // can drop the type alias. The member contract is the durable identity, and
  // it must match the physical names the Arrow/Rust boundary decodes.
  if (type.id() != LogicalTypeId::UNION ||
      UnionType::GetMemberCount(type) != 3) {
    return false;
  }
  return IsExactName(UnionType::GetMemberName(type, 0), "bytes") &&
         UnionType::GetMemberType(type, 0) == LogicalType::BLOB &&
         IsExactName(UnionType::GetMemberName(type, 1), "reference") &&
         IsStrictBlobDescriptorType(UnionType::GetMemberType(type, 1)) &&
         IsExactName(UnionType::GetMemberName(type, 2), "ingest") &&
         IsStrictBlobDescriptorType(UnionType::GetMemberType(type, 2));
}

// Stored default text is reparsed and bound on every INSERT/UPDATE/MERGE.
// DuckDB can coerce a UNION member holding a URI struct into the ingest or
// reference member of LANCE_BLOB_INPUT: identifiers are case-insensitive,
// struct fields are matched by name in any order, missing range fields become
// NULL, and integral offsets are widened to UBIGINT. Detect that coercible
// shape here, independently of strict write admission, so no URI-shaped
// default can reach table metadata.
static bool IsCoercibleBlobDescriptor(const LogicalType &type) {
  if (type.id() != LogicalTypeId::STRUCT) {
    return false;
  }
  bool has_uri = false;
  for (idx_t i = 0; i < StructType::GetChildCount(type); i++) {
    const auto &name = StructType::GetChildName(type, i);
    const auto &child = StructType::GetChildType(type, i);
    if (name == "uri") {
      if (child != LogicalType::VARCHAR) {
        return false;
      }
      has_uri = true;
    } else if (name == "position" || name == "size") {
      if (!child.IsIntegral() && child.id() != LogicalTypeId::SQLNULL) {
        return false;
      }
    } else {
      return false;
    }
  }
  return has_uri;
}

bool LanceIsBlobInputVariant(const LogicalType &type) {
  if (type.id() != LogicalTypeId::UNION) {
    return false;
  }
  for (idx_t i = 0; i < UnionType::GetMemberCount(type); i++) {
    const auto &name = UnionType::GetMemberName(type, i);
    if ((name == "reference" || name == "ingest") &&
        IsCoercibleBlobDescriptor(UnionType::GetMemberType(type, i))) {
      return true;
    }
  }
  return false;
}

// Require an absolute URI. Relative paths would otherwise be resolved against
// the query process's working directory, which is not part of the SQL value
// contract. Scheme support and URI normalization stay with Lance.
static void ValidateBlobUri(const string &uri, const char *function_name) {
  if (uri.empty()) {
    throw InvalidInputException("%s URI must not be empty", function_name);
  }
  auto scheme_end = uri.find("://");
  bool valid_scheme = scheme_end != string::npos && scheme_end > 0 &&
                      StringUtil::CharacterIsAlpha(uri[0]);
  for (idx_t i = 1; valid_scheme && i < scheme_end; i++) {
    auto c = uri[i];
    valid_scheme = StringUtil::CharacterIsAlphaNumeric(c) || c == '+' ||
                   c == '-' || c == '.';
  }
  if (!valid_scheme) {
    throw InvalidInputException(
        "%s requires an absolute URI with a scheme (e.g. file:///path or "
        "s3://bucket/key), got '%s'",
        function_name, uri);
  }
}

static string NormalizeBlobSourceUri(const string &uri) {
  const char *normalized = nullptr;
  if (lance_normalize_source_uri(uri.c_str(), &normalized) != 0) {
    auto error = LanceTakeCheckedError("Failed to normalize Lance source URI");
    throw InvalidInputException("Invalid source URI \"%s\"%s", uri,
                                LanceFormatErrorSuffix(error));
  }
  std::unique_ptr<const char, decltype(&lance_free_string)> owner(
      normalized, lance_free_string);
  return owner ? owner.get() : "";
}

static Value MakeBytesInput(const Value &bytes) {
  if (bytes.IsNull()) {
    return Value(LanceBlobInputType());
  }
  return Value::UNION(LanceBlobInputMembers(), 0,
                      bytes.DefaultCastAs(LogicalType::BLOB))
      .DefaultCastAs(LanceBlobInputType());
}

static Value MakeUriInput(LanceBlobKind kind, const string &uri, bool has_range,
                          uint64_t position, uint64_t size) {
  Value position_value = Value(LogicalType::UBIGINT);
  Value size_value = Value(LogicalType::UBIGINT);
  if (has_range) {
    position_value = Value::UBIGINT(position);
    size_value = Value::UBIGINT(size);
  }
  auto descriptor = Value::STRUCT({{"uri", Value(uri)},
                                   {"position", std::move(position_value)},
                                   {"size", std::move(size_value)}});
  return Value::UNION(LanceBlobInputMembers(), static_cast<uint8_t>(kind),
                      std::move(descriptor))
      .DefaultCastAs(LanceBlobInputType());
}

void LanceForEachIngestBatch(
    ClientContext &context, DataChunk &chunk,
    const std::function<void(DataChunk &, idx_t)> &consume) {
  LanceBatchSourceOptions source_options;
  vector<idx_t> columns;
  LanceCollectIngestSourceOptions(context, chunk, source_options, &columns);
  if (source_options.uris.empty()) {
    consume(chunk, 0);
    return;
  }

  vector<LogicalType> types;
  vector<string> names;
  for (auto col : columns) {
    types.push_back(chunk.data[col].GetType());
    names.push_back(to_string(col));
  }
  DataChunk inputs;
  inputs.InitializeEmpty(types);
  inputs.ReferenceColumns(chunk, columns);
  auto props = context.GetClientProperties();
  ArrowSchemaWrapper schema;
  ArrowConverter::ToArrowSchema(&schema.arrow_schema, types, names, props);
  ArrowArrayWrapper array;
  unordered_map<idx_t, const shared_ptr<ArrowTypeExtensionData>> extensions;
  ArrowConverter::ToArrowArray(inputs, &array.arrow_array, props, extensions);
  LanceBlobSourceOptionArrays options;
  BuildLanceBlobSourceOptionArrays(source_options, options);
  ArrowArrayStreamWrapper stream;
  if (lance_blob_ingest_batches(
          &schema.arrow_schema, &array.arrow_array, options.Uris(),
          options.KeyOffsets(), options.ValueOffsets(), options.Counts(),
          options.counts.size(), LanceBlobIngestBatchBudget(context),
          LanceGetSessionHandle(context), &stream.arrow_array_stream) != 0) {
    throw IOException("Failed to materialize Lance Blob ingest value" +
                      LanceFormatErrorSuffix());
  }

  ArrowSchemaWrapper output_schema;
  stream.GetSchema(output_schema);
  const vector<LogicalType> binary_types(columns.size(), LogicalType::BLOB);
  idx_t start = 0;
  while (start < chunk.size()) {
    ArrowArrayWrapper next;
    if (stream.arrow_array_stream.get_next(&stream.arrow_array_stream,
                                           &next.arrow_array)) {
      throw IOException("Failed to materialize Lance Blob ingest value: %s",
                        stream.GetError());
    }
    if (!next.arrow_array.release || next.arrow_array.length <= 0 ||
        NumericCast<idx_t>(next.arrow_array.length) > chunk.size() - start) {
      throw InternalException(
          "Lance ingest stream returned an invalid row count");
    }
    DataChunk bytes;
    LanceImportArrowChunk(context, next, output_schema.arrow_schema, bytes,
                          binary_types);
    DataChunk batch;
    batch.InitializeEmpty(chunk.GetTypes());
    batch.Slice(chunk, start, start + bytes.size());
    for (idx_t i = 0; i < columns.size(); i++) {
      if (!VectorOperations::HasNotNull(bytes.data[i])) {
        continue;
      }
      auto col = columns[i];
      Vector normalized(types[i], bytes.size());
      FlatVector::SetSize(normalized, count_t(bytes.size()));
      for (idx_t row = 0; row < bytes.size(); row++) {
        auto value = bytes.GetValue(i, row);
        normalized.SetValue(row, value.IsNull() ? batch.GetValue(col, row)
                                                : MakeBytesInput(value));
      }
      batch.data[col].Reference(normalized);
    }
    consume(batch, start);
    start += bytes.size();
  }
}

static void ValidateBlobRange(const Value &offset_value,
                              const Value &length_value,
                              const char *function_name, uint64_t &out_position,
                              uint64_t &out_size) {
  if (offset_value.IsNull() || length_value.IsNull()) {
    throw InvalidInputException(
        "%s range arguments must both be non-NULL when a range is supplied",
        function_name);
  }
  auto offset = offset_value.GetValue<int64_t>();
  auto length = length_value.GetValue<int64_t>();
  if (offset < 0) {
    throw InvalidInputException("%s offset must be >= 0, got %lld",
                                function_name, static_cast<long long>(offset));
  }
  if (length <= 0) {
    throw InvalidInputException("%s length must be > 0, got %lld",
                                function_name, static_cast<long long>(length));
  }
  auto position = static_cast<uint64_t>(offset);
  auto size = static_cast<uint64_t>(length);
  if (position > std::numeric_limits<uint64_t>::max() - size) {
    throw InvalidInputException(
        "%s offset + length overflows the supported external range",
        function_name);
  }
  out_position = position;
  out_size = size;
}

static void LanceBlobConstructor(DataChunk &args, ExpressionState &,
                                 Vector &result, LanceBlobKind kind) {
  const auto &function_name =
      kind == LanceBlobKind::INGEST ? "lance_blob_ingest" : "lance_blob_ref";
  const bool ranged = args.ColumnCount() == 3;
  for (idx_t row = 0; row < args.size(); row++) {
    auto uri_value = args.GetValue(0, row);
    if (uri_value.IsNull()) {
      result.SetValue(row, Value(LanceBlobInputType()));
      continue;
    }
    auto uri = uri_value.GetValue<string>();
    ValidateBlobUri(uri, function_name);
    bool has_range = false;
    uint64_t position = 0;
    uint64_t size = 0;
    if (ranged) {
      ValidateBlobRange(args.GetValue(1, row), args.GetValue(2, row),
                        function_name, position, size);
      has_range = true;
    }
    result.SetValue(row, MakeUriInput(kind, uri, has_range, position, size));
  }
}

static void LanceBlobRefFunction(DataChunk &args, ExpressionState &state,
                                 Vector &result) {
  LanceBlobConstructor(args, state, result, LanceBlobKind::REFERENCE);
}

static void LanceBlobIngestFunction(DataChunk &args, ExpressionState &state,
                                    Vector &result) {
  LanceBlobConstructor(args, state, result, LanceBlobKind::INGEST);
}

static bool LanceBlobBytesCast(Vector &source, Vector &result, idx_t count,
                               CastParameters &) {
  for (idx_t row = 0; row < count; row++) {
    auto value = source.GetValue(row);
    result.SetValue(row, MakeBytesInput(value));
  }
  return true;
}

bool LanceNormalizeBlobInput(const Value &value, LanceBlobInput &out,
                             string &error) {
  out = LanceBlobInput();
  if (value.IsNull()) {
    return true;
  }
  if (value.type().id() == LogicalTypeId::BLOB) {
    out.is_null = false;
    out.kind = LanceBlobKind::BYTES;
    out.bytes = StringValue::Get(value);
    return true;
  }
  if (!LanceIsBlobInput(value.type())) {
    error = "value is not a LANCE_BLOB_INPUT";
    return false;
  }
  auto tag = UnionValue::GetTag(value);
  const auto &member = UnionValue::GetValue(value);
  if (tag == static_cast<uint8_t>(LanceBlobKind::BYTES)) {
    if (member.IsNull()) {
      error = "non-NULL LANCE_BLOB_INPUT has NULL bytes";
      return false;
    }
    out.is_null = false;
    out.kind = LanceBlobKind::BYTES;
    out.bytes = StringValue::Get(member.DefaultCastAs(LogicalType::BLOB));
    return true;
  }
  if (tag != static_cast<uint8_t>(LanceBlobKind::REFERENCE) &&
      tag != static_cast<uint8_t>(LanceBlobKind::INGEST)) {
    error = "LANCE_BLOB_INPUT has an unknown variant";
    return false;
  }
  if (member.IsNull() || member.type().id() != LogicalTypeId::STRUCT) {
    error = "non-NULL LANCE_BLOB_INPUT has a NULL URI descriptor";
    return false;
  }
  const auto &children = StructValue::GetChildren(member);
  if (children.size() != 3 || children[0].IsNull()) {
    error = "LANCE_BLOB_INPUT URI descriptor is missing its uri";
    return false;
  }
  auto uri = children[0].GetValue<string>();
  if (uri.empty()) {
    error = "LANCE_BLOB_INPUT URI must not be empty";
    return false;
  }
  bool has_position = !children[1].IsNull();
  bool has_size = !children[2].IsNull();
  if (has_position != has_size) {
    error = "LANCE_BLOB_INPUT must set both position and size, or neither";
    return false;
  }
  out.is_null = false;
  out.kind = tag == static_cast<uint8_t>(LanceBlobKind::REFERENCE)
                 ? LanceBlobKind::REFERENCE
                 : LanceBlobKind::INGEST;
  out.uri = std::move(uri);
  if (has_position) {
    out.has_range = true;
    out.position = children[1].GetValue<uint64_t>();
    out.size = children[2].GetValue<uint64_t>();
    if (out.size == 0 ||
        out.position > std::numeric_limits<uint64_t>::max() - out.size) {
      error = "LANCE_BLOB_INPUT external range is invalid";
      return false;
    }
  }
  return true;
}

idx_t LanceBlobIngestBatchBudget(ClientContext &context) {
  auto max_memory = DBConfig::GetConfig(context).options.maximum_memory;
  if (max_memory == DConstants::INVALID_INDEX || max_memory == 0) {
    // DuckDB normally resolves its default before a query runs; this fallback
    // only guards callers that observe an unresolved config.
    return LANCE_BLOB_INGEST_BUDGET_FALLBACK;
  }
  // One eighth of DuckDB's memory limit is the per-batch ingest payload budget
  // shared by every blob column. Buffered batches awaiting vector-dimension
  // inference and the writer channel are separate bounded copies; this is not
  // an overall query or process memory bound.
  return std::max<idx_t>(max_memory / 8, 1);
}

static void
CollectBlobSourceOptions(ClientContext &context, DataChunk &chunk,
                         LanceBatchSourceOptions &out, bool include_references,
                         optional_ptr<vector<idx_t>> ingest_columns = nullptr) {
  out = LanceBatchSourceOptions();
  unordered_set<string> seen;
  for (idx_t col = 0; col < chunk.ColumnCount(); col++) {
    if (!LanceIsBlobInput(chunk.data[col].GetType())) {
      continue;
    }
    for (idx_t row = 0; row < chunk.size(); row++) {
      LanceBlobInput input;
      string error;
      auto value = chunk.data[col].GetValue(row);
      if (!LanceNormalizeBlobInput(value, input, error) || input.is_null ||
          (input.kind != LanceBlobKind::INGEST &&
           !(include_references && input.kind == LanceBlobKind::REFERENCE))) {
        continue;
      }
      if (ingest_columns &&
          (ingest_columns->empty() || ingest_columns->back() != col)) {
        ingest_columns->push_back(col);
      }
      if (!seen.insert(input.uri).second) {
        continue;
      }
      vector<string> keys;
      vector<string> values;
      // Admission and secret selection must use the same resource identity
      // that Lance resolves before opening the source object store.
      auto normalized_uri =
          NormalizeBlobSourceUri(LanceNormalizeS3Scheme(input.uri));
      // I/O happens in the sink, so the source URI is subject to DuckDB's
      // access policy exactly like any other file that the query would read.
      // Allowing the target dataset does not allow arbitrary sources.
      auto &config = DBConfig::GetConfig(context);
      if (!config.CanAccessFile(normalized_uri, FileType::FILE_TYPE_REGULAR,
                                ClientData::Get(context).file_opener.get())) {
        throw PermissionException(
            "Cannot access source URI \"%s\" - file system operations are "
            "disabled by configuration",
            normalized_uri);
      }
      LanceFillStorageOptionsFromSecrets(context, normalized_uri, keys, values);
      out.uris.push_back(std::move(input.uri));
      out.keys.push_back(std::move(keys));
      out.values.push_back(std::move(values));
    }
  }
}

void LanceCollectIngestSourceOptions(
    ClientContext &context, DataChunk &chunk, LanceBatchSourceOptions &out,
    optional_ptr<vector<idx_t>> ingest_columns) {
  CollectBlobSourceOptions(context, chunk, out, false, ingest_columns);
}

void LanceCollectMaterializedBlobSourceOptions(ClientContext &context,
                                               DataChunk &chunk,
                                               LanceBatchSourceOptions &out) {
  CollectBlobSourceOptions(context, chunk, out, true);
}

void BuildLanceBlobSourceOptionArrays(
    const LanceBatchSourceOptions &source_options,
    LanceBlobSourceOptionArrays &out) {
  out = LanceBlobSourceOptionArrays();
  size_t total = 0;
  for (auto &keys : source_options.keys) {
    total += keys.size();
  }
  out.uris.reserve(source_options.uris.size());
  out.counts.reserve(source_options.uris.size());
  out.key_offsets.reserve(source_options.uris.size());
  out.value_offsets.reserve(source_options.uris.size());
  out.all_keys.reserve(total);
  out.all_values.reserve(total);
  for (auto &uri : source_options.uris) {
    out.uris.push_back(uri.c_str());
  }
  for (idx_t i = 0; i < source_options.uris.size(); i++) {
    auto &keys = source_options.keys[i];
    auto &values = source_options.values[i];
    if (keys.size() != values.size()) {
      throw InternalException(
          "Lance batch source option keys/values size mismatch");
    }
    out.counts.push_back(keys.size());
    for (idx_t j = 0; j < keys.size(); j++) {
      out.all_keys.push_back(keys[j].c_str());
      out.all_values.push_back(values[j].c_str());
    }
  }
  // Per-URI offsets are only meaningful once all option pointers are final.
  idx_t offset = 0;
  for (auto count : out.counts) {
    out.key_offsets.push_back(count == 0 ? nullptr
                                         : out.all_keys.data() + offset);
    out.value_offsets.push_back(count == 0 ? nullptr
                                           : out.all_values.data() + offset);
    offset += count;
  }
}

int32_t LanceWriteBlobBatch(void *writer, ArrowArray *array,
                            const LanceBatchSourceOptions &source_options) {
  LanceBlobSourceOptionArrays arrays;
  BuildLanceBlobSourceOptionArrays(source_options, arrays);
  return lance_writer_write_batch_with_source_options(
      writer, array, arrays.Uris(), arrays.KeyOffsets(), arrays.ValueOffsets(),
      arrays.Counts(), arrays.counts.size());
}

vector<uint8_t> LanceBlobFlagsForTypes(const vector<LogicalType> &types) {
  std::function<bool(const LogicalType &)> contains_blob_input =
      [&](const LogicalType &type) {
        if (LanceIsBlobInput(type)) {
          return true;
        }
        switch (type.id()) {
        case LogicalTypeId::LIST:
          return contains_blob_input(ListType::GetChildType(type));
        case LogicalTypeId::STRUCT: {
          for (idx_t i = 0; i < StructType::GetChildCount(type); i++) {
            if (contains_blob_input(StructType::GetChildType(type, i))) {
              return true;
            }
          }
          return false;
        }
        case LogicalTypeId::MAP:
          return contains_blob_input(MapType::KeyType(type)) ||
                 contains_blob_input(MapType::ValueType(type));
        case LogicalTypeId::ARRAY:
          return contains_blob_input(ArrayType::GetChildType(type));
        default:
          return false;
        }
      };
  vector<uint8_t> flags;
  flags.reserve(types.size());
  for (auto &type : types) {
    flags.push_back(
        type.id() == LogicalTypeId::BLOB || contains_blob_input(type) ? 1 : 0);
  }
  return flags;
}

// Remove only the bound cast the INSERT binder adds on top of an input-typed
// blob projection. User-written casts are never rewritten: removing a cast
// whose child is not already the input type would change SQL semantics.
static void NormalizeLanceInsertBlobCasts(LogicalOperator &op) {
  for (auto &child : op.children) {
    if (child) {
      NormalizeLanceInsertBlobCasts(*child);
    }
  }
  if (op.type != LogicalOperatorType::LOGICAL_INSERT) {
    return;
  }
  auto &insert = op.Cast<LogicalInsert>();
  if (!dynamic_cast<LanceTableEntry *>(&insert.table) ||
      insert.children.empty()) {
    return;
  }
  auto &projection = *insert.children[0];
  if (projection.type != LogicalOperatorType::LOGICAL_PROJECTION) {
    return;
  }
  auto physical_count = insert.table.GetColumns().PhysicalColumnCount();
  for (idx_t i = 0; i < projection.expressions.size(); i++) {
    if (i >= physical_count ||
        insert.table.GetColumns().GetColumn(PhysicalIndex(i)).Type().id() !=
            LogicalTypeId::BLOB) {
      continue;
    }
    auto &expression = projection.expressions[i];
    if (!expression || !BoundCastExpression::IsCast(*expression)) {
      continue;
    }
    if (expression->GetReturnType().id() != LogicalTypeId::BLOB) {
      continue;
    }
    auto &cast = expression->Cast<BoundFunctionExpression>();
    if (!LanceIsBlobInput(BoundCastExpression::SourceType(cast))) {
      continue;
    }
    expression = std::move(BoundCastExpression::ChildMutable(cast));
  }
}

static void LanceBlobPostBind(PlannerExtensionInput &input,
                              BoundStatement &statement) {
  if (statement.plan) {
    NormalizeLanceInsertBlobCasts(*statement.plan);
    LanceWrapReturningOperator(*statement.plan);
    ValidateLanceCatalogDDL(input.context, *statement.plan);
  }
}

void RegisterLanceBlobInput(ExtensionLoader &loader) {
  loader.RegisterType(LANCE_BLOB_INPUT_TYPE_NAME, LanceBlobInputType());

  ScalarFunction ref_function("lance_blob_ref", {LogicalType::VARCHAR},
                              LanceBlobInputType(), LanceBlobRefFunction);
  ref_function.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
  ref_function.SetFallible();
  loader.RegisterFunction(ref_function);
  ScalarFunction ref_range_function(
      "lance_blob_ref",
      {LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::BIGINT},
      LanceBlobInputType(), LanceBlobRefFunction);
  ref_range_function.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
  ref_range_function.SetFallible();
  loader.RegisterFunction(ref_range_function);

  ScalarFunction ingest_function("lance_blob_ingest", {LogicalType::VARCHAR},
                                 LanceBlobInputType(), LanceBlobIngestFunction);
  ingest_function.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
  ingest_function.SetFallible();
  loader.RegisterFunction(ingest_function);
  ScalarFunction ingest_range_function(
      "lance_blob_ingest",
      {LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::BIGINT},
      LanceBlobInputType(), LanceBlobIngestFunction);
  ingest_range_function.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
  ingest_range_function.SetFallible();
  loader.RegisterFunction(ingest_range_function);

  // Ordinary values become the bytes variant only. The VARCHAR assignment
  // conversion keeps DuckDB's own string-to-BLOB rules; it never interprets a
  // string as a URI. A negative implicit cost keeps this out of unrelated
  // casts. There is deliberately no input-to-BLOB cast.
  loader.RegisterCastFunction(LogicalType::BLOB, LanceBlobInputType(),
                              BoundCastInfo(LanceBlobBytesCast), 1);
  loader.RegisterCastFunction(LogicalType::VARCHAR, LanceBlobInputType(),
                              BoundCastInfo(LanceBlobBytesCast), -1);
}

void RegisterLanceBlobPlannerExtension(DBConfig &config) {
  PlannerExtension extension;
  extension.post_bind_function = LanceBlobPostBind;
  PlannerExtension::Register(config, std::move(extension));
}

} // namespace duckdb
