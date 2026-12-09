#include "lance_arrow_compat.hpp"
#include "lance_common.hpp"
#include "lance_ffi.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/arrow/schema_metadata.hpp"
#include "duckdb/common/helper.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/vector_operations/unary_executor.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/common/operator/cast_operators.hpp"

#include <memory>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

void LanceImportArrowChunk(ClientContext &context, ArrowArrayWrapper &array,
                           ArrowSchema &schema, DataChunk &out,
                           const vector<LogicalType> &types) {
  ArrowTableSchema arrow_table;
  ArrowTableFunction::PopulateArrowTableSchema(context, arrow_table, schema);
  auto owned = make_uniq<ArrowArrayWrapper>();
  owned->arrow_array = array.arrow_array;
  array.arrow_array.release = nullptr;
  ArrowScanLocalState scan_state(std::move(owned), context);
  out.Initialize(context, types);
  out.SetChildCardinality(
      NumericCast<idx_t>(scan_state.chunk->arrow_array.length));
  ArrowTableFunction::ArrowToDuckDB(scan_state, arrow_table.GetColumns(), out,
                                    true, DConstants::INVALID_INDEX);
}

bool LanceArrowFieldContainsBlob(const ArrowSchema &field) {
  if (field.metadata) {
    ArrowSchemaMetadata metadata(field.metadata);
    if (metadata.GetOption("lance-encoding:blob") == "true" ||
        metadata.GetOption("ARROW:extension:name") == "lance.blob.v2") {
      return true;
    }
  }
  if (field.dictionary && LanceArrowFieldContainsBlob(*field.dictionary)) {
    return true;
  }
  for (int64_t child_idx = 0; child_idx < field.n_children; child_idx++) {
    if (field.children && field.children[child_idx] &&
        LanceArrowFieldContainsBlob(*field.children[child_idx])) {
      return true;
    }
  }
  return false;
}

vector<string> LanceArrowPhysicalFieldNames(const ArrowSchema &schema) {
  vector<string> result;
  result.reserve(schema.n_children);
  for (int64_t i = 0; i < schema.n_children; i++) {
    result.emplace_back(schema.children[i]->name);
  }
  return result;
}

LanceArrowBatch::LanceArrowBatch(void *batch, const char *export_error) {
  std::unique_ptr<void, decltype(&lance_free_batch)> batch_owner(
      batch, lance_free_batch);
  array = make_shared_ptr<ArrowArrayWrapper>();
  array->arrow_array = {};
  schema.arrow_schema = {};
  if (lance_batch_to_arrow(batch, &array->arrow_array, &schema.arrow_schema) !=
      0) {
    throw IOException(string(export_error) + LanceFormatErrorSuffix());
  }
  batch_owner.reset();
  LanceCoerceArrowArrayForDuckDB(&schema.arrow_schema, &array->arrow_array);
}

static bool CastNamespaceTimestamp(Vector &source, Vector &target, idx_t count,
                                   CastParameters &parameters) {
  auto type = source.GetType().id();
  bool all_valid = true;
  UnaryExecutor::Execute<timestamp_t, timestamp_t>(
      source, target, count, [&](timestamp_t value) -> optional<timestamp_t> {
        if (!value.IsFinite()) {
          return value;
        }
        try {
          switch (type) {
          case LogicalTypeId::TIMESTAMP_SEC:
            return Timestamp::FromEpochSeconds(value.value);
          case LogicalTypeId::TIMESTAMP_MS:
            return Timestamp::FromEpochMs(value.value);
          case LogicalTypeId::TIMESTAMP_NS:
          case LogicalTypeId::TIMESTAMP_TZ_NS:
            if (value.value % 1000 != 0) {
              throw ConversionException("cannot convert nanosecond timestamp "
                                        "without losing precision");
            }
            return Timestamp::FromEpochNanoSeconds(value.value);
          default:
            return value;
          }
        } catch (const ConversionException &error) {
          HandleCastError::AssignError(ErrorData(error).RawMessage(),
                                       parameters);
          all_valid = false;
          return optional<timestamp_t>();
        }
      });
  return all_valid;
}

LanceNamespaceResult::LanceNamespaceResult(vector<string> names_p,
                                           vector<LogicalType> types_p)
    : names(std::move(names_p)), types(std::move(types_p)) {
  // This private cast set leaves SQL casts and the session timezone unchanged.
  for (auto type : {LogicalType::TIMESTAMP_S, LogicalType::TIMESTAMP_MS,
                    LogicalType::TIMESTAMP_NS, LogicalType::TIMESTAMP_TZ,
                    LogicalType::TIMESTAMP_TZ_NS}) {
    casts.RegisterCastFunction(type, LogicalType::TIMESTAMP,
                               BoundCastInfo(CastNamespaceTimestamp));
  }
}

static bool NamespaceResultTypesMatch(const LogicalType &source,
                                      const LogicalType &target) {
  if (source == target) {
    return true;
  }
  if (target == LogicalType::TIMESTAMP) {
    switch (source.id()) {
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_TZ_NS:
      return true;
    default:
      return false;
    }
  }
  if (source.id() != target.id()) {
    return false;
  }
  switch (source.id()) {
  case LogicalTypeId::LIST:
  case LogicalTypeId::MAP:
    return NamespaceResultTypesMatch(ListType::GetChildType(source),
                                     ListType::GetChildType(target));
  case LogicalTypeId::ARRAY:
    return ArrayType::GetSize(source) == ArrayType::GetSize(target) &&
           NamespaceResultTypesMatch(ArrayType::GetChildType(source),
                                     ArrayType::GetChildType(target));
  case LogicalTypeId::STRUCT: {
    auto &source_fields = StructType::GetChildTypes(source);
    auto &target_fields = StructType::GetChildTypes(target);
    if (source_fields.size() != target_fields.size()) {
      return false;
    }
    for (idx_t i = 0; i < source_fields.size(); i++) {
      if (source_fields[i].first != target_fields[i].first ||
          !NamespaceResultTypesMatch(source_fields[i].second,
                                     target_fields[i].second)) {
        return false;
      }
    }
    return true;
  }
  default:
    return false;
  }
}

void LanceNamespaceResult::SetBatch(ArrowScanLocalState &state,
                                    LanceArrowBatch &batch) {
  auto &schema = batch.schema.arrow_schema;
  LanceCoerceArrowSchemaForDuckDB(&schema);
  unordered_map<string, idx_t> positions;
  for (idx_t i = 0; i < NumericCast<idx_t>(schema.n_children); i++) {
    auto name = schema.children[i]->name;
    if (name && !positions.emplace(name, i).second) {
      throw InvalidInputException(
          "Lance namespace query_table response has duplicate column \"%s\"",
          name);
    }
  }

  arrow_columns.clear();
  state.column_ids.clear();
  vector<LogicalType> response_types;
  convert_timestamps = false;
  for (idx_t i = 0; i < names.size(); i++) {
    auto entry = positions.find(names[i]);
    if (entry == positions.end()) {
      throw InvalidInputException(
          "Lance namespace query_table response is missing column \"%s\"",
          names[i]);
    }
    auto index = entry->second;
    auto arrow_type =
        ArrowType::GetArrowLogicalType(state.context, *schema.children[index]);
    arrow_type->ThrowIfInvalid();
    auto type = arrow_type->GetDuckType(true);
    if (type != types[i]) {
      // JsonArrowSchema represents timestamps as timezone-free microseconds.
      // Preserve the response's epoch value, independently of the session zone.
      if (!NamespaceResultTypesMatch(type, types[i])) {
        throw InvalidInputException("Lance namespace query_table column \"%s\" "
                                    "has type %s, expected %s",
                                    names[i], type.ToString(),
                                    types[i].ToString());
      }
      convert_timestamps = true;
    }
    response_types.push_back(type);
    state.column_ids.push_back(NumericCast<column_t>(index));
    arrow_columns.emplace(index, std::move(arrow_type));
  }
  decoded.Destroy();
  if (convert_timestamps) {
    decoded.Initialize(state.context, response_types);
  }
  // A response batch can replace a dictionary or change a field's encoding.
  state.array_states.clear();
}

void LanceNamespaceResult::Scan(ArrowScanLocalState &state, DataChunk &output) {
  if (!convert_timestamps) {
    ArrowTableFunction::ArrowToDuckDB(state, arrow_columns, output, false);
    return;
  }
  decoded.Reset();
  decoded.SetChildCardinality(output.size());
  ArrowTableFunction::ArrowToDuckDB(state, arrow_columns, decoded, false);
  for (idx_t i = 0; i < types.size(); i++) {
    auto &source = decoded.data[i];
    auto &target = output.data[i];
    if (source.GetType() == types[i]) {
      target.Reference(source);
      continue;
    }
    GetCastFunctionInput input(state.context);
    string error;
    if (!VectorOperations::TryCast(casts, input, source, target, output.size(),
                                   &error, true)) {
      throw InvalidInputException("Lance namespace query_table cannot "
                                  "represent column \"%s\" as %s: %s",
                                  names[i], types[i].ToString(), error);
    }
  }
}

namespace {

// ---------------------------------------------------------------------------
// Per-type coercion rules. Add new rules here; call sites never change.
// ---------------------------------------------------------------------------
//
// A rule describes a single Arrow type DuckDB cannot consume. Each rule
// provides:
//   * `matches(format)`: does this rule apply to the given Arrow format string?
//   * `coerced_format`:   static storage Arrow format the schema is rewritten
//   to.
//   * `convert(src, dst, n)`: widen `n` elements from the on-disk buffer into
//                              a DuckDB-native buffer. `dst` is a new buffer
//                              of `coerced_element_size * n` bytes.
//   * `src_element_size`:  bytes per element on disk.
//   * `coerced_element_size`: bytes per element after coercion.

struct CoercionRule {
  bool (*matches)(const char *format);
  const char *coerced_format;
  size_t src_element_size;
  size_t coerced_element_size;
  void (*convert)(const void *src, void *dst, int64_t count);
};

// --- Float16 → Float32 ------------------------------------------------------

// IEEE 754 half-precision (binary16) → single-precision (binary32) widening.
// Matches lance-spark's Float16Utils.halfToFloat bit-for-bit so readers across
// the two engines see identical values.
inline float HalfToFloat(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h >> 15) & 0x1u;
  uint32_t exponent = static_cast<uint32_t>(h >> 10) & 0x1Fu;
  uint32_t mantissa = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits;

  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign << 31;
    } else {
      int e = 1;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        e--;
      }
      mantissa &= 0x3FFu;
      uint32_t float_exp = static_cast<uint32_t>(e + (127 - 15));
      bits = (sign << 31) | (float_exp << 23) | (mantissa << 13);
    }
  } else if (exponent == 0x1Fu) {
    bits = (sign << 31) | 0x7F800000u | (mantissa << 13);
  } else {
    uint32_t float_exp = exponent + (127u - 15u);
    bits = (sign << 31) | (float_exp << 23) | (mantissa << 13);
  }

  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

bool MatchesFloat16(const char *format) {
  return format != nullptr && format[0] == 'e' && format[1] == '\0';
}

void ConvertFloat16ToFloat32(const void *src, void *dst, int64_t count) {
  const auto *in = static_cast<const uint16_t *>(src);
  auto *out = static_cast<float *>(dst);
  for (int64_t i = 0; i < count; i++) {
    out[i] = HalfToFloat(in[i]);
  }
}

constexpr char kFloat32FormatLiteral[] = "f";

constexpr CoercionRule kRules[] = {
    {MatchesFloat16, kFloat32FormatLiteral, sizeof(uint16_t), sizeof(float),
     ConvertFloat16ToFloat32},
};

const CoercionRule *FindRule(const char *format) {
  for (const auto &rule : kRules) {
    if (rule.matches(format)) {
      return &rule;
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// Generic recursion (unchanged by the set of coercion rules).
// ---------------------------------------------------------------------------

constexpr char kArrowJsonExtension[] = "arrow.json";

bool HasArrowJsonExtension(const ArrowSchema *schema) {
  if (!schema || !schema->metadata) {
    return false;
  }
  ArrowSchemaMetadata metadata(schema->metadata);
  return metadata.GetOption(ArrowSchemaMetadata::ARROW_EXTENSION_NAME) ==
         kArrowJsonExtension;
}

bool ContainsArrowJsonField(const ArrowSchema *schema) {
  if (!schema) {
    return false;
  }
  if (HasArrowJsonExtension(schema)) {
    return true;
  }
  for (int64_t child_idx = 0; child_idx < schema->n_children; child_idx++) {
    if (schema->children &&
        ContainsArrowJsonField(schema->children[child_idx])) {
      return true;
    }
  }
  return ContainsArrowJsonField(schema->dictionary);
}

bool SchemaNeedsStorageCoercion(const ArrowSchema *schema) {
  if (!schema) {
    return false;
  }
  if (FindRule(schema->format)) {
    return true;
  }
  for (int64_t child_idx = 0; child_idx < schema->n_children; child_idx++) {
    if (SchemaNeedsStorageCoercion(schema->children[child_idx])) {
      return true;
    }
  }
  return SchemaNeedsStorageCoercion(schema->dictionary);
}

bool SchemaNeedsRewrite(const ArrowSchema *schema) {
  if (!schema) {
    return false;
  }
  // Arrow decimal scales are signed. DuckDB assumes an unsigned scale while
  // importing the format and would raise an internal integer-cast error.
  const char *format = schema->format;
  if (format && std::strncmp(format, "d:", 2) == 0) {
    const char *scale = std::strchr(format, ',');
    if (scale && scale[1] == '-') {
      throw NotImplementedException(
          "Unsupported negative scale in Arrow decimal %s", format);
    }
  }
  bool needs_rewrite = FindRule(format) || HasArrowJsonExtension(schema);
  for (int64_t child_idx = 0; child_idx < schema->n_children; child_idx++) {
    if (SchemaNeedsRewrite(schema->children[child_idx])) {
      needs_rewrite = true;
    }
  }
  return SchemaNeedsRewrite(schema->dictionary) || needs_rewrite;
}

// --- Array buffer rewrite ---------------------------------------------------

struct ArrayOverride {
  struct Entry {
    ArrowArray *array;
    const void *original_buffer;
    void *new_buffer;
  };
  std::vector<Entry> entries;
  void (*original_release)(ArrowArray *) = nullptr;
  void *original_private_data = nullptr;
};

void ArrayReleaseWrapper(ArrowArray *array) {
  if (!array || !array->private_data) {
    return;
  }
  auto *state = static_cast<ArrayOverride *>(array->private_data);
  for (auto &e : state->entries) {
    e.array->buffers[1] = e.original_buffer;
    std::free(e.new_buffer);
  }
  auto *original_release = state->original_release;
  array->release = original_release;
  array->private_data = state->original_private_data;
  delete state;
  if (original_release) {
    original_release(array);
  }
}

void CoerceArrayRecursive(const ArrowSchema *schema, ArrowArray *array,
                          ArrayOverride &state) {
  if (!schema || !array) {
    return;
  }
  if (const auto *rule = FindRule(schema->format)) {
    if (array->n_buffers >= 2 && array->buffers != nullptr &&
        array->buffers[1] != nullptr) {
      int64_t total = array->length + array->offset;
      if (total > 0) {
        size_t out_bytes =
            static_cast<size_t>(total) * rule->coerced_element_size;
        std::unique_ptr<void, decltype(&std::free)> new_buf(
            std::malloc(out_bytes), std::free);
        if (!new_buf) {
          throw std::bad_alloc();
        }
        rule->convert(array->buffers[1], new_buf.get(), total);
        ArrayOverride::Entry entry;
        entry.array = array;
        entry.original_buffer = array->buffers[1];
        entry.new_buffer = new_buf.get();
        state.entries.push_back(entry);
        array->buffers[1] = new_buf.release();
      }
    }
  }
  int64_t n = std::min<int64_t>(schema->n_children, array->n_children);
  for (int64_t i = 0; i < n; i++) {
    CoerceArrayRecursive(schema->children[i], array->children[i], state);
  }
  if (schema->dictionary && array->dictionary) {
    CoerceArrayRecursive(schema->dictionary, array->dictionary, state);
  }
}

// --- Schema format and metadata rewrite ------------------------------------

struct SchemaOverride {
  struct Entry {
    ArrowSchema *schema;
    const char *original_format;
    const char *original_metadata;
    unsafe_unique_array<char> replacement_metadata;
  };
  std::vector<Entry> entries;
  void (*original_release)(ArrowSchema *) = nullptr;
  void *original_private_data = nullptr;
};

void SchemaReleaseWrapper(ArrowSchema *schema) {
  if (!schema || !schema->private_data) {
    return;
  }
  auto *state = static_cast<SchemaOverride *>(schema->private_data);
  for (auto &e : state->entries) {
    e.schema->format = e.original_format;
    e.schema->metadata = e.original_metadata;
  }
  auto *original_release = state->original_release;
  schema->release = original_release;
  schema->private_data = state->original_private_data;
  delete state;
  if (original_release) {
    original_release(schema);
  }
}

void CoerceSchemaRecursive(ArrowSchema *schema, SchemaOverride &state) {
  if (!schema) {
    return;
  }
  const auto *rule = FindRule(schema->format);
  const bool strip_json_extension = HasArrowJsonExtension(schema);
  if (rule || strip_json_extension) {
    unsafe_unique_array<char> replacement_metadata;
    if (strip_json_extension) {
      ArrowSchemaMetadata metadata(schema->metadata);
      metadata.AddOption(ArrowSchemaMetadata::ARROW_EXTENSION_NAME, "");
      metadata.AddOption(ArrowSchemaMetadata::ARROW_METADATA_KEY, "");
      replacement_metadata = metadata.SerializeMetadata();
    }
    const char *replacement_ptr = replacement_metadata.get();
    SchemaOverride::Entry entry;
    entry.schema = schema;
    entry.original_format = schema->format;
    entry.original_metadata = schema->metadata;
    entry.replacement_metadata = std::move(replacement_metadata);
    state.entries.push_back(std::move(entry));
    if (rule) {
      schema->format = rule->coerced_format;
    }
    if (strip_json_extension) {
      schema->metadata = replacement_ptr;
    }
  }
  for (int64_t child_idx = 0; child_idx < schema->n_children; child_idx++) {
    CoerceSchemaRecursive(schema->children[child_idx], state);
  }
  CoerceSchemaRecursive(schema->dictionary, state);
}

// Arrow C Data Interface metadata is a flat int32-prefixed key/value list.
// Re-serializing it through DuckDB's ArrowSchemaMetadata is not lossless: its
// parsing constructor inserts empty ARROW:extension:* keys, which Lance reads
// as an extension type and then rejects against a plain Arrow field on write.
static unsafe_unique_array<char> SerializeArrowMetadata(const char *metadata,
                                                        const string &key,
                                                        const string &value) {
  vector<pair<string, string>> options;
  if (metadata) {
    const char *ptr = metadata;
    int32_t count;
    memcpy(&count, ptr, sizeof(count));
    ptr += sizeof(count);
    for (int32_t i = 0; i < count; i++) {
      int32_t key_len;
      memcpy(&key_len, ptr, sizeof(key_len));
      ptr += sizeof(key_len);
      string option_key(ptr, key_len);
      ptr += key_len;
      int32_t value_len;
      memcpy(&value_len, ptr, sizeof(value_len));
      ptr += sizeof(value_len);
      string option_value(ptr, value_len);
      ptr += value_len;
      if (option_key != key) {
        options.emplace_back(std::move(option_key), std::move(option_value));
      }
    }
  }
  options.emplace_back(key, value);
  idx_t size = sizeof(int32_t);
  for (auto &option : options) {
    size += 2 * sizeof(int32_t) + option.first.size() + option.second.size();
  }
  auto buffer = make_unsafe_uniq_array<char>(size);
  char *ptr = buffer.get();
  int32_t count = static_cast<int32_t>(options.size());
  memcpy(ptr, &count, sizeof(count));
  ptr += sizeof(count);
  for (auto &option : options) {
    int32_t key_len = static_cast<int32_t>(option.first.size());
    memcpy(ptr, &key_len, sizeof(key_len));
    ptr += sizeof(key_len);
    memcpy(ptr, option.first.c_str(), key_len);
    ptr += key_len;
    int32_t value_len = static_cast<int32_t>(option.second.size());
    memcpy(ptr, &value_len, sizeof(value_len));
    ptr += sizeof(value_len);
    memcpy(ptr, option.second.c_str(), value_len);
    ptr += value_len;
  }
  return buffer;
}

} // namespace

LanceArrowFieldMetadataOverride::~LanceArrowFieldMetadataOverride() {
  for (auto &entry : entries) {
    entry.schema->metadata = entry.original_metadata;
  }
}

void LanceArrowFieldMetadataOverride::Set(ArrowSchema &field, const string &key,
                                          const string &value) {
  Entry entry;
  entry.schema = &field;
  entry.original_metadata = field.metadata;
  entry.replacement_metadata =
      SerializeArrowMetadata(field.metadata, key, value);
  field.metadata = entry.replacement_metadata.get();
  entries.push_back(std::move(entry));
}

bool LanceArrowSchemaNeedsCoercion(const ArrowSchema *schema) {
  return SchemaNeedsRewrite(schema);
}

LanceArrowSchemaCoercionResult
LanceCoerceArrowSchemaForDuckDB(ArrowSchema *schema) {
  LanceArrowSchemaCoercionResult result;
  if (!schema || !SchemaNeedsRewrite(schema)) {
    return result;
  }

  // Capture affected top-level column names before installing the release
  // wrapper. JSON remains a containment marker for the whole top-level field.
  for (int64_t child_idx = 0; child_idx < schema->n_children; child_idx++) {
    auto *child = schema->children[child_idx];
    if (!child || !child->name) {
      continue;
    }
    if (SchemaNeedsStorageCoercion(child)) {
      result.storage_coerced_columns.emplace_back(child->name);
    }
    if (ContainsArrowJsonField(child)) {
      result.json_columns.emplace_back(child->name);
    }
  }

  auto state = make_uniq<SchemaOverride>();
  state->original_release = schema->release;
  state->original_private_data = schema->private_data;
  try {
    CoerceSchemaRecursive(schema, *state);
  } catch (...) {
    for (auto &e : state->entries) {
      e.schema->format = e.original_format;
      e.schema->metadata = e.original_metadata;
    }
    throw;
  }
  schema->private_data = state.release();
  schema->release = SchemaReleaseWrapper;
  return result;
}

void LanceCoerceArrowArrayForDuckDB(const ArrowSchema *schema,
                                    ArrowArray *array) {
  if (!schema || !array || array->release == nullptr) {
    return;
  }
  if (!SchemaNeedsStorageCoercion(schema)) {
    return;
  }
  auto *state = new ArrayOverride();
  state->original_release = array->release;
  state->original_private_data = array->private_data;
  try {
    CoerceArrayRecursive(schema, array, *state);
  } catch (...) {
    for (auto &e : state->entries) {
      e.array->buffers[1] = e.original_buffer;
      std::free(e.new_buffer);
    }
    delete state;
    throw;
  }
  array->private_data = state;
  array->release = ArrayReleaseWrapper;
}

void LanceNormalizeArrowListFieldNames(ArrowSchema *schema) {
  if (!schema || schema->release == nullptr) {
    return;
  }
  static constexpr const char ARROW_LIST_ITEM_NAME[] = "item";
  if (schema->format &&
      (std::strcmp(schema->format, "+l") == 0 ||
       std::strcmp(schema->format, "+L") == 0) &&
      schema->n_children == 1 && schema->children && schema->children[0]) {
    // DuckDB assigns a string literal here, so overwriting the pointer with
    // another literal keeps the producer's release callback correct.
    schema->children[0]->name = ARROW_LIST_ITEM_NAME;
  }
  for (int64_t i = 0; i < schema->n_children; i++) {
    if (schema->children && schema->children[i]) {
      LanceNormalizeArrowListFieldNames(schema->children[i]);
    }
  }
}

namespace {

// Maps every UHUGEINT in `type`, nested ones included, to the HUGEINT whose
// bits DuckDB exports. `found` reports whether any was seen.
LogicalType UhugeintToHugeint(const LogicalType &type, bool &found) {
  switch (type.id()) {
  case LogicalTypeId::UHUGEINT:
    found = true;
    return LogicalType::HUGEINT;
  case LogicalTypeId::LIST:
    return LogicalType::LIST(
        UhugeintToHugeint(ListType::GetChildType(type), found));
  case LogicalTypeId::ARRAY:
    return LogicalType::ARRAY(
        UhugeintToHugeint(ArrayType::GetChildType(type), found),
        ArrayType::GetSize(type));
  case LogicalTypeId::MAP:
    return LogicalType::MAP(UhugeintToHugeint(MapType::KeyType(type), found),
                            UhugeintToHugeint(MapType::ValueType(type), found));
  case LogicalTypeId::STRUCT: {
    child_list_t<LogicalType> children;
    for (auto &child : StructType::GetChildTypes(type)) {
      children.emplace_back(child.first,
                            UhugeintToHugeint(child.second, found));
    }
    return LogicalType::STRUCT(std::move(children));
  }
  default:
    return type;
  }
}

} // namespace

void LanceValidateUhugeintValues(ClientContext &context, DataChunk &chunk) {
  // Lossless conversion exports UHUGEINT as fixed_size_binary(16), which keeps
  // every value.
  if (context.GetClientProperties().arrow_lossless_conversion) {
    return;
  }
  for (idx_t col = 0; col < chunk.ColumnCount(); col++) {
    bool found = false;
    auto target = UhugeintToHugeint(chunk.data[col].GetType(), found);
    if (!found) {
      continue;
    }
    Vector decimals(target, chunk.size());
    try {
      VectorOperations::Cast(context, chunk.data[col], decimals, chunk.size());
    } catch (std::exception &ex) {
      ErrorData error(ex);
      throw InvalidInputException(
          "Lance stores UHUGEINT as a signed 128-bit decimal; column #%llu "
          "holds a value above the HUGEINT maximum (%s). Cast the column to "
          "VARCHAR or a narrower type.",
          static_cast<unsigned long long>(col), error.RawMessage());
    }
  }
}

} // namespace duckdb
