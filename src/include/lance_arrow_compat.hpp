#pragma once

#include "duckdb/common/arrow/arrow_wrapper.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/main/client_context.hpp"

#include <string>
#include <vector>

namespace duckdb {

void LanceImportArrowChunk(ClientContext &context, ArrowArrayWrapper &array,
                           ArrowSchema &schema, DataChunk &out,
                           const vector<LogicalType> &types);

// Compatibility shim between the Arrow types Lance emits and the subset
// DuckDB's bundled Arrow consumer supports.
//
// Lance emits logical JSON text with the canonical `arrow.json` extension and
// some physical types DuckDB cannot represent natively (today:
// FloatingPoint(HALF)). The helpers below normalize those fields at the reader
// boundary:
//
//   * `LanceCoerceArrowSchemaForDuckDB` — in-place rewrite of the Arrow schema
//     so DuckDB's type mapper accepts it. It reports storage-coerced column
//     names and JSON-containing top-level columns separately. Callers retain
//     both lists because their write and pushdown rules differ.
//
//   * `LanceCoerceArrowArrayForDuckDB` — per-batch mirror: rewrite buffers of
//     storage-coerced fields so values DuckDB reads match the coerced schema.
//     JSON needs metadata normalization only; its text buffers are not
//     rewritten. `schema` MUST still carry the original formats and metadata.
//
// Ownership: both helpers install wrapping release callbacks so their new
// allocations are freed when the producer's release fires. Pass the ROOT
// ArrowSchema / ArrowArray; children are released transitively.

struct LanceArrowSchemaCoercionResult {
  std::vector<std::string> storage_coerced_columns;
  std::vector<std::string> json_columns;
};

// Umbrella helpers — call these at every Lance → DuckDB boundary.
LanceArrowSchemaCoercionResult
LanceCoerceArrowSchemaForDuckDB(ArrowSchema *schema);

void LanceCoerceArrowArrayForDuckDB(const ArrowSchema *schema,
                                    ArrowArray *array);

// Consumes the opaque Rust batch, including when export or coercion throws.
// The schema retains its original formats for column mapping. Arrays have
// already been widened for DuckDB; callers that consume the schema must coerce
// it separately. Keep array alive while DuckDB vectors reference its buffers.
struct LanceArrowBatch {
  explicit LanceArrowBatch(
      void *batch,
      const char *export_error =
          "Failed to export Lance RecordBatch to Arrow C Data Interface");
  LanceArrowBatch(const LanceArrowBatch &) = delete;
  LanceArrowBatch &operator=(const LanceArrowBatch &) = delete;

  ArrowSchemaWrapper schema;
  shared_ptr<ArrowArrayWrapper> array;
};

// Namespace responses choose their own Arrow encodings and column order. Bind
// SQL types once, but import each response with the descriptors it carries.
class LanceNamespaceResult {
public:
  LanceNamespaceResult(vector<string> names, vector<LogicalType> types);
  void SetBatch(ArrowScanLocalState &state, LanceArrowBatch &batch);
  void Scan(ArrowScanLocalState &state, DataChunk &output);

private:
  vector<string> names;
  vector<LogicalType> types;
  arrow_column_map_t arrow_columns;
  DataChunk decoded;
  CastFunctionSet casts;
  bool convert_timestamps = false;
};

// Quick predicate — true when the schema needs format or metadata
// normalization.
bool LanceArrowSchemaNeedsCoercion(const ArrowSchema *schema);

// True when this field, or any nested child, carries a Lance blob marker
// (Blob v1 or Blob v2). Ordinary Arrow binary fields do not match.
bool LanceArrowFieldContainsBlob(const ArrowSchema &field);

// Top-level Lance field names of an exported schema. DuckDB deduplicates
// case-insensitive Arrow names (Foo, foo -> Foo, foo_1) when it builds the
// scan schema, but Lance field names are case-sensitive, so projection and
// filter pushdown must address these physical names.
vector<string> LanceArrowPhysicalFieldNames(const ArrowSchema &schema);

// DuckDB's Arrow exporter names list child fields `l`; Arrow (and therefore
// Lance, pyarrow and DataFusion) call them `item`. Lance persists the name, and
// DataFusion's array-function coercion rewrites any list argument to an `item`
// field — which wraps a non-`item` column in a cast and hides it from Lance's
// scalar-index planner, so `array_has_any` / `array_has_all` can never reach a
// LABEL_LIST index. Rewrite the name on every DuckDB → Lance write boundary.
//
// Call on the ROOT ArrowSchema before handing it to Lance. Names are rewritten
// to static storage, so no allocation is added to the producer's lifetime.
void LanceNormalizeArrowListFieldNames(ArrowSchema *schema);

// Adds key=value to an exported ArrowSchema child without dropping its existing
// metadata. DuckDB's exporter serializes metadata into a buffer owned by the
// root schema, so the replacement must be kept alive until the FFI call that
// imports the schema returns; the owner then restores the original pointers.
class LanceArrowFieldMetadataOverride {
public:
  LanceArrowFieldMetadataOverride() = default;
  LanceArrowFieldMetadataOverride(const LanceArrowFieldMetadataOverride &) =
      delete;
  LanceArrowFieldMetadataOverride &
  operator=(const LanceArrowFieldMetadataOverride &) = delete;
  ~LanceArrowFieldMetadataOverride();

  void Set(ArrowSchema &field, const string &key, const string &value);

private:
  struct Entry {
    ArrowSchema *schema;
    const char *original_metadata;
    unsafe_unique_array<char> replacement_metadata;
  };
  vector<Entry> entries;
};

// DuckDB exports UHUGEINT as a signed decimal128(38, 0), so a value above the
// HUGEINT maximum (2^127 - 1) wraps negative on read. Refuse such a chunk
// before it is exported instead of persisting a different number. Call it at
// every DuckDB -> Lance write boundary. Does nothing under
// arrow_lossless_conversion, which keeps every value.
void LanceValidateUhugeintValues(ClientContext &context, DataChunk &chunk);

} // namespace duckdb
