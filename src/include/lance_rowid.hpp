#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/vector.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

enum class LanceRowIdExtractStatus : uint8_t {
  Ok,
  InvalidType,
  NullRowId,
  NegativeRowId
};

// Extract Lance uint64_t row IDs from either UBIGINT (`_rowid`) or ROW_TYPE
// (`rowid`) vectors into `out_row_ids`, rejecting NULL and negative values.
LanceRowIdExtractStatus LanceTryExtractRowIds(Vector &row_id_vector,
                                              idx_t count,
                                              vector<uint64_t> &out_row_ids,
                                              string &out_detail);

} // namespace duckdb
