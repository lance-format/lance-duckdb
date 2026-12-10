#include "lance_rowid.hpp"

namespace duckdb {

LanceRowIdExtractStatus LanceTryExtractRowIds(Vector &row_id_vector,
                                              idx_t count,
                                              vector<uint64_t> &out_row_ids,
                                              string &out_detail) {
  out_detail.clear();
  if (count == 0) {
    return LanceRowIdExtractStatus::Ok;
  }
  const bool is_ubigint = row_id_vector.GetType() == LogicalType::UBIGINT;
  if (!is_ubigint && row_id_vector.GetType() != LogicalType::ROW_TYPE) {
    out_detail = "rowid column must be UBIGINT or ROW_TYPE";
    return LanceRowIdExtractStatus::InvalidType;
  }

  UnifiedVectorFormat format;
  row_id_vector.ToUnifiedFormat(format);
  if (out_row_ids.empty()) {
    out_row_ids.reserve(count);
  }
  if (is_ubigint) {
    auto *u64_ids = UnifiedVectorFormat::GetData<uint64_t>(format);
    if (row_id_vector.GetVectorType() == VectorType::FLAT_VECTOR &&
        format.validity.CannotHaveNull()) {
      out_row_ids.insert(out_row_ids.end(), u64_ids, u64_ids + count);
      return LanceRowIdExtractStatus::Ok;
    }
    for (idx_t i = 0; i < count; i++) {
      auto idx = format.sel->get_index(i);
      if (!format.validity.RowIsValid(idx)) {
        out_detail = "rowid must not be NULL";
        return LanceRowIdExtractStatus::NullRowId;
      }
      out_row_ids.push_back(u64_ids[idx]);
    }
    return LanceRowIdExtractStatus::Ok;
  }

  auto *i64_ids = UnifiedVectorFormat::GetData<int64_t>(format);
  for (idx_t i = 0; i < count; i++) {
    auto idx = format.sel->get_index(i);
    if (!format.validity.RowIsValid(idx)) {
      out_detail = "rowid must not be NULL";
      return LanceRowIdExtractStatus::NullRowId;
    }
    auto row_id = i64_ids[idx];
    if (row_id < 0) {
      out_detail = "rowid must be non-negative";
      return LanceRowIdExtractStatus::NegativeRowId;
    }
    out_row_ids.push_back(NumericCast<uint64_t>(row_id));
  }
  return LanceRowIdExtractStatus::Ok;
}

} // namespace duckdb
