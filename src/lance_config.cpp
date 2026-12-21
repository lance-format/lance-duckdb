#include "duckdb.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include "lance_common.hpp"
#include "lance_config.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_resolver.hpp"

#include <memory>
#include <utility>

namespace duckdb {

vector<pair<string, string>>
LanceReadConfig(ClientContext &context,
                const LanceDatasetReference &dataset_ref) {
  string display_uri;
  auto target = dataset_ref.Resolve(context);
  LanceDatasetHandle dataset(target.Open(context, display_uri));
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + display_uri +
                      LanceFormatErrorSuffix());
  }

  LanceConfigEntry *raw_entries = nullptr;
  size_t entry_count = 0;
  {
    LanceInterruptScope interrupt_scope(context);
    auto rc = lance_dataset_list_config_entries(dataset.get(), &raw_entries,
                                                &entry_count);
    if (rc != 0) {
      throw IOException("Failed to read Lance dataset config: " + display_uri +
                        LanceFormatErrorSuffix());
    }
  }

  auto entries_deleter = [entry_count](LanceConfigEntry *ptr) {
    lance_free_config_entries(ptr, entry_count);
  };
  std::unique_ptr<LanceConfigEntry, decltype(entries_deleter)> entries(
      raw_entries, entries_deleter);

  vector<pair<string, string>> rows;
  rows.reserve(entry_count);
  for (idx_t i = 0; i < entry_count; i++) {
    const auto &entry = entries.get()[i];
    rows.emplace_back(entry.key && entry.key_len > 0
                          ? string(entry.key, entry.key_len)
                          : string(),
                      entry.value && entry.value_len > 0
                          ? string(entry.value, entry.value_len)
                          : string());
  }
  return rows;
}

namespace {

struct LanceConfigBindData final : public FunctionData {
  explicit LanceConfigBindData(LanceDatasetReference dataset_ref_p)
      : dataset_ref(std::move(dataset_ref_p)) {}

  LanceDatasetReference dataset_ref;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LanceConfigBindData>(dataset_ref);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceConfigBindData>();
    return dataset_ref == other.dataset_ref;
  }
};

struct LanceConfigGlobalState final : public GlobalTableFunctionState {
  vector<pair<string, string>> rows;
  idx_t offset = 0;
};

unique_ptr<FunctionData> LanceConfigBind(ClientContext &context,
                                         TableFunctionBindInput &input,
                                         vector<LogicalType> &return_types,
                                         vector<Identifier> &names) {
  auto dataset_ref =
      ResolveLanceDataset(context, input.inputs[0],
                          LanceResolvePolicy::FALLBACK_TO_PATH, "lance_config")
          .Reference();
  return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR};
  names = {"key", "value"};
  return make_uniq<LanceConfigBindData>(std::move(dataset_ref));
}

unique_ptr<GlobalTableFunctionState>
LanceConfigInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceConfigBindData>();
  auto state = make_uniq<LanceConfigGlobalState>();
  state->rows = LanceReadConfig(context, bind_data.dataset_ref);
  return std::move(state);
}

void LanceConfigFunc(ClientContext &, TableFunctionInput &data,
                     DataChunk &output) {
  auto &state = data.global_state->Cast<LanceConfigGlobalState>();
  idx_t count = 0;
  while (state.offset < state.rows.size() && count < STANDARD_VECTOR_SIZE) {
    const auto &row = state.rows[state.offset++];
    output.data[0].Append(Value(row.first));
    output.data[1].Append(Value(row.second));
    count++;
  }
}

} // namespace

void RegisterLanceConfig(ExtensionLoader &loader) {
  loader.RegisterFunction(TableFunction("lance_config", {LogicalType::VARCHAR},
                                        LanceConfigFunc, LanceConfigBind,
                                        LanceConfigInitGlobal));
}

} // namespace duckdb
