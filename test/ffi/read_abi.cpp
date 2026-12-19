// Raw ABI probes run before DuckDB consumes the thread-local error.
#include "lance_ffi.hpp"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
void lance_test_arm(const char *name, uint32_t stage, uint32_t nth);
uint32_t lance_test_calls();
uint32_t lance_test_hits();
}

namespace {
using Handle = std::unique_ptr<void, void (*)(void *)>;
constexpr uint32_t PREPARE = 2, PUBLISH = 3;

void Check(bool ok, const std::string &what) {
  if (!ok) {
    throw std::runtime_error(what);
  }
}

Handle Open(const std::filesystem::path &path) {
  Handle dataset(lance_open_dataset(path.c_str()), lance_close_dataset);
  Check(dataset != nullptr, "open " + path.string());
  return dataset;
}

template <class F> void ExpectPanic(const char *name, uint32_t stage, F call) {
  lance_test_arm(name, stage, 1);
  bool failed = call();
  Check(lance_test_hits() == 1 && lance_test_calls() == 1 && failed &&
            lance_last_error_code() == 70,
        std::string(name) + " failed at stage " + std::to_string(stage));
  std::unique_ptr<const char, decltype(&lance_free_string)> message(
      lance_last_error_message(), lance_free_string);
  Check(message && message.get() == std::string(name) + " panicked" &&
            !lance_last_error_code() && !lance_last_error_message(),
        std::string(name) + " error channel");
}

void CheckArrow(void *dataset) {
  Handle schema(lance_get_schema(dataset), lance_free_schema);
  Check(schema != nullptr, "get schema");
  ArrowSchema fields{};
  ExpectPanic("lance_schema_to_arrow", PUBLISH, [&] {
    return lance_schema_to_arrow(schema.get(), &fields) == -1 &&
           !fields.release;
  });

  auto scan = [&] {
    Handle stream(lance_create_dataset_stream_ir(dataset, nullptr, 0, 0,
                                                 nullptr, 0, 1, 0, 1),
                  lance_close_stream);
    Check(stream != nullptr, "create scan");
    return stream;
  };
  {
    auto stream = scan();
    void *batch = stream.get();
    ExpectPanic("lance_stream_next", PUBLISH, [&] {
      return lance_stream_next(stream.get(), &batch) == -1 && !batch;
    });
  }
  for (auto stage : {PREPARE, PUBLISH}) {
    auto stream = scan();
    void *batch = nullptr;
    Check(lance_stream_next(stream.get(), &batch) == 0 && batch, "fetch batch");
    Handle owner(batch, lance_free_batch);
    ArrowArray array{};
    ExpectPanic("lance_batch_to_arrow", stage, [&] {
      return lance_batch_to_arrow(batch, &array, &fields) == -1 &&
             !array.release && !fields.release;
    });
  }
}

void CheckArrays(void *search, void *blobs) {
  const LanceBlobRangeRequest requests[] = {{0, 0, 5}, {0, 6, 5}};
  const float values[4]{};
  LanceHybridQuery query{};
  query.vector_column = "vec";
  query.vector = {values, 4, 0, 0};
  query.text_column = "text";
  query.text_query = {"puppy", 5};
  query.k = 3;
  query.oversample_factor = 4;
  const char *columns[] = {"id"};
  for (auto stage : {PREPARE, PUBLISH}) {
    ExpectPanic("lance_dataset_list_named_field_stats", stage, [&] {
      size_t count = 42;
      return !lance_dataset_list_named_field_stats(search, nullptr, 0,
                                                   &count) &&
             !count;
    });
    ExpectPanic("lance_dataset_list_scalar_indexed_columns", stage, [&] {
      size_t count = 42;
      return !lance_dataset_list_scalar_indexed_columns(search, &count) &&
             !count;
    });
    ExpectPanic("lance_read_blob_ranges", stage, [&] {
      LanceBlobRangeResult *rows = nullptr;
      size_t count = 42;
      return lance_read_blob_ranges(blobs, "payload", 0, requests, 2, &rows,
                                    &count) == -1 &&
             !rows && !count;
    });
    ExpectPanic("lance_create_hybrid_stream_ir", stage, [&] {
      LanceStringList plans{nullptr, 42, nullptr};
      return !lance_create_hybrid_stream_ir(search, query, columns, 1, nullptr,
                                            0, 0.5f, &plans) &&
             !plans.count && !plans.items && !plans.lengths;
    });
  }
}

void CheckOwnership(void *dataset) {
  // Each injected failure is synchronous, immediately after ownership moves.
  auto release = [](void *counter) { ++*static_cast<int *>(counter); };
  int destroyed = 0;
  LanceSourceResolverCallbacks resolver{
      &destroyed,
      [](void *, const char *, const char ***, const char ***, size_t *,
         const char **) -> int32_t { return 0; },
      [](void *) {}, release};
  Handle parent(lance_create_session(0, 0), lance_close_session);
  Check(parent != nullptr, "create parent session");
  ExpectPanic("lance_create_source_session", PREPARE, [&] {
    return !lance_create_source_session(parent.get(), &resolver) &&
           destroyed == 1;
  });

  int released = 0;
  auto resize = [](void *, size_t) {};
  LanceExecContext context{
      1,
      {&released, resize, resize,
       [](void *, size_t, uint8_t, char *, size_t) -> int32_t { return 0; },
       [](void *) -> size_t { return 0; },
       [](void *) -> size_t { return 1 << 30; }, release}};
  const uint8_t ir[] = {0};
  ExpectPanic("lance_create_exec_plan", PREPARE, [&] {
    return !lance_create_exec_plan(dataset, ir, sizeof(ir), &context) &&
           released == 1;
  });

  // A cleanup failure must leave the pending error intact after releasing.
  Check(!lance_get_schema(nullptr) && lance_last_error_code() == 1,
        "seed invalid dataset");
  lance_test_arm("lance_close_session", 1, 1);
  parent.reset();
  Check(lance_test_calls() == 1 && lance_test_hits() == 1 &&
            lance_last_error_code() == 1,
        "cleanup changed error");
  std::unique_ptr<const char, decltype(&lance_free_string)> pending(
      lance_last_error_message(), lance_free_string);
  Check(pending && std::string(pending.get()) == "dataset is null",
        "cleanup changed message");
  Check(!lance_get_schema(nullptr) && lance_last_error_code() == 1 &&
            !lance_exec_plan_partition_count(nullptr) &&
            !lance_last_error_code(),
        "null plan must clear error");
  ExpectPanic("lance_exec_plan_partition_count", PUBLISH,
              [] { return !lance_exec_plan_partition_count(nullptr); });
}
} // namespace

void CheckReadAbi(const char *root) {
  auto fixtures =
      std::filesystem::path(__FILE__).parent_path().parent_path() / "data";
  auto dataset = Open(std::filesystem::path(root) / "alpha.lance");
  CheckArrow(dataset.get());
  CheckOwnership(dataset.get());
  auto search = Open(fixtures / "search_test_data.lance");
  auto blobs = Open(fixtures / "blob_range_fixture.lance");
  CheckArrays(search.get(), blobs.get());
}
