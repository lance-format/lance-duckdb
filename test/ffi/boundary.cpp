// Linked to the same fault-injected Rust archive as the static DuckDB
// extension.
#include "duckdb.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/planner/operator/logical_copy_database.hpp"
#include "lance_ffi.hpp"
#include "lance_interrupt.hpp"
#include "lance_session_state.hpp"
#include "lance_storage.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>

extern "C" {
void lance_test_arm(const char *name, uint32_t stage, uint32_t nth,
                    void (*on_hit)() = nullptr);
uint32_t lance_test_calls();
uint32_t lance_test_hits();
bool lance_test_unwind();
bool lance_test_extra_batch_released();
}

namespace {
constexpr uint32_t INNER = 1, PREPARE = 2, PUBLISH = 3, EXTRA_BATCH = 4;
constexpr int32_t INVALID_ARGUMENT = 1, UNSUPPORTED = 64, FFI_PANIC = 70;
using Names = std::vector<std::string>;

void Check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

using Handle = std::unique_ptr<void, void (*)(void *)>;
const auto DATA =
    std::filesystem::path(__FILE__).parent_path().parent_path() / "data";

void CheckHit(const std::string &name, uint32_t nth = 1) {
  Check(lance_test_hits() == 1 && lance_test_calls() == nth,
        name + ": expected one fault at call " + std::to_string(nth) +
            ", got " + std::to_string(lance_test_calls()) + " calls");
}

template <class F>
void ExpectPanic(const std::string &name, uint32_t stage, F call) {
  lance_test_arm(name.c_str(), stage, 1);
  bool failed = call();
  CheckHit(name);
  Check(failed && lance_last_error_code() == FFI_PANIC &&
            lance_last_error_code() == FFI_PANIC,
        name + " panic code or output");
  std::unique_ptr<const char, decltype(&lance_free_string)> message(
      lance_last_error_message(), lance_free_string);
  Check(message && message.get() == name + " panicked" &&
            !lance_last_error_code() && !lance_last_error_message(),
        name + " error channel");
}

Names Query(duckdb::Connection &con, const std::string &sql) {
  auto result = con.Query(sql);
  if (result->HasError()) {
    throw std::runtime_error(sql + ": " + result->GetError());
  }
  Names values;
  while (auto chunk = result->Fetch()) {
    for (duckdb::idx_t row = 0; row < chunk->size(); row++) {
      values.push_back(chunk->GetValue(0, row).ToString());
    }
  }
  return values;
}

void ExpectSqlPanic(duckdb::Connection &con, const std::string &name,
                    const std::string &sql, uint32_t stage = INNER,
                    uint32_t nth = 1) {
  lance_test_arm(name.c_str(), stage, nth);
  auto result = con.Query(sql);
  CheckHit(name, nth);
  Check(result->HasError() &&
            result->GetErrorType() == duckdb::ExceptionType::IO &&
            result->GetError().find(name + " panicked (code=70)") !=
                std::string::npos,
        sql + ": expected " + name + " IO failure, got " +
            (result->HasError() ? result->GetError() : "success"));
  if (!con.IsAutoCommit()) {
    con.Rollback();
  }
  Check(Query(con, "SELECT 1") == Names{"1"}, "SELECT 1 after " + sql);
}

// Namespace lists
enum class Op { Directory, Tables, Children };
std::string Name(Op op) {
  return op == Op::Directory ? "lance_dir_namespace_list_tables"
         : op == Op::Tables  ? "lance_namespace_list_tables"
                             : "lance_namespace_list_namespaces";
}

int32_t Call(Op op, const char *source, LanceStringList *out) {
  if (op == Op::Directory) {
    return lance_dir_namespace_list_tables(source, nullptr, nullptr, 0, out);
  }
  auto list = op == Op::Tables ? lance_namespace_list_tables
                               : lance_namespace_list_namespaces;
  return list(source, "default", nullptr, nullptr, "$", nullptr, out);
}

void ExpectListed(const Names &values, Op op) {
  for (const auto &name : op == Op::Children ? Names{"child1", "child2"}
                                             : Names{"alpha", "beta"}) {
    Check(std::find(values.begin(), values.end(), name) != values.end(),
          Name(op) + " missing " + name);
  }
}

void CheckList(Op op, const char *source, uint32_t stage) {
  LanceStringList out{nullptr, 42, nullptr};
  ExpectPanic(Name(op), stage, [&] {
    if (stage == INNER) {
      Check(Call(op, source, nullptr) == -1 &&
                lance_last_error_code() == INVALID_ARGUMENT,
            Name(op) + " null out");
      Check(Call(op, nullptr, &out) == -1 &&
                lance_last_error_code() == INVALID_ARGUMENT && !out.count &&
                !out.items && !out.lengths && !lance_test_calls(),
            Name(op) + " invalid input");
      out.count = 42;
    }
    return Call(op, source, &out) == -1 && !out.count && !out.items &&
           !out.lengths;
  });
  Check(Call(op, source, &out) == 0 && !lance_last_error_code() &&
            lance_test_hits() == 1 && lance_test_calls() == 2,
        Name(op) + " retry");
  std::unique_ptr<LanceStringList, decltype(&lance_free_string_list)> owner(
      &out, lance_free_string_list);
  Check(out.count == 2 && out.items && out.lengths,
        Name(op) + " malformed list");
  Names values;
  for (size_t i = 0; i < out.count; i++) {
    Check(out.items[i] != nullptr, "null string list item");
    values.emplace_back(out.items[i], out.lengths[i]);
  }
  ExpectListed(values, op);
}

const char *SHOW_TABLES = "SHOW TABLES FROM ns.main";
const char *SCHEMAS =
    "SELECT schema_name FROM duckdb_schemas() WHERE database_name = 'ns'";

void Local(const char *root) {
  for (auto stage : {INNER, PREPARE, PUBLISH}) {
    CheckList(Op::Directory, root, stage);
  }
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto attach = std::string("ATTACH '") + root + "' AS ns (TYPE LANCE)";
  for (auto stage : {INNER, PREPARE, PUBLISH}) {
    ExpectSqlPanic(con, Name(Op::Directory), attach, stage);
    Check(Query(con, "SELECT COUNT(*) FROM duckdb_databases() WHERE "
                     "database_name = 'ns'") == Names{"0"},
          "failed ATTACH left alias ns");
    Query(con, attach);
    ExpectSqlPanic(con, Name(Op::Directory), SHOW_TABLES, stage);
    ExpectListed(Query(con, SHOW_TABLES), Op::Directory);
    Query(con, "DETACH ns");
  }
}

// DuckDB debug builds assert on embedded NULs in native catalog entries.
// Exercise the copy preflight directly with a later invalid table instead.
void CheckRestCopyPreflight(duckdb::Connection &con) {
  auto info =
      duckdb::make_uniq<duckdb::CopyDatabaseInfo>(duckdb::Identifier("ns"));
  for (auto &name : {std::string("valid"), std::string("bad\0suffix", 10)}) {
    auto table = duckdb::make_uniq<duckdb::CreateTableInfo>();
    table->SetTableName(duckdb::Identifier(name));
    table->columns.AddColumn(duckdb::ColumnDefinition(
        duckdb::Identifier("id"), duckdb::LogicalType::INTEGER));
    info->entries.push_back(std::move(table));
  }
  duckdb::LogicalCopyDatabase plan(std::move(info));
  try {
    con.context->RunFunctionInTransaction(
        [&] { duckdb::ValidateLanceCatalogDDL(*con.context, plan); });
  } catch (const duckdb::InvalidInputException &ex) {
    Check(std::string(ex.what()).find(
              "Lance namespace identifier cannot contain a NUL byte") !=
              std::string::npos,
          ex.what());
    return;
  }
  throw std::runtime_error("REST database copy accepted a NUL in a table name");
}

void Rest(const char *endpoint) {
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto options =
      std::string(" AS ns (TYPE LANCE, ENDPOINT '") + endpoint + "')";
  for (auto stage : {INNER, PREPARE, PUBLISH}) {
    Query(con, "ATTACH 'default'" + options);
    ExpectSqlPanic(con, Name(Op::Children), SCHEMAS, stage);
    ExpectListed(Query(con, SCHEMAS), Op::Children);
    ExpectSqlPanic(con, Name(Op::Tables), SHOW_TABLES, stage);
    ExpectListed(Query(con, SHOW_TABLES), Op::Tables);
    if (stage == INNER) {
      CheckRestCopyPreflight(con);
      // Fail before any overwrite, including the second list at CTAS sink
      // startup.
      ExpectSqlPanic(con, Name(Op::Tables),
                     "CREATE OR REPLACE TABLE ns.main.alpha(i INTEGER)");
      auto ctas = "CREATE OR REPLACE TABLE ns.main.alpha AS SELECT 1 AS i";
      ExpectSqlPanic(con, Name(Op::Tables), ctas);
      ExpectSqlPanic(con, Name(Op::Tables), ctas, INNER, 2);
      ExpectListed(Query(con, SHOW_TABLES), Op::Tables);
    }
    Query(con, "DETACH ns");
  }

  const auto scan = std::string("SELECT id FROM __lance_namespace_scan('") +
                    endpoint +
                    "', 'default$alpha', '$') WHERE age > 30 ORDER BY id";
  const Names expected{"3", "4", "5"};
  Check(Query(con, scan) == expected, "namespace fixture");
  LanceDebugCounters before{}, after{};
  Check(!lance_debug_get_counters(&before) && Query(con, scan) == expected &&
            !lance_debug_get_counters(&after) &&
            after.dataset_open_count == before.dataset_open_count,
        "expected namespace cache hit before fault");
  ExpectSqlPanic(con, "lance_create_source_session", scan, PREPARE);
  Check(Query(con, scan) == expected && !lance_debug_get_counters(&after) &&
            after.dataset_open_count == before.dataset_open_count + 1,
        "expected fresh open on namespace retry");
  ExpectSqlPanic(con, "lance_dataset_namespace_checkout_latest_if_stale", scan,
                 PUBLISH);
  Check(Query(con, scan) == expected, "namespace retry after refresh failure");

  LanceStringList out{};
  Check(lance_namespace_list_namespaces(endpoint, "unsupported", nullptr,
                                        nullptr, "$", nullptr, &out) == -1 &&
            lance_last_error_code() == UNSUPPORTED,
        "unsupported namespace code");
  lance_free_string(lance_last_error_message());
  Query(con, "ATTACH 'unsupported'" + options);
  Query(con, SCHEMAS);
  Query(con, SCHEMAS);
}

// Read-side ABI probes
Handle Open(const std::filesystem::path &path) {
  Handle dataset(lance_open_dataset(path.c_str()), lance_close_dataset);
  Check(dataset != nullptr, "open " + path.string());
  return dataset;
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

void CheckArrays(void *dataset, void *search, void *blobs) {
  size_t count = 42;
  auto list = lance_dataset_list_scalar_indexed_columns;
  Check(!list(nullptr, nullptr) && !list(nullptr, &count) && !count &&
            lance_last_error_code() == INVALID_ARGUMENT,
        "invalid scalar index output");
  count = 42;
  Check(!list(dataset, &count) && !count && !lance_last_error_code(),
        "empty scalar index list did not clear the error");
  auto names = list(search, &count);
  Check(names && count == 2 && names[0] && names[1] && !lance_last_error_code(),
        "scalar index list");
  Names columns_found{names[0], names[1]};
  lance_free_scalar_indexed_columns(names, count);
  std::sort(columns_found.begin(), columns_found.end());
  Check(columns_found == Names{"keywords", "text"}, "scalar index names");

  // Address 0 holds bytes, 2 is null and 3 is empty.
  const LanceBlobRangeRequest requests[] = {{0, 0, 2}, {2, 0, 2}, {3, 0, 0}};
  LanceBlobRangeResult *rows = nullptr;
  auto read = [&](uint8_t selector, LanceBlobRangeResult **out) {
    count = 42;
    return lance_read_blob_ranges(blobs, "payload", selector, requests,
                                  std::size(requests), out, &count);
  };
  Check(read(255, nullptr) == -1 && !count && read(255, &rows) == -1 && !rows &&
            !count,
        "invalid blob outputs");
  Check(read(0, &rows) == 0 && !lance_last_error_code() && rows && count == 3,
        "blob range count");
  Check(rows[0].data_len == 2 && rows[0].data_ptr &&
            !std::memcmp(rows[0].data_ptr, "he", 2),
        "inline blob bytes");
  Check(rows[1].is_null && !rows[2].is_null && !rows[1].data_ptr &&
            !rows[1].data_len && !rows[2].data_ptr && !rows[2].data_len,
        "null and empty blob results");
  lance_free_blob_range_results(rows, count);
  rows = nullptr;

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
    ExpectPanic("lance_read_blob_ranges", stage,
                [&] { return read(0, &rows) == -1 && !rows && !count; });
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
  lance_test_arm("lance_close_session", INNER, 1);
  parent.reset();
  CheckHit("lance_close_session");
  Check(lance_last_error_code() == INVALID_ARGUMENT, "cleanup changed error");
  std::unique_ptr<const char, decltype(&lance_free_string)> pending(
      lance_last_error_message(), lance_free_string);
  Check(pending && std::string(pending.get()) == "dataset is null",
        "cleanup changed message");
  ExpectPanic("lance_exec_plan_partition_count", PUBLISH,
              [] { return !lance_exec_plan_partition_count(nullptr); });
}
void CheckReadAbi(const char *root) {
  auto dataset = Open(std::filesystem::path(root) / "alpha.lance");
  ExpectPanic("lance_dataset_checkout_version", PUBLISH, [&] {
    void *snapshot = dataset.get();
    return lance_dataset_checkout_version(dataset.get(), 1, &snapshot) == -1 &&
           !snapshot;
  });
  CheckArrow(dataset.get());
  CheckOwnership(dataset.get());
  auto search = Open(DATA / "search_test_data.lance");
  auto blobs = Open(DATA / "blob_range_fixture.lance");
  CheckArrays(dataset.get(), search.get(), blobs.get());
}

void CheckReadSql(const char *root) {
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto run = [&](const std::string &sql) { Query(con, sql); };
  run("SET threads = 1");
  auto session = duckdb::GetOrCreateLanceSessionState(*con.context);
  std::ostringstream profile;
  lance_test_arm("lance_session_get_stats", INNER, 1);
  session->WriteProfilingInformation(profile);
  CheckHit("lance_session_get_stats");
  Check(profile.str().find("unavailable") != std::string::npos &&
            !lance_last_error_code(),
        "optional statistics failure leaked into SQL");
  run("SELECT 1");
  std::ostringstream recovered;
  session->WriteProfilingInformation(recovered);
  Check(lance_test_calls() == 2 && !recovered.str().empty() &&
            recovered.str().find("unavailable") == std::string::npos,
        "statistics did not recover");
  const auto table = std::string("'") + root + "/alpha.lance'";
  const auto scan = "SELECT id FROM " + table + " WHERE age > 30";
  // Only replay reads. Namespace DDL tests check their own postconditions.
  auto fail = [&](const char *name, const std::string &sql,
                  uint32_t stage = INNER, uint32_t nth = 1) {
    ExpectSqlPanic(con, name, sql, stage, nth);
    return Query(con, sql);
  };
  auto fail_scan = [&](const char *name, uint32_t stage = INNER) {
    auto rows = fail(name, scan, stage);
    std::sort(rows.begin(), rows.end());
    Check(rows == Names{"3", "4", "5"},
          std::string(name) + ": wrong IDs on retry");
  };
  // The last single-threaded ANALYZE invocation builds execution metrics.
  // Count first since profiling can request bind information more than once.
  auto explain = [&](const char *name, const std::string &sql) {
    fail(name, "EXPLAIN " + sql);
    auto analyze = "EXPLAIN ANALYZE " + sql;
    lance_test_arm(name, INNER, 0);
    run(analyze);
    auto calls = lance_test_calls();
    Check(calls >= 2, analyze + ": missing metrics call");
    fail(name, analyze, INNER, calls);
  };

  fail_scan("lance_create_source_session", PREPARE);
  fail_scan("lance_dataset_checkout_latest_if_stale", PUBLISH);
  Check(lance_test_calls() == 1,
        "retry revalidated the invalidated cache entry");

  run(std::string("ATTACH '") + root + "' AS ns (TYPE LANCE)");
  fail("lance_schema_to_arrow", SHOW_TABLES, PUBLISH);
  fail("lance_get_schema", SHOW_TABLES);
  run("DETACH ns");

  fail("lance_dataset_count_rows", "WITH a AS (SELECT id FROM " + table +
                                       ") SELECT * FROM a JOIN a b USING (id)");
  fail_scan("lance_dataset_list_fragment_stats", PUBLISH);
  fail_scan("lance_dataset_list_scalar_indexed_columns", PUBLISH);
  fail_scan("lance_create_fragment_stream_ir");
  fail_scan("lance_stream_next", PUBLISH);
  fail_scan("lance_batch_to_arrow", PREPARE);
  fail_scan("lance_batch_to_arrow", PUBLISH);
  explain("lance_explain_dataset_scan_ir", scan);

  auto aggregate = "SELECT age, sum(score) FROM " + table + " GROUP BY age";
  fail("lance_get_exec_schema", aggregate);
  // Two schema exports for binding the scan, then one for the pushed aggregate.
  fail("lance_schema_to_arrow", aggregate, PUBLISH, 3);
  fail("lance_create_exec_plan", aggregate, PREPARE);
  fail("lance_exec_plan_partition_count", aggregate, PUBLISH);

  auto heavy = std::string("'") + root + "/aux/heavy.lance'";
  run("COPY (SELECT i AS id, repeat('x', 2000)::BLOB AS payload FROM range(8) "
      "r(i)) TO " +
      heavy + " (FORMAT lance)");
  auto deferred = "SELECT * FROM " + heavy + " WHERE id::VARCHAR LIKE '%3%'";
  fail("lance_dataset_list_named_field_stats", deferred, PREPARE);
  fail("lance_create_dataset_take_stream_unfiltered", deferred);
  // One scan batch, one take batch, then the take stream's mandatory EOF.
  Check(fail("lance_stream_next", deferred, INNER, 3) == Names{"3"},
        "deferred take returned wrong IDs on retry");

  // A protocol violation raises an internal error, invalidating that database.
  duckdb::DuckDB isolated(nullptr);
  duckdb::Connection other(isolated);
  lance_test_arm("lance_stream_next", EXTRA_BATCH, 1);
  auto extra = other.Query(deferred);
  CheckHit("lance_stream_next");
  Check(extra->HasError() &&
            extra->GetError().find("Deferred take returned multiple batches") !=
                std::string::npos &&
            lance_test_extra_batch_released(),
        "unexpected second take batch was not rejected and released");

  auto search = "'" + (DATA / "search_test_data.lance").string() + "', ";
  auto vector = search + "'vec', [0,0,0,0]::FLOAT[4], ";
  auto filter = "k=3, prefilter=false) WHERE label >= 3";
  auto knn = "SELECT id FROM lance_vector_search(" + vector +
             "use_index=false, distance_type='l2', " + filter;
  auto fts =
      "SELECT id FROM lance_fts(" + search + "'text', 'puppy', " + filter;
  auto hybrid = "SELECT id FROM lance_hybrid_search(" + vector +
                "'text', 'puppy', k=3, prefilter=false, distance_type='l2')";
  fail("lance_normalize_distance_type", knn);
  fail("lance_normalize_distance_type", hybrid);
  fail("lance_create_knn_stream_ir", knn);
  fail("lance_create_fts_stream_ir", fts);
  fail("lance_explain_knn_scan_ir", "EXPLAIN " + knn);
  fail("lance_explain_fts_scan_ir", "EXPLAIN " + fts);
  fail("lance_search_stream_plan", "EXPLAIN ANALYZE " + knn);
  fail("lance_search_stream_plan", "EXPLAIN ANALYZE " + fts);
  fail("lance_explain_hybrid_scan_ir", "EXPLAIN " + hybrid);
  fail("lance_create_hybrid_stream_ir", "EXPLAIN ANALYZE " + hybrid, PUBLISH);
}
// Each open must catch under its own name, with no URI escaping on failure.
void CheckOpens(const char *root) {
  const char *uri = root;
  ExpectPanic("lance_open_dataset_in_dir_namespace", PUBLISH, [&] {
    return !lance_open_dataset_in_dir_namespace(root, "alpha", nullptr, nullptr,
                                                0, &uri) &&
           !uri;
  });
  uri = root;
  ExpectPanic("lance_open_dataset_in_dir_namespace_with_session", PUBLISH, [&] {
    return !lance_open_dataset_in_dir_namespace_with_session(
               root, "alpha", nullptr, nullptr, 0, nullptr, 0, &uri) &&
           !uri;
  });
  uri = root;
  ExpectPanic("lance_open_dataset_in_namespace", PREPARE, [&] {
    return !lance_open_dataset_in_namespace(root, "alpha", nullptr, nullptr,
                                            nullptr, nullptr, &uri) &&
           !uri;
  });
  uri = root;
  ExpectPanic("lance_open_dataset_in_namespace_with_session", PREPARE, [&] {
    return !lance_open_dataset_in_namespace_with_session(
               root, "alpha", nullptr, nullptr, nullptr, nullptr, nullptr,
               &uri) &&
           !uri;
  });
  uri = root;
  ExpectPanic("lance_open_namespace_version", PREPARE, [&] {
    return !lance_open_namespace_version(root, "alpha", nullptr, nullptr,
                                         nullptr, nullptr, nullptr, 0, nullptr,
                                         &uri) &&
           !uri;
  });
}

// Both calls transfer the array. Only ingest takes ownership of the schema.
void CheckArrowInputs() {
  for (bool ingest : {false, true}) {
    for (auto stage : {INNER, PREPARE}) {
      int schemas = 0, arrays = 0;
      ArrowSchema schema{}, out_schema{};
      ArrowArray array{}, out_array{};
      ArrowArrayStream stream{};
      schema.format = "+s";
      schema.private_data = &schemas;
      schema.release = [](ArrowSchema *s) {
        ++*static_cast<int *>(s->private_data);
        s->release = nullptr;
      };
      const void *buffers[] = {nullptr};
      array.n_buffers = 1;
      array.buffers = buffers;
      array.private_data = &arrays;
      array.release = [](ArrowArray *a) {
        ++*static_cast<int *>(a->private_data);
        a->release = nullptr;
      };
      const char *name =
          ingest ? "lance_blob_ingest_batches" : "lance_blob_inputs_to_binary";
      ExpectPanic(name, stage, [&] {
        auto rc = ingest ? lance_blob_ingest_batches(&schema, &array, nullptr,
                                                     nullptr, nullptr, nullptr,
                                                     0, 1, nullptr, &stream)
                         : lance_blob_inputs_to_binary(
                               &schema, &array, nullptr, nullptr, nullptr,
                               nullptr, 0, 1, nullptr, &out_schema, &out_array);
        return rc == -1 && !stream.release && !out_schema.release &&
               !out_array.release;
      });
      Check(arrays == (stage == PREPARE) &&
                schemas == (ingest && stage == PREPARE),
            "unexpected Arrow ownership transfer");
      if (schema.release) {
        schema.release(&schema);
      }
      if (array.release) {
        array.release(&array);
      }
      Check(arrays == 1 && schemas == 1, "Arrow release count");
    }
  }
}

// Interrupt the active query at the publication fault itself, without a timer.
void CheckInterruptedWrite(duckdb::Connection &con, const std::string &name,
                           const std::string &sql, bool published = true) {
  static duckdb::Connection *active;
  active = &con;
  lance_test_arm(name.c_str(), PUBLISH, 1, [] { active->Interrupt(); });
  auto result = con.Query(sql);
  active = nullptr;
  CheckHit(name);
  Check(result->HasError(), "expected interrupt during " + sql);
  const auto message = result->GetError();
  // DuckDB wraps non-fatal transaction manager errors at explicit COMMIT.
  auto type = sql == "COMMIT" ? duckdb::ExceptionType::TRANSACTION
                              : duckdb::ExceptionType::INTERRUPT;
  const auto hint = name == "lance_dataset_mutate_tag"
                        ? "Check the tag name, branch and version in "
                          "lance_tags before retrying"
                        : "Check the dataset version before retrying";
  Check(result->GetErrorType() == type &&
            message.find("Interrupted!") != std::string::npos &&
            (message.find(hint) != std::string::npos) == published &&
            (!published ||
             message.find(name + " panicked (code=70)") != std::string::npos),
        sql + ": " + message);
}

void CheckWrites(const char *root) {
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto run = [&](const std::string &sql) { return Query(con, sql); };
  const auto dir = std::string(root) + "/writes";
  const auto path = "'" + dir + "/t.lance'";
  run("SET threads=4");
  run("ATTACH '" + dir + "' AS w (TYPE LANCE)");
  run("CREATE TABLE w.t AS SELECT 1 AS id");
  run("CREATE TABLE w.u AS SELECT 1 AS id");
  const auto ids = "SELECT id FROM w.t ORDER BY id";
  auto verify = [&](const Names &expected, int version) {
    duckdb::Connection other(db);
    Check(run(ids) == expected &&
              Query(other, "SELECT id FROM " + path + " ORDER BY id") ==
                  expected &&
              Query(other, "SELECT max(version) FROM lance_versions(" + path +
                               ")") == Names{std::to_string(version)},
          "unexpected published data or version " + std::to_string(version));
  };
  const auto insert = "INSERT INTO w.t VALUES (2)";
  ExpectSqlPanic(con, "lance_writer_write_batch_with_source_options", insert,
                 PUBLISH);
  ExpectSqlPanic(con, "lance_writer_finish_uncommitted", insert, PUBLISH);
  ExpectSqlPanic(con, "lance_update_finish_uncommitted", "UPDATE w.t SET id=2",
                 PUBLISH);
  // A failed sink must stop later batches from using the same handle.
  run("COPY (SELECT i AS id FROM range(32768) r(i)) TO '" + dir +
      "/many.lance' (FORMAT lance, max_rows_per_file 2048)");
  for (auto suffix : {"", " RETURNING id"}) {
    ExpectSqlPanic(con, "lance_delete_add_rowids",
                   std::string("DELETE FROM w.many WHERE id%2=0") + suffix,
                   PREPARE, 2);
    Check(run("SELECT count(*) FROM w.many") == Names{"32768"},
          "partial delete");
  }
  ExpectSqlPanic(con, "lance_delete_finish_uncommitted",
                 "DELETE FROM w.t WHERE id=1", INNER);
  ExpectSqlPanic(con, "lance_merge_finish_uncommitted",
                 "MERGE INTO w.t USING (SELECT 2 AS id) s ON t.id=s.id WHEN "
                 "NOT MATCHED THEN INSERT VALUES(s.id)",
                 PUBLISH);
  verify({"1"}, 1);

  // Exercise both sides of manifest publication. Only retry a write when
  // its absence has been established independently.
  const auto copy =
      "COPY (SELECT 2 AS id) TO " + path + " (FORMAT lance, mode 'append')";
  const char *commit = "lance_commit_transaction_with_storage_options";
  ExpectSqlPanic(con, commit, copy, PREPARE);
  verify({"1"}, 1);
  CheckInterruptedWrite(con, commit, copy);
  verify({"1", "2"}, 2);
  lance_test_arm(commit, 5, 1);
  auto error = con.Query(copy);
  CheckHit(commit);
  Check(error->HasError() &&
            error->GetError().find("injected failure after commit") !=
                std::string::npos,
        "ordinary post-commit failure lost");
  verify({"1", "2", "2"}, 3);

  // The second operation fails. The first is durable, and the third must
  // never run. A new statement must be able to acquire a write ticket.
  run("BEGIN");
  run("INSERT INTO w.t VALUES (3)");
  run("INSERT INTO w.u VALUES (4)");
  run("INSERT INTO w.t VALUES (5)");
  lance_debug_reset_counters();
  lance_test_arm(commit, PREPARE, 2);
  error = con.Query("COMMIT");
  CheckHit(commit, 2);
  LanceDebugCounters counts{};
  Check(error->HasError() &&
            error->GetError().find("Previously published writes: 1") !=
                std::string::npos &&
            error->GetError().find("panicked (code=70)") != std::string::npos &&
            !lance_debug_get_counters(&counts) && counts.commit_count == 1,
        error->HasError() ? error->GetError() : "unexpected commit success");
  verify({"1", "2", "2", "3"}, 4);
  Check(run("SELECT id FROM w.u") == Names{"1"}, "second write published");
  run("BEGIN");
  run("DELETE FROM w.t WHERE id=2");
  // Observe the manager's error before DuckDB wraps it for the SQL caller.
  struct CommitObserver : duckdb::ClientContextState {
    bool interrupted = false;
    void TransactionRollback(
        duckdb::MetaTransaction &, duckdb::ClientContext &,
        duckdb::optional_ptr<duckdb::ErrorData> error) override {
      interrupted = error && error->Type() == duckdb::ExceptionType::INTERRUPT;
    }
  };
  auto observer = con.context->registered_state->GetOrCreate<CommitObserver>(
      "commit_observer");
  CheckInterruptedWrite(con, "lance_commit_transaction_to_dataset", "COMMIT");
  Check(observer->interrupted, "transaction manager lost interrupt type");
  con.context->registered_state->Remove("commit_observer");
  verify({"1", "3"}, 5);

  const auto create_index = "CREATE INDEX by_id ON w.t (id) USING BTREE";
  run("BEGIN");
  ExpectSqlPanic(con, "lance_dataset_create_index", create_index, PUBLISH);
  CheckInterruptedWrite(con, "lance_dataset_create_index", create_index);
  Check(run("SHOW INDEXES ON w.t") == Names{"by_id"},
        "published index missing");
  ExpectSqlPanic(con, "lance_get_index_list_schema", "SHOW INDEXES ON w.t");
  CheckInterruptedWrite(con, "lance_dataset_add_columns",
                        "ALTER TABLE w.t ADD COLUMN n BIGINT");
  CheckInterruptedWrite(con, "lance_dataset_update_table_metadata",
                        "COMMENT ON TABLE w.t IS 'changed'");
  Check(run("SELECT n IS NULL FROM w.t LIMIT 1") == Names{"true"},
        "stale schema after ALTER");
  ExpectSqlPanic(con, "lance_dataset_update_field_metadata",
                 "COMMENT ON COLUMN w.t.id IS 'published'", PUBLISH);
  Check(run("SELECT comment FROM duckdb_columns() WHERE database_name='w' "
            "AND table_name='t' AND column_name='id'") == Names{"published"},
        "stale column comment");
  ExpectSqlPanic(
      con, "lance_dataset_cleanup_old_versions_with_options",
      "VACUUM LANCE w.t WITH (older_than_seconds = 0, dry_run = true)",
      PUBLISH);
  CheckInterruptedWrite(
      con, "lance_dataset_cleanup_old_versions_with_options",
      "VACUUM LANCE w.t WITH (older_than_seconds = 0, dry_run = true)", false);
  CheckInterruptedWrite(con, "lance_dataset_set_auto_cleanup",
                        "ALTER TABLE w.t SET AUTO_CLEANUP WITH (interval = 5, "
                        "older_than = '1d')");
  CheckInterruptedWrite(con, "lance_dataset_mutate_tag",
                        "ALTER TABLE w.t CREATE TAG 'published' AT VERSION 1");
  CheckInterruptedWrite(
      con, "lance_dir_namespace_mutate_branch",
      "ALTER TABLE w.t CREATE BRANCH 'snapshot' AT VERSION 1");
  Check(run("SHOW MAINTENANCE ON w.t") ==
            Names{"enabled", "interval", "older_than"},
        "published maintenance settings missing");
  ExpectSqlPanic(con, "lance_dir_namespace_drop_table", "DROP TABLE w.u",
                 PUBLISH);
  CheckInterruptedWrite(con, "lance_writer_finish",
                        "CREATE TABLE w.u (id INTEGER)");
  Check(run("SELECT count(*) FROM w.u") == Names{"0"},
        "published table missing");
}
} // namespace

int main(int argc, char **argv) {
  try {
    Check(argc == 4, "usage: boundary <mode> <directory-root> <rest-endpoint>");
    std::string mode = argv[1];
    Check(lance_test_unwind() == (mode != "abort"),
          "archive panic strategy mismatch");
    if (mode == "abort") {
      lance_test_arm(Name(Op::Directory).c_str(), INNER, 1);
      LanceStringList out{};
      (void)Call(Op::Directory, argv[2], &out);
      throw std::runtime_error("armed abort returned");
    } else if (mode == "callback") {
      struct TestContext {
        int step = 0;
        void BlockingInterruptCheck() {
          if (++step == 2) {
            throw duckdb::InterruptException();
          }
          if (step == 3) {
            std::fputs("lance-ffi-unexpected-callback-error\n", stderr);
            throw std::runtime_error("unexpected callback failure");
          }
        }
      } context;
      auto check = duckdb::LanceIsInterrupted<TestContext>;
      Check(check(&context) == 0, "ordinary check");
      Check(check(&context) == 1, "interrupted check");
      (void)check(&context);
      throw std::runtime_error("unexpected exception did not terminate");
    } else if (mode == "local") {
      Local(argv[2]);
      CheckReadAbi(argv[2]);
      CheckReadSql(argv[2]);
      CheckOpens(argv[2]);
      CheckArrowInputs();
      CheckWrites(argv[2]);
    } else if (mode.rfind("lance_", 0) == 0) {
      lance_test_arm(mode.c_str(), INNER, 1);
      if (mode == "lance_last_error_code") {
        (void)lance_last_error_code();
      } else if (mode == "lance_last_error_message") {
        lance_free_string(lance_last_error_message());
      } else if (mode == "lance_set_interrupt_check") {
        lance_set_interrupt_check(nullptr, nullptr);
      } else if (mode == "lance_debug_reset_counters") {
        lance_debug_reset_counters();
      }
      throw std::runtime_error("fail-stop probe returned: " + mode);
    } else if (mode == "abi") {
      for (auto op : {Op::Tables, Op::Children}) {
        for (auto stage : {INNER, PREPARE, PUBLISH}) {
          CheckList(op, argv[3], stage);
        }
      }
    } else {
      Check(mode == "sql", "unknown mode");
      Rest(argv[3]);
    }
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "boundary: %s\n", ex.what());
    return 1;
  }
}
