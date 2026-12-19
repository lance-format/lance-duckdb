// Run in the unwind driver with a private, writable fixture directory.
#include "duckdb.hpp"
#include "lance_ffi.hpp"
#include "lance_session_state.hpp"
#include <sstream>

#include <filesystem>
#include <stdexcept>

extern "C" {
void lance_test_arm(const char *name, uint32_t stage, uint32_t nth);
uint32_t lance_test_calls();
uint32_t lance_test_hits();
bool lance_test_extra_batch_released();
}

void CheckReadSql(const char *root) {
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto run = [&](const std::string &sql) {
    auto result = con.Query(sql);
    if (result->HasError()) {
      throw std::runtime_error(sql + ": " + result->GetError());
    }
  };
  run("SET threads = 1");
  auto session = duckdb::GetOrCreateLanceSessionState(*con.context);
  std::ostringstream profile;
  lance_test_arm("lance_session_get_stats", 1, 1);
  session->WriteProfilingInformation(profile);
  if (lance_test_hits() != 1 || lance_test_calls() != 1 ||
      profile.str().find("unavailable") == std::string::npos ||
      lance_last_error_code() != 0) {
    throw std::runtime_error("optional statistics failure leaked into SQL");
  }
  run("SELECT 1");
  std::ostringstream recovered;
  session->WriteProfilingInformation(recovered);
  if (recovered.str().find("approx_num_items=") == std::string::npos) {
    throw std::runtime_error("statistics did not recover");
  }
  auto fail = [&](const char *name, const std::string &sql, uint32_t stage = 1,
                  uint32_t nth = 1) {
    lance_test_arm(name, stage, nth);
    auto result = con.Query(sql);
    if (lance_test_hits() != 1 || lance_test_calls() != nth ||
        !result->HasError() ||
        result->GetErrorType() != duckdb::ExceptionType::IO ||
        result->GetError().find(std::string(name) + " panicked") ==
            std::string::npos) {
      throw std::runtime_error(
          sql + ": expected IO failure in " + name + " at call " +
          std::to_string(nth) + ", got " + std::to_string(lance_test_calls()) +
          " calls, " + (result->HasError() ? result->GetError() : "success"));
    }
    run("SELECT 1");
    run(sql);
  };
  // The last single-threaded ANALYZE invocation builds execution metrics.
  // Count first since profiling can request bind information more than once.
  auto explain = [&](const char *name, const std::string &sql) {
    fail(name, "EXPLAIN " + sql);
    auto analyze = "EXPLAIN ANALYZE " + sql;
    lance_test_arm(name, 1, 0);
    run(analyze);
    auto calls = lance_test_calls();
    if (calls < 2) {
      throw std::runtime_error(analyze + ": missing metrics call");
    }
    fail(name, analyze, 1, calls);
  };

  const auto table = std::string("'") + root + "/alpha.lance'";
  const auto scan = "SELECT id FROM " + table + " WHERE age > 30";
  fail("lance_create_source_session", scan, 2);
  fail("lance_dataset_checkout_latest_if_stale", scan, 3);
  if (lance_test_calls() != 1) {
    throw std::runtime_error("retry revalidated the invalidated cache entry");
  }

  run(std::string("ATTACH '") + root + "' AS ns (TYPE LANCE)");
  fail("lance_schema_to_arrow", "SHOW TABLES FROM ns.main", 3);
  fail("lance_get_schema", "SHOW TABLES FROM ns.main");
  run("DETACH ns");

  fail("lance_dataset_count_rows", "WITH a AS (SELECT id FROM " + table +
                                       ") SELECT * FROM a JOIN a b USING (id)");
  fail("lance_dataset_list_fragment_stats", scan, 3);
  fail("lance_dataset_list_scalar_indexed_columns", scan, 3);
  fail("lance_create_fragment_stream_ir", scan);
  fail("lance_stream_next", scan, 3);
  fail("lance_batch_to_arrow", scan, 2);
  fail("lance_batch_to_arrow", scan, 3);
  explain("lance_explain_dataset_scan_ir", scan);

  auto aggregate = "SELECT age, sum(score) FROM " + table + " GROUP BY age";
  fail("lance_get_exec_schema", aggregate);
  // Two schema exports for binding the scan, then one for the pushed aggregate.
  fail("lance_schema_to_arrow", aggregate, 3, 3);
  fail("lance_create_exec_plan", aggregate, 2);
  fail("lance_exec_plan_partition_count", aggregate, 3);

  auto heavy = std::string("'") + root + "/aux/heavy.lance'";
  run("COPY (SELECT i AS id, repeat('x', 2000)::BLOB AS payload FROM range(8) "
      "r(i)) TO " +
      heavy + " (FORMAT lance)");
  auto deferred = "SELECT * FROM " + heavy + " WHERE id::VARCHAR LIKE '%3%'";
  fail("lance_dataset_list_named_field_stats", deferred, 2);
  fail("lance_create_dataset_take_stream_unfiltered", deferred);
  // One scan batch, one take batch, then the take stream's mandatory EOF.
  fail("lance_stream_next", deferred, 1, 3);

  // A protocol violation raises an internal error, invalidating that database.
  duckdb::DuckDB isolated(nullptr);
  duckdb::Connection other(isolated);
  lance_test_arm("lance_stream_next", 4, 1);
  auto extra = other.Query(deferred);
  if (lance_test_hits() != 1 || lance_test_calls() != 1 || !extra->HasError() ||
      extra->GetError().find("Deferred take returned multiple batches") ==
          std::string::npos ||
      !lance_test_extra_batch_released()) {
    throw std::runtime_error(
        "unexpected second take batch was not rejected and released");
  }

  auto data = std::filesystem::path(__FILE__).parent_path().parent_path() /
              "data/search_test_data.lance";
  auto search = "'" + data.string() + "', ";
  auto vector = search + "'vec', [0,0,0,0]::FLOAT[4], ";
  auto filter = "k=3, prefilter=false) WHERE label >= 3";
  auto knn = "SELECT id FROM lance_vector_search(" + vector +
             "use_index=false, " + filter;
  auto fts =
      "SELECT id FROM lance_fts(" + search + "'text', 'puppy', " + filter;
  auto hybrid = "SELECT id FROM lance_hybrid_search(" + vector +
                "'text', 'puppy', k=3, prefilter=false)";
  fail("lance_create_knn_stream_ir", knn);
  fail("lance_create_fts_stream_ir", fts);
  explain("lance_explain_knn_scan_ir", knn);
  explain("lance_explain_fts_scan_ir", fts);
  fail("lance_explain_hybrid_scan_ir", "EXPLAIN " + hybrid);
  fail("lance_create_hybrid_stream_ir", "EXPLAIN ANALYZE " + hybrid, 3);
}
