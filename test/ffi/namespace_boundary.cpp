// Linked to the same fault-injected Rust archive as the static DuckDB
// extension.
#include "duckdb.hpp"
#include "lance_ffi.hpp"
#include "lance_interrupt.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

extern "C" {
void lance_test_arm(const char *name, uint32_t stage, uint32_t nth);
uint32_t lance_test_calls();
uint32_t lance_test_hits();
bool lance_test_unwind();
}

void CheckReadAbi(const char *root);
void CheckReadSql(const char *root);

namespace {
enum class Op : uint32_t { Directory = 1, Tables = 2, Children = 3 };
constexpr uint32_t INNER = 1, PREPARE = 2, BEFORE_PUBLISH = 3;
constexpr int32_t INVALID_ARGUMENT = 1, UNSUPPORTED = 64, FFI_PANIC = 70;
using Names = std::vector<std::string>;

void Check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string Name(Op op) {
  return op == Op::Directory ? "lance_dir_namespace_list_tables"
         : op == Op::Tables  ? "lance_namespace_list_tables"
                             : "lance_namespace_list_namespaces";
}

void Arm(Op op, uint32_t stage = INNER, uint32_t nth = 1) {
  lance_test_arm(Name(op).c_str(), stage, nth);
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

void CheckAbi(Op op, const char *source, uint32_t stage, bool retry) {
  Arm(op, stage);
  LanceStringList out{};
  out.count = 42;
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
  Check(Call(op, source, &out) == -1 && lance_test_calls() == 1 &&
            lance_test_hits() == 1,
        Name(op) + " fault");
  Check(lance_last_error_code() == FFI_PANIC &&
            lance_last_error_code() == FFI_PANIC,
        Name(op) + " panic code");
  std::unique_ptr<const char, decltype(&lance_free_string)> message(
      lance_last_error_message(), lance_free_string);
  Check(message && message.get() == Name(op) + " panicked",
        Name(op) + " panic message");
  Check(!lance_last_error_code() && !lance_last_error_message() && !out.count &&
            !out.items && !out.lengths,
        Name(op) + " panic leftovers");
  if (!retry) {
    return;
  }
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

void ExpectPanic(duckdb::Connection &con, Op op, const std::string &sql,
                 uint32_t stage = INNER, uint32_t nth = 1) {
  Arm(op, stage, nth);
  auto result = con.Query(sql);
  Check(lance_test_hits() == 1 && lance_test_calls() == nth &&
            result->HasError() &&
            result->GetErrorType() == duckdb::ExceptionType::IO &&
            result->GetError().find(Name(op) + " panicked") !=
                std::string::npos,
        sql + ": expected " + Name(op) + " IO failure, got " +
            (result->HasError() ? result->GetError() : "success"));
  Check(Query(con, "SELECT 1") == Names{"1"}, "SELECT 1 after " + sql);
}

const char *SHOW_TABLES = "SHOW TABLES FROM ns.main";
const char *SCHEMAS =
    "SELECT schema_name FROM duckdb_schemas() WHERE database_name = 'ns'";

void Local(const char *root, const char *endpoint) {
  for (auto stage : {INNER, PREPARE, BEFORE_PUBLISH}) {
    CheckAbi(Op::Directory, root, stage, true);
  }
  for (auto op : {Op::Tables, Op::Children}) {
    CheckAbi(op, endpoint, INNER, false);
  }
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto attach = std::string("ATTACH '") + root + "' AS ns (TYPE LANCE)";
  for (auto stage : {INNER, PREPARE, BEFORE_PUBLISH}) {
    ExpectPanic(con, Op::Directory, attach, stage);
    Check(Query(con, "SELECT COUNT(*) FROM duckdb_databases() WHERE "
                     "database_name = 'ns'") == Names{"0"},
          "failed ATTACH left alias ns");
    Query(con, attach);
    ExpectPanic(con, Op::Directory, SHOW_TABLES, stage);
    ExpectListed(Query(con, SHOW_TABLES), Op::Directory);
    Query(con, "DETACH ns");
  }
  Query(con, std::string("ATTACH 'default' AS ns (TYPE LANCE, ENDPOINT '") +
                 endpoint + "')");
  ExpectPanic(con, Op::Children, SCHEMAS);
}

void Rest(const char *endpoint) {
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto options =
      std::string(" AS ns (TYPE LANCE, ENDPOINT '") + endpoint + "')";
  for (auto stage : {INNER, PREPARE, BEFORE_PUBLISH}) {
    Query(con, "ATTACH 'default'" + options);
    ExpectPanic(con, Op::Children, SCHEMAS, stage);
    ExpectListed(Query(con, SCHEMAS), Op::Children);
    ExpectPanic(con, Op::Tables, SHOW_TABLES, stage);
    ExpectListed(Query(con, SHOW_TABLES), Op::Tables);
    if (stage == INNER) {
      // Fail before any overwrite, including the second list at CTAS sink
      // startup.
      ExpectPanic(con, Op::Tables,
                  "CREATE OR REPLACE TABLE ns.main.alpha(i INTEGER)");
      auto ctas = "CREATE OR REPLACE TABLE ns.main.alpha AS SELECT 1 AS i";
      ExpectPanic(con, Op::Tables, ctas);
      ExpectPanic(con, Op::Tables, ctas, INNER, 2);
      ExpectListed(Query(con, SHOW_TABLES), Op::Tables);
    }
    Query(con, "DETACH ns");
  }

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
} // namespace

int main(int argc, char **argv) {
  try {
    Check(argc == 4, "usage: namespace_boundary <abort|local|abi|sql> "
                     "<directory-root> <rest-endpoint>");
    std::string mode = argv[1];
    Check(lance_test_unwind() == (mode != "abort"),
          "archive panic strategy mismatch");
    if (mode == "abort") {
      Arm(Op::Directory);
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
      Local(argv[2], argv[3]);
      CheckReadAbi(argv[2]);
      CheckReadSql(argv[2]);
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
        for (auto stage : {INNER, PREPARE, BEFORE_PUBLISH}) {
          CheckAbi(op, argv[3], stage, true);
        }
      }
    } else {
      Check(mode == "sql", "unknown mode");
      Rest(argv[3]);
    }
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "namespace_boundary: %s\n", ex.what());
    return 1;
  }
}
