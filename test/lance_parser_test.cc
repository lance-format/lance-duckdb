#include "lance_parser.hpp"

#include "duckdb.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/peg/compiled_grammar.hpp"
#include "duckdb/parser/peg/tokenizer/parser_tokenizer.hpp"
#include "duckdb/parser/peg/tokenizer/tokenizer.hpp"
#include "duckdb/parser/statement/extension_statement.hpp"
#include "duckdb/parser/token_iterator.hpp"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace duckdb;

namespace {

int g_failures = 0;

void Check(bool ok, const char *what) {
  if (ok) {
    std::printf("ok   %s\n", what);
  } else {
    g_failures++;
    std::printf("FAIL %s\n", what);
  }
}

vector<SimpleToken> TokenizeSql(const string &sql) {
  auto normalized = Parser::NormalizeSQLString(sql);
  auto grammar = CompiledGrammar::DefaultGrammar();
  ParserTokenizerBehavior behavior(normalized);
  grammar->GetTokenizer().TokenizeInput(behavior);
  TokenIterator iter(behavior);
  return iter.RemainingTokens();
}

void TestMaintenanceStatements() {
  // ParseSignedInt64 boundary tests (INT64_MIN, INT64_MAX, overflow)
  {
    auto test_signed = [](const string &sql_num, bool expect_ok,
                          int64_t expected) -> bool {
      auto tokens = TokenizeSql(sql_num);
      LanceTokenStream ts(tokens);
      int64_t val = 0;
      string err;
      bool ok = ts.ParseSignedInt64(val, err);
      return ok == expect_ok && (!expect_ok || val == expected);
    };
    Check(test_signed("-9223372036854775808", true,
                      std::numeric_limits<int64_t>::min()),
          "ParseSignedInt64 handles INT64_MIN without UB");
    Check(test_signed("9223372036854775807", true,
                      std::numeric_limits<int64_t>::max()),
          "ParseSignedInt64 handles INT64_MAX");
    Check(test_signed("9223372036854775808", false, 0),
          "ParseSignedInt64 rejects INT64_MAX + 1 overflow");
    Check(test_signed("-9223372036854775809", false, 0),
          "ParseSignedInt64 rejects INT64_MIN - 1 overflow");
  }
}

void TestJsonAndHelpers() {
  string raw = "a\\b\"c\n\r\t\b\f";
  raw.push_back('\0');
  raw.push_back('\x1f');
  raw += "数据";
  Check(EscapeLanceJsonString(raw) ==
            "a\\\\b\\\"c\\n\\r\\t\\b\\f\\u0000\\u001f数据",
        "EscapeLanceJsonString handles controls, NUL, and UTF-8 safely");
  Check(QuoteSqlIdentifier("plain_1") == "plain_1", "QuoteSqlIdentifier plain");
  Check(QuoteSqlIdentifier("my-idx\"1") == "\"my-idx\"\"1\"",
        "QuoteSqlIdentifier special + quote");
  Check(QuoteSqlIdentifier("select") == "\"select\"",
        "QuoteSqlIdentifier reserved keyword");
}

} // namespace

int main() {
  TestMaintenanceStatements();
  TestJsonAndHelpers();
  if (g_failures > 0) {
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
  }
  std::printf("ALL PASSED\n");
  return 0;
}
