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

ParserExtensionParseResult ParseIndexSql(const string &sql) {
  auto tokens = TokenizeSql(sql);
  return LanceParseIndexTokens(nullptr, tokens);
}

void ExpectErrorContains(const ParserExtensionParseResult &res,
                         const string &substr, const char *what) {
  bool ok = res.type == ParserExtensionResultType::DISPLAY_EXTENSION_ERROR &&
            res.consumed_tokens < 0 && res.error.find(substr) != string::npos;
  if (!ok) {
    std::printf("  actual: type=%d consumed=%lld err='%s' expected~='%s'\n",
                static_cast<int>(res.type),
                static_cast<long long>(res.consumed_tokens), res.error.c_str(),
                substr.c_str());
  }
  Check(ok, what);
}

void ExpectNoMatch(const ParserExtensionParseResult &res, const char *what) {
  bool ok = res.type == ParserExtensionResultType::DISPLAY_ORIGINAL_ERROR &&
            res.consumed_tokens == 0;
  if (!ok) {
    std::printf("  actual: type=%d consumed=%lld err='%s'\n",
                static_cast<int>(res.type),
                static_cast<long long>(res.consumed_tokens), res.error.c_str());
  }
  Check(ok, what);
}

void TestIndexStatements() {
  // Quoted index name, quoted catalog/table, double-quoted column with comma,
  // paren, escaped quotes, comments, and mixed WITH keys.
  {
    auto res = ParseIndexSql(
        "/* lead */ CREATE INDEX IF NOT EXISTS \"my-idx\"\"1\" ON "
        "\"qa\"\"; 数据\".main.\"sales.q1\" (\"a,b)\"\"c\") "
        "USING \"IVF-PQ\" WITH (\"Num_Partitions\" = 4, METRIC_TYPE = 'l2', "
        "replace = '1', train = 0, hnsw_prefetch_distance = NULL);");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.consumed_tokens > 0,
          "create index complex quoted parses");
    if (res.parse_data) {
      auto &data = res.parse_data->Cast<LanceIndexParseData>();
      Check(data.kind == LanceIndexStmtKind::Create, "create kind");
      Check(data.if_clause, "create if_clause");
      Check(data.index_name == "my-idx\"1", "create index_name unquoted");
      Check(!data.target.is_path &&
                data.target.target_sql == "\"qa\"\"; 数据\".main.\"sales.q1\"",
            "create target_sql preserves quotes");
      Check(data.column_segments.size() == 1 &&
                data.column_segments[0].size() == 1 &&
                data.column_segments[0][0] == "a,b)\"c",
            "create column segment decoded");
      Check(FormatLanceFieldPath(data.column_segments[0]) == "`a,b)\"c`",
            "create column formatted to Lance field path");
      Check(data.index_type == "IVF_PQ", "create index_type normalized");
      Check(data.replace && !data.train, "create replace=1 train=0");
      Check(data.params_json == "{\"num_partitions\":4,\"metric_type\":\"l2\","
                                "\"hnsw_prefetch_distance\":null}",
            "create params_json encoded");

      auto copy = data.Copy();
      auto &copy_data = copy->Cast<LanceIndexParseData>();
      Check(copy_data.index_name == data.index_name &&
                copy_data.target == data.target &&
                copy_data.column_segments == data.column_segments &&
                copy_data.params_json == data.params_json &&
                copy_data.if_clause == data.if_clause,
            "create Copy() preserves all fields");
      Check(data.ToString().find("\"my-idx\"\"1\"") != string::npos &&
                data.ToString().find("IF NOT EXISTS") != string::npos,
            "create ToString() quotes index_name and preserves IF NOT EXISTS");
    }
  }

  // Nested backtick + double-quoted mixed path on dataset URI.
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/tmp/a.lance' (\"escaped\".`a``b`) USING BTREE;");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "create index mixed double-quote + backtick path");
    if (res.parse_data) {
      auto &data = res.parse_data->Cast<LanceIndexParseData>();
      Check(data.target.is_path && data.target.dataset_uri == "/tmp/a.lance",
            "path target decoded");
      Check(FormatLanceFieldPath(data.column_segments[0]) == "escaped.`a``b`",
            "mixed path formats cleanly");
    }
  }

  // Unquoted index named `if` must not break MatchIfNotExists rollback.
  {
    auto res = ParseIndexSql("CREATE INDEX if ON '/p' (id) USING BTREE");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().index_name == "if" &&
              !res.parse_data->Cast<LanceIndexParseData>().if_clause,
          "create index named unquoted 'if' succeeds via rollback");
  }

  // Quoted keyword index name `"on"` and post-dot reserved table `ns.default.t`
  {
    auto res = ParseIndexSql(
        "CREATE INDEX \"on\" ON ns.default.order (\"vector\") USING BTREE");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().index_name == "on" &&
              res.parse_data->Cast<LanceIndexParseData>().target.target_sql ==
                  "ns.default.order",
          "create index quoted 'on' + post-dot reserved ns.default.order");
  }

  // Missing index name, greedy WITH, whitespace index type, retrain, params
  // exclusivity, bool strictness.
  ExpectErrorContains(ParseIndexSql("CREATE INDEX ON '/p' (id) USING BTREE"),
                      "CREATE INDEX requires an index name",
                      "missing index name before ON");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX IF NOT EXISTS ON '/p' (id) USING BTREE"),
      "CREATE INDEX requires an index name",
      "missing index name after IF NOT EXISTS");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON '/p' (id) USING WITH (a=1)"),
      "CREATE INDEX requires USING <type>", "USING WITH rejected");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON '/p' (id) USING \"   \""),
      "CREATE INDEX requires USING <type>", "whitespace USING rejected");
  ExpectErrorContains(
      ParseIndexSql(
          "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (retrain=false)"),
      "CREATE INDEX does not accept retrain", "retrain=false rejected");
  ExpectErrorContains(
      ParseIndexSql(
          "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (replace=+1)"),
      "WITH replace must be a boolean", "replace=+1 rejected");
  ExpectErrorContains(
      ParseIndexSql(
          "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (train=\"true\")"),
      "invalid value in WITH clause", "train=\"true\" rejected");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON '/p' (id) USING BTREE WITH "
                    "(metric_type='l2', params='{}')"),
      "WITH params cannot be combined with other index options",
      "params exclusivity reverse order");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON '/p' (id) USING BTREE WITH "
                    "(metric_type='l2', METRIC_TYPE='cosine')"),
      "Duplicate option \"METRIC_TYPE\" in WITH clause",
      "duplicate option preserves raw_key");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON qidx..\"sales.q1\" (id) USING BTREE"),
      "Zero-length identifier", "create index deferred .. target error");

  // Native DuckDB CREATE INDEX (USING before columns) MUST return NoMatch
  // even with a single-quoted table name!
  ExpectNoMatch(ParseIndexSql("CREATE INDEX idx ON 'tbl' USING BTREE (id)"),
                "native CREATE INDEX on quoted string table returns NoMatch");
  ExpectNoMatch(ParseIndexSql("CREATE INDEX idx ON tbl USING BTREE (id)"),
                "native CREATE INDEX USING-before-cols returns NoMatch");
  ExpectNoMatch(ParseIndexSql("CREATE INDEX idx ON tbl ()"),
                "malformed native CREATE INDEX without USING returns NoMatch");
  ExpectErrorContains(ParseIndexSql("CREATE INDEX idx ON tbl () USING BTREE"),
                      "CREATE INDEX requires a non-empty column list",
                      "Lance CREATE INDEX empty () with USING commits");
  // Omitted WITH, empty WITH (), control-only WITH, params valid combo & errors
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/p' (id) USING BTREE (num_partitions = 1)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().params_json ==
                  "{\"num_partitions\":1}",
          "CREATE INDEX omitted WITH keyword succeeds");
  }
  {
    auto res = ParseIndexSql("CREATE INDEX idx ON '/p' (id) USING BTREE "
                             "WITH ()");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().params_json.empty(),
          "CREATE INDEX empty WITH () yields empty params_json");
  }
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (replace = true, "
        "train = false)");
    auto &data = res.parse_data->Cast<LanceIndexParseData>();
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              data.replace && !data.train && data.params_json.empty(),
          "CREATE INDEX control-only WITH yields empty params_json");
  }
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/p' (id) USING BTREE WITH "
        "(params = '{\"num_partitions\":1}', replace = true, train = false)");
    auto &data = res.parse_data->Cast<LanceIndexParseData>();
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              data.replace && !data.train &&
              data.params_json == "{\"num_partitions\":1}",
          "CREATE INDEX params combined with replace/train succeeds");
  }
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (params = '')");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().params_json.empty(),
          "CREATE INDEX empty params string literal succeeds");
  }
  ExpectErrorContains(
      ParseIndexSql(
          "CREATE INDEX idx ON '/p' (id) USING BTREE WITH (params = 123)"),
      "WITH params must be a single-quoted string literal",
      "CREATE INDEX non-string params rejected");
  {
    auto res =
        ParseIndexSql("CREATE INDEX idx ON '/p' (vec) USING IVF_FLAT WITH "
                      "(metric_type = cosine)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().params_json ==
                  "{\"metric_type\":\"cosine\"}",
          "CREATE INDEX bare-word WITH value encodes as JSON string");
  }
  ExpectErrorContains(
      ParseIndexSql(string("CREATE INDEX idx ON qidx.main.\"sales.q1") + '\0' +
                    "extra\" (id) USING BTREE"),
      "Lance identifiers cannot contain NUL bytes",
      "CREATE INDEX NUL byte in post-dot segment through probe");
  ExpectErrorContains(
      ParseIndexSql("CREATE INDEX idx ON ns.main.`t` (id) USING BTREE"),
      "expected dataset path or table identifier",
      "CREATE INDEX post-dot backtick table commits and errors");

  // DROP INDEX & SHOW INDEXES
  {
    auto res = ParseIndexSql(
        "DROP INDEX IF EXISTS \"my-idx\" ON ns.main.\"sales.q1\"");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "drop index quoted name + quoted table");
    auto &data = res.parse_data->Cast<LanceIndexParseData>();
    Check(data.index_name == "my-idx" && data.if_clause &&
              data.ToString() ==
                  "DROP INDEX IF EXISTS \"my-idx\" ON ns.main.\"sales.q1\"",
          "drop index fields and ToString");
  }
  ExpectNoMatch(ParseIndexSql("DROP INDEX my_idx"),
                "native DROP INDEX returns NoMatch");
  ExpectNoMatch(ParseIndexSql("DROP INDEX on"),
                "bare native DROP INDEX on returns NoMatch (B1)");
  ExpectNoMatch(ParseIndexSql("DROP INDEX IF EXISTS on"),
                "bare native DROP INDEX IF EXISTS on returns NoMatch (B1)");
  ExpectNoMatch(
      ParseIndexSql(string("DROP INDEX \"foo") + '\0' + "bar\" BAD"),
      "native DROP INDEX with NUL name and no ON returns NoMatch (B1)");
  ExpectErrorContains(
      ParseIndexSql(string("DROP INDEX \"foo") + '\0' + "bar\" ON ns.main.t"),
      "Lance identifiers cannot contain NUL bytes",
      "Lance DROP INDEX with NUL name followed by ON commits (B1)");
  {
    string long_if = "DROP INDEX IF";
    for (idx_t i = 0; i < 1000; i++) {
      long_if += " tok";
    }
    ExpectNoMatch(ParseIndexSql(long_if),
                  "long DROP INDEX IF lookahead completes linearly (SF1)");
  }
  ExpectNoMatch(
      ParseIndexSql("DROP INDEX IF foo; CREATE INDEX a ON b (c) USING BTREE"),
      "DROP INDEX IF lookahead does not cross semicolon");
  ExpectErrorContains(ParseIndexSql("DROP INDEX IF foo ON ns.main.t"),
                      "DROP INDEX IF requires EXISTS",
                      "DROP INDEX IF foo ON commits");
  ExpectErrorContains(ParseIndexSql("DROP INDEX ON ns.main.t"),
                      "DROP INDEX requires an index name",
                      "DROP INDEX missing name before ON");
  ExpectErrorContains(ParseIndexSql("DROP INDEX idx ON qidx..\"sales.q1\""),
                      "Zero-length identifier", "DROP INDEX .. target error");
  ExpectErrorContains(
      ParseIndexSql(string("DROP INDEX by_id ON qidx.main.\"sales.q1") + '\0' +
                    "extra\""),
      "Lance identifiers cannot contain NUL bytes",
      "DROP INDEX NUL byte in post-dot segment");

  {
    auto res = ParseIndexSql("SHOW INDEXES FROM ns.default.\"t\"");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceIndexParseData>().target.target_sql ==
                  "ns.default.\"t\"",
          "SHOW INDEXES FROM ns.default.\"t\"");
  }
  ExpectNoMatch(ParseIndexSql("SHOW INDEXES WHERE name = 'x'"),
                "SHOW INDEXES without ON/FROM returns NoMatch");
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
  TestIndexStatements();
  TestMaintenanceStatements();
  TestJsonAndHelpers();
  if (g_failures > 0) {
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
  }
  std::printf("ALL PASSED\n");
  return 0;
}
