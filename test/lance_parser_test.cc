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

ParserExtensionParseResult ParseMaintSql(const string &sql) {
  auto tokens = TokenizeSql(sql);
  return LanceParseMaintenanceTokens(nullptr, tokens);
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
  // OPTIMIZE: reserved keyword guard, trailing-dot WITH, max_overlays NULL,
  // compaction_mode NULL, RFC 8259 numbers, excluded_fragment_ids.
  {
    auto res = ParseMaintSql(
        "OPTIMIZE ns.default.t WITH (TARGET_ROWS_PER_FRAGMENT = 1_024, "
        "materialize_deletions_threshold = .5, max_overlays_per_fragment = "
        "NULL, compaction_mode = NULL, excluded_fragment_ids = [0, 1], "
        "ratio = 1.e2)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "OPTIMIZE complex WITH parses");
    if (res.parse_data) {
      auto &data = res.parse_data->Cast<LanceMaintenanceParseData>();
      Check(data.options_json == "{\"target_rows_per_fragment\":1024,"
                                 "\"materialize_deletions_threshold\":0.5,"
                                 "\"max_overlays_per_fragment\":null,"
                                 "\"compaction_mode\":\"NULL\","
                                 "\"excluded_fragment_ids\":[0,1],"
                                 "\"ratio\":1.0e2}",
            "OPTIMIZE options_json RFC 8259 & NULL parity");
    }
  }
  ExpectErrorContains(ParseMaintSql("OPTIMIZE;"),
                      "expected dataset path or table identifier",
                      "OPTIMIZE; empty target");
  ExpectErrorContains(ParseMaintSql("OPTIMIZE WITH (num_threads = 1)"),
                      "expected dataset path or table identifier",
                      "OPTIMIZE WITH (...) missing target rejected");
  ExpectErrorContains(ParseMaintSql("OPTIMIZE a. WITH (num_threads = 1)"),
                      "expected dataset path or table identifier",
                      "OPTIMIZE a. WITH (...) trailing dot rejected");
  {
    auto res = ParseMaintSql("OPTIMIZE a.with WITH (num_threads = 1)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>()
                      .target.target_sql == "a.with",
          "OPTIMIZE post-dot table literally named 'with' succeeds");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE '/p' (num_threads = 1, scope = all)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"num_threads\":1,\"scope\":\"all\"}",
          "OPTIMIZE omitted WITH and bare-word keyword value succeed");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE '/p' WITH ()");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>()
                  .options_json.empty(),
          "OPTIMIZE empty WITH () yields empty options_json");
  }
  {
    auto res =
        ParseMaintSql("OPTIMIZE t WITH (max_overlays_per_fragment = 'NULL')");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"max_overlays_per_fragment\":\"NULL\"}",
          "OPTIMIZE single-quoted 'NULL' stays JSON string on nullable key");
  }
  ExpectErrorContains(ParseMaintSql("OPTIMIZE $"),
                      "expected dataset path or table identifier",
                      "OPTIMIZE $ EOF lone dollar rejected");
  ExpectErrorContains(ParseMaintSql("OPTIMIZE `a.b`"),
                      "expected dataset path or table identifier",
                      "OPTIMIZE backtick table rejected");
  ExpectErrorContains(ParseMaintSql("OPTIMIZE t WITH (num_threads = 01)"),
                      "invalid numeric literal",
                      "leading zero JSON number rejected");
  ExpectErrorContains(ParseMaintSql("OPTIMIZE t WITH (num_threads = 1..2)"),
                      "invalid numeric literal", "double-dot number rejected");
  ExpectErrorContains(
      ParseMaintSql("OPTIMIZE t WITH (excluded_fragment_ids = [1_000])"),
      "OPTIMIZE excluded_fragment_ids must be a list of unsigned integers",
      "excluded_fragment_ids rejects underscore via raw_text");
  ExpectErrorContains(
      ParseMaintSql("OPTIMIZE t WITH (excluded_fragment_ids = [0, 'x'])"),
      "OPTIMIZE excluded_fragment_ids must be a list of unsigned integers",
      "excluded_fragment_ids rejects string element");

  // VACUUM LANCE: versions list errors (parse vs unsigned integers)
  {
    auto res = ParseMaintSql(
        "VACUUM LANCE vac.t WITH (versions = [1, 1, 4], older_than_seconds = "
        "-1, dry_run = true)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"versions\":[1,1,4],\"older_than_seconds\":-1,"
                  "\"dry_run\":true}",
          "VACUUM LANCE preserves duplicates and negative int");
  }
  {
    auto res = ParseMaintSql("VACUUM LANCE vac.t WITH (versions = [])");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"versions\":[]}",
          "VACUUM LANCE allows empty versions [] for Rust validation");
  }
  ExpectErrorContains(
      ParseMaintSql("VACUUM LANCE vac.t WITH (versions = [1,])"), "parse",
      "VACUUM versions [1,] error contains 'parse'");
  ExpectErrorContains(
      ParseMaintSql("VACUUM LANCE vac.t WITH (versions = [1, NULL])"),
      "VACUUM versions must be a list of unsigned integers",
      "VACUUM versions [1, NULL]");
  ExpectErrorContains(
      ParseMaintSql("VACUUM LANCE vac.t WITH (versions = NULL)"),
      "VACUUM versions must be a list of unsigned integers",
      "VACUUM versions = NULL");
  ExpectErrorContains(
      ParseMaintSql("VACUUM LANCE vac.t WITH (versions = [[1]])"), "parse",
      "nested list rejected iteratively");
  ExpectErrorContains(
      ParseMaintSql(
          "VACUUM LANCE vac.t WITH (versions = [99999999999999999999999])"),
      "VACUUM versions must be a list of unsigned integers",
      "VACUUM versions uint64 overflow rejected");
  ExpectNoMatch(ParseMaintSql("VACUUM my_table"),
                "plain VACUUM returns NoMatch");

  // ALTER INDEX quoted name & ToString()
  {
    auto res = ParseMaintSql(
        "ALTER INDEX \"my-idx\" ON '/p' OPTIMIZE WITH (MODE = NULL)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "ALTER INDEX quoted name parses");
    auto &data = res.parse_data->Cast<LanceMaintenanceParseData>();
    Check(data.index_name == "my-idx" &&
              data.options_json == "{\"mode\":\"NULL\"}" &&
              data.ToString() == "ALTER INDEX \"my-idx\" ON '/p' OPTIMIZE",
          "ALTER INDEX unquoted name, mode=NULL string, quoted ToString");
  }
  ExpectErrorContains(ParseMaintSql("ALTER INDEX ON '/p' OPTIMIZE"),
                      "ALTER INDEX requires an index name",
                      "ALTER INDEX missing name before ON");

  // ALTER TABLE commit points, deferred target errors, BRANCH/TAG, AUTO_CLEANUP
  ExpectNoMatch(ParseMaintSql("ALTER TABLE t ADD COLUM x INT"),
                "invalid native ALTER TABLE ADD COLUM is NOT hijacked");
  ExpectNoMatch(ParseMaintSql("ALTER TABLE t DROP COLUMN x"),
                "native ALTER TABLE DROP COLUMN is NOT hijacked");
  ExpectNoMatch(ParseMaintSql("ALTER TABLE a..b ADD COLUM x INT"),
                "invalid native ALTER TABLE with .. target is NOT hijacked");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE tag_ns..\"tag.case\" DROP TAG 'release-2'"),
      "Zero-length identifier",
      "ALTER TABLE deferred .. target error fires on DROP TAG");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main. DROP BRANCH 'old'"),
      "expected dataset path or table identifier",
      "ALTER TABLE trailing dot before DROP BRANCH does not swallow DROP");
  {
    auto res = ParseMaintSql(
        "ALTER TABLE ns.main.set SET AUTO_CLEANUP WITH (INTERVAL = 1, "
        "older_than = '1d', delete_concurrency = 9223372036854775807)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>()
                      .target.target_sql == "ns.main.set",
          "table literally named 'set' before SET AUTO_CLEANUP succeeds");
  }
  ExpectErrorContains(ParseMaintSql("ALTER TABLE '/p' OPTIMIZE INDEXES extra"),
                      "WITH clause must be a parenthesized key=value list",
                      "OPTIMIZE INDEXES extra preserves exact error contract");
  ExpectErrorContains(ParseMaintSql("ALTER TABLE '/p' SET AUTO_CLEANUP"),
                      "AUTO_CLEANUP requires interval and older_than",
                      "SET AUTO_CLEANUP without WITH fails");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE '/p' SET AUTO_CLEANUP WITH ()"),
      "AUTO_CLEANUP requires interval and older_than",
      "SET AUTO_CLEANUP WITH () fails");
  {
    auto res = ParseMaintSql(
        "ALTER TABLE ns.main.\"sales.q1\" CREATE BRANCH 'exp/test' FROM BRANCH "
        "'old' AT VERSION 1");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "CREATE BRANCH FROM BRANCH AT VERSION parses");
    if (res.parse_data) {
      auto &data = res.parse_data->Cast<LanceMaintenanceParseData>();
      Check(data.kind == LanceMaintenanceStmtKind::CHANGE_REF &&
                data.change.create && data.change.branch &&
                data.change.name == "exp/test" &&
                data.change.from_branch == "old" && data.change.version == 1,
            "CREATE BRANCH fields match");
      auto copy = data.Copy();
      Check(copy->Cast<LanceMaintenanceParseData>().change == data.change &&
                data.ToString().find("FROM BRANCH 'old' AT VERSION 1") !=
                    string::npos,
            "CREATE BRANCH Copy() and ToString()");
    }
  }
  {
    auto res = ParseMaintSql("ALTER TABLE ns.main.t CREATE BRANCH 'latest'");
    Check(
        res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
            res.parse_data->Cast<LanceMaintenanceParseData>().change.version ==
                0,
        "CREATE BRANCH without AT VERSION succeeds");
  }
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t CREATE BRANCH 'bad' AT VERSION 0"),
      "expected AT VERSION followed by a positive integer",
      "CREATE BRANCH AT VERSION 0 fails");
  {
    auto res = ParseMaintSql("ALTER TABLE ns.main.t CREATE TAG 'release' "
                             "FROM BRANCH 'qa/it''s' AT VERSION 2");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL,
          "CREATE TAG FROM BRANCH AT VERSION parses");
    if (res.type == ParserExtensionResultType::PARSE_SUCCESSFUL) {
      auto &data = res.parse_data->Cast<LanceMaintenanceParseData>();
      Check(data.kind == LanceMaintenanceStmtKind::CHANGE_REF &&
                data.change.create && !data.change.branch &&
                data.change.name == "release" &&
                data.change.from_branch == "qa/it's" &&
                data.change.version == 2,
            "CREATE TAG preserves the source branch and version");
      auto copy = data.Copy();
      Check(copy->Cast<LanceMaintenanceParseData>().change == data.change &&
                copy->ToString() ==
                    "ALTER TABLE ns.main.t CREATE TAG "
                    "'release' FROM BRANCH 'qa/it''s' AT VERSION 2",
            "CREATE TAG Copy() and ToString() preserve escaped branch names");
    }
  }
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t CREATE TAG 't' FROM BRANCH 'dev'"),
      "expected AT VERSION followed by a positive integer",
      "CREATE TAG FROM BRANCH requires a version");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t CREATE TAG 't' FROM BRANCH 'dev' "
                    "AT VERSION 0"),
      "expected AT VERSION followed by a positive integer",
      "CREATE TAG FROM BRANCH rejects version zero");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t DROP TAG 't' FROM BRANCH 'dev'"),
      "unexpected trailing tokens after DROP TAG or DROP BRANCH",
      "DROP TAG rejects FROM BRANCH");
  // Additional maintenance/ref edge cases (Angle 2 S1 & Angle 1 S3)
  {
    auto res = ParseMaintSql("VACUUM LANCE '/p' (older_than_seconds = 0)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"older_than_seconds\":0}",
          "VACUUM LANCE omitted WITH succeeds");
  }
  {
    auto res = ParseMaintSql("VACUUM LANCE '/p' WITH ()");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>()
                  .options_json.empty(),
          "VACUUM LANCE empty WITH () yields empty options_json");
  }
  ExpectErrorContains(ParseMaintSql("VACUUM LANCE t WITH (versions = [+1])"),
                      "VACUUM versions must be a list of unsigned integers",
                      "VACUUM versions rejects leading '+' via raw_text");
  {
    auto res = ParseMaintSql("ALTER INDEX idx ON '/p' OPTIMIZE (mode = merge)");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"mode\":\"merge\"}",
          "ALTER INDEX omitted WITH and bare-word mode succeed");
  }
  {
    auto res = ParseMaintSql("ALTER INDEX idx ON '/p' OPTIMIZE WITH ()");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>()
                  .options_json.empty(),
          "ALTER INDEX empty WITH () yields empty options_json");
  }
  {
    auto res = ParseMaintSql(
        "ALTER TABLE '/p' SET AUTO_CLEANUP (interval = +1, older_than = '1d')");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"interval\":1,\"older_than\":\"1d\"}",
          "SET AUTO_CLEANUP omitted WITH and +1 interval succeed");
  }
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE '/p' SET AUTO_CLEANUP WITH (older_than = 1)"),
      "AUTO_CLEANUP older_than must be a single-quoted string literal",
      "SET AUTO_CLEANUP non-string older_than fails");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE '/p' SET AUTO_CLEANUP WITH (interval = -1, "
                    "older_than = '1d')"),
      "AUTO_CLEANUP interval must be > 0",
      "SET AUTO_CLEANUP negative interval fails");
  {
    auto res = ParseMaintSql(
        "ALTER TABLE ns.main.t CREATE BRANCH 'b' FROM BRANCH 'old'");
    auto &data = res.parse_data->Cast<LanceMaintenanceParseData>();
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              data.change.from_branch == "old" && data.change.version == 0,
          "CREATE BRANCH FROM BRANCH without AT VERSION succeeds");
  }
  ExpectErrorContains(ParseMaintSql("ALTER TABLE '/p' CREATE BRANCH 'b'"),
                      "reference changes require an attached Lance table",
                      "CREATE BRANCH on path target rejected");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t CREATE BRANCH 'b' FROM 'old'"),
      "expected FROM BRANCH followed by a branch name",
      "CREATE BRANCH missing BRANCH after FROM rejected");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t CREATE TAG 't' AT VERSION 1 extra"),
      "expected AT VERSION followed by a positive integer",
      "CREATE TAG trailing tokens rejected");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.t DROP BRANCH 'b' extra"),
      "unexpected trailing tokens after DROP TAG or DROP BRANCH",
      "DROP BRANCH trailing tokens rejected");
  ExpectErrorContains(ParseMaintSql("ALTER TABLE DROP TAG 'x'"),
                      "expected dataset path or table identifier",
                      "ALTER TABLE missing target before DROP TAG errors");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE SET AUTO_CLEANUP WITH (interval = 1, "
                    "older_than = '1d')"),
      "expected dataset path or table identifier",
      "ALTER TABLE missing target before SET AUTO_CLEANUP errors");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE tag_ns..5 DROP TAG 'x'"),
      "Zero-length identifier",
      "ALTER TABLE ..5 target deferred error fires on DROP TAG");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE a.b.c.d DROP TAG 'x'"),
      "expected dataset path or table identifier",
      "ALTER TABLE 4-segment target deferred error fires on DROP TAG");
  ExpectErrorContains(
      ParseMaintSql("ALTER TABLE ns.main.`t` DROP TAG 'x'"),
      "expected dataset path or table identifier",
      "ALTER TABLE post-dot backtick table deferred error fires (S3)");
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

void TestEndToEndMultiStatementPeeling() {
  DuckDB db(nullptr);
  auto &config = DBConfig::GetConfig(*db.instance);

  ParserExtension idx_ext;
  idx_ext.parse_function = LanceParseIndexTokens;
  idx_ext.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(idx_ext));

  ParserExtension maint_ext;
  maint_ext.parse_function = LanceParseMaintenanceTokens;
  maint_ext.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(maint_ext));

  Connection con(db);
  auto stmts = con.ExtractStatements(
      "CREATE INDEX \"my-idx\" ON \"qa\"\"; 数据\".main.\"t\" (\"a,b\") "
      "USING BTREE; SELECT 42; OPTIMIZE ns.default.t WITH (num_threads = 2);");
  Check(stmts.size() == 3, "ExtractStatements peels 3 mixed statements");
  if (stmts.size() == 3) {
    Check(stmts[0]->type == StatementType::EXTENSION_STATEMENT &&
              stmts[1]->type == StatementType::SELECT_STATEMENT &&
              stmts[2]->type == StatementType::EXTENSION_STATEMENT,
          "ExtractStatements statement types match");
  }

  // Verify DuckDB 2.0 PEG backtrack mutations across all distinct mutation
  // paths (TABLE_NAME, SETTING_NAME, COLUMN_NAME) via
  // Connection::ExtractStatements.
  {
    auto path_stmts = con.ExtractStatements(
        "CREATE INDEX \"my-idx\" ON '/tmp/ds.lance' (\"a,b\") USING BTREE; "
        "DROP INDEX \"my-idx\" ON '/tmp/ds.lance'; "
        "SHOW INDEXES ON '/tmp/ds.lance'; "
        "SHOW MAINTENANCE ON '/tmp/ds.lance'; "
        "VACUUM LANCE '/tmp/ds.lance' WITH (older_than_seconds = 0); "
        "ALTER TABLE '/tmp/ds.lance' UNSET AUTO_CLEANUP; "
        "ALTER TABLE ns.main.t DROP TAG 'v1'; "
        "ALTER TABLE ns.main.t DROP BRANCH 'b1';");
    Check(path_stmts.size() == 8,
          "ExtractStatements peels all 8 PEG backtrack mutation paths");
    if (path_stmts.size() == 8) {
      auto get_idx = [&](idx_t i) -> LanceIndexParseData * {
        auto *ext = dynamic_cast<ExtensionStatement *>(path_stmts[i].get());
        return ext ? dynamic_cast<LanceIndexParseData *>(ext->parse_data.get())
                   : nullptr;
      };
      auto get_maint = [&](idx_t i) -> LanceMaintenanceParseData * {
        auto *ext = dynamic_cast<ExtensionStatement *>(path_stmts[i].get());
        return ext ? dynamic_cast<LanceMaintenanceParseData *>(
                         ext->parse_data.get())
                   : nullptr;
      };
      auto *d0 = get_idx(0);
      auto *d1 = get_idx(1);
      auto *d2 = get_idx(2);
      auto *d3 = get_maint(3);
      auto *d4 = get_maint(4);
      auto *d5 = get_maint(5);
      auto *d6 = get_maint(6);
      auto *d7 = get_maint(7);
      Check(d0 && d0->target.is_path &&
                d0->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements CREATE INDEX preserves path target");
      Check(d1 && d1->target.is_path &&
                d1->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements DROP INDEX preserves path target");
      Check(d2 && d2->target.is_path &&
                d2->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements SHOW INDEXES handles SETTING_NAME + path");
      Check(d3 && d3->target.is_path &&
                d3->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements SHOW MAINTENANCE handles SETTING_NAME + path");
      Check(d4 && d4->target.is_path &&
                d4->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements VACUUM LANCE handles TABLE_NAME + path");
      Check(d5 && d5->target.is_path &&
                d5->target.dataset_uri == "/tmp/ds.lance",
            "ExtractStatements ALTER TABLE UNSET AUTO_CLEANUP preserves path");
      Check(d6 && d6->kind == LanceMaintenanceStmtKind::CHANGE_REF &&
                !d6->change.branch && !d6->change.create &&
                d6->change.name == "v1",
            "ExtractStatements ALTER TABLE DROP TAG handles COLUMN_NAME");
      Check(d7 && d7->kind == LanceMaintenanceStmtKind::CHANGE_REF &&
                d7->change.branch && !d7->change.create &&
                d7->change.name == "b1",
            "ExtractStatements ALTER TABLE DROP BRANCH handles COLUMN_NAME");
    }
  }

  // Compare with an unmodified DuckDB instance. A blacklist of extension
  // error messages misses new diagnostics and does not check the error
  // location.
  DuckDB native_db(nullptr);
  Connection native(native_db);
  auto parse_error = [](Connection &connection, const string &sql) -> string {
    try {
      connection.ExtractStatements(sql);
    } catch (const std::exception &ex) {
      ErrorData error(ex);
      if (error.Type() != ExceptionType::PARSER) {
        throw;
      }
      return error.RawMessage();
    }
    return "";
  };
  auto expect_native_error = [&](const string &sql, const char *label) {
    const auto expected = parse_error(native, sql);
    Check(!expected.empty() && expected == parse_error(con, sql), label);
  };
  expect_native_error("ALTER TABLE t DROP tag CASCAD;",
                      "DROP tag keeps native error for misspelled CASCADE");
  expect_native_error("ALTER TABLE t DROP branch, ADD COLUM x INT;",
                      "DROP branch keeps native error in a later action");
  expect_native_error("ALTER TABLE t DROP tag, ADD COLUM x INT;",
                      "DROP tag keeps native error in a later action");
  for (const auto &name : {"tag", "branch"}) {
    auto sql = string("ALTER TABLE t DROP ") + name + ";";
    const auto original = native.ExtractStatements(sql);
    const auto actual = con.ExtractStatements(sql);
    Check(original.size() == 1 && actual.size() == 1 &&
              original[0]->type == StatementType::ALTER_STATEMENT &&
              actual[0]->type == original[0]->type,
          sql.c_str());
  }
  ExpectErrorContains(ParseMaintSql("ALTER TABLE t DROP TAG ''"),
                      "expected a non-empty tag name",
                      "DROP TAG with empty literal keeps Lance diagnostic");
  ExpectErrorContains(ParseMaintSql("ALTER TABLE t DROP BRANCH ''"),
                      "expected a non-empty branch name",
                      "DROP BRANCH with empty literal keeps Lance diagnostic");
  expect_native_error(
      "ALTER TABLE foo ADD COLUM bar INT;",
      "ExtractStatements does not hijack native ALTER TABLE syntax error");
  expect_native_error(
      "DROP INDEX on;",
      "ExtractStatements does not hijack bare native DROP INDEX on");
  expect_native_error(
      string("DROP INDEX \"a") + '\0' + "b\" BAD;",
      "ExtractStatements does not hijack native DROP INDEX NUL without ON");
}

} // namespace

int main() {
  TestIndexStatements();
  TestMaintenanceStatements();
  TestJsonAndHelpers();
  TestEndToEndMultiStatementPeeling();
  if (g_failures > 0) {
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
  }
  std::printf("ALL PASSED\n");
  return 0;
}
