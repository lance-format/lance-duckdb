#include "lance_parser.hpp"

#include "duckdb.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/json_document.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/extension_callback_manager.hpp"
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

namespace duckdb {

namespace {

int g_failures = 0;

struct CountingParserInfo final : public ParserExtensionInfo {
  idx_t calls = 0;
  vector<SimpleToken> tokens;
};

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

vector<string> TargetPath(const LanceParsedTarget &target) {
  vector<string> out;
  for (const auto &part : target.table_name.Path()) {
    out.push_back(part.GetIdentifierName());
  }
  return out;
}

void ExpectErrorContains(const ParserExtensionParseResult &res,
                         const char *substr, const char *what) {
  const bool ok =
      res.type == ParserExtensionResultType::DISPLAY_EXTENSION_ERROR &&
      res.consumed_tokens < 0 && res.error.find(substr) != string::npos;
  if (!ok) {
    std::printf("  expected error containing '%s', got type=%d consumed=%lld "
                "error='%s'\n",
                substr, static_cast<int>(res.type),
                static_cast<long long>(res.consumed_tokens), res.error.c_str());
  }
  Check(ok, what);
}

void ExpectNoMatch(const ParserExtensionParseResult &res, const char *what) {
  const bool ok =
      res.type == ParserExtensionResultType::DISPLAY_ORIGINAL_ERROR &&
      res.consumed_tokens == 0 && !res.parse_data;
  if (!ok) {
    std::printf("  expected NoMatch, got type=%d consumed=%lld error='%s'\n",
                static_cast<int>(res.type),
                static_cast<long long>(res.consumed_tokens), res.error.c_str());
  }
  Check(ok, what);
}

void TestIndexStatements() {
  // Complex CREATE INDEX with comments, IF NOT EXISTS, Unicode/semicolon/dot
  // quoted target, quoted special-char column, case-insensitive options, flags.
  {
    auto res = ParseIndexSql(
        "/* lead */ CREATE INDEX IF NOT EXISTS a.b ON "
        "\"qa\"\"; 数据\".main.\"sales.q1\" (\"a,b)\"\"c\") "
        "USING IVF_PQ WITH (Num_Partitions = 4, METRIC_TYPE = 'l2', "
        "replace = '1', train = 0, hnsw_prefetch_distance = NULL);");
    Check(res.type == ParserExtensionResultType::PARSE_SUCCESSFUL &&
              res.consumed_tokens > 0 && res.parse_data != nullptr,
          "create index complex quoted parses");
    if (res.parse_data) {
      auto &data = res.parse_data->Cast<LanceIndexParseData>();
      Check(data.kind == LanceIndexStmtKind::Create && data.if_clause &&
                data.index_name == "a.b" && !data.target.is_path &&
                TargetPath(data.target) ==
                    vector<string>{"qa\"; 数据", "main", "sales.q1"} &&
                data.columns.size() == 1 && data.columns[0].parsed &&
                data.columns[0].segments == vector<string>{"a,b)\"c"} &&
                FormatLanceFieldPath(data.columns[0].segments) == "`a,b)\"c`" &&
                data.index_type == "IVF_PQ" && data.replace && !data.train &&
                data.params_json ==
                    "{\"num_partitions\":4,\"metric_type\":\"l2\","
                    "\"hnsw_prefetch_distance\":\"NULL\"}",
            "create index complex fields and JSON match");
    }
  }

  // Mixed double-quote + backtick nested path, literal backtick, keyword name,
  // numeric name, post-dot reserved table, and bare dotted names.
  {
    auto res = ParseIndexSql(
        "CREATE INDEX idx ON '/tmp/a.lance' (\"escaped\".`a``b`) USING BTREE;");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceIndexParseData>().target.is_path &&
              res.parse_data->Cast<LanceIndexParseData>().target.dataset_uri ==
                  "/tmp/a.lance" &&
              FormatLanceFieldPath(res.parse_data->Cast<LanceIndexParseData>()
                                       .columns[0]
                                       .segments) == "escaped.`a``b`",
          "mixed double-quote + backtick path formats cleanly");
  }
  {
    auto res = ParseIndexSql(R"(CREATE INDEX i ON t ("a`b") USING BTREE)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceIndexParseData>().columns.size() == 1 &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].parsed &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].segments ==
                  vector<string>{"a`b"} &&
              FormatLanceFieldPath({"a`b"}) == "`a``b`",
          "literal backtick in top-level field");
  }
  {
    auto res = ParseIndexSql("CREATE INDEX if ON '/p' (id) USING BTREE");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceIndexParseData>().index_name == "if" &&
              !res.parse_data->Cast<LanceIndexParseData>().if_clause,
          "index named unquoted 'if' succeeds");
  }
  {
    auto res = ParseIndexSql(
        "CREATE INDEX 123 ON ns.default.order (\"vector\") USING BTREE");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceIndexParseData>().index_name == "123" &&
              TargetPath(res.parse_data->Cast<LanceIndexParseData>().target) ==
                  vector<string>{"ns", "default", "order"},
          "numeric index name + post-dot reserved ns.default.order");
  }
  for (const auto &name : {"on", "if.not", "a..b", "123.45"}) {
    for (const auto &sql :
         {string("CREATE INDEX ") + name + " ON t (x) USING BTREE",
          string("DROP INDEX ") + name + " ON t"}) {
      auto res = ParseIndexSql(sql);
      Check(res.parse_data &&
                res.parse_data->Cast<LanceIndexParseData>().index_name == name,
            sql.c_str());
    }
    auto res = ParseMaintSql(string("ALTER INDEX ") + name + " ON t OPTIMIZE");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().index_name ==
                  name,
          name);
  }
  for (const auto &name : {".b", "a.123", "123.a"}) {
    Check(
        !ParseIndexSql(string("CREATE INDEX ") + name + " ON t (x) USING BTREE")
                .parse_data &&
            !ParseIndexSql(string("DROP INDEX ") + name + " ON t").parse_data &&
            !ParseMaintSql(string("ALTER INDEX ") + name + " ON t OPTIMIZE")
                 .parse_data,
        name);
  }
  // Bare table/index identifiers preserve main's character set (ASCII alnum,
  // '_', non-leading '$', or non-ASCII >= 0x80 for tables) and reject raw
  // ASCII control bytes like 0x01, 0x1f, 0x7f; double-quoted table identifiers
  // continue to accept them.
  for (char c : {'\x01', '\x1f', '\x7f'}) {
    const string bare_ns = string("ns") + c + "x";
    const string quoted_ns = string("\"") + bare_ns + "\"";
    Check(!ParseIndexSql("CREATE INDEX idx ON " + bare_ns +
                         ".main.t (id) USING BTREE")
               .parse_data,
          "bare table name with ASCII control byte rejected on CREATE INDEX");
    Check(!ParseIndexSql("SHOW INDEXES ON " + bare_ns + ".main.t").parse_data,
          "bare table name with ASCII control byte rejected on SHOW INDEXES");
    Check(!ParseIndexSql("DROP INDEX idx ON " + bare_ns + ".main.t").parse_data,
          "bare table name with ASCII control byte rejected on DROP INDEX");
    Check(!ParseMaintSql("OPTIMIZE " + bare_ns + ".main.t").parse_data,
          "bare table name with ASCII control byte rejected on OPTIMIZE");
    Check(!ParseIndexSql("CREATE INDEX idx" + string(1, c) +
                         "x ON t (id) USING BTREE")
               .parse_data,
          "bare index name with ASCII control byte rejected");
    auto quoted_create = ParseIndexSql("CREATE INDEX idx ON " + quoted_ns +
                                       ".main.t (id) USING BTREE");
    Check(quoted_create.parse_data != nullptr &&
              TargetPath(quoted_create.parse_data->Cast<LanceIndexParseData>()
                             .target) == vector<string>{bare_ns, "main", "t"},
          "double-quoted table name with ASCII control byte stays accepted");
    auto quoted_opt = ParseMaintSql("OPTIMIZE " + quoted_ns + ".main.t");
    Check(
        quoted_opt.parse_data != nullptr &&
            TargetPath(quoted_opt.parse_data->Cast<LanceMaintenanceParseData>()
                           .target) == vector<string>{bare_ns, "main", "t"},
        "double-quoted table name with ASCII control byte accepted on "
        "OPTIMIZE");
  }

  // Valid WITH options: omitted WITH, empty WITH (), control-only WITH
  // (must yield empty params_json to preserve INVERTED defaults), explicit
  // params='{}', params+flags, retrain=false/0, trailing commas, bare words,
  // strict signed/unsigned/decimal JSON values including -0 -> -0.0.
  struct IndexOptionCase {
    const char *sql;
    bool replace;
    bool train;
    const char *expected_json;
  };
  for (const auto &tc : vector<IndexOptionCase>{
           {"CREATE INDEX i ON '/p' (id) USING BTREE (num_partitions = 1)",
            false, true, "{\"num_partitions\":1}"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH ()", false, true, ""},
           {"CREATE INDEX i ON '/p' (id) USING INVERTED WITH (replace=true, "
            "train=false)",
            true, false, ""},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (retrain=false,)",
            false, true, ""},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (retrain=0)", false,
            true, ""},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(params='{\"num_partitions\":1}', replace=true, train=false)",
            true, false, "{\"num_partitions\":1}"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (params='{}')", false,
            true, "{}"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (params='')", false,
            true, ""},
           {"CREATE INDEX i ON '/p' (vec) USING IVF_FLAT WITH "
            "(metric_type=cosine, num_partitions=1,)",
            false, true, "{\"metric_type\":\"cosine\",\"num_partitions\":1}"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(foo='a, replace=true, train=false')",
            false, true, "{\"foo\":\"a, replace=true, train=false\"}"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(a=0, b=-0, c=0.0, d=-0.0, e=1.0, f=-123, "
            "g=18446744073709551615, h=-9223372036854775808)",
            false, true,
            "{\"a\":0,\"b\":-0.0,\"c\":0.0,\"d\":-0.0,\"e\":1.0,\"f\":-123,"
            "\"g\":18446744073709551615,\"h\":-9223372036854775808}"},
       }) {
    auto res = ParseIndexSql(tc.sql);
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceIndexParseData>().replace ==
                  tc.replace &&
              res.parse_data->Cast<LanceIndexParseData>().train == tc.train &&
              res.parse_data->Cast<LanceIndexParseData>().params_json ==
                  tc.expected_json,
          tc.sql);
  }

  // Diagnostics for malformed CREATE INDEX statements and strict booleans.
  struct ErrorCase {
    string sql;
    const char *substr;
  };
  for (const auto &ec : vector<ErrorCase>{
           {"CREATE INDEX ON '/p' (id) USING BTREE",
            "CREATE INDEX requires an index name"},
           {"CREATE INDEX IF NOT EXISTS ON '/p' (id) USING BTREE",
            "CREATE INDEX requires an index name"},
           {"CREATE INDEX \"bad\" ON '/p' (id) USING BTREE",
            "CREATE INDEX requires an index name"},
           {"CREATE INDEX i ON .t (id) USING BTREE",
            "expected dataset path or table identifier"},
           {"CREATE INDEX i ON qidx..\"sales.q1\" (id) USING BTREE",
            "Zero-length identifier"},
           {"CREATE INDEX i ON ns.main.`t` (id) USING BTREE",
            "expected dataset path or table identifier"},
           {string("CREATE INDEX i ON qidx.main.\"sales.q1") + '\0' +
                "extra\" (id) USING BTREE",
            "Lance identifiers cannot contain NUL bytes"},
           {"CREATE INDEX i ON '/p' () USING BTREE",
            "CREATE INDEX requires a non-empty column list"},
           {"CREATE INDEX i ON '/p' (id) USING WITH (a=1)",
            "CREATE INDEX requires USING <type>"},
           {"CREATE INDEX i ON '/p' (id) USING \"   \"",
            "CREATE INDEX requires USING <type>"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (retrain=true)",
            "CREATE INDEX does not accept retrain"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (retrain=abc)",
            "WITH retrain must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (replace=+1)",
            "WITH replace must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (replace=-0)",
            "WITH replace must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (replace=01)",
            "WITH replace must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (replace=1.0)",
            "WITH replace must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (train=ture)",
            "WITH train must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (train=\"true\")",
            "WITH train must be a boolean"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(metric_type='l2', params='{}')",
            "WITH params cannot be combined with other index options"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH (params=123)",
            "WITH params must be a single-quoted string literal"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(metric_type='l2', METRIC_TYPE='cosine')",
            "Duplicate option \"METRIC_TYPE\" in WITH clause"},
           {"CREATE INDEX i ON '/p' (id) USING BTREE WITH "
            "(\"replace\"=true, \"REPLACE\"=false)",
            "Duplicate option \"\"REPLACE\"\" in WITH clause"},
           {string("CREATE INDEX i ON t (\"a") + '\0' + "b\") USING BTREE",
            "Lance identifiers cannot contain NUL bytes"},
       }) {
    ExpectErrorContains(ParseIndexSql(ec.sql), ec.substr, ec.sql.c_str());
  }

  // Preserved main field-path compatibility: single-token numeric fields
  // (123, 1_000, 1e3), multi-token literal columns (a + b, a b), main token
  // spacing (meta.123 -> "meta ".123, 2024_sales -> "2024 _sales"), quoted
  // paths, and empty commas in column lists.
  struct FieldPathCase {
    string field;
    vector<string> expected;
  };
  for (const auto &fc : vector<FieldPathCase>{
           {"123", {"123"}},
           {"0123", {"0123"}},
           {"1_000", {"1_000"}},
           {"1e3", {"1e3"}},
           {"123 . id", {"123", "id"}},
           {"meta . 123", {"meta", "123"}},
           {"meta.123", {"meta ", "123"}},
           {"2024_sales", {"2024 _sales"}},
           {"\"2024_sales\"", {"2024_sales"}},
           {"meta.\"0\"", {"meta", "0"}},
           {"a + b", {"a + b"}},
           {"a b", {"a b"}},
           {"\"a.b\".\"x\"\"y\"", {"a.b", "x\"y"}},
           {"foo$bar", {"foo$bar"}},
           {"meta.\"a\"\"b\".`c``d`", {"meta", "a\"b", "c`d"}},
           {"id,", {"id"}},
           {",id", {"id"}},
           {"id,,", {"id"}},
       }) {
    auto res = ParseIndexSql(string("CREATE INDEX i ON t (") + fc.field +
                             ") USING BTREE");
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceIndexParseData>().columns.size() == 1 &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].parsed &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].segments ==
                  fc.expected,
          fc.field.c_str());
  }
  {
    // Unparsed field paths (such as mid-segment backticks) stay raw instead of
    // being re-quoted by FormatLanceFieldPath.
    auto res = ParseIndexSql("CREATE INDEX i ON t (a `b`) USING BTREE");
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceIndexParseData>().columns.size() == 1 &&
              !res.parse_data->Cast<LanceIndexParseData>().columns[0].parsed &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].raw ==
                  "a `b`",
          "unparsed field path preserves raw fallback without re-quoting");
  }

  {
    // Dollar-quoted/escape column names preserve main's legacy quote pairing
    // (including cross-token pairing such as ($$'$$ , $$'$$)), while inputs
    // that main split on unquoted ','/')' or rejected as unterminated stay
    // rejected and never become single-column writes.
    auto res = ParseIndexSql("CREATE INDEX i ON t ($$abc$$) USING BTREE");
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceIndexParseData>().columns.size() == 1 &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].parsed &&
              res.parse_data->Cast<LanceIndexParseData>().columns[0].segments ==
                  vector<string>{"$$abc$$"},
          "comma-free dollar-quoted column preserves main behavior");
    auto res_quoted =
        ParseIndexSql("CREATE INDEX i ON t ($$'ok'$$) USING BTREE");
    Check(
        res_quoted.parse_data != nullptr &&
            res_quoted.parse_data->Cast<LanceIndexParseData>().columns.size() ==
                1 &&
            res_quoted.parse_data->Cast<LanceIndexParseData>()
                    .columns[0]
                    .segments == vector<string>{"$$'ok'$$"},
        "balanced quoted dollar-quoted column preserves main behavior");
    for (auto tc : vector<pair<const char *, const char *>>{
             {"$$'$$ , $$'$$", "$$'$$ , $$'$$"},
             {"$$'$$ $$'$$", "$$'$$ $$'$$"},
             {"$$'$$ ) $$'$$", "$$'$$ ) $$'$$"},
             {"E'a\\'b' E'c\\'d'", "E'a\\'b' E'c\\'d'"},
         }) {
      auto cross = ParseIndexSql(string("CREATE INDEX i ON t (") + tc.first +
                                 ") USING BTREE");
      Check(
          cross.parse_data != nullptr &&
              cross.parse_data->Cast<LanceIndexParseData>().columns.size() ==
                  1 &&
              cross.parse_data->Cast<LanceIndexParseData>().columns[0].parsed &&
              cross.parse_data->Cast<LanceIndexParseData>()
                      .columns[0]
                      .segments == vector<string>{tc.second},
          tc.first);
    }
    for (auto tc : vector<pair<const char *, const char *>>{
             {"$$\"$$ , $$\"$$", "$$\"$$ , $$\"$$"},
             {"$$`$$ , $$`$$", "$$`$$ , $$`$$"},
         }) {
      auto cross_raw = ParseIndexSql(string("CREATE INDEX i ON t (") +
                                     tc.first + ") USING BTREE");
      Check(cross_raw.parse_data != nullptr &&
                cross_raw.parse_data->Cast<LanceIndexParseData>()
                        .columns.size() == 1 &&
                !cross_raw.parse_data->Cast<LanceIndexParseData>()
                     .columns[0]
                     .parsed &&
                cross_raw.parse_data->Cast<LanceIndexParseData>()
                        .columns[0]
                        .raw == tc.second,
            tc.first);
    }
    auto cross_multi =
        ParseIndexSql("CREATE INDEX i ON t ($$'$$ , $$'$$, id) USING BTREE");
    Check(cross_multi.parse_data != nullptr &&
              cross_multi.parse_data->Cast<LanceIndexParseData>()
                      .columns.size() == 2 &&
              cross_multi.parse_data->Cast<LanceIndexParseData>()
                      .columns[0]
                      .segments == vector<string>{"$$'$$ , $$'$$"} &&
              cross_multi.parse_data->Cast<LanceIndexParseData>()
                      .columns[1]
                      .segments == vector<string>{"id"},
          "cross-token quoted column followed by second column");
    for (auto bad_col : {"$$a,b$$", "$$a)$$", "$q$a,b$q$", "$中文$a,b$中文$",
                         "E'a\\',b' E'c\\'d'", "$$'$$ 'a,b' $$'$$"}) {
      ExpectErrorContains(ParseIndexSql(string("CREATE INDEX i ON t (") +
                                        bad_col + ") USING BTREE"),
                          "invalid column path in CREATE INDEX", bad_col);
    }
    for (auto unclosed_col : {"$$\"$$", "$$'$$", "$$`$$", "E'a\\'b'"}) {
      ExpectNoMatch(ParseIndexSql(string("CREATE INDEX i ON t (") +
                                  unclosed_col + ") USING BTREE"),
                    unclosed_col);
    }
    // Unbalanced '(' in a column list matches main's first-')' boundary, while
    // balanced nested parens like (lower(a)) USING OTHER_EXT return NO_MATCH.
    auto res_paren = ParseIndexSql("CREATE INDEX i ON t (f(1) USING BTREE");
    Check(
        res_paren.parse_data != nullptr &&
            res_paren.parse_data->Cast<LanceIndexParseData>().columns.size() ==
                1 &&
            res_paren.parse_data->Cast<LanceIndexParseData>()
                .columns[0]
                .parsed &&
            res_paren.parse_data->Cast<LanceIndexParseData>()
                    .columns[0]
                    .segments == vector<string>{"f ( 1"},
        "single closing paren column path preserves main boundary");
    ExpectNoMatch(
        ParseIndexSql("CREATE INDEX i ON t (lower(a)) USING OTHER_EXT"),
        "nested expression index with postfix USING stays NO_MATCH");
  }

  // Preserved main WITH option semantics: quoted keys stay quoted (never
  // enabling replace/train), bare non-decimal tokens become strings, compound
  // '=' splits at the first '=', escape strings without \' and mid-identifier
  // '$' stay accepted, overflow ints encode as JSON doubles, and raw invalid
  // legacy numbers pass verbatim for CREATE INDEX (so IF NOT EXISTS matches
  // main and Rust rejects them on creation).
  {
    auto res = ParseIndexSql(
        "CREATE INDEX i ON t (id) USING BTREE WITH (\"replace\"=true, "
        "\"train\"=false, replace:=true, k==1, empty=, a=1e3, b=1e-1, "
        "c=1_000, d=[1], e=a[b], f={a=1}, g=$$abc$$, h=E'abc', j=E'a,b', "
        "k2=E'a\\nb', m=abc$q$, , i=1,,)");
    Check(res.parse_data != nullptr, "preserved main WITH forms parse");
    const auto &data = res.parse_data->Cast<LanceIndexParseData>();
    Check(!data.replace && data.train,
          "quoted replace/train and replace:=true do not flip control flags");
    Check(data.params_json ==
              "{\"\\\"replace\\\"\":true,\"\\\"train\\\"\":false,"
              "\"replace :\":true,\"k\":\"= 1\",\"empty\":\"\","
              "\"a\":\"1e3\",\"b\":\"1e-1\",\"c\":\"1_000\","
              "\"d\":\"[ 1 ]\",\"e\":\"a [ b ]\",\"f\":\"{ a = 1 }\","
              "\"g\":\"$$abc$$\",\"h\":\"E'abc'\",\"j\":\"E'a,b'\","
              "\"k2\":\"E'a\\\\nb'\",\"m\":\"abc$q$\",\"i\":1}",
          "preserved main WITH JSON encoding matches baseline");
  }
  {
    auto res =
        ParseIndexSql("CREATE INDEX i ON t (id) USING BTREE WITH "
                      "(a=18446744073709551616, b=-9223372036854775809)");
    Check(res.parse_data != nullptr &&
              !res.parse_data->Cast<LanceIndexParseData>().params_json.empty(),
          "overflow integers encode as finite JSON doubles matching serde");
  }
  {
    auto res =
        ParseIndexSql("CREATE INDEX IF NOT EXISTS i ON t (id) USING BTREE WITH "
                      "(a=+1, b=001, c=.5, d=1., e='ok')");
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceIndexParseData>().params_json ==
                  "{\"a\":+1,\"b\":001,\"c\":.5,\"d\":1.,\"e\":\"ok\"}",
          "CREATE INDEX preserves legacy invalid numeric tokens verbatim for "
          "downstream Rust validation and IF NOT EXISTS early-out");
  }
  {
    auto res = ParseIndexSql("CREATE INDEX i ON t (id) USING BTREE WITH "
                             "(\"replace\"=true, replace=false)");
    Check(res.parse_data != nullptr &&
              !res.parse_data->Cast<LanceIndexParseData>().replace,
          "quoted and unquoted replace are distinct keys");
  }

  // Guarded WITH rejections: embedded comma/delimiter/quote splitting (P0),
  // invalid control bools, and raw control characters.
  for (auto entry : {"replace==true",
                     "train==false",
                     "replace=true,foo=[1,2]",
                     "foo=a[1,replace=true,b=1]",
                     "foo={a=1,replace=true,b=1}",
                     "foo={a=1,train=false,b=1},replace=true",
                     "foo[x=1,replace=true,y=1]",
                     "foo=$q$a, replace=true$q$",
                     "foo=$$a,replace=true,b=1$$",
                     "foo=$中文$a,replace=true,b=1$中文$",
                     "foo=$q中文$a,replace=true,b=1$q中文$",
                     "foo=$$'$$,replace=true",
                     "foo=$$\"$$,replace=true",
                     "foo=$$`$$,replace=true",
                     "foo=f(1,replace=true,b=1",
                     "foo=(1,replace=true",
                     "foo=f(1,train=false,b=1),replace=true",
                     "foo=(1),replace=true",
                     "foo=E'a\\',replace=true,b=\\'c'",
                     "foo=E'a\\\\\\',replace=true,b=\\'c'",
                     "replace=true, foo=E'it\\'s'"}) {
    auto res = ParseIndexSql(
        string("CREATE INDEX i ON t (id) USING BTREE WITH (") + entry + ")");
    Check(res.type == ParserExtensionResultType::DISPLAY_EXTENSION_ERROR,
          entry);
  }
  for (char c : {'\f', '\v', '\x01', '\x1f'}) {
    auto passthrough =
        ParseIndexSql(string("CREATE INDEX IF NOT EXISTS i ON t (id) USING "
                             "BTREE WITH (replace=true, foo='a") +
                      c + "b')");
    Check(passthrough.parse_data != nullptr &&
              passthrough.parse_data->Cast<LanceIndexParseData>().params_json ==
                  string("{\"foo\":\"a") + c + "b\"}",
          "index WITH preserves raw control character verbatim for Rust JSON "
          "validation and IF NOT EXISTS parity");
    auto raw_params =
        ParseIndexSql(string("CREATE INDEX IF NOT EXISTS i ON t (id) USING "
                             "BTREE WITH (params='{\"x\":\"a") +
                      c + "b\"}')");
    Check(raw_params.parse_data != nullptr &&
              raw_params.parse_data->Cast<LanceIndexParseData>().params_json ==
                  string("{\"x\":\"a") + c + "b\"}",
          "index WITH params preserves raw control character verbatim");
  }

  // Native DuckDB index statements MUST return NoMatch.
  for (auto sql :
       {"CREATE INDEX idx ON 'tbl' USING BTREE (id)",
        "CREATE INDEX idx ON tbl USING BTREE (id)",
        "CREATE INDEX idx ON tbl ()", "DROP INDEX my_idx", "DROP INDEX on",
        "DROP INDEX IF EXISTS on", "SHOW INDEXES WHERE name = 'x'",
        "SHOW INDEXES ON t WITH", "SHOW INDEXES ON t COVERAGE",
        "SHOW INDEXES ON t WITH COVERAGE extra",
        "SHOW INDEXES ON ns.main.123"}) {
    ExpectNoMatch(ParseIndexSql(sql), sql);
  }
  ExpectNoMatch(ParseIndexSql(string("DROP INDEX \"foo") + '\0' + "bar\" BAD"),
                "native DROP INDEX with NUL name and no ON returns NoMatch");
  ExpectNoMatch(
      ParseIndexSql(string("DROP INDEX \"foo") + '\0' + "bar\" ON t CASCADE"),
      "DROP INDEX with NUL name + CASCADE returns NoMatch");
  ExpectNoMatch(ParseIndexSql(string("DROP INDEX i ON $$a") + '\0' + "b$$"),
                "DROP INDEX with dollar-quoted NUL returns NoMatch");
  ExpectNoMatch(ParseIndexSql(string("SHOW INDEXES ON $$a") + '\0' + "b$$"),
                "SHOW INDEXES with dollar-quoted NUL returns NoMatch");
  ExpectErrorContains(
      ParseIndexSql(string("DROP INDEX \"foo") + '\0' + "bar\" ON ns.main.t"),
      "Lance identifiers cannot contain NUL bytes",
      "Lance DROP INDEX with NUL name + ON target commits");
  ExpectErrorContains(
      ParseIndexSql(string("DROP INDEX by_id ON qidx.main.\"sales.q1") + '\0' +
                    "extra\""),
      "Lance identifiers cannot contain NUL bytes",
      "DROP INDEX NUL byte in post-dot segment");
  ExpectErrorContains(ParseIndexSql("DROP INDEX ON t"),
                      "DROP INDEX requires an index name",
                      "DROP INDEX missing name");
  ExpectErrorContains(ParseIndexSql("DROP INDEX IF idx ON t"),
                      "DROP INDEX IF requires EXISTS",
                      "DROP INDEX IF missing EXISTS");
  {
    string long_if = "DROP INDEX IF";
    for (idx_t i = 0; i < 1000; i++) {
      long_if += " tok";
    }
    ExpectNoMatch(ParseIndexSql(long_if),
                  "long DROP INDEX IF lookahead completes linearly");
  }
}

void TestMaintenanceStatements() {
  // OPTIMIZE: typed numbers, -0 -> -0.0, NULL handling, uint64 list, omitted
  // WITH, empty WITH (), bare-word value, keyword table targets.
  {
    auto res = ParseMaintSql(
        "OPTIMIZE ns.default.t WITH (TARGET_ROWS_PER_FRAGMENT = 1024, "
        "materialize_deletions_threshold = 0.5, max_overlays_per_fragment = "
        "NULL, compaction_mode = NULL, excluded_fragment_ids = [0, 1], "
        "ratio = 1.5, neg_zero = -0)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"target_rows_per_fragment\":1024,"
                  "\"materialize_deletions_threshold\":0.5,"
                  "\"max_overlays_per_fragment\":null,"
                  "\"compaction_mode\":\"NULL\","
                  "\"excluded_fragment_ids\":[0,1],"
                  "\"ratio\":1.5,\"neg_zero\":-0.0}",
          "OPTIMIZE JSONWriter encoding parity including -0 and NULL");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE WITH (num_threads = 1)");
    Check(res.parse_data &&
              TargetPath(
                  res.parse_data->Cast<LanceMaintenanceParseData>().target) ==
                  vector<string>{"WITH"},
          "OPTIMIZE table named WITH");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE a.with WITH (num_threads = 1)");
    Check(res.parse_data &&
              TargetPath(
                  res.parse_data->Cast<LanceMaintenanceParseData>().target) ==
                  vector<string>{"a", "with"},
          "OPTIMIZE post-dot table named 'with'");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE '/p' (num_threads = 1, scope = all)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"num_threads\":1,\"scope\":\"all\"}",
          "OPTIMIZE omitted WITH and bare-word value");
  }
  {
    auto res = ParseMaintSql("OPTIMIZE '/p' WITH ()");
    Check(res.parse_data && res.parse_data->Cast<LanceMaintenanceParseData>()
                                .options_json.empty(),
          "OPTIMIZE empty WITH () yields empty options_json");
  }
  {
    auto res =
        ParseMaintSql("OPTIMIZE t WITH (max_overlays_per_fragment = 'NULL')");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"max_overlays_per_fragment\":\"NULL\"}",
          "OPTIMIZE single-quoted 'NULL' stays string on nullable key");
  }

  // VACUUM LANCE: -0 must emit -0.0 (never integer 0), versions lists & errors.
  {
    auto res = ParseMaintSql(
        "VACUUM LANCE vac.t WITH (versions = [1, 1, 4], older_than_seconds = "
        "-1, dry_run = true)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"versions\":[1,1,4],\"older_than_seconds\":-1,"
                  "\"dry_run\":true}",
          "VACUUM LANCE uint64 list and negative int");
  }
  {
    auto res = ParseMaintSql("VACUUM LANCE vac.t WITH (older_than_seconds=-0)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"older_than_seconds\":-0.0}",
          "VACUUM LANCE -0 preserves float -0.0 so Rust rejects integer 0");
  }
  {
    auto res = ParseMaintSql("VACUUM LANCE vac.t WITH (versions = [])");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"versions\":[]}",
          "VACUUM LANCE allows empty versions [] for Rust validation");
  }
  {
    auto res = ParseMaintSql("VACUUM LANCE '/p' (older_than_seconds = 0)");
    Check(res.parse_data &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"older_than_seconds\":0}",
          "VACUUM LANCE omitted WITH succeeds");
  }

  // Maintenance option / target / list / AUTO_CLEANUP / ref DDL errors.
  struct ErrorCase {
    string sql;
    const char *substr;
  };
  for (const auto &ec : vector<ErrorCase>{
           {"OPTIMIZE;", "expected dataset path or table identifier"},
           {"OPTIMIZE $", "expected dataset path or table identifier"},
           {"OPTIMIZE `a.b`", "expected dataset path or table identifier"},
           {"OPTIMIZE a.b.c.d", "expected dataset path or table identifier"},
           {"OPTIMIZE t WITH (=1)", "WITH (...) entry key cannot be empty"},
           {"OPTIMIZE t WITH (num_threads = 1) extra",
            "unexpected trailing tokens after WITH (...)"},
           {"OPTIMIZE t WITH (num_threads = +1)", "invalid numeric value"},
           {"OPTIMIZE t WITH (num_threads = 01)", "invalid numeric value"},
           {"OPTIMIZE t WITH (num_threads = .5)", "invalid numeric value"},
           {"OPTIMIZE t WITH (num_threads = 1.)", "invalid numeric value"},
           {"OPTIMIZE t WITH (num_threads = [1])",
            "list values are not supported for WITH option 'num_threads'"},
           {"OPTIMIZE t WITH (versions = [1])",
            "list values are not supported for WITH option 'versions'"},
           {"VACUUM LANCE t WITH (dry_run = [1])",
            "list values are not supported for WITH option 'dry_run'"},
           {"VACUUM LANCE t WITH (excluded_fragment_ids = [1])",
            "list values are not supported for WITH option "
            "'excluded_fragment_ids'"},
           {"OPTIMIZE t WITH (excluded_fragment_ids = [1_000])",
            "excluded_fragment_ids must be a list of unsigned integers"},
           {"OPTIMIZE t WITH (excluded_fragment_ids = [0, 'x'])",
            "excluded_fragment_ids must be a list of unsigned integers"},
           {"OPTIMIZE t WITH (excluded_fragment_ids = [1, 2)",
            "unterminated list in WITH clause"},
           {"OPTIMIZE t WITH (excluded_fragment_ids = [1, 2",
            "unterminated list in WITH clause"},
           {string("OPTIMIZE t WITH (excluded_fragment_ids=['a") + '\0' +
                "b'])",
            "invalid value in WITH clause"},
           {"VACUUM LANCE vac.t WITH (versions = [1,])", "parse"},
           {"VACUUM LANCE vac.t WITH (versions = [1,])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = [99999999999999999999999])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = [1, NULL])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = NULL)",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = [+1])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = [01])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE vac.t WITH (versions = [[1]])",
            "versions must be a list of unsigned integers"},
           {"VACUUM LANCE ns..t", "Zero-length identifier"},
           {"VACUUM LANCE t RETAIN 7 DAYS",
            "WITH clause must be a parenthesized key=value list"},
           {"ALTER INDEX i ON '/p'", "ALTER INDEX requires trailing OPTIMIZE"},
           {"ALTER INDEX i ON ns..t OPTIMIZE", "Zero-length identifier"},
           {"ALTER INDEX ON '/p' OPTIMIZE",
            "ALTER INDEX requires an index name"},
           {string("ALTER INDEX \"a") + '\0' + "b\" ON t OPTIMIZE",
            "Lance identifiers cannot contain NUL bytes"},
           {string("ALTER INDEX \"a") + '\0' + "b\" ON t",
            "Lance identifiers cannot contain NUL bytes"},
           {"ALTER TABLE t UNSET AUTO_CLEANUP extra",
            "unexpected trailing tokens"},
           {"ALTER TABLE a..b OPTIMIZE", "Zero-length identifier"},
           {"ALTER TABLE t OPTIMIZE",
            "ALTER TABLE ... OPTIMIZE INDEXES is required"},
           {"ALTER TABLE '/p' OPTIMIZE INDEXES extra",
            "WITH clause must be a parenthesized key=value list"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP",
            "AUTO_CLEANUP requires interval and older_than"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP WITH ()",
            "AUTO_CLEANUP requires interval and older_than"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP WITH (older_than = 1)",
            "AUTO_CLEANUP older_than must be a single-quoted string literal"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP WITH (older_than = $$1d$$)",
            "single-quoted string"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP WITH (interval = -1, "
            "older_than = '1d')",
            "AUTO_CLEANUP interval must be > 0"},
           {"ALTER TABLE '/p' SET AUTO_CLEANUP WITH (interval = 0, "
            "older_than = '1d')",
            "AUTO_CLEANUP interval must be > 0"},
           {"ALTER TABLE '/p' CREATE BRANCH 'b'",
            "reference changes require an attached Lance table"},
           {"ALTER TABLE ns.main.t CREATE BRANCH 'b' FROM 'old'",
            "expected FROM BRANCH followed by a branch name"},
           {"ALTER TABLE ns.main.t CREATE BRANCH 'b' AT VERSION 0",
            "expected AT VERSION followed by a positive integer"},
           {"ALTER TABLE ns.main.t CREATE TAG 't' FROM BRANCH 'dev'",
            "expected AT VERSION followed by a positive integer"},
           {"ALTER TABLE ns.main.t CREATE TAG 't' AT VERSION 1 extra",
            "expected AT VERSION followed by a positive integer"},
           {"ALTER TABLE ns.main.t DROP TAG 't' FROM BRANCH 'dev'",
            "unexpected trailing tokens after DROP TAG or DROP BRANCH"},
           {"ALTER TABLE ns.main.t DROP BRANCH 'b' extra",
            "unexpected trailing tokens after DROP TAG or DROP BRANCH"},
           {"ALTER TABLE DROP TAG 'x'",
            "expected dataset path or table identifier"},
           {"ALTER TABLE SET AUTO_CLEANUP WITH (interval=1, older_than='1d')",
            "expected dataset path or table identifier"},
           {"ALTER TABLE tag_ns..\"tag.case\" DROP TAG 'r'",
            "Zero-length identifier"},
           {"ALTER TABLE tag_ns..5 DROP TAG 'x'", "Zero-length identifier"},
           {"ALTER TABLE a.b.c.d DROP TAG 'x'",
            "expected dataset path or table identifier"},
           {"ALTER TABLE ns.main. DROP BRANCH 'old'",
            "expected dataset path or table identifier"},
           {"ALTER TABLE ns.main.`t` DROP TAG 'x'",
            "expected dataset path or table identifier"},
       }) {
    ExpectErrorContains(ParseMaintSql(ec.sql), ec.substr, ec.sql.c_str());
  }

  for (char c : {'\f', '\v', '\x01', '\x1f'}) {
    for (auto prefix :
         {"ALTER TABLE t SET AUTO_CLEANUP WITH (interval=1, older_than='0s",
          "ALTER INDEX i ON t OPTIMIZE WITH (mode='auto",
          "ALTER TABLE t OPTIMIZE INDEXES WITH (mode='auto"}) {
      ExpectErrorContains(ParseMaintSql(string(prefix) + c + "')"),
                          "control character", prefix);
    }
  }
  for (char c : {'\t', '\r', '\n'}) {
    Check(ParseMaintSql(string("ALTER TABLE t SET AUTO_CLEANUP WITH "
                               "(interval=1, older_than='1d") +
                        c + "')")
                  .parse_data != nullptr,
          "AUTO_CLEANUP allows tab/CR/LF whitespace");
  }
  // Tiny positive/negative decimal literals underflow to 0.0/-0.0 like Rust
  // serde_json, while overflow stays rejected.
  {
    const string tiny = "0." + string(330, '0') + "1";
    auto res = ParseMaintSql(
        "OPTIMIZE t WITH (dry_run=true, materialize_deletions_threshold=" +
        tiny + ")");
    Check(res.parse_data != nullptr &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"dry_run\":true,\"materialize_deletions_threshold\":0.0}",
          "tiny decimal underflow encodes as 0.0");
    const string huge = "1" + string(400, '0') + ".0";
    ExpectErrorContains(
        ParseMaintSql(
            "OPTIMIZE t WITH (dry_run=true, materialize_deletions_threshold=" +
            huge + ")"),
        "invalid numeric value", "overflow decimal stays rejected");
  }
  // AUTO_CLEANUP preserves +1 and leading-zero positive integers.
  {
    auto res = ParseMaintSql(
        "ALTER TABLE ns.main.set SET AUTO_CLEANUP (INTERVAL = +1, "
        "older_than = '1d', retain_versions = 003, "
        "delete_concurrency = 9223372036854775807)");
    Check(res.parse_data &&
              TargetPath(
                  res.parse_data->Cast<LanceMaintenanceParseData>().target) ==
                  vector<string>{"ns", "main", "set"} &&
              res.parse_data->Cast<LanceMaintenanceParseData>().options_json ==
                  "{\"interval\":1,\"older_than\":\"1d\","
                  "\"retain_versions\":3,"
                  "\"delete_concurrency\":9223372036854775807}",
          "SET AUTO_CLEANUP preserves +1, 003, INT64_MAX and table 'set'");
  }

  // Native maintenance/ALTER statements return NoMatch.
  for (auto sql :
       {"VACUUM my_table", "ALTER TABLE t ADD COLUM x INT",
        "ALTER TABLE t DROP COLUMN x", "ALTER TABLE a..b ADD COLUM x INT"}) {
    ExpectNoMatch(ParseMaintSql(sql), sql);
  }
  ExpectNoMatch(
      ParseMaintSql(string("ALTER INDEX \"a") + '\0' + "b\" ON t RENAME TO j"),
      "ALTER INDEX with NUL name + non-OPTIMIZE returns NoMatch");
}

void TestHelpers() {
  // ParseSignedInt64 and TryParsePositiveInt64Option boundary checks.
  auto test_signed = [](const string &sql_num, bool expect_ok,
                        int64_t expected) -> bool {
    auto tokens = TokenizeSql(sql_num);
    LanceTokenStream ts(tokens);
    int64_t val = 42;
    bool ok = ts.ParseSignedInt64(val);
    return ok == expect_ok && (expect_ok ? (val == expected && ts.AtEnd())
                                         : (val == 0 && ts.Position() == 0));
  };
  Check(test_signed("-9223372036854775808", true,
                    std::numeric_limits<int64_t>::min()),
        "ParseSignedInt64 INT64_MIN");
  Check(test_signed("9223372036854775807", true,
                    std::numeric_limits<int64_t>::max()),
        "ParseSignedInt64 INT64_MAX");
  Check(test_signed("+1", true, 1) && test_signed("+0", true, 0) &&
            test_signed("-0", true, 0) && test_signed("00123", true, 123),
        "ParseSignedInt64 signs and leading zeros");
  for (auto bad : {"9223372036854775808", "-9223372036854775809", "+-1", "++1",
                   "--1", "+", "-", "1_000", "1e2", "1.0"}) {
    Check(test_signed(bad, false, 0),
          (string("ParseSignedInt64 rejects ") + bad).c_str());
  }

  auto test_pos_opt = [](const string &raw, bool expect_ok,
                         int64_t expected) -> bool {
    LanceWithValue val;
    val.kind = LanceWithValueKind::NUMBER;
    val.text = raw;
    int64_t parsed = 99;
    bool ok = TryParsePositiveInt64Option(val, parsed);
    return ok == expect_ok && (expect_ok ? parsed == expected : parsed == 0);
  };
  Check(test_pos_opt("+1", true, 1) && test_pos_opt("00123", true, 123),
        "TryParsePositiveInt64Option +1 and 00123");
  for (auto bad : {"+0", "-0", "0", "-1", "+-1", "++1", "--1", "+", "-",
                   "1_000", "1e2", "1.0", " 1", "1 ", "123abc"}) {
    Check(test_pos_opt(bad, false, 0),
          (string("TryParsePositiveInt64Option rejects ") + bad).c_str());
  }

  // JSONWriter ALLOW_INVALID_UNICODE + control escaping (including raw 0xFF).
  {
    JSONWriter writer;
    auto obj = writer.CreateObject();
    string raw = "a\\b\"c\n\r\t\b\f";
    raw.push_back('\x1f');
    raw += "数据";
    obj.AddString("k", raw);
    writer.SetRoot(obj);
    auto encoded = WriteLanceJsonObject(writer);
    JSONParseError err;
    auto parsed = JSONDocument::TryParse(encoded.c_str(), encoded.size(), err);
    Check(parsed && parsed->GetRoot().GetMember("k").GetString() == raw &&
              encoded.find('\x1f') == string::npos,
          "WriteLanceJsonObject escapes controls and round-trips UTF-8");
  }
  {
    JSONWriter writer;
    auto obj = writer.CreateObject();
    string invalid = "a";
    invalid.push_back(static_cast<char>(0xFF));
    invalid += "b";
    obj.AddString("k", invalid);
    writer.SetRoot(obj);
    auto encoded = WriteLanceJsonObject(writer);
    Check(encoded == string("{\"k\":\"") + invalid + "\"}",
          "WriteLanceJsonObject preserves raw invalid UTF-8 bytes without "
          "throwing SerializationException");
  }

  // StripMatchingColumnQualifier & FormatLanceFieldPath.
  const vector<string> qualifier = {"ns", "main", "t"};
  Check(
      StripMatchingColumnQualifier({"ns", "main", "t", "id"}, qualifier) ==
              vector<string>{"id"} &&
          StripMatchingColumnQualifier({"main", "t", "id"}, qualifier) ==
              vector<string>{"id"} &&
          StripMatchingColumnQualifier({"t", "id"}, qualifier) ==
              vector<string>{"id"} &&
          StripMatchingColumnQualifier({"t", "t", "x"}, qualifier) ==
              vector<string>{"t", "x"} &&
          StripMatchingColumnQualifier({"ns", "main", "t", "t", "x"},
                                       qualifier) == vector<string>{"t", "x"} &&
          StripMatchingColumnQualifier({"T", "meta", "x"}, qualifier) ==
              vector<string>{"meta", "x"} &&
          StripMatchingColumnQualifier({"other", "id"}, qualifier) ==
              vector<string>{"other", "id"} &&
          StripMatchingColumnQualifier({"t"}, qualifier) == vector<string>{"t"},
      "StripMatchingColumnQualifier prefix and same-name struct cases");
  Check(FormatLanceFieldPath({"meta", "a\"b", "c`d"}) == "meta.`a\"b`.`c``d`",
        "FormatLanceFieldPath backtick doubling");
}

struct DownstreamStatement : ParserExtensionParseData {
  unique_ptr<ParserExtensionParseData> Copy() const override {
    return make_uniq<DownstreamStatement>();
  }
  string ToString() const override { return "DOWNSTREAM"; }
};

// Full DuckDB Parser::ParseQuery round-trip + native precedence + downstream
// extension fallback + multi-statement peeling.
void TestEndToEndRoundTripAndPeeling() {
  DBConfig opts;
  opts.options.load_extensions = false;
  DuckDB db(nullptr, &opts);
  auto &config = DBConfig::GetConfig(*db.instance);

  Check(!config.GetCallbackManager().HasParserExtensions(),
        "test instance starts without parser extensions");

  auto index_info = make_shared_ptr<CountingParserInfo>();
  ParserExtension index_ext;
  index_ext.parser_info = index_info;
  index_ext.parse_function = [](ParserExtensionInfo *info,
                                const vector<SimpleToken> &tokens) {
    static_cast<CountingParserInfo *>(info)->calls++;
    return LanceParseIndexTokens(info, tokens);
  };
  ParserExtension::Register(config, std::move(index_ext));

  auto maint_info = make_shared_ptr<CountingParserInfo>();
  ParserExtension maint_ext;
  maint_ext.parser_info = maint_info;
  maint_ext.parse_function = [](ParserExtensionInfo *info,
                                const vector<SimpleToken> &tokens) {
    static_cast<CountingParserInfo *>(info)->calls++;
    return LanceParseMaintenanceTokens(info, tokens);
  };
  ParserExtension::Register(config, std::move(maint_ext));

  auto fallback_info = make_shared_ptr<CountingParserInfo>();
  ParserExtension fallback_ext;
  fallback_ext.parser_info = fallback_info;
  fallback_ext.parse_function = [](ParserExtensionInfo *info,
                                   const vector<SimpleToken> &tokens) {
    auto &state = *static_cast<CountingParserInfo *>(info);
    state.calls++;
    state.tokens = tokens;
    return LanceTokenStream::MakeNoMatch();
  };
  ParserExtension::Register(config, std::move(fallback_ext));

  Connection con(db);

  // Full DuckDB round-trip: ExtractStatements(sql + "; SELECT 42;") -> Copy ->
  // ToString -> ExtractStatements(replayed) must still route to the same Lance
  // parser extension with identical structured semantics and exact target case.
  for (
      const string sql : {
          "CREATE INDEX IF NOT EXISTS a . 123 ON "
          "\"qa\"\"; 数据\".main.\"sales.q1\" (\"a,b)\"\"c\") USING IVF_FLAT "
          "WITH (Train=false, replace=true, metric_type='cosine', "
          "num_partitions=1,)",
          R"(CREATE INDEX i ON '/p' ("a`b") USING BTREE (params='{"x":"a''b; replace=true"}'))",
          "CREATE INDEX 1 . 23 . x ON 12.34.56 (123) USING BTREE WITH ()",
          "CREATE INDEX .123 ON ns.main._123 (meta . 123) USING a . 123",
          "CREATE INDEX 123. ON ns.\"a.b\".\"c.d\" (\"escaped\".`a``b`) "
          "USING BTREE WITH (retrain=false)",
          "CREATE INDEX idx ON '/p' ($$'$$ , $$'$$) USING BTREE",
          "DROP INDEX IF EXISTS a . 123 ON ns.main.\"sales.q1\"",
          "SHOW INDEXES ON 012.034",
          "SHOW INDEXES FROM ns.default.\"t\" WITH COVERAGE",
          "SHOW INDEXES ON '/p' WITH COVERAGE",
      }) {
    auto stmts = con.ExtractStatements(sql + "; SELECT 42;");
    Check(stmts.size() == 2 &&
              stmts[0]->type == StatementType::EXTENSION_STATEMENT &&
              stmts[1]->type == StatementType::SELECT_STATEMENT,
          sql.c_str());
    if (stmts.size() != 2 ||
        stmts[0]->type != StatementType::EXTENSION_STATEMENT) {
      continue;
    }
    auto &before = stmts[0]
                       ->Cast<ExtensionStatement>()
                       .parse_data->Cast<LanceIndexParseData>();
    auto copy = stmts[0]->Copy();
    auto rendered = copy->ToString();
    auto reparsed = con.ExtractStatements(rendered);
    bool ok = reparsed.size() == 1 &&
              reparsed[0]->type == StatementType::EXTENSION_STATEMENT;
    if (ok) {
      auto *after = dynamic_cast<LanceIndexParseData *>(
          reparsed[0]->Cast<ExtensionStatement>().parse_data.get());
      ok = after != nullptr && before.kind == after->kind &&
           before.target == after->target &&
           before.index_name == after->index_name &&
           before.columns == after->columns &&
           before.index_type == after->index_type &&
           before.if_clause == after->if_clause &&
           before.train == after->train && before.replace == after->replace &&
           before.with_coverage == after->with_coverage &&
           before.params_json == after->params_json &&
           rendered == reparsed[0]->ToString() &&
           rendered.find("SELECT 42") == string::npos;
    }
    Check(ok, ("round-trip " + sql).c_str());
  }

  for (const string sql : {
           "OPTIMIZE 012 . 034 WITH (num_threads=1, dry_run=true,)",
           "OPTIMIZE '/p'",
           "VACUUM LANCE '/p' WITH (versions=[1,2], dry_run=true)",
           "VACUUM LANCE t",
           "ALTER INDEX a . 123 ON '/p' OPTIMIZE WITH (MODE='auto')",
           "ALTER INDEX 1 . b ON ns.main._123 OPTIMIZE",
           "ALTER TABLE t OPTIMIZE INDEXES WITH (MODE='auto')",
           "ALTER TABLE t OPTIMIZE INDEXES",
           "ALTER TABLE t SET AUTO_CLEANUP WITH (interval=+1, "
           "older_than='1d', retain_versions=3)",
           "ALTER TABLE t SET AUTO_CLEANUP (interval=50, older_than='1d')",
           "ALTER TABLE t UNSET AUTO_CLEANUP",
           "SHOW MAINTENANCE ON t",
           "SHOW MAINTENANCE FROM '/p'",
           "ALTER TABLE ns.main.\"sales.q1\" CREATE BRANCH 'exp/test' "
           "FROM BRANCH 'dev' AT VERSION +1",
           "ALTER TABLE t CREATE BRANCH 'b''1' AT VERSION 5",
           "ALTER TABLE t DROP BRANCH 'b1'",
           "ALTER TABLE t CREATE TAG 'r''1' FROM BRANCH 'qa/it''s' AT "
           "VERSION 2",
           "ALTER TABLE t DROP TAG 't1'",
       }) {
    auto stmts = con.ExtractStatements(sql + "; SELECT 42;");
    Check(stmts.size() == 2 &&
              stmts[0]->type == StatementType::EXTENSION_STATEMENT &&
              stmts[1]->type == StatementType::SELECT_STATEMENT,
          sql.c_str());
    if (stmts.size() != 2 ||
        stmts[0]->type != StatementType::EXTENSION_STATEMENT) {
      continue;
    }
    auto &before = stmts[0]
                       ->Cast<ExtensionStatement>()
                       .parse_data->Cast<LanceMaintenanceParseData>();
    auto copy = stmts[0]->Copy();
    auto rendered = copy->ToString();
    auto reparsed = con.ExtractStatements(rendered);
    bool ok = reparsed.size() == 1 &&
              reparsed[0]->type == StatementType::EXTENSION_STATEMENT;
    if (ok) {
      auto *after = dynamic_cast<LanceMaintenanceParseData *>(
          reparsed[0]->Cast<ExtensionStatement>().parse_data.get());
      ok = after != nullptr && before.kind == after->kind &&
           before.target == after->target &&
           before.index_name == after->index_name &&
           before.change == after->change &&
           before.options_json == after->options_json &&
           rendered == reparsed[0]->ToString() &&
           rendered.find("SELECT 42") == string::npos;
    }
    Check(ok, ("round-trip " + sql).c_str());
  }

  // Native DuckDB SQL MUST parse cleanly without calling Lance extensions.
  index_info->calls = 0;
  maint_info->calls = 0;
  for (auto sql : {"CREATE TABLE t (id INT, tag INT, branch INT); "
                   "CREATE INDEX idx ON t USING ART (id); "
                   "DROP INDEX idx; "
                   "DROP INDEX IF EXISTS idx CASCADE; "
                   "SHOW INDEXES; "
                   "ALTER TABLE t ADD COLUMN y INT; "
                   "ALTER TABLE t DROP tag; "
                   "ALTER TABLE t DROP branch; "
                   "VACUUM t; "
                   "VACUUM lance.t; "
                   "VACUUM lance (id); "
                   "SELECT 'CREATE INDEX x ON t (id) USING BTREE';"}) {
    auto stmts = con.ExtractStatements(sql);
    Check(stmts.size() == 12 && index_info->calls == 0 &&
              maint_info->calls == 0,
          "native DuckDB statements bypass Lance parser extensions");
  }

  // Ambiguous / unrelated syntax must NOT be hijacked: native errors surface
  // AND downstream parser extensions receive the full statement token stream.
  const vector<string> ambiguous = {
      "CREATE INDEX idx ON 'tbl' USING BTREE (id) GARBAGE",
      "DROP INDEX",
      "DROP INDEX i CASCADE BAD",
      "DROP INDEX IF EXISTS i ON t CASCADE",
      "DROP INDEX i ON.t",
      "DROP INDEX IF i ON t CASCADE",
      "DROP INDEX ON CASCADE",
      "DROP INDEX i ON 'a' EXTRA",
      "DROP INDEX foo$bar ON t",
      "SHOW INDEXES ON",
      "SHOW INDEXES ON 'p' EXTRA",
      "SHOW INDEXES ON t WITH BAD",
      "SHOW MAINTENANCE ON t EXTRA",
      "VACUUM lance.123",
      "VACUUM lance ()",
      "VACUUM lance (id BAD)",
      "ALTER INDEX",
      "ALTER INDEX on RENAME TO x",
      "ALTER INDEX i ON",
      "ALTER INDEX i ON.t RENAME TO x",
      "ALTER INDEX i ON.123",
      "ALTER INDEX i ON, foo",
      "ALTER INDEX i ON t RENAME TO j",
      "ALTER TABLE t OPTIMIZE LAYOUT",
      "ALTER TABLE '/tmp/ds.lance' OPTIMIZE LAYOUT",
      "ALTER TABLE t OPTIMIZE ZORDER BY x",
      "ALTER TABLE a..b OPTIMIZE LAYOUT",
      string("DROP INDEX \"a") + '\0' + "b\" ON t CASCADE",
      string("ALTER INDEX \"a") + '\0' + "b\" ON t RENAME TO j",
      string("DROP INDEX i ON $$a") + '\0' + "b$$",
      string("SHOW INDEXES ON $$a") + '\0' + "b$$",
  };
  for (const auto &sql : ambiguous) {
    fallback_info->tokens.clear();
    bool threw_native = false;
    try {
      con.ExtractStatements(sql);
    } catch (const std::exception &ex) {
      threw_native = string(ex.what()).find("syntax error") != string::npos;
    }
    auto expected_tokens = TokenizeSql(sql);
    bool full_stream = fallback_info->tokens.size() == expected_tokens.size();
    for (idx_t i = 0; full_stream && i < expected_tokens.size(); i++) {
      full_stream = fallback_info->tokens[i].text == expected_tokens[i].text;
    }
    Check(threw_native && full_stream, sql.c_str());
  }

  ParserExtension downstream;
  downstream.parser_info = make_shared_ptr<ParserExtensionInfo>();
  downstream.parse_function = [](ParserExtensionInfo *,
                                 const vector<SimpleToken> &tokens) {
    LanceTokenStream ts(tokens);
    while (!ts.AtEnd()) {
      ts.Advance();
    }
    ParserExtensionParseResult res(make_uniq<DownstreamStatement>());
    res.consumed_tokens = NumericCast<int64_t>(ts.Position());
    return res;
  };
  ParserExtension::Register(config, std::move(downstream));
  for (const auto &sql : ambiguous) {
    const auto batch = "SELECT 'a;b'; " + sql + "; SELECT 42;";
    auto statements = con.ExtractStatements(batch);
    Check(statements.size() == 3 &&
              statements[0]->type == StatementType::SELECT_STATEMENT &&
              statements[1]->type == StatementType::EXTENSION_STATEMENT &&
              statements[1]->ToString() == "DOWNSTREAM" &&
              statements[2]->type == StatementType::SELECT_STATEMENT,
          batch.c_str());
  }
  for (auto sql :
       {"DROP INDEX i ON ns..t", "SHOW INDEXES ON ns..t WITH COVERAGE",
        "SHOW MAINTENANCE ON ns..t"}) {
    bool zero_len = false;
    try {
      con.ExtractStatements(sql);
    } catch (const std::exception &ex) {
      zero_len =
          string(ex.what()).find("Zero-length identifier") != string::npos;
    }
    Check(zero_len, sql);
  }
}

} // namespace
} // namespace duckdb

int main() {
  duckdb::TestIndexStatements();
  duckdb::TestMaintenanceStatements();
  duckdb::TestHelpers();
  duckdb::TestEndToEndRoundTripAndPeeling();
  if (duckdb::g_failures != 0) {
    std::printf("FAILED: %d check(s)\n", duckdb::g_failures);
    return 1;
  }
  std::printf("ALL PASSED\n");
  return 0;
}
