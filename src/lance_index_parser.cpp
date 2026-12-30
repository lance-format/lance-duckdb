#include "lance_parser.hpp"

#include "duckdb/common/case_insensitive_map.hpp"
#include "duckdb/common/string_util.hpp"

#include <algorithm>

namespace duckdb {

namespace {

string NormalizeLanceIndexType(string index_type) {
  StringUtil::Trim(index_type);
  index_type = StringUtil::Upper(index_type);
  index_type = StringUtil::Replace(index_type, "-", "_");
  index_type = StringUtil::Replace(index_type, " ", "_");
  return index_type;
}

bool TryParseIndexBoolOption(const LanceWithValue &val, const char *key,
                             bool &out_value, string &out_error) {
  if (val.kind == LanceWithValueKind::BOOLEAN ||
      val.kind == LanceWithValueKind::STRING_LITERAL ||
      val.kind == LanceWithValueKind::NUMBER) {
    if (val.text == "1" || (val.kind != LanceWithValueKind::NUMBER &&
                            StringUtil::CIEquals(val.text, "true"))) {
      out_value = true;
      return true;
    }
    if (val.text == "0" || (val.kind != LanceWithValueKind::NUMBER &&
                            StringUtil::CIEquals(val.text, "false"))) {
      out_value = false;
      return true;
    }
  }
  out_error = string("WITH ") + key + " must be a boolean";
  return false;
}

ParserExtensionParseResult ParseCreateIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeywords({"create", "index"})) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Parse prefix once, then commit ONLY when `(...) USING` follows.
  // DuckDB 2.0's native CreateIndexStmt puts USING before (...) and allows
  // single-quoted TableName literals, so we never commit on 'path' alone.
  const bool if_clause = ts.MatchKeywords({"if", "not", "exists"});
  const bool missing_name = ts.AtEnd() || ts.AtIndexOnClause();
  string index_name;
  string name_err;
  if (!missing_name && !ts.ParseIndexName(index_name, name_err)) {
    // A malformed quoted name can still precede Lance's postfix USING.
    // Punctuation alone does not constitute an index name.
    if (ts.PeekKeyword("on", 1) && ts.Peek().type != TokenType::OPERATOR) {
      ts.Advance();
      if (name_err.empty()) {
        name_err = "CREATE INDEX requires an index name";
      }
    } else {
      return LanceTokenStream::MakeNoMatch();
    }
  }
  if (!ts.MatchKeyword("on")) {
    return LanceTokenStream::MakeNoMatch();
  }
  const bool leading_dot = ts.PeekOperator(".");
  LanceParsedTarget target;
  string target_err;
  if (!ts.ScanTargetWithDeferredError(target, target_err)) {
    return LanceTokenStream::MakeNoMatch();
  }
  auto probe = ts;
  if (!probe.SkipColumnListParens() || !probe.PeekKeyword("using")) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (missing_name) {
    return LanceTokenStream::MakeError("CREATE INDEX requires an index name");
  }
  if (!name_err.empty()) {
    return LanceTokenStream::MakeError(name_err);
  }
  if (leading_dot) {
    return LanceTokenStream::MakeError(
        "expected dataset path or table identifier");
  }
  if (!target_err.empty()) {
    return LanceTokenStream::MakeError(target_err);
  }

  string err;
  vector<LanceIndexColumn> columns;
  if (!ts.ParseFieldPathList(columns, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "CREATE INDEX requires a non-empty column list" : err);
  }

  if (!ts.MatchKeyword("using")) {
    return LanceTokenStream::MakeError("CREATE INDEX requires USING <type>");
  }
  if (ts.AtEnd() || ts.PeekKeyword("with")) {
    return LanceTokenStream::MakeError("CREATE INDEX requires USING <type>");
  }
  string index_type;
  if (!ts.ParseIndexName(index_type, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "CREATE INDEX requires USING <type>" : err);
  }
  index_type = NormalizeLanceIndexType(std::move(index_type));
  if (index_type.empty()) {
    return LanceTokenStream::MakeError("CREATE INDEX requires USING <type>");
  }

  vector<LanceWithOption> options;
  if (!ts.ParseWithClause(options, err)) {
    return LanceTokenStream::MakeError(err);
  }

  bool replace = false;
  bool train = true;
  bool has_raw_params = false;
  string raw_params_json;
  vector<pair<string, LanceWithValue>> passthrough_options;

  case_insensitive_set_t seen_keys;
  for (const auto &opt : options) {
    if (!seen_keys.insert(opt.key).second) {
      return LanceTokenStream::MakeError("Duplicate option \"" + opt.key +
                                         "\" in WITH clause");
    }
    const auto key = StringUtil::Lower(opt.key);
    if (key == "replace") {
      if (!TryParseIndexBoolOption(opt.value, "replace", replace, err)) {
        return LanceTokenStream::MakeError(err);
      }
      continue;
    }
    if (key == "train") {
      if (!TryParseIndexBoolOption(opt.value, "train", train, err)) {
        return LanceTokenStream::MakeError(err);
      }
      continue;
    }
    if (key == "retrain") {
      bool retrain = false;
      if (!TryParseIndexBoolOption(opt.value, "retrain", retrain, err)) {
        return LanceTokenStream::MakeError(err);
      }
      if (retrain) {
        return LanceTokenStream::MakeError(
            "CREATE INDEX does not accept retrain");
      }
      continue;
    }
    if (key == "params") {
      if (opt.value.kind != LanceWithValueKind::STRING_LITERAL) {
        return LanceTokenStream::MakeError(
            "WITH params must be a single-quoted string literal");
      }
      raw_params_json = opt.value.text;
      has_raw_params = true;
      continue;
    }
    passthrough_options.emplace_back(key, opt.value);
  }

  string params_json;
  if (has_raw_params) {
    if (!passthrough_options.empty()) {
      return LanceTokenStream::MakeError(
          "WITH params cannot be combined with other index options");
    }
    params_json = std::move(raw_params_json);
  } else if (!passthrough_options.empty()) {
    params_json = EncodeLanceIndexParamsJson(passthrough_options);
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Create);
  out->index_name = std::move(index_name);
  out->target = std::move(target);
  out->columns = std::move(columns);
  out->index_type = std::move(index_type);
  out->params_json = std::move(params_json);
  out->replace = replace;
  out->train = train;
  out->if_clause = if_clause;
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseDropIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeywords({"drop", "index"})) {
    return LanceTokenStream::MakeNoMatch();
  }

  // A qualified name such as main.on or on.id does not establish an ON
  // clause. Require a complete target before diagnosing a malformed IF.
  const bool if_clause = ts.MatchKeywords({"if", "exists"});
  if (!if_clause && ts.PeekKeyword("if") && !ts.PeekKeyword("on", 1) &&
      !ts.PeekOperator(".", 1)) {
    ts.Advance();
    string name, error;
    LanceParsedTarget target;
    if (ts.ParseIndexName(name, error) && ts.MatchKeyword("on") &&
        !ts.PeekKeyword("cascade") && !ts.PeekKeyword("restrict") &&
        ts.ParseTarget(target, error) && ts.AtEnd()) {
      return LanceTokenStream::MakeError("DROP INDEX IF requires EXISTS");
    }
    return LanceTokenStream::MakeNoMatch();
  }

  if (ts.AtEnd() || ts.AtIndexOnClause()) {
    // Without a name only a complete ON <target> identifies Lance syntax.
    // CASCADE and RESTRICT are native DROP suffixes.
    LanceParsedTarget target;
    string err;
    if (ts.MatchKeyword("on") && !ts.PeekKeyword("cascade") &&
        !ts.PeekKeyword("restrict") && ts.ParseTarget(target, err) &&
        ts.AtEnd()) {
      return LanceTokenStream::MakeError("DROP INDEX requires an index name");
    }
    return LanceTokenStream::MakeNoMatch();
  }

  string index_name;
  string name_err;
  if (!ts.ParseIndexName(index_name, name_err)) {
    // A native name (e.g. foo$bar) need not be a Lance index name.
    // Defer a concrete identifier error (such as NUL) until a complete
    // Lance ON <target> statement matches.
    if (name_err.empty() || !ts.PeekKeyword("on", 1)) {
      return LanceTokenStream::MakeNoMatch();
    }
    ts.Advance();
  }
  // Only claim a complete ON <target>. Defer target diagnostics until
  // we know the remaining tokens belong to this rule.
  LanceParsedTarget target;
  string target_err;
  if (!ts.MatchKeyword("on") ||
      !ts.ScanTargetWithDeferredError(target, target_err,
                                      LanceTokenStream::TargetMode::TERMINAL) ||
      !ts.AtEnd()) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!name_err.empty()) {
    return LanceTokenStream::MakeError(name_err);
  }
  if (!target_err.empty()) {
    return LanceTokenStream::MakeError(target_err);
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Drop);
  out->index_name = std::move(index_name);
  out->target = std::move(target);
  out->if_clause = if_clause;
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseShowIndexes(LanceTokenStream &ts) {
  if (!ts.MatchKeywords({"show", "indexes"})) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!ts.MatchKeyword("on") && !ts.MatchKeyword("from")) {
    return LanceTokenStream::MakeNoMatch();
  }

  LanceParsedTarget target;
  string err;
  if (!ts.ScanTargetWithDeferredError(target, err,
                                      LanceTokenStream::TargetMode::TERMINAL)) {
    return LanceTokenStream::MakeNoMatch();
  }
  const bool with_coverage = ts.MatchKeywords({"with", "coverage"});
  if (!ts.AtEnd()) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!err.empty()) {
    return LanceTokenStream::MakeError(err);
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Show);
  out->with_coverage = with_coverage;
  out->target = std::move(target);
  return ts.MakeSuccess(std::move(out));
}

} // namespace

vector<string>
StripMatchingColumnQualifier(const vector<string> &column_names,
                             const vector<string> &table_qualifier) {
  if (column_names.size() <= 1 || table_qualifier.empty()) {
    return column_names;
  }
  auto max_prefix =
      std::min<idx_t>(column_names.size() - 1, table_qualifier.size());
  for (idx_t prefix_len = max_prefix; prefix_len > 0; prefix_len--) {
    auto qualifier_offset = table_qualifier.size() - prefix_len;
    bool matches = true;
    for (idx_t i = 0; i < prefix_len; i++) {
      if (!StringUtil::CIEquals(column_names[i],
                                table_qualifier[qualifier_offset + i])) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return vector<string>(column_names.begin() + prefix_len,
                            column_names.end());
    }
  }
  return column_names;
}

unique_ptr<ParserExtensionParseData> LanceIndexParseData::Copy() const {
  return make_uniq<LanceIndexParseData>(*this);
}

ParserExtensionParseResult
LanceParseIndexTokens(ParserExtensionInfo *,
                      const vector<SimpleToken> &tokens) {
  return DispatchLanceStatementRules(tokens, {{"create", ParseCreateIndex},
                                              {"drop", ParseDropIndex},
                                              {"show", ParseShowIndexes}});
}

} // namespace duckdb
