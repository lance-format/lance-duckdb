#include "lance_parser.hpp"

#include "duckdb/common/string_util.hpp"

#include <algorithm>

namespace duckdb {

namespace {

bool TryParseIndexBoolOption(const LanceWithValue &val, const char *key,
                             bool &out_value, string &out_error) {
  if (val.kind == LanceWithValueKind::BOOLEAN) {
    out_value = (val.text == "true");
    return true;
  }
  if (val.kind == LanceWithValueKind::NUMBER) {
    if (val.raw_text == "1") {
      out_value = true;
      return true;
    }
    if (val.raw_text == "0") {
      out_value = false;
      return true;
    }
  }
  if (val.kind == LanceWithValueKind::STRING_LITERAL) {
    auto lowered = StringUtil::Lower(val.text);
    if (lowered == "true" || lowered == "1") {
      out_value = true;
      return true;
    }
    if (lowered == "false" || lowered == "0") {
      out_value = false;
      return true;
    }
  }
  out_error = string("WITH ") + key + " must be a boolean";
  return false;
}

bool MatchIfExists(LanceTokenStream &ts) {
  LanceTokenStream::ScopedRollback guard(ts);
  if (ts.MatchKeyword("if") && ts.MatchKeyword("exists")) {
    guard.Commit();
    return true;
  }
  return false;
}

bool MatchIfNotExists(LanceTokenStream &ts) {
  LanceTokenStream::ScopedRollback guard(ts);
  if (ts.MatchKeyword("if") && ts.MatchKeyword("not") &&
      ts.MatchKeyword("exists")) {
    guard.Commit();
    return true;
  }
  return false;
}

bool SkipBalancedParens(LanceTokenStream &ts) {
  if (!ts.MatchOperator("(")) {
    return false;
  }
  idx_t depth = 1;
  while (!ts.AtEnd() && depth > 0) {
    if (ts.MatchOperator("(")) {
      depth++;
    } else if (ts.MatchOperator(")")) {
      depth--;
    } else {
      ts.Advance();
    }
  }
  return depth == 0;
}

bool ParseFieldPathList(LanceTokenStream &ts, vector<vector<string>> &paths,
                        string &error) {
  const char *missing = "CREATE INDEX requires a non-empty column list";
  if (!ts.MatchOperator("(")) {
    error = missing;
    return false;
  }
  do {
    vector<string> path;
    do {
      string segment;
      if (!ts.ParseIdentifier(segment, error, /*allow_backtick=*/true)) {
        if (error.empty()) {
          error =
              path.empty() ? missing : "invalid column path in CREATE INDEX";
        }
        return false;
      }
      path.push_back(std::move(segment));
    } while (ts.MatchOperator("."));
    paths.push_back(std::move(path));
  } while (ts.MatchOperator(","));
  if (!ts.MatchOperator(")")) {
    error = missing;
    return false;
  }
  return true;
}

ParserExtensionParseResult ParseCreateIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("create") || !ts.MatchKeyword("index")) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Speculatively probe ahead to commit ONLY when `(...) USING` follows.
  // DuckDB 2.0's native CreateIndexStmt puts USING before (...) and allows
  // single-quoted TableName literals, so we never commit on 'path' alone.
  bool has_trailing_using = false;
  {
    LanceTokenStream::ScopedRollback probe_guard(ts);
    MatchIfNotExists(ts);
    if (!ts.AtEnd() && !ts.PeekKeyword("on")) {
      string dummy_name;
      string dummy_err;
      if (ts.ParseIdentifier(dummy_name, dummy_err)) {
        // Consumed index name.
      } else {
        // Still allow NUL-byte or bad index name to reach commit check if ON
        // follows immediately.
        if (ts.HasNext(1) && ts.PeekKeyword("on", 1)) {
          ts.Advance();
        }
      }
    }
    if (ts.MatchKeyword("on")) {
      LanceParsedTarget dummy_target;
      string dummy_target_err;
      if (ts.ScanTargetWithDeferredError(dummy_target, dummy_target_err) &&
          SkipBalancedParens(ts) && ts.PeekKeyword("using")) {
        has_trailing_using = true;
      }
    }
  }
  if (!has_trailing_using) {
    return LanceTokenStream::MakeNoMatch();
  }

  bool if_clause = MatchIfNotExists(ts);

  if (ts.AtEnd() || ts.PeekKeyword("on")) {
    return LanceTokenStream::MakeError("CREATE INDEX requires an index name");
  }
  string index_name;
  string err;
  if (!ts.ParseIdentifier(index_name, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "CREATE INDEX requires an index name" : err);
  }
  if (!ts.MatchKeyword("on")) {
    return LanceTokenStream::MakeError("CREATE INDEX requires ON <dataset>");
  }

  LanceParsedTarget target;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "CREATE INDEX requires ON <dataset>" : err);
  }

  vector<vector<string>> column_segments;
  if (!ParseFieldPathList(ts, column_segments, err)) {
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
  if (!ts.ParseIdentifier(index_type, err)) {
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
  string json = "{";
  bool first = true;

  for (const auto &opt : options) {
    if (opt.key_lower == "replace") {
      if (!TryParseIndexBoolOption(opt.value, "replace", replace, err)) {
        return LanceTokenStream::MakeError(err);
      }
      continue;
    }
    if (opt.key_lower == "train") {
      if (!TryParseIndexBoolOption(opt.value, "train", train, err)) {
        return LanceTokenStream::MakeError(err);
      }
      continue;
    }
    if (opt.key_lower == "retrain") {
      return LanceTokenStream::MakeError(
          "CREATE INDEX does not accept retrain");
    }
    if (opt.key_lower == "params") {
      if (opt.value.kind != LanceWithValueKind::STRING_LITERAL) {
        return LanceTokenStream::MakeError(
            "WITH params must be a single-quoted string literal");
      }
      raw_params_json = opt.value.text;
      has_raw_params = true;
      continue;
    }
    const bool allow_null = (opt.key_lower == "hnsw_prefetch_distance");
    if (!AppendLanceJsonOption(json, first, opt.key_lower, opt.value,
                               allow_null, err)) {
      return LanceTokenStream::MakeError(err);
    }
  }

  string params_json;
  if (has_raw_params) {
    if (!first) {
      return LanceTokenStream::MakeError(
          "WITH params cannot be combined with other index options");
    }
    params_json = std::move(raw_params_json);
  } else if (!first) {
    json += "}";
    params_json = std::move(json);
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Create);
  out->index_name = std::move(index_name);
  out->target = std::move(target);
  out->column_segments = std::move(column_segments);
  out->index_type = std::move(index_type);
  out->params_json = std::move(params_json);
  out->replace = replace;
  out->train = train;
  out->if_clause = if_clause;
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseDropIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("drop") || !ts.MatchKeyword("index")) {
    return LanceTokenStream::MakeNoMatch();
  }

  bool if_clause = MatchIfExists(ts);
  if (!if_clause && ts.PeekKeyword("if") && !ts.PeekKeyword("on", 1)) {
    // Check linearly within the current statement whether `ON` follows so
    // malformed `DROP INDEX IF foo ON target` reports a clear Lance error
    // without hijacking native `DROP INDEX` statements.
    bool saw_on = false;
    {
      LanceTokenStream::ScopedRollback scan_guard(ts);
      ts.Advance();
      while (!ts.AtEnd()) {
        if (ts.PeekKeyword("on")) {
          saw_on = true;
          break;
        }
        ts.Advance();
      }
    }
    if (saw_on) {
      return LanceTokenStream::MakeError("DROP INDEX IF requires EXISTS");
    }
    return LanceTokenStream::MakeNoMatch();
  }

  if (ts.AtEnd() || ts.PeekKeyword("on")) {
    // Only commit when another token follows `ON` (e.g. `DROP INDEX ON
    // target`), avoiding hijacking invalid native `DROP INDEX on;`.
    if (ts.PeekKeyword("on") && ts.HasNext(1)) {
      return LanceTokenStream::MakeError("DROP INDEX requires an index name");
    }
    return LanceTokenStream::MakeNoMatch();
  }

  string index_name;
  string err;
  if (!ts.ParseIdentifier(index_name, err)) {
    // Only commit on NUL-byte index names when followed by `ON` so invalid
    // native `DROP INDEX "a\0b" BAD;` is never hijacked.
    if (!err.empty() && err.find("NUL") != string::npos && ts.HasNext(1) &&
        ts.PeekKeyword("on", 1)) {
      return LanceTokenStream::MakeError(err);
    }
    return LanceTokenStream::MakeNoMatch();
  }
  if (!ts.MatchKeyword("on")) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Committed at `DROP INDEX [IF EXISTS] <name> ON`.
  LanceParsedTarget target;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  if (!ts.AtEnd()) {
    return LanceTokenStream::MakeError("unexpected trailing tokens");
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Drop);
  out->index_name = std::move(index_name);
  out->target = std::move(target);
  out->if_clause = if_clause;
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseShowIndexes(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("show") || !ts.MatchKeyword("indexes")) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!ts.MatchKeyword("on") && !ts.MatchKeyword("from")) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Committed at `SHOW INDEXES (ON | FROM)`.
  LanceParsedTarget target;
  string err;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  if (!ts.AtEnd()) {
    return LanceTokenStream::MakeError("unexpected trailing tokens");
  }

  auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Show);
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

bool TryParseLanceFieldPathSegments(const string &path,
                                    vector<string> &out_segments) {
  out_segments.clear();
  string trimmed = path;
  StringUtil::Trim(trimmed);
  if (trimmed.empty()) {
    return false;
  }
  idx_t i = 0;
  while (i < trimmed.size()) {
    string segment;
    if (trimmed[i] == '`' || trimmed[i] == '"') {
      const char quote = trimmed[i];
      i++;
      bool closed = false;
      while (i < trimmed.size()) {
        char c = trimmed[i];
        if (c == quote) {
          if (i + 1 < trimmed.size() && trimmed[i + 1] == quote) {
            segment.push_back(quote);
            i += 2;
            continue;
          }
          i++;
          closed = true;
          break;
        }
        segment.push_back(c);
        i++;
      }
      if (!closed) {
        return false;
      }
    } else {
      idx_t start = i;
      while (i < trimmed.size() && trimmed[i] != '.') {
        if (trimmed[i] == '`' || trimmed[i] == '"') {
          return false;
        }
        i++;
      }
      segment = trimmed.substr(start, i - start);
    }
    if (segment.empty()) {
      return false;
    }
    out_segments.push_back(std::move(segment));
    if (i == trimmed.size()) {
      return true;
    }
    if (trimmed[i] != '.') {
      return false;
    }
    i++;
    if (i == trimmed.size()) {
      return false;
    }
  }
  return !out_segments.empty();
}

string NormalizeLanceIndexType(string index_type) {
  StringUtil::Trim(index_type);
  index_type = StringUtil::Upper(index_type);
  index_type = StringUtil::Replace(index_type, "-", "_");
  index_type = StringUtil::Replace(index_type, " ", "_");
  return index_type;
}

unique_ptr<ParserExtensionParseData> LanceIndexParseData::Copy() const {
  return make_uniq<LanceIndexParseData>(*this);
}

string LanceIndexParseData::ToString() const {
  switch (kind) {
  case LanceIndexStmtKind::Create: {
    vector<string> formatted_cols;
    formatted_cols.reserve(column_segments.size());
    for (const auto &segments : column_segments) {
      formatted_cols.push_back(FormatLanceFieldPath(segments));
    }
    return "CREATE INDEX " + string(if_clause ? "IF NOT EXISTS " : "") +
           QuoteSqlIdentifier(index_name) + " ON " + target.target_sql + " (" +
           StringUtil::Join(formatted_cols, ", ") + ") USING " + index_type;
  }
  case LanceIndexStmtKind::Drop:
    return "DROP INDEX " + string(if_clause ? "IF EXISTS " : "") +
           QuoteSqlIdentifier(index_name) + " ON " + target.target_sql;
  case LanceIndexStmtKind::Show:
    return "SHOW INDEXES ON " + target.target_sql;
  default:
    return "LANCE INDEX STMT";
  }
}

ParserExtensionParseResult
LanceParseIndexTokens(ParserExtensionInfo *,
                      const vector<SimpleToken> &tokens) {
  static constexpr LanceStatementRule RULES[] = {
      {"create", ParseCreateIndex},
      {"drop", ParseDropIndex},
      {"show", ParseShowIndexes},
  };
  return DispatchLanceStatementRules(tokens, RULES,
                                     sizeof(RULES) / sizeof(RULES[0]));
}

} // namespace duckdb
