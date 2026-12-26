#include "lance_parser.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"

namespace duckdb {

namespace {

bool IsAlterTableActionStart(const LanceTokenStream &ts) {
  if (ts.AtEnd()) {
    return false;
  }
  if ((ts.PeekKeyword("create") || ts.PeekKeyword("drop")) &&
      (ts.PeekKeyword("tag", 1) || ts.PeekKeyword("branch", 1))) {
    return true;
  }
  if ((ts.PeekKeyword("set") || ts.PeekKeyword("unset")) &&
      ts.PeekKeyword("auto_cleanup", 1)) {
    return true;
  }
  if (ts.PeekKeyword("optimize") &&
      (ts.PeekKeyword("indexes", 1) || !ts.HasNext(1))) {
    return true;
  }
  return false;
}

bool EncodeMaintenanceOptions(LanceMaintenanceStmtKind kind,
                              const vector<LanceWithOption> &options,
                              string &out_json, string &out_error) {
  if (options.empty()) {
    out_json.clear();
    return true;
  }
  string json = "{";
  bool first = true;
  for (const auto &opt : options) {
    const bool compact = kind == LanceMaintenanceStmtKind::COMPACT;
    const bool cleanup = kind == LanceMaintenanceStmtKind::CLEANUP;
    const auto &key = opt.key_lower;
    if ((compact && key == "excluded_fragment_ids") ||
        (cleanup && key == "versions")) {
      const char *error =
          compact ? "OPTIMIZE excluded_fragment_ids must be a list of unsigned "
                    "integers"
                  : "VACUUM versions must be a list of unsigned integers";
      string list_json;
      if (!TryFormatUint64ListOption(opt.value, error, list_json, out_error)) {
        return false;
      }
      if (!first) {
        json += ",";
      }
      first = false;
      json += "\"" + key + "\":" + list_json;
      continue;
    }
    const bool allow_null = compact && key == "max_overlays_per_fragment";
    if (!AppendLanceJsonOption(json, first, key, opt.value, allow_null,
                               out_error)) {
      return false;
    }
  }
  json += "}";
  out_json = std::move(json);
  return true;
}

bool EncodeAutoCleanupOptions(const vector<LanceWithOption> &options,
                              string &out_json, string &out_error) {
  out_json.clear();
  if (options.empty()) {
    out_error = "AUTO_CLEANUP requires interval and older_than";
    return false;
  }
  string json = "{";
  bool first = true;
  for (const auto &opt : options) {
    if (opt.key_lower == "older_than") {
      if (opt.value.kind != LanceWithValueKind::STRING_LITERAL) {
        out_error =
            "AUTO_CLEANUP older_than must be a single-quoted string literal";
        return false;
      }
      if (!first) {
        json += ",";
      }
      first = false;
      json += "\"older_than\":\"";
      json += EscapeLanceJsonString(opt.value.text);
      json += "\"";
      continue;
    }
    int64_t number = 0;
    if (!TryParsePositiveInt64Option(opt.value, number)) {
      out_error = "AUTO_CLEANUP " + opt.key_lower + " must be > 0";
      return false;
    }
    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += EscapeLanceJsonString(opt.key_lower);
    json += "\":";
    json += to_string(number);
  }
  json += "}";
  out_json = std::move(json);
  return true;
}

ParserExtensionParseResult FinishMaintenance(LanceTokenStream &ts,
                                             LanceMaintenanceStmtKind kind,
                                             LanceParsedTarget target,
                                             string index_name = {}) {
  auto out = make_uniq<LanceMaintenanceParseData>(kind);
  out->target = std::move(target);
  out->index_name = std::move(index_name);
  vector<LanceWithOption> options;
  string err;
  if (!ts.ParseWithClause(options, err)) {
    return LanceTokenStream::MakeError(err);
  }
  if (kind == LanceMaintenanceStmtKind::SET_AUTO_CLEANUP) {
    if (!EncodeAutoCleanupOptions(options, out->options_json, err)) {
      return LanceTokenStream::MakeError(err);
    }
  } else if (!EncodeMaintenanceOptions(kind, options, out->options_json, err)) {
    return LanceTokenStream::MakeError(err);
  }
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseOptimize(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("optimize")) {
    return LanceTokenStream::MakeNoMatch();
  }
  LanceParsedTarget target;
  string err;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  return FinishMaintenance(ts, LanceMaintenanceStmtKind::COMPACT,
                           std::move(target));
}

ParserExtensionParseResult ParseVacuumLance(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("vacuum") || !ts.MatchKeyword("lance")) {
    return LanceTokenStream::MakeNoMatch();
  }
  LanceParsedTarget target;
  string err;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  return FinishMaintenance(ts, LanceMaintenanceStmtKind::CLEANUP,
                           std::move(target));
}

ParserExtensionParseResult ParseShowMaintenance(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("show") || !ts.MatchKeyword("maintenance")) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!ts.MatchKeyword("on") && !ts.MatchKeyword("from")) {
    return LanceTokenStream::MakeError(
        "SHOW MAINTENANCE requires ON/FROM <target>");
  }
  LanceParsedTarget target;
  string err;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  if (!ts.AtEnd()) {
    return LanceTokenStream::MakeError("unexpected trailing tokens");
  }
  auto out = make_uniq<LanceMaintenanceParseData>(
      LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP);
  out->target = std::move(target);
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseAlterIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("alter") || !ts.MatchKeyword("index")) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (ts.AtEnd() || ts.PeekKeyword("on")) {
    return LanceTokenStream::MakeError("ALTER INDEX requires an index name");
  }
  string index_name;
  string err;
  if (!ts.ParseIdentifier(index_name, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "ALTER INDEX requires an index name" : err);
  }
  if (!ts.MatchKeyword("on")) {
    return LanceTokenStream::MakeError("ALTER INDEX requires ON <target>");
  }
  LanceParsedTarget target;
  if (!ts.ParseTarget(target, err)) {
    return LanceTokenStream::MakeError(
        err.empty() ? "expected dataset path or table identifier" : err);
  }
  if (!ts.MatchKeyword("optimize")) {
    return LanceTokenStream::MakeError(
        "ALTER INDEX requires trailing OPTIMIZE");
  }
  return FinishMaintenance(ts, LanceMaintenanceStmtKind::OPTIMIZE_INDEX,
                           std::move(target), std::move(index_name));
}

ParserExtensionParseResult ParseAlterTableRef(LanceTokenStream &ts,
                                              LanceParsedTarget target,
                                              const string &target_err,
                                              bool create, bool branch) {
  if (!target_err.empty()) {
    return LanceTokenStream::MakeError(target_err);
  }
  if (target.is_path) {
    return LanceTokenStream::MakeError(
        "reference changes require an attached Lance table");
  }

  auto out = make_uniq<LanceMaintenanceParseData>(
      LanceMaintenanceStmtKind::CHANGE_REF);
  out->target = std::move(target);
  auto &change = out->change;
  change.create = create;
  change.branch = branch;

  auto parse_ref_name = [&](string &out_name) -> bool {
    string err;
    return ts.ParseStringLiteral(out_name, err) && !out_name.empty();
  };

  if (!parse_ref_name(change.name)) {
    return LanceTokenStream::MakeError(string("expected a non-empty ") +
                                       change.Kind() +
                                       " name as a string literal");
  }

  if (create && ts.MatchKeyword("from")) {
    if (!ts.MatchKeyword("branch") || !parse_ref_name(change.from_branch)) {
      return LanceTokenStream::MakeError(
          "expected FROM BRANCH followed by a branch name");
    }
  }

  if (create && (!branch || !ts.AtEnd())) {
    string err;
    if (!ts.MatchKeyword("at") || !ts.MatchKeyword("version") ||
        !ts.ParseSignedInt64(change.version, err) || change.version <= 0 ||
        !ts.AtEnd()) {
      return LanceTokenStream::MakeError(
          "expected AT VERSION followed by a positive integer");
    }
  } else if (!ts.AtEnd()) {
    return LanceTokenStream::MakeError(
        "unexpected trailing tokens after DROP TAG or DROP BRANCH");
  }

  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseAlterTable(LanceTokenStream &ts) {
  if (!ts.MatchKeyword("alter") || !ts.MatchKeyword("table")) {
    return LanceTokenStream::MakeNoMatch();
  }

  LanceParsedTarget target;
  string target_err;
  if (IsAlterTableActionStart(ts)) {
    target_err = "expected dataset path or table identifier";
  } else if (!ts.ScanTargetWithDeferredError(target, target_err,
                                             IsAlterTableActionStart)) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Action 1: CREATE/DROP TAG|BRANCH
  {
    LanceTokenStream::ScopedRollback guard(ts);
    bool create = ts.MatchKeyword("create");
    if (create || ts.MatchKeyword("drop")) {
      bool branch = ts.MatchKeyword("branch");
      if (branch || ts.MatchKeyword("tag")) {
        // DuckDB accepts DROP [COLUMN] tag/branch. If the rest of a native
        // ALTER fails, only a string literal identifies a Lance reference.
        if (!create && !ts.PeekStringLiteral()) {
          return LanceTokenStream::MakeNoMatch();
        }
        guard.Commit();
        return ParseAlterTableRef(ts, std::move(target), target_err, create,
                                  branch);
      }
    }
  }

  // Action 2: SET AUTO_CLEANUP [WITH ...]
  {
    LanceTokenStream::ScopedRollback guard(ts);
    if (ts.MatchKeyword("set") && ts.MatchKeyword("auto_cleanup")) {
      guard.Commit();
      if (!target_err.empty()) {
        return LanceTokenStream::MakeError(target_err);
      }
      return FinishMaintenance(ts, LanceMaintenanceStmtKind::SET_AUTO_CLEANUP,
                               std::move(target));
    }
  }

  // Action 3: UNSET AUTO_CLEANUP
  {
    LanceTokenStream::ScopedRollback guard(ts);
    if (ts.MatchKeyword("unset") && ts.MatchKeyword("auto_cleanup")) {
      guard.Commit();
      if (!target_err.empty()) {
        return LanceTokenStream::MakeError(target_err);
      }
      if (!ts.AtEnd()) {
        return LanceTokenStream::MakeError("unexpected trailing tokens");
      }
      auto out = make_uniq<LanceMaintenanceParseData>(
          LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP);
      out->target = std::move(target);
      return ts.MakeSuccess(std::move(out));
    }
  }

  // Action 4: OPTIMIZE INDEXES [WITH ...]
  if (ts.MatchKeyword("optimize")) {
    if (!target_err.empty()) {
      return LanceTokenStream::MakeError(target_err);
    }
    if (!ts.MatchKeyword("indexes")) {
      return LanceTokenStream::MakeError(
          "ALTER TABLE ... OPTIMIZE INDEXES is required");
    }
    return FinishMaintenance(ts, LanceMaintenanceStmtKind::OPTIMIZE_INDEX,
                             std::move(target));
  }

  // Unrecognized ALTER TABLE action: do NOT hijack DuckDB native errors.
  return LanceTokenStream::MakeNoMatch();
}

} // namespace

unique_ptr<ParserExtensionParseData> LanceMaintenanceParseData::Copy() const {
  return make_uniq<LanceMaintenanceParseData>(*this);
}

string LanceMaintenanceParseData::ToString() const {
  switch (kind) {
  case LanceMaintenanceStmtKind::CHANGE_REF: {
    auto sql = "ALTER TABLE " + target.target_sql +
               (change.create ? " CREATE " : " DROP ") +
               (change.branch ? "BRANCH " : "TAG ") +
               Value(change.name).ToSQLString();
    if (!change.from_branch.empty()) {
      sql += " FROM BRANCH " + Value(change.from_branch).ToSQLString();
    }
    if (change.version != 0) {
      sql += " AT VERSION " + to_string(change.version);
    }
    return sql;
  }
  case LanceMaintenanceStmtKind::COMPACT:
    return "OPTIMIZE " + target.target_sql;
  case LanceMaintenanceStmtKind::CLEANUP:
    return "VACUUM LANCE " + target.target_sql;
  case LanceMaintenanceStmtKind::OPTIMIZE_INDEX:
    if (index_name.empty()) {
      return "ALTER TABLE " + target.target_sql + " OPTIMIZE INDEXES";
    }
    return "ALTER INDEX " + QuoteSqlIdentifier(index_name) + " ON " +
           target.target_sql + " OPTIMIZE";
  case LanceMaintenanceStmtKind::SET_AUTO_CLEANUP:
    return "ALTER TABLE " + target.target_sql + " SET AUTO_CLEANUP";
  case LanceMaintenanceStmtKind::UNSET_AUTO_CLEANUP:
    return "ALTER TABLE " + target.target_sql + " UNSET AUTO_CLEANUP";
  case LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP:
    return "SHOW MAINTENANCE ON " + target.target_sql;
  default:
    return "LANCE MAINTENANCE";
  }
}

ParserExtensionParseResult
LanceParseMaintenanceTokens(ParserExtensionInfo *,
                            const vector<SimpleToken> &tokens) {
  static constexpr LanceStatementRule RULES[] = {
      {"optimize", ParseOptimize},    {"vacuum", ParseVacuumLance},
      {"show", ParseShowMaintenance}, {"alter", ParseAlterIndex},
      {"alter", ParseAlterTable},
  };
  return DispatchLanceStatementRules(tokens, RULES,
                                     sizeof(RULES) / sizeof(RULES[0]));
}

} // namespace duckdb
