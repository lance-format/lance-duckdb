#include "lance_parser.hpp"

#include "duckdb/common/json_document.hpp"
#include "duckdb/common/string_util.hpp"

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
  return ts.PeekKeyword("optimize") && ts.PeekKeyword("indexes", 1);
}

bool EncodeMaintenanceOptions(LanceMaintenanceStmtKind kind,
                              const vector<LanceWithOption> &options,
                              string &out_json, string &out_error) {
  out_json.clear();
  if (options.empty()) {
    return true;
  }
  JSONWriter writer;
  auto obj = writer.CreateObject();
  const bool compact = kind == LanceMaintenanceStmtKind::COMPACT;
  const bool cleanup = kind == LanceMaintenanceStmtKind::CLEANUP;
  for (const auto &opt : options) {
    const auto key = StringUtil::Lower(opt.key);
    const bool list_key = (compact && key == "excluded_fragment_ids") ||
                          (cleanup && key == "versions");
    const bool is_list = opt.value.kind == LanceWithValueKind::UINT64_LIST;
    if (list_key && !is_list) {
      out_error = compact
                      ? "OPTIMIZE excluded_fragment_ids must be a list of "
                        "unsigned integers"
                      : "VACUUM versions must be a list of unsigned integers";
      return false;
    }
    if (is_list && !list_key) {
      out_error = "list values are not supported for WITH option '" + key + "'";
      return false;
    }
    const bool allow_null = compact && key == "max_overlays_per_fragment";
    if (!AppendLanceJsonOption(writer, obj, key, opt.value, allow_null,
                               out_error)) {
      return false;
    }
  }
  writer.SetRoot(obj);
  out_json = WriteLanceJsonObject(writer);
  return true;
}

bool EncodeAutoCleanupOptions(const vector<LanceWithOption> &options,
                              string &out_json, string &out_error) {
  out_json.clear();
  if (options.empty()) {
    out_error = "AUTO_CLEANUP requires interval and older_than";
    return false;
  }
  JSONWriter writer;
  auto obj = writer.CreateObject();
  for (const auto &opt : options) {
    const auto key = StringUtil::Lower(opt.key);
    if (HasInvalidLanceOptionControl(key)) {
      out_error = "invalid control character in WITH option";
      return false;
    }
    if (key == "older_than") {
      if (opt.value.kind != LanceWithValueKind::STRING_LITERAL) {
        out_error =
            "AUTO_CLEANUP older_than must be a single-quoted string literal";
        return false;
      }
      if (!AppendLanceJsonOption(writer, obj, "older_than", opt.value, false,
                                 out_error)) {
        return false;
      }
      continue;
    }
    int64_t number = 0;
    if (!TryParsePositiveInt64Option(opt.value, number)) {
      out_error = "AUTO_CLEANUP " + key + " must be > 0";
      return false;
    }
    obj.Add(key, writer.CreateSignedInteger(number));
  }
  writer.SetRoot(obj);
  out_json = WriteLanceJsonObject(writer);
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
  const char *list_context = nullptr;
  if (kind == LanceMaintenanceStmtKind::COMPACT) {
    list_context = "OPTIMIZE";
  } else if (kind == LanceMaintenanceStmtKind::CLEANUP) {
    list_context = "VACUUM";
  }
  if (!ts.ParseWithClause(options, err, list_context)) {
    return LanceTokenStream::MakeError(err);
  }
  if (kind == LanceMaintenanceStmtKind::SET_AUTO_CLEANUP) {
    if (!EncodeAutoCleanupOptions(options, out->options_json, err)) {
      return LanceTokenStream::MakeError(err);
    }
  } else {
    if (!EncodeMaintenanceOptions(kind, options, out->options_json, err)) {
      return LanceTokenStream::MakeError(err);
    }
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
  // In native VACUUM, lance can be a relation followed by a column
  // list or part of a qualified name. Require a Lance target first.
  LanceParsedTarget target;
  string err;
  if (!ts.MatchKeywords({"vacuum", "lance"}) || ts.PeekOperator(".") ||
      !ts.ScanTargetWithDeferredError(target, err)) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!err.empty()) {
    return LanceTokenStream::MakeError(err);
  }
  return FinishMaintenance(ts, LanceMaintenanceStmtKind::CLEANUP,
                           std::move(target));
}

ParserExtensionParseResult ParseShowMaintenance(LanceTokenStream &ts) {
  if (!ts.MatchKeywords({"show", "maintenance"})) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!ts.MatchKeyword("on") && !ts.MatchKeyword("from")) {
    return LanceTokenStream::MakeNoMatch();
  }
  LanceParsedTarget target;
  string err;
  if (!ts.ScanTargetWithDeferredError(target, err,
                                      LanceTokenStream::TargetMode::TERMINAL) ||
      !ts.AtEnd()) {
    return LanceTokenStream::MakeNoMatch();
  }
  if (!err.empty()) {
    return LanceTokenStream::MakeError(err);
  }
  auto out = make_uniq<LanceMaintenanceParseData>(
      LanceMaintenanceStmtKind::SHOW_AUTO_CLEANUP);
  out->target = std::move(target);
  return ts.MakeSuccess(std::move(out));
}

ParserExtensionParseResult ParseAlterIndex(LanceTokenStream &ts) {
  if (!ts.MatchKeywords({"alter", "index"})) {
    return LanceTokenStream::MakeNoMatch();
  }
  const bool missing_name = ts.AtIndexOnClause();
  string index_name;
  string name_err;
  if (!missing_name && !ts.ParseIndexName(index_name, name_err)) {
    if (name_err.empty() || !ts.PeekKeyword("on", 1)) {
      return LanceTokenStream::MakeNoMatch();
    }
    ts.Advance();
  }

  LanceParsedTarget target;
  string target_err;
  if (!ts.MatchKeyword("on") || ts.PeekOperator(".") ||
      !ts.ScanTargetWithDeferredError(target, target_err)) {
    return LanceTokenStream::MakeNoMatch();
  }
  // A different action may belong to another extension. Preserve the
  // missing OPTIMIZE diagnostic for an otherwise complete Lance prefix.
  if (!ts.MatchKeyword("optimize")) {
    if (missing_name || !ts.AtEnd()) {
      return LanceTokenStream::MakeNoMatch();
    }
    if (!name_err.empty()) {
      return LanceTokenStream::MakeError(name_err);
    }
    return LanceTokenStream::MakeError(
        target_err.empty() ? "ALTER INDEX requires trailing OPTIMIZE"
                           : target_err);
  }
  if (missing_name) {
    return LanceTokenStream::MakeError("ALTER INDEX requires an index name");
  }
  if (!name_err.empty()) {
    return LanceTokenStream::MakeError(name_err);
  }
  if (!target_err.empty()) {
    return LanceTokenStream::MakeError(target_err);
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
    if (!ts.MatchKeywords({"at", "version"}) ||
        !ts.ParseSignedInt64(change.version) || change.version <= 0 ||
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
  if (!ts.MatchKeywords({"alter", "table"})) {
    return LanceTokenStream::MakeNoMatch();
  }

  LanceParsedTarget target;
  string target_err;
  if (IsAlterTableActionStart(ts)) {
    target_err = "expected dataset path or table identifier";
  } else if (!ts.ScanTargetWithDeferredError(
                 target, target_err, LanceTokenStream::TargetMode::PREFIX,
                 IsAlterTableActionStart)) {
    return LanceTokenStream::MakeNoMatch();
  }

  // Action 1: CREATE/DROP TAG|BRANCH
  {
    auto probe = ts;
    const bool create = probe.MatchKeyword("create");
    if (create || probe.MatchKeyword("drop")) {
      const bool branch = probe.MatchKeyword("branch");
      if (branch || probe.MatchKeyword("tag")) {
        // DuckDB accepts DROP [COLUMN] tag/branch. If the rest of a native
        // ALTER fails, only a string literal identifies a Lance reference.
        if (!create && !probe.PeekStringLiteral()) {
          return LanceTokenStream::MakeNoMatch();
        }
        ts = probe;
        return ParseAlterTableRef(ts, std::move(target), target_err, create,
                                  branch);
      }
    }
  }

  // Action 2: SET AUTO_CLEANUP [WITH ...]
  if (ts.MatchKeywords({"set", "auto_cleanup"})) {
    if (!target_err.empty()) {
      return LanceTokenStream::MakeError(target_err);
    }
    return FinishMaintenance(ts, LanceMaintenanceStmtKind::SET_AUTO_CLEANUP,
                             std::move(target));
  }

  // Action 3: UNSET AUTO_CLEANUP
  if (ts.MatchKeywords({"unset", "auto_cleanup"})) {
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

  // Action 4: OPTIMIZE INDEXES [WITH ...]
  if (ts.MatchKeyword("optimize")) {
    // Another extension may own a different OPTIMIZE action. Keep the
    // missing INDEXES diagnostic when the statement ends here.
    if (!ts.AtEnd() && !ts.PeekKeyword("indexes")) {
      return LanceTokenStream::MakeNoMatch();
    }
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

ParserExtensionParseResult
LanceParseMaintenanceTokens(ParserExtensionInfo *,
                            const vector<SimpleToken> &tokens) {
  return DispatchLanceStatementRules(tokens, {{"optimize", ParseOptimize},
                                              {"vacuum", ParseVacuumLance},
                                              {"show", ParseShowMaintenance},
                                              {"alter", ParseAlterIndex},
                                              {"alter", ParseAlterTable}});
}

} // namespace duckdb
