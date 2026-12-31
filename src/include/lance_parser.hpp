#pragma once

#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/qualified_name.hpp"

#include <cstdint>
#include <initializer_list>

namespace duckdb {

struct LanceRefChange {
  bool branch = false;
  bool create = false;
  string name;
  string from_branch;
  int64_t version = 0;

  const char *Kind() const { return branch ? "branch" : "tag"; }
  bool operator==(const LanceRefChange &other) const {
    return branch == other.branch && create == other.create &&
           name == other.name && from_branch == other.from_branch &&
           version == other.version;
  }
};

struct LanceParsedTarget {
  bool is_path = false;
  string dataset_uri;
  QualifiedName table_name;

  bool operator==(const LanceParsedTarget &other) const {
    if (is_path != other.is_path || dataset_uri != other.dataset_uri) {
      return false;
    }
    const auto &lhs = table_name.Path();
    const auto &rhs = other.table_name.Path();
    if (lhs.size() != rhs.size()) {
      return false;
    }
    for (idx_t i = 0; i < lhs.size(); i++) {
      if (lhs[i].GetIdentifierName() != rhs[i].GetIdentifierName()) {
        return false;
      }
    }
    return true;
  }
};

enum class LanceWithValueKind : uint8_t {
  STRING_LITERAL,
  NUMBER,
  BOOLEAN,
  NULL_LITERAL,
  BARE_WORD,
  UINT64_LIST,
};

struct LanceWithValue {
  LanceWithValueKind kind = LanceWithValueKind::BARE_WORD;
  // Decoded string for STRING_LITERAL, lower-case boolean for BOOLEAN,
  // raw spelling for NUMBER, NULL_LITERAL, and BARE_WORD.
  string text;
  vector<uint64_t> uint_list;
};

struct LanceWithOption {
  string key;
  LanceWithValue value;
};

struct LanceParseData : public ParserExtensionParseData {
  // Owned statement SQL reconstructed from consumed tokens for Copy/ToString.
  string statement_sql;

  string ToString() const override { return statement_sql; }
};

enum class LanceIndexStmtKind : uint8_t { Create = 0, Drop = 1, Show = 2 };

struct LanceIndexColumn {
  vector<string> segments;
  string raw;
  bool parsed = true;

  bool operator==(const LanceIndexColumn &other) const {
    return parsed == other.parsed &&
           (parsed ? segments == other.segments : raw == other.raw);
  }
};

struct LanceIndexParseData final : public LanceParseData {
  explicit LanceIndexParseData(LanceIndexStmtKind kind_p) : kind(kind_p) {}

  LanceIndexStmtKind kind;
  string index_name;
  LanceParsedTarget target;
  vector<LanceIndexColumn> columns;
  string index_type;
  string params_json;
  bool replace = false;
  bool train = true;
  // IF NOT EXISTS on CREATE INDEX, IF EXISTS on DROP INDEX.
  bool if_clause = false;
  bool with_coverage = false;

  unique_ptr<ParserExtensionParseData> Copy() const override;
};

enum class LanceMaintenanceStmtKind : uint8_t {
  COMPACT = 1,
  CLEANUP = 2,
  OPTIMIZE_INDEX = 3,
  SET_AUTO_CLEANUP = 4,
  UNSET_AUTO_CLEANUP = 5,
  SHOW_AUTO_CLEANUP = 6,
  CHANGE_REF,
};

struct LanceMaintenanceParseData final : public LanceParseData {
  explicit LanceMaintenanceParseData(LanceMaintenanceStmtKind kind_p)
      : kind(kind_p) {}

  LanceMaintenanceStmtKind kind;
  LanceRefChange change;
  LanceParsedTarget target;
  string options_json;
  string index_name;

  unique_ptr<ParserExtensionParseData> Copy() const override;
};

// Lightweight, copyable cursor over DuckDB 2.0's PEG SimpleToken view.
class LanceTokenStream {
public:
  explicit LanceTokenStream(const vector<SimpleToken> &tokens_p);

  bool AtEnd() const;
  idx_t Position() const { return pos; }
  void Reset(idx_t new_pos);
  bool HasNext(idx_t offset = 0) const;
  const SimpleToken &Peek(idx_t offset = 0) const;
  const SimpleToken &Advance();

  bool PeekKeyword(const char *keyword, idx_t offset = 0) const;
  bool MatchKeyword(const char *keyword);
  bool MatchKeywords(std::initializer_list<const char *> keywords);
  bool PeekOperator(const char *op, idx_t offset = 0) const;
  bool MatchOperator(const char *op);

  bool AtIndexOnClause() const;
  bool ParseIndexName(string &name, string &error);
  bool SkipColumnListParens();
  bool ParseFieldPathList(vector<LanceIndexColumn> &out_columns,
                          string &out_error);
  // Preserve token boundaries when reconstructing consumed statement SQL.
  string RenderStatementSQL() const;
  bool PeekStringLiteral() const;
  bool ParseStringLiteral(string &out_value, string &out_error);
  bool ParseSignedInt64(int64_t &out_value);
  bool ParseTarget(LanceParsedTarget &out_target, string &out_error);
  // Only terminal targets can decline a spelling without probing for a
  // later Lance action (e.g. ALTER TABLE ... CREATE TAG).
  enum class TargetMode { PREFIX, TERMINAL };
  bool ScanTargetWithDeferredError(
      LanceParsedTarget &out_target, string &out_target_error,
      TargetMode mode = TargetMode::PREFIX,
      bool (*stop_after_dot)(const LanceTokenStream &) = nullptr);
  bool ParseWithClause(vector<LanceWithOption> &out_options, string &out_error,
                       const char *list_context = nullptr);

  static ParserExtensionParseResult MakeNoMatch();
  static ParserExtensionParseResult MakeError(string error);
  ParserExtensionParseResult MakeSuccess(unique_ptr<LanceParseData> data) const;

private:
  const vector<SimpleToken> *tokens;
  idx_t pos = 0;
};

using LanceRuleFn = ParserExtensionParseResult (*)(LanceTokenStream &ts);

struct LanceStatementRule {
  const char *leading_keyword;
  LanceRuleFn parse;
};

ParserExtensionParseResult
DispatchLanceStatementRules(const vector<SimpleToken> &tokens,
                            std::initializer_list<LanceStatementRule> rules);

// Field-path and option validation helpers shared across Lance DDL.
string FormatLanceFieldPath(const vector<string> &segments);
bool HasInvalidLanceOptionControl(const string &text);
string EscapeLegacyLanceJsonString(const string &text);

// Index field-path and index-type helpers defined in lance_index_parser.cpp.
vector<string>
StripMatchingColumnQualifier(const vector<string> &column_names,
                             const vector<string> &table_qualifier);
string NormalizeLanceIndexType(string index_type);

// Shared WITH option JSON encoder helpers backed by DuckDB JSONWriter.
class JSONWriter;
class JSONMutableValue;

bool AppendLanceJsonOption(JSONWriter &writer, JSONMutableValue &obj,
                           const string &key, const LanceWithValue &val,
                           bool null_as_json_null, string &out_error);
string WriteLanceJsonObject(const JSONWriter &writer);
string
EncodeLanceIndexParamsJson(const vector<pair<string, LanceWithValue>> &options);
bool TryParsePositiveInt64Option(const LanceWithValue &val, int64_t &out_value);

// Statement-level entry points registered with DuckDB ParserExtension.
ParserExtensionParseResult
LanceParseIndexTokens(ParserExtensionInfo *info,
                      const vector<SimpleToken> &tokens);
ParserExtensionParseResult
LanceParseMaintenanceTokens(ParserExtensionInfo *info,
                            const vector<SimpleToken> &tokens);

} // namespace duckdb
