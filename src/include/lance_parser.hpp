#pragma once

#include "duckdb/parser/parser_extension.hpp"

#include <cstdint>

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
  string target_sql;

  bool operator==(const LanceParsedTarget &other) const {
    return is_path == other.is_path && dataset_uri == other.dataset_uri &&
           target_sql == other.target_sql;
  }
};

enum class LanceWithValueKind : uint8_t {
  STRING_LITERAL,
  NUMBER,
  BOOLEAN,
  NULL_LITERAL,
  BARE_WORD,
  LIST,
};

struct LanceWithValue {
  LanceWithValueKind kind = LanceWithValueKind::BARE_WORD;
  // Decoded string literal, RFC 8259 normalized number, "true"/"false",
  // or unquoted bare word.
  string text;
  // Original spelling (e.g. "NULL", "+1", "1_000") for strict validators.
  string raw_text;
  // Flat 1-level items populated when kind == LIST.
  vector<LanceWithValue> list_items;
};

struct LanceWithOption {
  string key_lower;
  LanceWithValue value;
};

enum class LanceIndexStmtKind : uint8_t { Create = 0, Drop = 1, Show = 2 };

struct LanceIndexParseData final : public ParserExtensionParseData {
  explicit LanceIndexParseData(LanceIndexStmtKind kind_p) : kind(kind_p) {}

  LanceIndexStmtKind kind;
  string index_name;
  LanceParsedTarget target;
  vector<vector<string>> column_segments;
  string index_type;
  string params_json;
  bool replace = false;
  bool train = true;
  // IF NOT EXISTS on CREATE INDEX, IF EXISTS on DROP INDEX.
  bool if_clause = false;

  unique_ptr<ParserExtensionParseData> Copy() const override;
  string ToString() const override;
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

struct LanceMaintenanceParseData final : public ParserExtensionParseData {
  explicit LanceMaintenanceParseData(LanceMaintenanceStmtKind kind_p)
      : kind(kind_p) {}

  LanceMaintenanceStmtKind kind;
  LanceRefChange change;
  LanceParsedTarget target;
  string options_json;
  string index_name;

  unique_ptr<ParserExtensionParseData> Copy() const override;
  string ToString() const override;
};

// Reusable token-stream cursor over DuckDB 2.0's PEG SimpleToken view.
class LanceTokenStream {
public:
  class ScopedRollback {
  public:
    explicit ScopedRollback(LanceTokenStream &stream_p)
        : stream(stream_p), saved_pos(stream_p.Position()) {}
    ~ScopedRollback() {
      if (active) {
        stream.Reset(saved_pos);
      }
    }
    ScopedRollback(const ScopedRollback &) = delete;
    ScopedRollback &operator=(const ScopedRollback &) = delete;

    void Commit() { active = false; }

  private:
    LanceTokenStream &stream;
    idx_t saved_pos;
    bool active = true;
  };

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
  bool PeekOperator(const char *op, idx_t offset = 0) const;
  bool MatchOperator(const char *op);

  bool ParseIdentifier(string &out_value, string &out_error,
                       bool allow_backtick = false);
  bool PeekStringLiteral() const;
  bool ParseStringLiteral(string &out_value, string &out_error);
  bool ParseSignedInt64(int64_t &out_value, string &out_error);
  bool ParseTarget(LanceParsedTarget &out_target, string &out_error);
  bool ScanTargetWithDeferredError(
      LanceParsedTarget &out_target, string &out_target_error,
      bool (*stop_after_dot)(const LanceTokenStream &) = nullptr);
  bool ParseWithClause(vector<LanceWithOption> &out_options, string &out_error);

  static ParserExtensionParseResult MakeNoMatch();
  static ParserExtensionParseResult MakeError(string error);
  ParserExtensionParseResult
  MakeSuccess(unique_ptr<ParserExtensionParseData> data) const;

private:
  const vector<SimpleToken> &tokens;
  idx_t pos = 0;
};

using LanceRuleFn = ParserExtensionParseResult (*)(LanceTokenStream &ts);

struct LanceStatementRule {
  const char *leading_keyword;
  LanceRuleFn parse;
};

ParserExtensionParseResult
DispatchLanceStatementRules(const vector<SimpleToken> &tokens,
                            const LanceStatementRule *rules, idx_t rule_count);

// Field-path, identifier, and JSON encoding helpers shared across Lance DDL.
string FormatLanceFieldPath(const vector<string> &segments);
vector<string>
StripMatchingColumnQualifier(const vector<string> &column_names,
                             const vector<string> &table_qualifier);
bool TryParseLanceFieldPathSegments(const string &path,
                                    vector<string> &out_segments);
string NormalizeLanceIndexType(string index_type);
string EscapeLanceJsonString(const string &value);
string QuoteSqlIdentifier(const string &identifier);

// Shared WITH option encoder helpers.
bool AppendLanceJsonOption(string &json, bool &first, const string &key,
                           const LanceWithValue &val, bool null_as_json_null,
                           string &out_error);
bool TryFormatUint64ListOption(const LanceWithValue &val,
                               const char *type_error, string &out_json,
                               string &out_error);
bool TryParsePositiveInt64Option(const LanceWithValue &val, int64_t &out_value);

// Statement-level entry points registered with DuckDB ParserExtension.
ParserExtensionParseResult
LanceParseIndexTokens(ParserExtensionInfo *info,
                      const vector<SimpleToken> &tokens);
ParserExtensionParseResult
LanceParseMaintenanceTokens(ParserExtensionInfo *info,
                            const vector<SimpleToken> &tokens);

} // namespace duckdb
