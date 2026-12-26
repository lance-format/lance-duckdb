#include "lance_parser.hpp"

#include "duckdb/common/case_insensitive_map.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/parser/keyword_helper.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace duckdb {

namespace {

constexpr idx_t MAX_QUALIFIED_TARGET_SEGMENTS = 3;
constexpr uint64_t INT64_MAX_MAGNITUDE =
    static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
constexpr uint64_t INT64_MIN_MAGNITUDE = INT64_MAX_MAGNITUDE + 1ULL;

bool IsAsciiAlpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool IsAsciiDigit(char c) { return c >= '0' && c <= '9'; }

bool IsAsciiAlnumOrUnderscore(char c) {
  return IsAsciiAlpha(c) || IsAsciiDigit(c) || c == '_';
}

bool IsTerminatorOrEnd(const SimpleToken &tok) {
  return tok.type == TokenType::TERMINATOR ||
         tok.type == TokenType::END_OF_INPUT ||
         tok.type == TokenType::END_OF_INPUT_AUTOCOMPLETE;
}

bool IsDoubleQuoted(const SimpleToken &tok) {
  return !tok.text.empty() && tok.text.front() == '"';
}

bool IsBacktickQuoted(const SimpleToken &tok) {
  return !tok.text.empty() && tok.text.front() == '`';
}

bool IsSingleQuoted(const SimpleToken &tok) {
  return !tok.text.empty() && tok.text.front() == '\'';
}

bool IsIdentifierLikeToken(const SimpleToken &tok) {
  switch (tok.type) {
  case TokenType::IDENTIFIER:
  case TokenType::CATALOG_NAME:
  case TokenType::SCHEMA_NAME:
  case TokenType::TABLE_NAME:
  case TokenType::TYPE_NAME:
  case TokenType::COLUMN_NAME:
  case TokenType::SCALAR_FUNCTION:
  case TokenType::TABLE_FUNCTION:
  case TokenType::PRAGMA_FUNCTION:
  case TokenType::SETTING_NAME:
    return true;
  default:
    return false;
  }
}

bool IsStringLiteralToken(const SimpleToken &tok) {
  // A failed native TableName match can annotate a quoted path as
  // TABLE_NAME before DuckDB copies the tokens into the extension view.
  return tok.type == TokenType::STRING_LITERAL ||
         (IsIdentifierLikeToken(tok) && IsSingleQuoted(tok));
}

bool IsUnquotedWord(const SimpleToken &tok) {
  return (IsIdentifierLikeToken(tok) || tok.type == TokenType::KEYWORD) &&
         !tok.text.empty() && !IsDoubleQuoted(tok) && !IsBacktickQuoted(tok) &&
         !IsSingleQuoted(tok) && !IsAsciiDigit(tok.text.front()) &&
         tok.text.front() != '.';
}

bool ContainsNul(const string &text) { return text.find('\0') != string::npos; }

bool DecodeDoubledDelimited(const string &raw, char delimiter,
                            string &out_value) {
  out_value.clear();
  if (raw.size() < 2 || raw.front() != delimiter || raw.back() != delimiter) {
    return false;
  }
  out_value.reserve(raw.size() - 2);
  for (idx_t i = 1; i + 1 < raw.size(); i++) {
    char c = raw[i];
    if (c == delimiter) {
      if (i + 2 < raw.size() && raw[i + 1] == delimiter) {
        out_value.push_back(delimiter);
        i++;
        continue;
      }
      return false;
    }
    out_value.push_back(c);
  }
  return true;
}

bool TryParseStrictUInt64Text(const string &text, uint64_t &out_value) {
  out_value = 0;
  if (text.empty()) {
    return false;
  }
  if (text.size() > 1 && text[0] == '0') {
    return false;
  }
  constexpr uint64_t MAX_U64 = std::numeric_limits<uint64_t>::max();
  uint64_t acc = 0;
  for (char c : text) {
    if (!IsAsciiDigit(c)) {
      return false;
    }
    uint64_t digit = static_cast<uint64_t>(c - '0');
    if (acc > (MAX_U64 - digit) / 10ULL) {
      return false;
    }
    acc = acc * 10ULL + digit;
  }
  out_value = acc;
  return true;
}

bool TryParseStrictInt64Text(const string &text, int64_t &out_value) {
  out_value = 0;
  if (text.empty()) {
    return false;
  }
  idx_t idx = 0;
  bool negative = false;
  if (text[0] == '+' || text[0] == '-') {
    negative = (text[0] == '-');
    idx = 1;
  }
  if (idx >= text.size()) {
    return false;
  }
  uint64_t limit = negative ? INT64_MIN_MAGNITUDE : INT64_MAX_MAGNITUDE;
  uint64_t acc = 0;
  for (; idx < text.size(); idx++) {
    char c = text[idx];
    if (!IsAsciiDigit(c)) {
      return false;
    }
    uint64_t digit = static_cast<uint64_t>(c - '0');
    if (acc > (limit - digit) / 10ULL) {
      return false;
    }
    acc = acc * 10ULL + digit;
  }
  if (negative) {
    if (acc == INT64_MIN_MAGNITUDE) {
      out_value = std::numeric_limits<int64_t>::min();
    } else {
      out_value = -static_cast<int64_t>(acc);
    }
  } else {
    out_value = static_cast<int64_t>(acc);
  }
  return true;
}

bool ValidateRfc8259JsonNumber(const string &num) {
  if (num.empty()) {
    return false;
  }
  idx_t i = 0;
  if (num[i] == '-') {
    i++;
    if (i >= num.size()) {
      return false;
    }
  }
  if (num[i] == '0') {
    i++;
  } else if (num[i] >= '1' && num[i] <= '9') {
    i++;
    while (i < num.size() && IsAsciiDigit(num[i])) {
      i++;
    }
  } else {
    return false;
  }
  if (i < num.size() && num[i] == '.') {
    i++;
    if (i >= num.size() || !IsAsciiDigit(num[i])) {
      return false;
    }
    while (i < num.size() && IsAsciiDigit(num[i])) {
      i++;
    }
  }
  if (i < num.size() && (num[i] == 'e' || num[i] == 'E')) {
    i++;
    if (i < num.size() && (num[i] == '+' || num[i] == '-')) {
      i++;
    }
    if (i >= num.size() || !IsAsciiDigit(num[i])) {
      return false;
    }
    while (i < num.size() && IsAsciiDigit(num[i])) {
      i++;
    }
  }
  return i == num.size();
}

bool NormalizeJsonNumber(char sign, const string &raw_token, string &out_json) {
  out_json.clear();
  if (raw_token.empty() || ContainsNul(raw_token)) {
    return false;
  }
  // Strip digit separators only when strictly between two ASCII digits.
  string cleaned;
  cleaned.reserve(raw_token.size() + 3);
  for (idx_t i = 0; i < raw_token.size(); i++) {
    char c = raw_token[i];
    if (c == '_') {
      if (i == 0 || i + 1 >= raw_token.size() ||
          !IsAsciiDigit(raw_token[i - 1]) || !IsAsciiDigit(raw_token[i + 1])) {
        return false;
      }
      continue;
    }
    cleaned.push_back(c);
  }
  if (cleaned.empty()) {
    return false;
  }
  // Normalize leading decimal (.5 -> 0.5), guarding against "." or ".e5".
  if (cleaned.size() >= 2 && cleaned[0] == '.' && IsAsciiDigit(cleaned[1])) {
    cleaned.insert(cleaned.begin(), '0');
  }
  // Normalize trailing decimal before end or exponent (1. -> 1.0, 1.e5 ->
  // 1.0e5).
  string with_frac;
  with_frac.reserve(cleaned.size() + 2);
  for (idx_t i = 0; i < cleaned.size(); i++) {
    char c = cleaned[i];
    with_frac.push_back(c);
    if (c == '.' && (i + 1 == cleaned.size() || cleaned[i + 1] == 'e' ||
                     cleaned[i + 1] == 'E')) {
      with_frac.push_back('0');
    }
  }
  if (sign == '-') {
    out_json.push_back('-');
  }
  out_json += with_frac;
  return ValidateRfc8259JsonNumber(out_json);
}

bool ParseTableSegment(LanceTokenStream &ts, bool is_first_segment,
                       string &out_raw_token, string &out_error) {
  out_raw_token.clear();
  out_error.clear();
  if (ts.AtEnd()) {
    return false;
  }
  const auto &tok = ts.Peek();
  if (ContainsNul(tok.text)) {
    out_error = "Lance identifiers cannot contain NUL bytes";
    return false;
  }
  if (IsIdentifierLikeToken(tok) && IsDoubleQuoted(tok)) {
    string decoded;
    if (!DecodeDoubledDelimited(tok.text, '"', decoded) || decoded.empty()) {
      out_error = "expected dataset path or table identifier";
      return false;
    }
    out_raw_token = tok.text;
    ts.Advance();
    return true;
  }
  if (IsIdentifierLikeToken(tok) && IsBacktickQuoted(tok)) {
    return false;
  }
  if (!IsUnquotedWord(tok)) {
    return false;
  }
  if (tok.text.front() == '$') {
    return false;
  }
  if (is_first_segment) {
    // Reject reserved keywords on segment 0 (matching DuckDB's
    // UnqualifiedBaseTableName) so e.g. `OPTIMIZE WITH (...)` fails cleanly.
    if (KeywordHelper::KeywordCategoryType(tok.text) ==
        KeywordCategory::KEYWORD_RESERVED) {
      return false;
    }
  } else {
    // Match DuckDB's ReservedTableName: post-dot segments allow reserved
    // keywords (e.g. ns.default.t, ns.main.order), except unquoted `WITH (`
    // which begins a trailing WITH clause after a malformed trailing dot.
    if (StringUtil::CIEquals(tok.text, "with") && ts.PeekOperator("(", 1)) {
      return false;
    }
  }
  out_raw_token = tok.text;
  ts.Advance();
  return true;
}

bool ParseSingleWithScalar(LanceTokenStream &ts, LanceWithValue &out_val,
                           string &out_error) {
  out_val = LanceWithValue{};
  if (ts.AtEnd()) {
    out_error = "WITH (...) entry value cannot be empty";
    return false;
  }
  const auto &tok = ts.Peek();
  if (ContainsNul(tok.text)) {
    out_error = "WITH (...) values cannot contain NUL bytes";
    return false;
  }
  if (IsStringLiteralToken(tok)) {
    string decoded;
    if (!ts.ParseStringLiteral(decoded, out_error)) {
      out_error = "WITH string values must be single-quoted string literals";
      return false;
    }
    out_val.kind = LanceWithValueKind::STRING_LITERAL;
    out_val.text = std::move(decoded);
    out_val.raw_text = tok.text;
    return true;
  }
  const bool has_sign = ts.PeekOperator("+") || ts.PeekOperator("-");
  if (has_sign || tok.type == TokenType::NUMBER_LITERAL) {
    const char sign = has_sign ? ts.Advance().text[0] : '\0';
    if (ts.AtEnd() || ts.Peek().type != TokenType::NUMBER_LITERAL ||
        !NormalizeJsonNumber(sign, ts.Peek().text, out_val.text)) {
      out_error = "invalid numeric literal in WITH clause";
      return false;
    }
    out_val.kind = LanceWithValueKind::NUMBER;
    const auto &number = ts.Advance().text;
    out_val.raw_text = has_sign ? string(1, sign) + number : number;
    return true;
  }
  if (IsUnquotedWord(tok) && tok.text.front() != '$') {
    auto lowered = StringUtil::Lower(tok.text);
    if (lowered == "true" || lowered == "false") {
      out_val.kind = LanceWithValueKind::BOOLEAN;
      out_val.text = std::move(lowered);
    } else if (lowered == "null") {
      out_val.kind = LanceWithValueKind::NULL_LITERAL;
      out_val.text = "null";
    } else {
      out_val.kind = LanceWithValueKind::BARE_WORD;
      out_val.text = tok.text;
    }
    out_val.raw_text = ts.Advance().text;
    return true;
  }
  out_error = "invalid value in WITH clause";
  return false;
}

bool ParseWithValue(LanceTokenStream &ts, LanceWithValue &out_val,
                    string &out_error) {
  if (ts.PeekOperator("[")) {
    ts.Advance();
    out_val = LanceWithValue{};
    out_val.kind = LanceWithValueKind::LIST;
    if (ts.MatchOperator("]")) {
      return true;
    }
    while (true) {
      if (ts.AtEnd()) {
        out_error = "failed to parse list in WITH clause: missing closing ']'";
        return false;
      }
      if (ts.PeekOperator("]")) {
        out_error =
            "failed to parse list in WITH clause: unexpected trailing comma";
        return false;
      }
      if (ts.PeekOperator(",")) {
        out_error = "failed to parse list in WITH clause: unexpected comma";
        return false;
      }
      if (ts.PeekOperator("[")) {
        out_error = "failed to parse list in WITH clause: nested lists are not "
                    "supported";
        return false;
      }
      LanceWithValue item;
      if (!ParseSingleWithScalar(ts, item, out_error)) {
        out_error = "failed to parse list in WITH clause: " + out_error;
        return false;
      }
      out_val.list_items.push_back(std::move(item));
      if (ts.MatchOperator(",")) {
        continue;
      }
      if (ts.MatchOperator("]")) {
        return true;
      }
      out_error = "failed to parse list in WITH clause: expected ',' or ']'";
      return false;
    }
  }
  return ParseSingleWithScalar(ts, out_val, out_error);
}

} // namespace

// --- LanceTokenStream Implementation ---

LanceTokenStream::LanceTokenStream(const vector<SimpleToken> &tokens_p)
    : tokens(tokens_p) {}

bool LanceTokenStream::AtEnd() const {
  return pos >= tokens.size() || IsTerminatorOrEnd(tokens[pos]);
}

void LanceTokenStream::Reset(idx_t new_pos) {
  D_ASSERT(new_pos <= tokens.size());
  pos = new_pos;
}

bool LanceTokenStream::HasNext(idx_t offset) const {
  if (pos >= tokens.size() || offset >= tokens.size() - pos) {
    return false;
  }
  idx_t idx = pos + offset;
  // Never cross a statement terminator or end sentinel in lookahead.
  for (idx_t check_idx = pos; check_idx <= idx; check_idx++) {
    if (IsTerminatorOrEnd(tokens[check_idx])) {
      return false;
    }
  }
  return true;
}

const SimpleToken &LanceTokenStream::Peek(idx_t offset) const {
  D_ASSERT(pos + offset < tokens.size());
  return tokens[pos + offset];
}

const SimpleToken &LanceTokenStream::Advance() {
  D_ASSERT(!AtEnd());
  return tokens[pos++];
}

bool LanceTokenStream::PeekKeyword(const char *keyword, idx_t offset) const {
  if (!HasNext(offset)) {
    return false;
  }
  const auto &tok = Peek(offset);
  return IsUnquotedWord(tok) && StringUtil::CIEquals(tok.text, keyword);
}

bool LanceTokenStream::MatchKeyword(const char *keyword) {
  if (!PeekKeyword(keyword)) {
    return false;
  }
  pos++;
  return true;
}

bool LanceTokenStream::PeekOperator(const char *op, idx_t offset) const {
  if (!HasNext(offset)) {
    return false;
  }
  const auto &tok = Peek(offset);
  return tok.type == TokenType::OPERATOR && tok.text == op;
}

bool LanceTokenStream::MatchOperator(const char *op) {
  if (!PeekOperator(op)) {
    return false;
  }
  pos++;
  return true;
}

bool LanceTokenStream::ParseIdentifier(string &out_value, string &out_error,
                                       bool allow_backtick) {
  out_value.clear();
  out_error.clear();
  if (AtEnd()) {
    return false;
  }
  const auto &tok = Peek();
  if (ContainsNul(tok.text)) {
    out_error = "Lance identifiers cannot contain NUL bytes";
    return false;
  }
  if (IsIdentifierLikeToken(tok) && IsDoubleQuoted(tok)) {
    if (!DecodeDoubledDelimited(tok.text, '"', out_value) ||
        out_value.empty()) {
      return false;
    }
    pos++;
    return true;
  }
  if (IsIdentifierLikeToken(tok) && IsBacktickQuoted(tok)) {
    if (!allow_backtick) {
      return false;
    }
    if (!DecodeDoubledDelimited(tok.text, '`', out_value) ||
        out_value.empty()) {
      return false;
    }
    pos++;
    return true;
  }
  if (!IsUnquotedWord(tok) || tok.text.front() == '$') {
    return false;
  }
  out_value = tok.text;
  pos++;
  return true;
}

bool LanceTokenStream::PeekStringLiteral() const {
  return !AtEnd() && IsStringLiteralToken(Peek());
}

bool LanceTokenStream::ParseStringLiteral(string &out_value,
                                          string &out_error) {
  out_value.clear();
  out_error.clear();
  if (!PeekStringLiteral()) {
    return false;
  }
  const auto &tok = Peek();
  if (ContainsNul(tok.text)) {
    out_error = "string literals cannot contain NUL bytes";
    return false;
  }
  if (!DecodeDoubledDelimited(tok.text, '\'', out_value)) {
    return false;
  }
  pos++;
  return true;
}

bool LanceTokenStream::ParseSignedInt64(int64_t &out_value, string &out_error) {
  out_value = 0;
  out_error.clear();
  if (AtEnd()) {
    return false;
  }
  ScopedRollback guard(*this);
  string combined;
  if (PeekOperator("+") || PeekOperator("-")) {
    combined.push_back(Advance().text[0]);
  }
  if (AtEnd() || Peek().type != TokenType::NUMBER_LITERAL) {
    return false;
  }
  combined += Advance().text;
  if (!TryParseStrictInt64Text(combined, out_value)) {
    return false;
  }
  guard.Commit();
  return true;
}

bool LanceTokenStream::ParseTarget(LanceParsedTarget &out_target,
                                   string &out_error) {
  // A committed rule reports the first error immediately. A probe uses
  // the same scanner but can defer that error until it sees a Lance action.
  if (PeekOperator(".") ||
      !ScanTargetWithDeferredError(out_target, out_error)) {
    out_target = LanceParsedTarget{};
    out_error = "expected dataset path or table identifier";
    return false;
  }
  return out_error.empty();
}

bool LanceTokenStream::ScanTargetWithDeferredError(
    LanceParsedTarget &out_target, string &out_target_error,
    bool (*stop_after_dot)(const LanceTokenStream &)) {
  out_target = LanceParsedTarget{};
  out_target_error.clear();
  if (AtEnd()) {
    return false;
  }
  auto record_err = [&](string err) {
    if (out_target_error.empty()) {
      out_target_error = std::move(err);
    }
  };

  if (PeekStringLiteral()) {
    if (ParseStringLiteral(out_target.dataset_uri, out_target_error)) {
      out_target.is_path = true;
      out_target.target_sql = Value(out_target.dataset_uri).ToSQLString();
    } else {
      Advance();
      record_err("invalid dataset path string literal");
    }
    return true;
  }

  vector<string> raw_segments;
  string seg_raw;
  string seg_err;
  if (ParseTableSegment(*this, true, seg_raw, seg_err)) {
    raw_segments.push_back(std::move(seg_raw));
  } else if (PeekOperator(".")) {
    record_err("Zero-length identifier");
  } else if (!seg_err.empty()) {
    // Consume NUL-containing or malformed quoted identifier token so scanning
    // can still reach the action keyword.
    record_err(std::move(seg_err));
    Advance();
  } else if (IsIdentifierLikeToken(Peek()) && IsBacktickQuoted(Peek())) {
    record_err("expected dataset path or table identifier");
    Advance();
  } else {
    return false;
  }

  while (MatchOperator(".")) {
    if (AtEnd()) {
      record_err("expected dataset path or table identifier");
      break;
    }
    if (stop_after_dot && stop_after_dot(*this)) {
      record_err("expected dataset path or table identifier");
      break;
    }
    if (PeekOperator(".")) {
      record_err("Zero-length identifier");
      continue;
    }
    if (Peek().type == TokenType::NUMBER_LITERAL && !Peek().text.empty() &&
        Peek().text[0] == '.') {
      record_err("Zero-length identifier");
      Advance();
      continue;
    }
    if (ParseTableSegment(*this, false, seg_raw, seg_err)) {
      raw_segments.push_back(std::move(seg_raw));
    } else if (!seg_err.empty()) {
      record_err(std::move(seg_err));
      Advance();
    } else if (IsIdentifierLikeToken(Peek()) && IsBacktickQuoted(Peek())) {
      record_err("expected dataset path or table identifier");
      Advance();
    } else {
      record_err("expected dataset path or table identifier");
      break;
    }
  }

  if (raw_segments.size() > MAX_QUALIFIED_TARGET_SEGMENTS) {
    record_err("expected dataset path or table identifier");
  }
  if (out_target_error.empty()) {
    out_target.target_sql = StringUtil::Join(raw_segments, ".");
  }
  return true;
}

bool LanceTokenStream::ParseWithClause(vector<LanceWithOption> &out_options,
                                       string &out_error) {
  out_options.clear();
  out_error.clear();
  if (AtEnd()) {
    return true;
  }

  MatchKeyword("with");
  if (!MatchOperator("(")) {
    out_error = "WITH clause must be a parenthesized key=value list";
    return false;
  }

  if (!MatchOperator(")")) {
    case_insensitive_set_t seen_keys;
    while (true) {
      if (AtEnd()) {
        out_error = "WITH clause must be a parenthesized key=value list";
        return false;
      }
      if (PeekOperator(")") || PeekOperator(",")) {
        out_error = "WITH (...) entries must be key=value";
        return false;
      }
      string raw_key;
      if (!ParseIdentifier(raw_key, out_error, /*allow_backtick=*/false)) {
        if (out_error.empty()) {
          out_error = "WITH (...) entry key cannot be empty";
        }
        return false;
      }
      if (!MatchOperator("=")) {
        out_error = "WITH (...) entries must be key=value";
        return false;
      }
      if (!seen_keys.insert(raw_key).second) {
        out_error = "Duplicate option \"" + raw_key + "\" in WITH clause";
        return false;
      }
      LanceWithValue val;
      if (!ParseWithValue(*this, val, out_error)) {
        return false;
      }
      LanceWithOption option;
      option.key_lower = StringUtil::Lower(raw_key);
      option.value = std::move(val);
      out_options.push_back(std::move(option));

      if (MatchOperator(",")) {
        if (AtEnd() || PeekOperator(")")) {
          out_error = "WITH (...) entries must be key=value";
          return false;
        }
        continue;
      }
      if (MatchOperator(")")) {
        break;
      }
      out_error = "WITH clause must be a parenthesized key=value list";
      return false;
    }
  }

  if (!AtEnd()) {
    out_error = "unexpected trailing tokens after WITH (...)";
    return false;
  }
  return true;
}

ParserExtensionParseResult LanceTokenStream::MakeNoMatch() {
  ParserExtensionParseResult res;
  res.consumed_tokens = 0;
  return res;
}

ParserExtensionParseResult LanceTokenStream::MakeError(string error) {
  D_ASSERT(!error.empty());
  ParserExtensionParseResult res(std::move(error));
  res.consumed_tokens = -1;
  return res;
}

ParserExtensionParseResult
LanceTokenStream::MakeSuccess(unique_ptr<ParserExtensionParseData> data) const {
  if (!AtEnd()) {
    return MakeError("unexpected trailing tokens");
  }
  D_ASSERT(pos > 0 && pos <= tokens.size());
  if (pos == 0 || pos > tokens.size()) {
    return MakeError("internal parser error: invalid consumed token count");
  }
  ParserExtensionParseResult res(std::move(data));
  res.consumed_tokens = NumericCast<int64_t>(pos);
  return res;
}

// --- Dispatcher ---

ParserExtensionParseResult
DispatchLanceStatementRules(const vector<SimpleToken> &tokens,
                            const LanceStatementRule *rules, idx_t rule_count) {
  LanceTokenStream ts(tokens);
  if (ts.AtEnd()) {
    return LanceTokenStream::MakeNoMatch();
  }
  for (idx_t rule_idx = 0; rule_idx < rule_count; rule_idx++) {
    ts.Reset(0);
    if (!ts.PeekKeyword(rules[rule_idx].leading_keyword)) {
      continue;
    }
    auto result = rules[rule_idx].parse(ts);
    if (result.consumed_tokens != 0) {
      return result;
    }
  }
  return LanceTokenStream::MakeNoMatch();
}

// --- Shared Field-Path, Identifier & JSON Helpers ---

static bool LanceFieldPathSegmentNeedsQuoting(const string &segment) {
  if (segment.empty()) {
    return true;
  }
  for (char c : segment) {
    if (!IsAsciiAlnumOrUnderscore(c)) {
      return true;
    }
  }
  return false;
}

string FormatLanceFieldPath(const vector<string> &segments) {
  if (segments.empty()) {
    return "";
  }
  string out;
  for (idx_t i = 0; i < segments.size(); i++) {
    if (i > 0) {
      out.push_back('.');
    }
    const auto &segment = segments[i];
    if (!LanceFieldPathSegmentNeedsQuoting(segment)) {
      out += segment;
      continue;
    }
    out.push_back('`');
    for (char c : segment) {
      if (c == '`') {
        out += "``";
      } else {
        out.push_back(c);
      }
    }
    out.push_back('`');
  }
  return out;
}

string EscapeLanceJsonString(const string &value) {
  static constexpr char HEX_DIGITS[] = "0123456789abcdef";
  string out;
  out.reserve(value.size() + 8);
  for (idx_t i = 0; i < value.size(); i++) {
    unsigned char uc = static_cast<unsigned char>(value[i]);
    switch (uc) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (uc < 0x20) {
        out += "\\u00";
        out.push_back(HEX_DIGITS[(uc >> 4) & 0x0F]);
        out.push_back(HEX_DIGITS[uc & 0x0F]);
      } else {
        out.push_back(static_cast<char>(uc));
      }
      break;
    }
  }
  return out;
}

string QuoteSqlIdentifier(const string &identifier) {
  bool needs_quote = identifier.empty() ||
                     (!IsAsciiAlpha(identifier[0]) && identifier[0] != '_');
  if (!needs_quote) {
    for (char c : identifier) {
      if (!IsAsciiAlnumOrUnderscore(c)) {
        needs_quote = true;
        break;
      }
    }
  }
  if (!needs_quote && KeywordHelper::KeywordCategoryType(identifier) ==
                          KeywordCategory::KEYWORD_RESERVED) {
    needs_quote = true;
  }
  if (!needs_quote) {
    return identifier;
  }
  string out;
  out.reserve(identifier.size() + 2);
  out.push_back('"');
  for (char c : identifier) {
    if (c == '"') {
      out += "\"\"";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

// --- Shared WITH Option Encoder Helpers ---

bool AppendLanceJsonOption(string &json, bool &first, const string &key,
                           const LanceWithValue &val, bool null_as_json_null,
                           string &out_error) {
  if (val.kind == LanceWithValueKind::LIST) {
    out_error = "WITH option \"" + key + "\" does not accept a list value";
    return false;
  }
  if (!first) {
    json += ",";
  }
  first = false;
  json += "\"";
  json += EscapeLanceJsonString(key);
  json += "\":";

  switch (val.kind) {
  case LanceWithValueKind::STRING_LITERAL:
  case LanceWithValueKind::BARE_WORD:
    json += "\"";
    json += EscapeLanceJsonString(val.text);
    json += "\"";
    return true;
  case LanceWithValueKind::NUMBER:
  case LanceWithValueKind::BOOLEAN:
    json += val.text;
    return true;
  case LanceWithValueKind::NULL_LITERAL:
    if (null_as_json_null) {
      json += "null";
    } else {
      json += "\"";
      json += EscapeLanceJsonString(val.raw_text);
      json += "\"";
    }
    return true;
  case LanceWithValueKind::LIST:
    break;
  }
  out_error = "unsupported WITH option value";
  return false;
}

bool TryFormatUint64ListOption(const LanceWithValue &val,
                               const char *type_error, string &out_json,
                               string &out_error) {
  out_json.clear();
  if (val.kind != LanceWithValueKind::LIST) {
    out_error = type_error;
    return false;
  }
  string json = "[";
  for (idx_t i = 0; i < val.list_items.size(); i++) {
    const auto &item = val.list_items[i];
    uint64_t parsed = 0;
    if (item.kind != LanceWithValueKind::NUMBER ||
        !TryParseStrictUInt64Text(item.raw_text, parsed)) {
      out_error = type_error;
      return false;
    }
    if (i > 0) {
      json += ",";
    }
    json += to_string(parsed);
  }
  json += "]";
  out_json = std::move(json);
  return true;
}

bool TryParsePositiveInt64Option(const LanceWithValue &val,
                                 int64_t &out_value) {
  out_value = 0;
  if (val.kind != LanceWithValueKind::NUMBER) {
    return false;
  }
  int64_t parsed = 0;
  if (!TryParseStrictInt64Text(val.raw_text, parsed) || parsed <= 0) {
    return false;
  }
  out_value = parsed;
  return true;
}

} // namespace duckdb
