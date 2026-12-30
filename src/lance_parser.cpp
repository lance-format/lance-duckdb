#include "lance_parser.hpp"

#include "duckdb/common/json_document.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/operator/double_cast_operator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/keyword_helper.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>

namespace duckdb {

namespace {

// LanceDuckCatalog::SupportsNestedSchemas() is false. Quoted dots are part
// of one identifier, so only catalog, schema and table count here.
constexpr idx_t MAX_QUALIFIED_TARGET_SEGMENTS = 3;

bool IsAsciiAlnumOrUnderscore(char c) {
  return StringUtil::CharacterIsAlphaNumeric(c) || c == '_';
}

bool IsAllDigits(const string &text) {
  return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) {
    return StringUtil::CharacterIsDigit(c);
  });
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
         !IsSingleQuoted(tok) &&
         !StringUtil::CharacterIsDigit(tok.text.front()) &&
         tok.text.front() != '.';
}

bool ContainsNul(const string &text) { return text.find('\0') != string::npos; }

bool DecodeDoubledDelimited(const string &raw, char delimiter,
                            string &out_value) {
  idx_t pos = 0;
  string decoded;
  if (!StringUtil::TryParseQuotedString(raw, pos, decoded, delimiter) ||
      pos != raw.size()) {
    out_value.clear();
    return false;
  }
  out_value = std::move(decoded);
  return true;
}

bool TryParseStrictInt64Text(const string &text, int64_t &out_value) {
  out_value = 0;
  if (text.empty()) {
    return false;
  }
  const char *first = text.data();
  const char *last = first + text.size();
  if (*first == '+') {
    ++first;
    if (first == last || !StringUtil::CharacterIsDigit(*first)) {
      return false;
    }
  }
  int64_t parsed = 0;
  auto res = std::from_chars(first, last, parsed, 10);
  if (res.ec != std::errc{} || res.ptr != last) {
    return false;
  }
  out_value = parsed;
  return true;
}

bool ParseTableToken(LanceTokenStream &ts, vector<Identifier> &segments,
                     string &out_error) {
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
    segments.emplace_back(std::move(decoded));
  } else if (tok.type == TokenType::NUMBER_LITERAL) {
    // A numeric token can span a qualified name (12.34 or 12.34.56).
    // Never accept a partial component such as .123 in ns.main.123.
    const auto &text = tok.text;
    if (text.empty() || text.front() == '.' || text.back() == '.' ||
        text.find("..") != string::npos ||
        !std::all_of(text.begin(), text.end(), [](char c) {
          return IsAsciiAlnumOrUnderscore(c) || c == '.';
        })) {
      return false;
    }
    // Defer the same diagnostic as a.b.c.d, including when all four
    // components arrive in one token. An unrelated suffix can still defer.
    if (static_cast<idx_t>(std::count(text.begin(), text.end(), '.')) >=
        MAX_QUALIFIED_TARGET_SEGMENTS) {
      out_error = "expected dataset path or table identifier";
      return false;
    }
    for (const auto &part : StringUtil::Split(text, '.')) {
      segments.emplace_back(part);
    }
  } else if (IsUnquotedWord(tok) && tok.text.front() != '$' &&
             std::all_of(tok.text.begin(), tok.text.end(), [](char c) {
               const auto uc = static_cast<unsigned char>(c);
               return IsAsciiAlnumOrUnderscore(c) || uc >= 0x80 || c == '$';
             })) {
    segments.emplace_back(tok.text);
  } else {
    return false;
  }
  ts.Advance();
  return true;
}

bool TryParseStrictUint64Text(const string &text, uint64_t &out_value) {
  out_value = 0;
  if (!IsAllDigits(text) || (text.size() > 1 && text[0] == '0')) {
    return false;
  }
  uint64_t parsed = 0;
  auto res =
      std::from_chars(text.data(), text.data() + text.size(), parsed, 10);
  if (res.ec != std::errc{} || res.ptr != text.data() + text.size()) {
    return false;
  }
  out_value = parsed;
  return true;
}

bool IsMainNumberLiteral(const string &s) {
  if (s.empty()) {
    return false;
  }
  idx_t i = 0;
  if (s[i] == '-' || s[i] == '+') {
    i++;
  }
  bool saw_digit = false;
  bool saw_dot = false;
  for (; i < s.size(); i++) {
    auto c = s[i];
    if (StringUtil::CharacterIsDigit(c)) {
      saw_digit = true;
      continue;
    }
    if (c == '.' && !saw_dot) {
      saw_dot = true;
      continue;
    }
    return false;
  }
  return saw_digit;
}

// Preserve legacy token spacing for field names and option values
// whose interpretation depends on the original SQL reconstruction.
string JoinTokensMainSpacing(const vector<SimpleToken> &tokens, idx_t start,
                             idx_t end) {
  string out;
  string previous;
  for (idx_t i = start; i < end; i++) {
    const auto &tok = tokens[i];
    if (!out.empty() && tok.text != "." && previous != "." &&
        !(tok.type == TokenType::NUMBER_LITERAL &&
          (previous == "-" || previous == "+"))) {
      out.push_back(' ');
    }
    out += tok.text;
    previous = tok.text;
  }
  return out;
}

bool TryParseLanceFieldPathSegments(const string &column,
                                    vector<string> &out_segments) {
  out_segments.clear();
  string s = column;
  StringUtil::Trim(s);
  if (s.empty()) {
    return false;
  }
  idx_t i = 0;
  while (i < s.size()) {
    string segment;
    if (s[i] == '`' || s[i] == '"') {
      const char quote = s[i++];
      bool closed = false;
      while (i < s.size()) {
        char c = s[i];
        if (c == quote) {
          if (i + 1 < s.size() && s[i + 1] == quote) {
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
      const idx_t start = i;
      while (i < s.size() && s[i] != '.') {
        if (s[i] == '`' || s[i] == '"') {
          return false;
        }
        i++;
      }
      segment = s.substr(start, i - start);
    }
    if (segment.empty()) {
      return false;
    }
    out_segments.push_back(std::move(segment));
    if (i == s.size()) {
      return true;
    }
    if (s[i] != '.') {
      return false;
    }
    i++;
    if (i == s.size()) {
      return false;
    }
  }
  return !out_segments.empty();
}

bool HasUnsafeWithStringLiteral(const SimpleToken &tok) {
  if (tok.type != TokenType::STRING_LITERAL || IsSingleQuoted(tok) ||
      tok.text.empty()) {
    return false;
  }
  const auto &raw = tok.text;
  if (raw[0] == '$') {
    const auto second_dollar = raw.find('$', 1);
    if (second_dollar == string::npos) {
      return true;
    }
    const auto tag_len = second_dollar + 1;
    if (raw.size() < tag_len * 2) {
      return true;
    }
    const auto content_end = raw.size() - tag_len;
    if (raw.compare(content_end, tag_len, raw, 0, tag_len) != 0) {
      return true;
    }
    for (idx_t j = tag_len; j < content_end; j++) {
      char inner = raw[j];
      if (inner == ',' || inner == ')' || inner == '\'' || inner == '"' ||
          inner == '`') {
        return true;
      }
    }
    return false;
  }
  if ((raw[0] == 'E' || raw[0] == 'e') && raw.size() >= 3 && raw[1] == '\'' &&
      raw.back() == '\'') {
    for (idx_t j = 2; j + 1 < raw.size();) {
      if (raw[j] == '\\') {
        if (j + 2 >= raw.size()) {
          return true;
        }
        if (raw[j + 1] == '\'') {
          return true;
        }
        j += 2;
        continue;
      }
      j++;
    }
    return false;
  }
  return false;
}

// Advance main's legacy column-list quote state across one token.
// Preserves cross-token quote pairing (such as ($$'$$ , $$'$$)) while
// rejecting unquoted ',' or ')' inside a token (such as $$a,b$$, $$a)$$, or
// 'a,b' while an outer cross-token quote is open) when reject_unquoted_delims
// is true so inputs that main split or rejected never become single-column
// writes.
bool AdvanceLegacyColumnQuoteState(const SimpleToken &tok, char &quote,
                                   bool reject_unquoted_delims) {
  if (quote == 0 &&
      (tok.type != TokenType::STRING_LITERAL || IsSingleQuoted(tok))) {
    return true;
  }
  const auto &s = tok.text;
  for (idx_t i = 0; i < s.size(); i++) {
    const char c = s[i];
    if (quote != 0) {
      if (c == quote) {
        if (i + 1 < s.size() && s[i + 1] == quote) {
          i++;
        } else {
          quote = 0;
        }
      }
      continue;
    }
    if (c == '\'' || c == '"' || c == '`') {
      quote = c;
    } else if (reject_unquoted_delims && (c == ',' || c == ')')) {
      return false;
    }
  }
  return true;
}

bool ParseUint64List(LanceTokenStream &ts, const char *list_context,
                     const string &key, vector<uint64_t> &out_list,
                     string &error) {
  out_list.clear();
  const auto invalid_list_error = [&]() {
    return string("failed to parse: ") + list_context + " " + key +
           " must be a list of unsigned integers";
  };
  if (ts.PeekOperator("]")) {
    ts.Advance();
    return true;
  }
  while (true) {
    if (ts.AtEnd()) {
      error = "unterminated list in WITH clause";
      return false;
    }
    const auto &tok = ts.Peek();
    if (ContainsNul(tok.text)) {
      error = "invalid list in WITH clause";
      return false;
    }
    uint64_t element = 0;
    if (tok.type != TokenType::NUMBER_LITERAL ||
        !TryParseStrictUint64Text(tok.text, element)) {
      error = invalid_list_error();
      return false;
    }
    ts.Advance();
    out_list.push_back(element);
    if (ts.MatchOperator(",")) {
      continue;
    }
    if (ts.MatchOperator("]")) {
      return true;
    }
    error =
        ts.AtEnd() ? "unterminated list in WITH clause" : invalid_list_error();
    return false;
  }
}

bool ClassifyWithValueText(const string &val_sql, LanceWithValue &val,
                           string &error) {
  val = LanceWithValue{};
  if (!val_sql.empty() && val_sql.front() == '\'') {
    val.kind = LanceWithValueKind::STRING_LITERAL;
    if (!DecodeDoubledDelimited(val_sql, '\'', val.text)) {
      error = "WITH string values must be single-quoted string literals";
      return false;
    }
    return true;
  }
  if (StringUtil::CIEquals(val_sql, "true") ||
      StringUtil::CIEquals(val_sql, "false")) {
    val.kind = LanceWithValueKind::BOOLEAN;
    val.text = StringUtil::Lower(val_sql);
    return true;
  }
  if (StringUtil::CIEquals(val_sql, "null")) {
    val.kind = LanceWithValueKind::NULL_LITERAL;
    val.text = val_sql;
    return true;
  }
  if (IsMainNumberLiteral(val_sql)) {
    val.kind = LanceWithValueKind::NUMBER;
    val.text = val_sql;
    return true;
  }
  val.kind = LanceWithValueKind::BARE_WORD;
  val.text = val_sql;
  return true;
}

bool TryCreateJsonNumber(JSONWriter &writer, const string &key,
                         const string &text, JSONMutableValue &out_val,
                         string &out_error) {
  auto invalid = [&]() {
    out_error =
        "invalid numeric value '" + text + "' for WITH option '" + key + "'";
    return false;
  };
  if (text.empty() || text[0] == '+') {
    return invalid();
  }
  const bool negative = text[0] == '-';
  idx_t pos = negative ? 1 : 0;
  if (pos >= text.size() || !StringUtil::CharacterIsDigit(text[pos])) {
    return invalid();
  }
  const idx_t int_start = pos;
  while (pos < text.size() && StringUtil::CharacterIsDigit(text[pos])) {
    pos++;
  }
  if (pos - int_start > 1 && text[int_start] == '0') {
    return invalid();
  }
  if (pos == text.size()) {
    if (negative) {
      if (pos - int_start == 1 && text[int_start] == '0') {
        // Preserve JSON -0 as floating-point -0.0 so Rust integer fields
        // reject it rather than accepting integer 0.
        out_val = writer.CreateDouble(-0.0);
        return true;
      }
      int64_t parsed = 0;
      auto res =
          std::from_chars(text.data(), text.data() + text.size(), parsed, 10);
      if (res.ec == std::errc{} && res.ptr == text.data() + text.size()) {
        out_val = writer.CreateSignedInteger(parsed);
        return true;
      }
      double parsed_double = 0.0;
      if (TryDoubleCast<double>(text.data(), text.size(), parsed_double,
                                true) &&
          std::isfinite(parsed_double)) {
        out_val = writer.CreateDouble(parsed_double);
        return true;
      }
      return invalid();
    }
    uint64_t parsed = 0;
    auto res =
        std::from_chars(text.data(), text.data() + text.size(), parsed, 10);
    if (res.ec == std::errc{} && res.ptr == text.data() + text.size()) {
      out_val = writer.CreateUnsignedInteger(parsed);
      return true;
    }
    double parsed_double = 0.0;
    if (TryDoubleCast<double>(text.data(), text.size(), parsed_double, true) &&
        std::isfinite(parsed_double)) {
      out_val = writer.CreateDouble(parsed_double);
      return true;
    }
    return invalid();
  }
  if (text[pos] != '.') {
    return invalid();
  }
  pos++;
  if (pos >= text.size()) {
    return invalid();
  }
  while (pos < text.size() && StringUtil::CharacterIsDigit(text[pos])) {
    pos++;
  }
  if (pos != text.size()) {
    return invalid();
  }
  double parsed = 0.0;
  if (!TryDoubleCast<double>(text.data(), text.size(), parsed, true) ||
      !std::isfinite(parsed)) {
    return invalid();
  }
  out_val = writer.CreateDouble(parsed);
  return true;
}

bool TryCreateLanceJsonValue(JSONWriter &writer, const string &key,
                             const LanceWithValue &val, bool null_as_json_null,
                             JSONMutableValue &out_val, string &out_error) {
  switch (val.kind) {
  case LanceWithValueKind::NUMBER:
    return TryCreateJsonNumber(writer, key, val.text, out_val, out_error);
  case LanceWithValueKind::BOOLEAN:
    out_val = writer.CreateBoolean(val.text == "true");
    return true;
  case LanceWithValueKind::NULL_LITERAL:
    out_val =
        null_as_json_null ? writer.CreateNull() : writer.CreateString(val.text);
    return true;
  case LanceWithValueKind::UINT64_LIST: {
    auto arr = writer.CreateArray();
    for (uint64_t v : val.uint_list) {
      arr.Append(writer.CreateUnsignedInteger(v));
    }
    out_val = arr;
    return true;
  }
  case LanceWithValueKind::STRING_LITERAL:
  case LanceWithValueKind::BARE_WORD:
    if (HasInvalidLanceOptionControl(val.text)) {
      out_error = "invalid control character in WITH option";
      return false;
    }
    out_val = writer.CreateString(val.text);
    return true;
  }
  return false;
}

} // namespace

// --- LanceTokenStream Implementation ---

LanceTokenStream::LanceTokenStream(const vector<SimpleToken> &tokens_p)
    : tokens(&tokens_p) {}

bool LanceTokenStream::AtEnd() const {
  return pos >= tokens->size() || IsTerminatorOrEnd((*tokens)[pos]);
}

void LanceTokenStream::Reset(idx_t new_pos) {
  D_ASSERT(new_pos <= tokens->size());
  pos = new_pos;
}

bool LanceTokenStream::HasNext(idx_t offset) const {
  if (pos >= tokens->size() || offset >= tokens->size() - pos) {
    return false;
  }
  idx_t idx = pos + offset;
  // Never cross a statement terminator or end sentinel in lookahead.
  for (idx_t check_idx = pos; check_idx <= idx; check_idx++) {
    if (IsTerminatorOrEnd((*tokens)[check_idx])) {
      return false;
    }
  }
  return true;
}

const SimpleToken &LanceTokenStream::Peek(idx_t offset) const {
  D_ASSERT(pos + offset < tokens->size());
  return (*tokens)[pos + offset];
}

const SimpleToken &LanceTokenStream::Advance() {
  D_ASSERT(!AtEnd());
  return (*tokens)[pos++];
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

bool LanceTokenStream::MatchKeywords(
    std::initializer_list<const char *> keywords) {
  idx_t offset = 0;
  for (const char *keyword : keywords) {
    if (!PeekKeyword(keyword, offset++)) {
      return false;
    }
  }
  pos += offset;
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

bool LanceTokenStream::AtIndexOnClause() const {
  // "on" itself can name an index, e.g. DROP INDEX on ON t.
  return PeekKeyword("on") && !PeekKeyword("on", 1) && !PeekOperator(".", 1);
}

// Index names are bare, and dots are part of the name (not a catalog path).
// In particular do not convert a numeric name to an integer or quote it on
// output.
bool LanceTokenStream::ParseIndexName(string &name, string &error) {
  name.clear();
  error.clear();
  // Only a standalone dot joins adjacent tokens. DuckDB can also return
  // a numeric token such as ".123" or "123." which has no such effect.
  bool after_dot = false;
  while (!AtEnd()) {
    const auto &text = Peek().text;
    if (ContainsNul(text)) {
      error = "Lance identifiers cannot contain NUL bytes";
      return false;
    }
    if (text.empty() || (name.empty() && text == ".") ||
        (!name.empty() && !after_dot && text != ".")) {
      break;
    }
    if (!std::all_of(text.begin(), text.end(), [](char c) {
          return IsAsciiAlnumOrUnderscore(c) || c == '.';
        })) {
      break;
    }
    after_dot = text == ".";
    name += Advance().text;
  }
  return !name.empty();
}

bool LanceTokenStream::SkipColumnListParens() {
  if (!MatchOperator("(")) {
    return false;
  }
  char quote = 0;
  while (!AtEnd() && !(quote == 0 && PeekOperator(")"))) {
    AdvanceLegacyColumnQuoteState(Advance(), quote, false);
  }
  return quote == 0 && MatchOperator(")");
}

bool LanceTokenStream::ParseFieldPathList(vector<LanceIndexColumn> &out_columns,
                                          string &out_error) {
  out_columns.clear();
  out_error.clear();
  const char *missing = "CREATE INDEX requires a non-empty column list";
  if (!MatchOperator("(")) {
    out_error = missing;
    return false;
  }
  char quote = 0;
  while (!AtEnd() && !(quote == 0 && PeekOperator(")"))) {
    while (quote == 0 && MatchOperator(",")) {
    }
    if (AtEnd() || (quote == 0 && PeekOperator(")"))) {
      break;
    }
    const idx_t item_start = pos;
    while (!AtEnd() &&
           !(quote == 0 && (PeekOperator(",") || PeekOperator(")")))) {
      const auto &tok = Peek();
      if (ContainsNul(tok.text)) {
        out_error = "Lance identifiers cannot contain NUL bytes";
        return false;
      }
      if (!AdvanceLegacyColumnQuoteState(tok, quote, true)) {
        out_error = "invalid column path in CREATE INDEX";
        return false;
      }
      Advance();
    }
    const idx_t item_end = pos;
    auto raw = JoinTokensMainSpacing(*tokens, item_start, item_end);
    LanceIndexColumn col;
    if (TryParseLanceFieldPathSegments(raw, col.segments)) {
      col.parsed = true;
    } else {
      col.parsed = false;
      col.raw = std::move(raw);
    }
    out_columns.push_back(std::move(col));
    if (quote == 0) {
      MatchOperator(",");
    }
  }
  if (quote != 0 || out_columns.empty() || !MatchOperator(")")) {
    out_error = missing;
    return false;
  }
  return true;
}

// Replaying a . 123 as a.123 turns the dot into part of a number.
// Keep each original spelling, including compound operators and literals.
string LanceTokenStream::RenderStatementSQL() const {
  string sql;
  for (idx_t i = 0; i < pos; i++) {
    if (i > 0) {
      sql += " ";
    }
    sql += (*tokens)[i].text;
  }
  return sql;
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
    out_error = "expected a single-quoted string literal";
    return false;
  }
  pos++;
  return true;
}

bool LanceTokenStream::ParseSignedInt64(int64_t &out_value) {
  out_value = 0;
  if (AtEnd()) {
    return false;
  }
  auto probe = *this;
  string combined;
  if (probe.PeekOperator("+") || probe.PeekOperator("-")) {
    combined.push_back(probe.Advance().text[0]);
  }
  if (probe.AtEnd() || probe.Peek().type != TokenType::NUMBER_LITERAL) {
    return false;
  }
  combined += probe.Advance().text;
  if (!TryParseStrictInt64Text(combined, out_value)) {
    return false;
  }
  *this = probe;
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
    LanceParsedTarget &out_target, string &out_target_error, TargetMode mode,
    bool (*stop_after_dot)(const LanceTokenStream &)) {
  const bool terminal = mode == TargetMode::TERMINAL;
  out_target = LanceParsedTarget{};
  out_target_error.clear();
  if (AtEnd() || (terminal && PeekOperator("."))) {
    return false;
  }
  auto record_err = [&](string err) {
    if (out_target_error.empty()) {
      out_target_error = std::move(err);
    }
  };

  if (PeekStringLiteral()) {
    if (terminal && !IsSingleQuoted(Peek())) {
      return false;
    }
    if (ParseStringLiteral(out_target.dataset_uri, out_target_error)) {
      out_target.is_path = true;
    } else {
      D_ASSERT(!out_target_error.empty());
      Advance();
    }
    return true;
  }

  vector<Identifier> segments;
  string seg_err;
  if (!ParseTableToken(*this, segments, seg_err)) {
    if (PeekOperator(".")) {
      record_err("Zero-length identifier");
    } else if (!seg_err.empty()) {
      // Consume NUL-containing or malformed quoted identifier token so scanning
      // can still reach the action keyword.
      record_err(std::move(seg_err));
      Advance();
    } else if (!terminal && IsIdentifierLikeToken(Peek()) &&
               IsBacktickQuoted(Peek())) {
      record_err("expected dataset path or table identifier");
      Advance();
    } else {
      return false;
    }
  }
  while (MatchOperator(".")) {
    if (AtEnd()) {
      if (terminal) {
        return false;
      }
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
    if (ParseTableToken(*this, segments, seg_err)) {
      continue;
    } else if (!seg_err.empty()) {
      record_err(std::move(seg_err));
      Advance();
    } else if (!terminal && IsIdentifierLikeToken(Peek()) &&
               IsBacktickQuoted(Peek())) {
      record_err("expected dataset path or table identifier");
      Advance();
    } else if (terminal) {
      return false;
    } else {
      record_err("expected dataset path or table identifier");
      break;
    }
  }

  if (segments.empty() || segments.size() > MAX_QUALIFIED_TARGET_SEGMENTS) {
    record_err("expected dataset path or table identifier");
  }
  if (out_target_error.empty()) {
    D_ASSERT(std::all_of(segments.begin(), segments.end(),
                         [](const Identifier &id) { return !id.empty(); }));
    out_target.table_name = QualifiedName::FromPath(std::move(segments));
  }
  return true;
}

bool LanceTokenStream::ParseWithClause(vector<LanceWithOption> &out_options,
                                       string &out_error,
                                       const char *list_context) {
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

  while (!AtEnd() && !PeekOperator(")")) {
    while (MatchOperator(",")) {
    }
    if (AtEnd() || PeekOperator(")")) {
      break;
    }
    const idx_t entry_start = pos;
    idx_t bracket_depth = 0;
    idx_t brace_depth = 0;
    idx_t paren_depth = 0;
    while (!AtEnd()) {
      const auto &tok = Peek();
      if (ContainsNul(tok.text)) {
        out_error = "invalid value in WITH clause";
        return false;
      }
      if (HasUnsafeWithStringLiteral(tok)) {
        out_error = "WITH clause must be a parenthesized key=value list";
        return false;
      }
      if (tok.type == TokenType::OPERATOR) {
        if (tok.text == ")") {
          break;
        }
        if (tok.text == "(") {
          paren_depth++;
          Advance();
          continue;
        }
        if (tok.text == "[") {
          bracket_depth++;
          Advance();
          continue;
        }
        if (tok.text == "]" && bracket_depth > 0) {
          bracket_depth--;
          Advance();
          continue;
        }
        if (tok.text == "{") {
          brace_depth++;
          Advance();
          continue;
        }
        if (tok.text == "}" && brace_depth > 0) {
          brace_depth--;
          Advance();
          continue;
        }
        if (tok.text == ",") {
          if (bracket_depth == 0 && brace_depth == 0 && paren_depth == 0) {
            break;
          }
          if (list_context != nullptr && brace_depth == 0 && paren_depth == 0 &&
              bracket_depth == 1) {
            Advance();
            continue;
          }
          out_error = "WITH clause must be a parenthesized key=value list";
          return false;
        }
      }
      Advance();
    }
    const idx_t entry_end = pos;
    if (list_context != nullptr && bracket_depth > 0) {
      out_error = "unterminated list in WITH clause";
      return false;
    }

    auto entry_sql = JoinTokensMainSpacing(*tokens, entry_start, entry_end);
    const auto eq_pos = entry_sql.find('=');
    if (eq_pos == string::npos) {
      out_error = "WITH (...) entries must be key=value";
      return false;
    }
    string key = entry_sql.substr(0, eq_pos);
    StringUtil::Trim(key);
    string val_sql = entry_sql.substr(eq_pos + 1);
    StringUtil::Trim(val_sql);
    if (key.empty()) {
      out_error = "WITH (...) entry key cannot be empty";
      return false;
    }

    LanceWithOption option;
    option.key = key;

    // For OPTIMIZE / VACUUM list values `[...]`, parse the token slice directly
    // so unsigned integer validation preserves existing list diagnostics.
    bool parsed_list = false;
    if (list_context != nullptr && !val_sql.empty() && val_sql.front() == '[') {
      idx_t eq_tok = entry_start;
      while (eq_tok < entry_end && (*tokens)[eq_tok].text != "=") {
        eq_tok++;
      }
      if (eq_tok + 1 < entry_end &&
          (*tokens)[eq_tok + 1].type == TokenType::OPERATOR &&
          (*tokens)[eq_tok + 1].text == "[") {
        auto list_ts = *this;
        list_ts.Reset(eq_tok + 2);
        option.value.kind = LanceWithValueKind::UINT64_LIST;
        if (!ParseUint64List(list_ts, list_context, StringUtil::Lower(key),
                             option.value.uint_list, out_error)) {
          return false;
        }
        if (list_ts.Position() != entry_end) {
          out_error = string("failed to parse: ") + list_context + " " +
                      StringUtil::Lower(key) +
                      " must be a list of unsigned integers";
          return false;
        }
        parsed_list = true;
      }
    }
    if (!parsed_list &&
        !ClassifyWithValueText(val_sql, option.value, out_error)) {
      return false;
    }
    out_options.push_back(std::move(option));
    MatchOperator(",");
  }
  if (!MatchOperator(")")) {
    out_error = "WITH clause must be a parenthesized key=value list";
    return false;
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
LanceTokenStream::MakeSuccess(unique_ptr<LanceParseData> data) const {
  if (!AtEnd()) {
    return MakeError("unexpected trailing tokens");
  }
  D_ASSERT(pos > 0 && pos <= tokens->size());
  if (pos == 0 || pos > tokens->size()) {
    return MakeError("internal parser error: invalid consumed token count");
  }
  data->statement_sql = RenderStatementSQL();
  ParserExtensionParseResult res(std::move(data));
  res.consumed_tokens = NumericCast<int64_t>(pos);
  return res;
}

// --- Dispatcher ---

ParserExtensionParseResult
DispatchLanceStatementRules(const vector<SimpleToken> &tokens,
                            std::initializer_list<LanceStatementRule> rules) {
  LanceTokenStream ts(tokens);
  if (ts.AtEnd()) {
    return LanceTokenStream::MakeNoMatch();
  }
  for (const auto &rule : rules) {
    ts.Reset(0);
    if (!ts.PeekKeyword(rule.leading_keyword)) {
      continue;
    }
    auto result = rule.parse(ts);
    if (result.consumed_tokens != 0) {
      return result;
    }
  }
  return LanceTokenStream::MakeNoMatch();
}

// --- Shared Field-Path, Identifier & JSON Helpers ---

string FormatLanceFieldPath(const vector<string> &segments) {
  return StringUtil::Join(segments, ".", [](const string &segment) {
    if (!segment.empty() &&
        std::all_of(segment.begin(), segment.end(), IsAsciiAlnumOrUnderscore)) {
      return segment;
    }
    return KeywordHelper::WriteQuotedAndEscaped(segment, '`');
  });
}

bool HasInvalidLanceOptionControl(const string &text) {
  return std::any_of(text.begin(), text.end(), [](unsigned char c) {
    return c < 0x20 && c != '\n' && c != '\r' && c != '\t';
  });
}

static string EscapeLegacyLanceJsonString(const string &text) {
  string out;
  out.reserve(text.size() + 8);
  for (auto c : text) {
    switch (c) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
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
      out.push_back(c);
      break;
    }
  }
  return out;
}

// --- Shared WITH Option JSONWriter Helpers ---

bool AppendLanceJsonOption(JSONWriter &writer, JSONMutableValue &obj,
                           const string &key, const LanceWithValue &val,
                           bool null_as_json_null, string &out_error) {
  if (HasInvalidLanceOptionControl(key)) {
    out_error = "invalid control character in WITH option";
    return false;
  }
  JSONMutableValue json_val;
  if (!TryCreateLanceJsonValue(writer, key, val, null_as_json_null, json_val,
                               out_error)) {
    return false;
  }
  obj.Add(key, json_val);
  return true;
}

string WriteLanceJsonObject(const JSONWriter &writer) {
  return writer.ToString(JSONWriteFlags::ALLOW_INVALID_UNICODE);
}

string EncodeLanceIndexParamsJson(
    const vector<pair<string, LanceWithValue>> &options) {
  if (options.empty()) {
    return {};
  }
  {
    JSONWriter writer;
    auto obj = writer.CreateObject();
    string err;
    bool all_valid = true;
    for (const auto &entry : options) {
      if (!AppendLanceJsonOption(writer, obj, entry.first, entry.second, false,
                                 err)) {
        all_valid = false;
        break;
      }
    }
    if (all_valid) {
      writer.SetRoot(obj);
      return WriteLanceJsonObject(writer);
    }
  }
  // Preserve raw legacy numeric spellings (such as +1, 001, .5, 1.) and
  // unescaped ASCII control bytes (< 0x20 other than \n/\r/\t) in CREATE INDEX
  // params_json so scalar IF NOT EXISTS early-out and downstream Rust JSON
  // validation match main without converting invalid inputs into valid JSON.
  string out = "{";
  for (idx_t i = 0; i < options.size(); i++) {
    if (i > 0) {
      out.push_back(',');
    }
    if (HasInvalidLanceOptionControl(options[i].first)) {
      out.push_back('"');
      out += EscapeLegacyLanceJsonString(options[i].first);
      out.push_back('"');
    } else {
      JSONWriter key_writer;
      key_writer.SetRoot(key_writer.CreateString(options[i].first));
      out += WriteLanceJsonObject(key_writer);
    }
    out.push_back(':');

    JSONWriter val_writer;
    JSONMutableValue json_val;
    string err;
    if (TryCreateLanceJsonValue(val_writer, options[i].first, options[i].second,
                                false, json_val, err)) {
      val_writer.SetRoot(json_val);
      out += WriteLanceJsonObject(val_writer);
    } else if (options[i].second.kind == LanceWithValueKind::NUMBER) {
      out += options[i].second.text;
    } else {
      D_ASSERT((options[i].second.kind == LanceWithValueKind::STRING_LITERAL ||
                options[i].second.kind == LanceWithValueKind::BARE_WORD) &&
               HasInvalidLanceOptionControl(options[i].second.text));
      out.push_back('"');
      out += EscapeLegacyLanceJsonString(options[i].second.text);
      out.push_back('"');
    }
  }
  out.push_back('}');
  return out;
}

bool TryParsePositiveInt64Option(const LanceWithValue &val,
                                 int64_t &out_value) {
  out_value = 0;
  if (val.kind != LanceWithValueKind::NUMBER) {
    return false;
  }
  int64_t parsed = 0;
  if (!TryParseStrictInt64Text(val.text, parsed) || parsed <= 0) {
    return false;
  }
  out_value = parsed;
  return true;
}

} // namespace duckdb
