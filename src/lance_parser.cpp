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

bool IsAsciiAlpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool IsAsciiDigit(char c) { return c >= '0' && c <= '9'; }

bool IsAsciiAlnumOrUnderscore(char c) {
  return IsAsciiAlpha(c) || IsAsciiDigit(c) || c == '_';
}

} // namespace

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

} // namespace duckdb
