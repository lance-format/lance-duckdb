#pragma once

#include "duckdb/common/exception/parser_exception.hpp"
#include "duckdb/parser/parser_extension.hpp"

#include <cctype>

namespace duckdb {

// Keep quoted table components intact for QualifiedName::TryParse. Dots,
// spaces and doubled quotes inside them are part of the identifier.
inline bool TryParseLanceIdentifier(const string &sql, string &out_ident,
                                    idx_t &out_consumed,
                                    bool table_name = false) {
  out_ident.clear();
  out_consumed = 0;
  idx_t i = 0;
  bool quoted = false;
  for (; i < sql.size(); i++) {
    auto c = static_cast<unsigned char>(sql[i]);
    // Namespace identifiers cross the FFI as null-terminated strings.
    if (c == '\0') {
      throw ParserException("Lance identifiers cannot contain NUL bytes");
    }
    // DuckDB allows '$' inside a bare identifier, but a leading '$' can
    // start a dollar-quoted string or a parameter.
    if (!quoted && c == '$' && (i == 0 || sql[i - 1] == '.')) {
      return false;
    }
    if (table_name && c == '"') {
      quoted = !quoted;
    } else if (!quoted && !std::isalnum(c) && c != '_' && c != '.' &&
               !(table_name && (c >= 128 || c == '$'))) {
      break;
    }
  }
  if (i == 0 || quoted || (table_name && sql[i - 1] == '.')) {
    return false;
  }
  out_ident = sql.substr(0, i);
  out_consumed = i;
  return true;
}

// The PEG parser supplies the unparsed tail, which can contain later SQL
// statements. Pass exactly one statement to the Lance grammar and claim only
// its tokens. Token text retains quotes and escapes; dots remain adjacent so
// the existing qualified-name and field-path grammar sees a single path.
inline ParserExtensionParseResult
ParseLanceStatement(ParserExtensionInfo *info,
                    const vector<SimpleToken> &tokens,
                    ParserExtensionParseResult (*parse)(ParserExtensionInfo *,
                                                        const string &)) {
  string statement;
  idx_t consumed = 0;
  string previous;
  for (const auto &token : tokens) {
    if (token.text == ";") {
      break;
    }
    if (!statement.empty() && token.text != "." && previous != "." &&
        !(token.type == TokenType::NUMBER_LITERAL &&
          (previous == "-" || previous == "+"))) {
      statement += " ";
    }
    statement += token.text;
    previous = token.text;
    consumed++;
  }
  auto result = parse(info, statement);
  if (result.type == ParserExtensionResultType::PARSE_SUCCESSFUL) {
    result.consumed_tokens = NumericCast<int64_t>(consumed);
  } else if (result.type ==
             ParserExtensionResultType::DISPLAY_EXTENSION_ERROR) {
    result.consumed_tokens = -1;
  }
  return result;
}

// Field-path, identifier, and JSON encoding helpers shared across Lance DDL.
string FormatLanceFieldPath(const vector<string> &segments);
string EscapeLanceJsonString(const string &value);
string QuoteSqlIdentifier(const string &identifier);

} // namespace duckdb
