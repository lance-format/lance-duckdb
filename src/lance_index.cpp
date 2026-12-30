#include "duckdb/execution/physical_plan_generator.hpp"
#include "lance_parser.hpp"
#include "duckdb.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/arrow/arrow.hpp"
#include "duckdb/common/enums/on_create_conflict.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/index/index_type.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/function/table/arrow.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/operator/logical_create_index.hpp"

#include "lance_common.hpp"
#include "lance_arrow_compat.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_insert.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"
#include "lance_write_fence.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <mutex>

namespace duckdb {

// --- Utilities ---

static bool IsSpace(char c) {
  return std::isspace(static_cast<unsigned char>(c)) != 0;
}

static string TrimCopy(string s) {
  StringUtil::Trim(s);
  return s;
}

static string TrimTrailingSemicolons(string s) {
  StringUtil::Trim(s);
  while (!s.empty() && s.back() == ';') {
    s.pop_back();
    StringUtil::Trim(s);
  }
  return s;
}

static bool HasKeywordPrefix(const string &lower, const char *keyword) {
  auto kw_len = strlen(keyword);
  if (lower.size() < kw_len) {
    return false;
  }
  if (lower.compare(0, kw_len, keyword) != 0) {
    return false;
  }
  if (lower.size() == kw_len) {
    return true;
  }
  return IsSpace(lower[kw_len]);
}

static bool ConsumeKeyword(string &sql, const string &keyword) {
  auto trimmed = TrimCopy(sql);
  auto lower = StringUtil::Lower(trimmed);
  if (!HasKeywordPrefix(lower, keyword.c_str())) {
    return false;
  }
  sql = TrimCopy(trimmed.substr(keyword.size()));
  return true;
}

static bool LanceFieldPathSegmentNeedsQuoting(const string &segment) {
  if (segment.empty()) {
    return true;
  }
  for (auto c : segment) {
    if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '_') {
      return true;
    }
  }
  return false;
}

static string FormatLanceFieldPath(const vector<string> &segments) {
  if (segments.empty()) {
    throw InternalException("field path has no segments");
  }

  string out;
  for (idx_t i = 0; i < segments.size(); i++) {
    if (i > 0) {
      out.push_back('.');
    }

    auto &segment = segments[i];
    if (!LanceFieldPathSegmentNeedsQuoting(segment)) {
      out += segment;
      continue;
    }

    out.push_back('`');
    for (auto c : segment) {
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

static vector<string>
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

static bool TryParseLanceFieldPathSegments(const string &path,
                                           vector<string> &out_segments) {
  out_segments.clear();
  auto s = TrimCopy(path);
  if (s.empty()) {
    return false;
  }

  idx_t i = 0;
  while (i < s.size()) {
    string segment;
    // Support both Lance backtick-quoted segments and SQL double-quoted
    // identifiers (each doubled to escape).
    if (s[i] == '`' || s[i] == '"') {
      const auto quote = s[i];
      i++;
      bool closed = false;
      while (i < s.size()) {
        auto c = s[i];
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
      auto start = i;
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

static string NormalizeLanceFieldPath(const string &column) {
  vector<string> segments;
  if (!TryParseLanceFieldPathSegments(column, segments)) {
    return column;
  }
  return FormatLanceFieldPath(segments);
}

static string NormalizeTableIndexColumnPath(const string &column,
                                            const QualifiedName &table_name) {
  vector<string> segments;
  if (!TryParseLanceFieldPathSegments(column, segments)) {
    return column;
  }

  vector<string> table_qualifier = {table_name.Catalog().GetIdentifierName(),
                                    table_name.Schema().GetIdentifierName(),
                                    table_name.Name().GetIdentifierName()};
  return FormatLanceFieldPath(
      StripMatchingColumnQualifier(segments, table_qualifier));
}

// DuckDB deduplicates case-insensitive column names, so the catalog name of a
// column can differ from its Lance field. Resolve the leading segment by its
// catalog position and keep nested segments, which are native field names.
static vector<string>
ResolveTableIndexFieldSegments(const LanceTableEntry &table,
                               vector<string> segments) {
  if (segments.empty()) {
    return segments;
  }
  const auto &columns = table.GetColumns();
  for (auto &column : columns.Logical()) {
    if (StringUtil::CIEquals(column.Name().GetIdentifierName(), segments[0])) {
      segments[0] = table.PhysicalColumnName(column.StorageOid());
      break;
    }
  }
  return segments;
}

static string ResolveTableIndexColumnPath(const LanceTableEntry &table,
                                          const string &column) {
  vector<string> segments;
  if (!TryParseLanceFieldPathSegments(column, segments)) {
    return column;
  }
  return FormatLanceFieldPath(
      ResolveTableIndexFieldSegments(table, std::move(segments)));
}

static bool StartsWithQuotedString(const string &sql) {
  return !sql.empty() && sql[0] == '\'';
}

static bool TryParseSqlStringLiteral(const string &sql, string &out_value,
                                     idx_t &out_consumed) {
  out_value.clear();
  out_consumed = 0;
  if (sql.empty() || sql[0] != '\'') {
    return false;
  }
  idx_t i = 1;
  while (i < sql.size()) {
    auto c = sql[i];
    if (c == '\'') {
      if (i + 1 < sql.size() && sql[i + 1] == '\'') {
        out_value.push_back('\'');
        i += 2;
        continue;
      }
      out_consumed = i + 1;
      return true;
    }
    out_value.push_back(c);
    i++;
  }
  return false;
}

static bool IsDuckDBDollarTagChar(unsigned char uc, bool first) {
  if (uc >= 0x80) {
    return true;
  }
  if (uc == '_' || (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z')) {
    return true;
  }
  return !first && (uc >= '0' && uc <= '9');
}

static bool IsDuckDBIdentBodyChar(unsigned char uc) {
  return uc == '$' || IsDuckDBDollarTagChar(uc, false);
}

static bool TryMatchDollarQuoteTag(const string &s, idx_t pos,
                                   string &out_tag) {
  out_tag.clear();
  if (pos >= s.size() || s[pos] != '$') {
    return false;
  }
  idx_t i = pos + 1;
  if (i < s.size() && s[i] == '$') {
    out_tag = "$$";
    return true;
  }
  if (i >= s.size() ||
      !IsDuckDBDollarTagChar(static_cast<unsigned char>(s[i]), true)) {
    return false;
  }
  i++;
  while (i < s.size() &&
         IsDuckDBDollarTagChar(static_cast<unsigned char>(s[i]), false)) {
    i++;
  }
  if (i >= s.size() || s[i] != '$') {
    return false;
  }
  out_tag = s.substr(pos, i - pos + 1);
  return true;
}

static bool TryParseParenList(const string &sql, vector<string> &out_items,
                              idx_t &out_consumed,
                              bool reject_nested_option_splits = false) {
  out_items.clear();
  out_consumed = 0;
  auto s = TrimCopy(sql);
  if (s.empty() || s[0] != '(') {
    return false;
  }
  idx_t i = 1;
  idx_t start = i;
  bool in_str = false;
  bool in_backtick = false;
  bool in_double_quote = false;
  idx_t bracket_depth = 0;
  idx_t brace_depth = 0;
  idx_t paren_depth = 0;
  for (; i < s.size(); i++) {
    auto c = s[i];
    if (in_str) {
      if (c == '\'') {
        if (i + 1 < s.size() && s[i + 1] == '\'') {
          i++;
          continue;
        }
        in_str = false;
      }
      continue;
    }
    if (in_backtick) {
      if (c == '`') {
        if (i + 1 < s.size() && s[i + 1] == '`') {
          i++;
          continue;
        }
        in_backtick = false;
      }
      continue;
    }
    if (in_double_quote) {
      if (c == '"') {
        if (i + 1 < s.size() && s[i + 1] == '"') {
          i++;
          continue;
        }
        in_double_quote = false;
      }
      continue;
    }
    if (reject_nested_option_splits && c == '$' &&
        (i == start ||
         !IsDuckDBIdentBodyChar(static_cast<unsigned char>(s[i - 1])))) {
      string tag;
      if (TryMatchDollarQuoteTag(s, i, tag)) {
        auto content_start = i + tag.size();
        auto close_pos = s.find(tag, content_start);
        if (close_pos == string::npos) {
          return false;
        }
        for (idx_t j = content_start; j < close_pos; j++) {
          char inner = s[j];
          if (inner == ',' || inner == ')' || inner == '\'' || inner == '"' ||
              inner == '`') {
            return false;
          }
        }
        i = close_pos + tag.size() - 1;
        continue;
      }
    }
    if (reject_nested_option_splits && (c == 'E' || c == 'e') &&
        i + 1 < s.size() && s[i + 1] == '\'' &&
        (i == start ||
         !IsDuckDBIdentBodyChar(static_cast<unsigned char>(s[i - 1])))) {
      idx_t j = i + 2;
      bool closed = false;
      bool saw_escaped_quote = false;
      while (j < s.size()) {
        if (s[j] == '\\') {
          if (j + 1 >= s.size()) {
            return false;
          }
          if (s[j + 1] == '\'') {
            saw_escaped_quote = true;
          }
          j += 2;
          continue;
        }
        if (s[j] == '\'') {
          if (j + 1 < s.size() && s[j + 1] == '\'') {
            j += 2;
            continue;
          }
          closed = true;
          break;
        }
        j++;
      }
      if (!closed || saw_escaped_quote) {
        return false;
      }
      i = j;
      continue;
    }
    if (c == '\'') {
      in_str = true;
      continue;
    }
    if (c == '`') {
      in_backtick = true;
      continue;
    }
    if (c == '"') {
      in_double_quote = true;
      continue;
    }
    if (reject_nested_option_splits) {
      if (c == '(') {
        paren_depth++;
        continue;
      }
      if (c == '[') {
        bracket_depth++;
        continue;
      }
      if (c == ']' && bracket_depth > 0) {
        bracket_depth--;
        continue;
      }
      if (c == '{') {
        brace_depth++;
        continue;
      }
      if (c == '}' && brace_depth > 0) {
        brace_depth--;
        continue;
      }
    }
    if (c == ',') {
      if (reject_nested_option_splits &&
          (bracket_depth > 0 || brace_depth > 0 || paren_depth > 0)) {
        return false;
      }
      auto part = TrimCopy(s.substr(start, i - start));
      if (!part.empty()) {
        out_items.push_back(part);
      }
      start = i + 1;
      continue;
    }
    if (c == ')') {
      auto part = TrimCopy(s.substr(start, i - start));
      if (!part.empty()) {
        out_items.push_back(part);
      }
      out_consumed = i + 1;
      return true;
    }
  }
  return false;
}

static string NormalizeIndexType(string t) {
  StringUtil::Trim(t);
  t = StringUtil::Upper(t);
  t = StringUtil::Replace(t, "-", "_");
  t = StringUtil::Replace(t, " ", "_");
  return t;
}

static bool IsNumberLiteral(const string &s) {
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
    if (c >= '0' && c <= '9') {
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

static string EscapeJsonString(const string &s) {
  string out;
  out.reserve(s.size() + 8);
  for (auto c : s) {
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

static bool TryParseWithBool(const string &raw_val, const char *key, bool &out,
                             string &out_error) {
  string val = raw_val;
  // Honor a single-quoted literal (e.g. replace='true') like a bare token,
  // matching the spellings the DuckDB-native ValueToBoolOrThrow accepts.
  if (StartsWithQuotedString(val)) {
    string lit;
    idx_t lit_consumed = 0;
    if (!TryParseSqlStringLiteral(val, lit, lit_consumed) ||
        !TrimCopy(val.substr(lit_consumed)).empty()) {
      out_error = string("WITH ") + key + " must be a boolean";
      return false;
    }
    val = lit;
  }
  auto lowered = StringUtil::Lower(val);
  if (lowered == "true" || lowered == "1") {
    out = true;
    return true;
  }
  if (lowered == "false" || lowered == "0") {
    out = false;
    return true;
  }
  out_error = string("WITH ") + key + " must be a boolean";
  return false;
}

static bool TryBuildParamsJsonFromWithClause(const string &with_clause_sql,
                                             bool &out_replace, bool &out_train,
                                             bool &out_retrain,
                                             string &out_params_json,
                                             string &out_error) {
  out_error.clear();
  out_params_json.clear();
  out_replace = false;
  out_train = true;
  out_retrain = false;

  auto rest = TrimCopy(with_clause_sql);
  if (rest.empty()) {
    out_params_json.clear();
    return true;
  }

  // Accept either "(...)" or "WITH (...)"
  auto lower = StringUtil::Lower(rest);
  if (HasKeywordPrefix(lower, "with")) {
    rest = TrimCopy(rest.substr(strlen("with")));
  }

  vector<string> kvs;
  idx_t consumed = 0;
  if (!TryParseParenList(rest, kvs, consumed, true)) {
    out_error = "WITH clause must be a parenthesized key=value list";
    return false;
  }
  auto trailing = TrimCopy(rest.substr(consumed));
  if (!trailing.empty()) {
    out_error = "unexpected trailing tokens after WITH (...)";
    return false;
  }

  bool has_raw_params_json = false;
  string raw_params_json;
  vector<pair<string, string>> passthrough;
  case_insensitive_set_t seen_keys;
  for (auto &kv : kvs) {
    auto eq_pos = kv.find('=');
    if (eq_pos == string::npos) {
      out_error = "WITH (...) entries must be key=value";
      return false;
    }
    auto key = TrimCopy(kv.substr(0, eq_pos));
    auto val = TrimCopy(kv.substr(eq_pos + 1));
    if (key.empty()) {
      out_error = "WITH (...) entry key cannot be empty";
      return false;
    }
    // Option names are case-insensitive, as in DuckDB's own WITH clauses, so a
    // repeated name would silently drop one of its values.
    if (!seen_keys.insert(key).second) {
      out_error = "Duplicate option \"" + key + "\" in WITH clause";
      return false;
    }
    auto key_lower = StringUtil::Lower(key);
    if (key_lower == "replace") {
      if (!TryParseWithBool(val, "replace", out_replace, out_error)) {
        return false;
      }
      continue;
    }
    if (key_lower == "train") {
      if (!TryParseWithBool(val, "train", out_train, out_error)) {
        return false;
      }
      continue;
    }
    if (key_lower == "retrain") {
      if (!TryParseWithBool(val, "retrain", out_retrain, out_error)) {
        return false;
      }
      continue;
    }
    if (key_lower == "params") {
      if (StartsWithQuotedString(val)) {
        string lit;
        idx_t lit_consumed = 0;
        if (!TryParseSqlStringLiteral(val, lit, lit_consumed) ||
            TrimCopy(val.substr(lit_consumed)) != "") {
          out_error = "WITH params must be a single-quoted string literal";
          return false;
        }
        raw_params_json = std::move(lit);
        has_raw_params_json = true;
      } else {
        out_error = "WITH params must be a single-quoted string literal";
        return false;
      }
      continue;
    }
    // Lance option names are lower-case.
    passthrough.emplace_back(std::move(key_lower), std::move(val));
  }

  if (has_raw_params_json) {
    // A raw `params` JSON is the complete parameter set. Silently dropping any
    // sibling index options (e.g. metric_type) would build a different index
    // than the user asked for, so reject the combination instead.
    if (!passthrough.empty()) {
      out_error = "WITH params cannot be combined with other index options";
      return false;
    }
    out_params_json = raw_params_json;
    return true;
  }

  // Build a minimal JSON object from the remaining options.
  string json = "{";
  bool first = true;
  for (auto &kv : passthrough) {
    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += EscapeJsonString(kv.first);
    json += "\":";

    auto v = kv.second;
    if (StartsWithQuotedString(v)) {
      string lit;
      idx_t lit_consumed = 0;
      if (!TryParseSqlStringLiteral(v, lit, lit_consumed) ||
          TrimCopy(v.substr(lit_consumed)) != "") {
        out_error = "WITH string values must be single-quoted string literals";
        return false;
      }
      json += "\"";
      json += EscapeJsonString(lit);
      json += "\"";
    } else {
      auto v_lower = StringUtil::Lower(v);
      if (v_lower == "true" || v_lower == "false") {
        json += v_lower;
      } else if (IsNumberLiteral(v)) {
        json += v;
      } else {
        json += "\"";
        json += EscapeJsonString(v);
        json += "\"";
      }
    }
  }
  json += "}";
  if (json == "{}") {
    out_params_json.clear();
  } else {
    out_params_json = json;
  }
  return true;
}

static bool ValueToBoolOrThrow(const Value &value, const string &key) {
  if (value.IsNull()) {
    throw BinderException("WITH " + key + " cannot be NULL");
  }
  switch (value.type().id()) {
  case LogicalTypeId::BOOLEAN:
    return value.GetValue<bool>();
  case LogicalTypeId::TINYINT:
    return value.GetValue<int8_t>() != 0;
  case LogicalTypeId::SMALLINT:
    return value.GetValue<int16_t>() != 0;
  case LogicalTypeId::INTEGER:
    return value.GetValue<int32_t>() != 0;
  case LogicalTypeId::BIGINT:
    return value.GetValue<int64_t>() != 0;
  case LogicalTypeId::UTINYINT:
    return value.GetValue<uint8_t>() != 0;
  case LogicalTypeId::USMALLINT:
    return value.GetValue<uint16_t>() != 0;
  case LogicalTypeId::UINTEGER:
    return value.GetValue<uint32_t>() != 0;
  case LogicalTypeId::UBIGINT:
    return value.GetValue<uint64_t>() != 0;
  case LogicalTypeId::VARCHAR: {
    auto v = StringUtil::Lower(value.GetValue<string>());
    if (v == "true" || v == "1") {
      return true;
    }
    if (v == "false" || v == "0") {
      return false;
    }
    throw BinderException("WITH " + key + " must be a boolean");
  }
  default:
    throw BinderException("WITH " + key + " must be a boolean");
  }
}

static string ValueToStringOrThrow(const Value &value, const string &key) {
  if (value.IsNull()) {
    throw BinderException("WITH " + key + " cannot be NULL");
  }
  if (value.type().id() != LogicalTypeId::VARCHAR) {
    throw BinderException("WITH " + key + " must be a string");
  }
  return value.GetValue<string>();
}

static void AppendJsonValue(string &json, const Value &value) {
  if (value.IsNull()) {
    json += "null";
    return;
  }
  switch (value.type().id()) {
  case LogicalTypeId::BOOLEAN:
    json += value.GetValue<bool>() ? "true" : "false";
    return;
  case LogicalTypeId::TINYINT:
  case LogicalTypeId::SMALLINT:
  case LogicalTypeId::INTEGER:
  case LogicalTypeId::BIGINT:
  case LogicalTypeId::UTINYINT:
  case LogicalTypeId::USMALLINT:
  case LogicalTypeId::UINTEGER:
  case LogicalTypeId::UBIGINT:
  case LogicalTypeId::FLOAT:
  case LogicalTypeId::DOUBLE:
  case LogicalTypeId::DECIMAL:
    json += value.ToString();
    return;
  case LogicalTypeId::VARCHAR: {
    json += "\"";
    json += EscapeJsonString(value.GetValue<string>());
    json += "\"";
    return;
  }
  default:
    json += "\"";
    json += EscapeJsonString(value.ToString());
    json += "\"";
    return;
  }
}

static void BuildLanceParamsJsonFromDuckdbWithOptions(
    const case_insensitive_map_t<Value> &options, bool &out_replace,
    bool &out_train, string &out_params_json) {
  out_replace = false;
  out_train = true;
  out_params_json.clear();

  bool has_raw_params_json = false;
  string raw_params_json;
  vector<pair<string, Value>> passthrough;
  passthrough.reserve(options.size());

  for (auto &kv : options) {
    auto key_lower = StringUtil::Lower(kv.first);
    if (key_lower == "replace") {
      out_replace = ValueToBoolOrThrow(kv.second, "replace");
      continue;
    }
    if (key_lower == "train") {
      out_train = ValueToBoolOrThrow(kv.second, "train");
      continue;
    }
    if (key_lower == "retrain") {
      throw BinderException("CREATE INDEX does not accept retrain");
    }
    if (key_lower == "params") {
      raw_params_json = ValueToStringOrThrow(kv.second, "params");
      has_raw_params_json = true;
      continue;
    }
    passthrough.emplace_back(key_lower, kv.second);
  }

  if (has_raw_params_json) {
    // Mirror the SQL-string path: a raw `params` JSON is authoritative, so a
    // sibling option would be silently dropped. Reject rather than mislead.
    if (!passthrough.empty()) {
      throw BinderException(
          "WITH params cannot be combined with other index options");
    }
    out_params_json = raw_params_json;
    return;
  }

  if (passthrough.empty()) {
    out_params_json.clear();
    return;
  }

  string json = "{";
  bool first = true;
  for (auto &kv : passthrough) {
    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += EscapeJsonString(kv.first);
    json += "\":";
    AppendJsonValue(json, kv.second);
  }
  json += "}";
  if (json == "{}") {
    out_params_json.clear();
  } else {
    out_params_json = json;
  }
}

// --- Lance index metadata listing (SHOW INDEXES / PRAGMA / system table) ---

struct LanceIndexListBindData final : public TableFunctionData {
  LanceDatasetReference target;
  bool with_coverage = false;
  ArrowSchemaWrapper schema_root;
  ArrowTableSchema arrow_table;
};

struct LanceIndexListGlobalState final : public GlobalTableFunctionState {
  std::atomic<idx_t> lines_read{0};
  std::atomic<idx_t> record_batches{0};
  std::atomic<idx_t> record_batch_rows{0};

  idx_t MaxThreads() const override { return 1; }
};

struct LanceIndexListLocalState final : public ArrowScanLocalState {
  explicit LanceIndexListLocalState(unique_ptr<ArrowArrayWrapper> current_chunk,
                                    ClientContext &context)
      : ArrowScanLocalState(std::move(current_chunk), context) {}

  void *stream = nullptr;
  LanceIndexListGlobalState *global_state = nullptr;

  ~LanceIndexListLocalState() override {
    if (stream) {
      lance_close_stream(stream);
    }
  }
};

static unique_ptr<FunctionData>
BindIndexListSchema(ClientContext &context, LanceDatasetReference target,
                    bool with_coverage, vector<LogicalType> &return_types,
                    vector<Identifier> &names) {
  auto result = make_uniq<LanceIndexListBindData>();
  result->target = std::move(target);
  result->with_coverage = with_coverage;
  auto *schema_handle = lance_get_index_list_schema(with_coverage);
  if (!schema_handle) {
    throw IOException("Failed to get Lance index list schema" +
                      LanceFormatErrorSuffix());
  }
  memset(&result->schema_root.arrow_schema, 0,
         sizeof(result->schema_root.arrow_schema));
  LanceExportSchema(
      schema_handle, result->schema_root.arrow_schema,
      "Failed to export Lance index list schema to Arrow C Data Interface");
  ArrowTableFunction::PopulateArrowTableSchema(
      context, result->arrow_table, result->schema_root.arrow_schema);
  for (const auto &name : result->arrow_table.GetNames()) {
    names.emplace_back(name);
  }
  return_types = result->arrow_table.GetTypes();
  return std::move(result);
}

static unique_ptr<FunctionData>
LanceIndexListBind(ClientContext &context, TableFunctionBindInput &input,
                   vector<LogicalType> &return_types,
                   vector<Identifier> &names) {
  if (input.inputs.size() != 2) {
    throw BinderException("__lance_indexes requires (uri, with_coverage)");
  }
  if (input.inputs[0].IsNull()) {
    throw BinderException("__lance_indexes dataset uri cannot be NULL");
  }

  auto path = input.inputs[0].GetValue<string>();
  if (path.empty()) {
    throw BinderException("__lance_indexes dataset uri cannot be empty");
  }
  return BindIndexListSchema(context, {std::move(path), false},
                             input.inputs[1].GetValue<bool>(), return_types,
                             names);
}

static LanceTableEntry &LookupIndexTable(ClientContext &context,
                                         const QualifiedName &name) {
  // DuckDB's TABLE_ENTRY lookup also returns views.
  auto &entry = LookupLanceDDLTarget(context, name);
  auto *table = dynamic_cast<LanceTableEntry *>(&entry);
  if (!table) {
    throw BinderException("Index target must be an attached Lance table");
  }
  return *table;
}

static LanceTableEntry &LookupIndexTable(ClientContext &context,
                                         const string &catalog,
                                         const string &schema,
                                         const string &table) {
  return LookupIndexTable(context,
                          QualifiedName(Identifier(catalog), Identifier(schema),
                                        Identifier(table)));
}

static unique_ptr<FunctionData>
LanceIndexListTableBind(ClientContext &context, TableFunctionBindInput &input,
                        vector<LogicalType> &return_types,
                        vector<Identifier> &names) {
  if (input.inputs.size() != 4) {
    throw BinderException("__lance_indexes_table requires (catalog, schema, "
                          "table, with_coverage)");
  }
  if (input.inputs[0].IsNull() || input.inputs[1].IsNull() ||
      input.inputs[2].IsNull()) {
    throw BinderException("__lance_indexes_table inputs cannot be NULL");
  }

  auto catalog = input.inputs[0].GetValue<string>();
  auto schema = input.inputs[1].GetValue<string>();
  auto table = input.inputs[2].GetValue<string>();
  if (catalog.empty() || schema.empty() || table.empty()) {
    throw BinderException(
        "__lance_indexes_table catalog/schema/table cannot be empty");
  }

  auto &lance_entry = LookupIndexTable(context, catalog, schema, table);

  return BindIndexListSchema(
      context, LanceResolvedDataset{string(), &lance_entry}.Reference(),
      input.inputs[3].GetValue<bool>(), return_types, names);
}

static unique_ptr<GlobalTableFunctionState>
LanceIndexListInitGlobal(ClientContext &, TableFunctionInitInput &input) {
  auto &bind_data = input.bind_data->Cast<LanceIndexListBindData>();
  auto state =
      make_uniq_base<GlobalTableFunctionState, LanceIndexListGlobalState>();
  (void)bind_data;
  return state;
}

static unique_ptr<LocalTableFunctionState>
LanceIndexListInitLocal(ExecutionContext &context,
                        TableFunctionInitInput &input,
                        GlobalTableFunctionState *global_state) {
  auto &global = global_state->Cast<LanceIndexListGlobalState>();
  auto chunk = make_uniq<ArrowArrayWrapper>();
  auto result =
      make_uniq<LanceIndexListLocalState>(std::move(chunk), context.client);
  result->column_ids = input.column_ids;
  result->global_state = &global;
  auto &bind = input.bind_data->Cast<LanceIndexListBindData>();
  shared_ptr<LanceDatasetCacheEntry> pinned;
  void *pending = nullptr;
  auto target = ResolveLanceIndexTarget(context.client, bind.target);
  if (target.table && !context.client.transaction.IsAutoCommit()) {
    pending = LanceGetPendingIndex(context.client, target.table->catalog,
                                   bind.target.identifier, pinned);
  }
  if (!pinned) {
    string display_uri;
    auto handle = target.Open(context.client, display_uri);
    if (!handle) {
      throw IOException("Failed to open Lance dataset: " + display_uri +
                        LanceFormatErrorSuffix());
    }
    pinned = make_shared_ptr<LanceDatasetCacheEntry>(LanceDatasetHandle(handle),
                                                     display_uri);
  }
  result->stream = lance_create_index_list_stream(pinned->Handle(), pending,
                                                  bind.with_coverage);
  if (!result->stream) {
    throw IOException("Failed to open Lance index list stream" +
                      LanceFormatErrorSuffix());
  }
  return std::move(result);
}

static bool LanceIndexListLoadNextBatch(LanceIndexListLocalState &local_state,
                                        LanceIndexListGlobalState &global) {
  if (!local_state.stream) {
    return false;
  }

  void *batch = nullptr;
  auto rc = lance_stream_next(local_state.stream, &batch);
  if (rc == 1) {
    lance_close_stream(local_state.stream);
    local_state.stream = nullptr;
    return false;
  }
  if (rc != 0) {
    throw IOException("Failed to read next Lance RecordBatch" +
                      LanceFormatErrorSuffix());
  }

  LanceArrowBatch exported(batch);
  auto &new_chunk = exported.array;

  global.record_batches.fetch_add(1);
  auto rows = NumericCast<idx_t>(new_chunk->arrow_array.length);
  global.record_batch_rows.fetch_add(rows);

  local_state.chunk = std::move(new_chunk);
  local_state.chunk_offset = 0;
  local_state.Reset();
  return true;
}

static void LanceIndexListFunc(ClientContext &context, TableFunctionInput &data,
                               DataChunk &output) {
  if (!data.local_state) {
    return;
  }

  auto &bind_data = data.bind_data->Cast<LanceIndexListBindData>();
  auto &global_state = data.global_state->Cast<LanceIndexListGlobalState>();
  auto &local_state = data.local_state->Cast<LanceIndexListLocalState>();

  while (true) {
    if (local_state.chunk_offset >=
        NumericCast<idx_t>(local_state.chunk->arrow_array.length)) {
      if (!LanceIndexListLoadNextBatch(local_state, global_state)) {
        return;
      }
    }

    auto remaining = NumericCast<idx_t>(local_state.chunk->arrow_array.length) -
                     local_state.chunk_offset;
    auto output_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, remaining);
    global_state.lines_read.fetch_add(output_size);

    output.SetChildCardinality(output_size);
    // The Lance index list stream always returns all columns (no projection
    // pushdown), so we must map DuckDB projection column ids to Arrow children.
    ArrowTableFunction::ArrowToDuckDB(
        local_state, bind_data.arrow_table.GetColumns(), output,
        /*arrow_scan_is_projected=*/false);
    local_state.chunk_offset += output_size;

    if (output.size() == 0) {
      continue;
    }
    output.Verify();
    return;
  }
}

static TableFunction LanceInternalIndexesTableFunction() {
  TableFunction f("__lance_indexes",
                  {LogicalType::VARCHAR, LogicalType::BOOLEAN},
                  LanceIndexListFunc, LanceIndexListBind,
                  LanceIndexListInitGlobal, LanceIndexListInitLocal);
  f.projection_pushdown = true;
  return f;
}

static TableFunction LanceInternalIndexesTableTableFunction() {
  TableFunction f("__lance_indexes_table",
                  {LogicalType::VARCHAR, LogicalType::VARCHAR,
                   LogicalType::VARCHAR, LogicalType::BOOLEAN},
                  LanceIndexListFunc, LanceIndexListTableBind,
                  LanceIndexListInitGlobal, LanceIndexListInitLocal);
  f.projection_pushdown = true;
  return f;
}

// --- Internal DDL table functions ---

struct LanceIndexDdlBindData final : public FunctionData {
  explicit LanceIndexDdlBindData(string dataset_uri_p, string index_name_p,
                                 vector<string> columns_p, string index_type_p,
                                 string params_json_p, bool replace_p,
                                 bool train_p, bool if_clause_p)
      : dataset_uri(std::move(dataset_uri_p)),
        index_name(std::move(index_name_p)), columns(std::move(columns_p)),
        index_type(std::move(index_type_p)),
        params_json(std::move(params_json_p)), replace(replace_p),
        train(train_p), if_clause(if_clause_p) {}

  LanceIndexDdlBindData(string catalog_p, string schema_p, string table_p,
                        string index_name_p, vector<string> columns_p,
                        string index_type_p, string params_json_p,
                        bool replace_p, bool train_p, bool if_clause_p)
      : target_is_table(true), catalog(std::move(catalog_p)),
        schema(std::move(schema_p)), table(std::move(table_p)),
        index_name(std::move(index_name_p)), columns(std::move(columns_p)),
        index_type(std::move(index_type_p)),
        params_json(std::move(params_json_p)), replace(replace_p),
        train(train_p), if_clause(if_clause_p) {}

  bool target_is_table = false;
  string dataset_uri;
  string catalog;
  string schema;
  string table;
  string index_name;
  vector<string> columns;
  string index_type;
  string params_json;
  bool replace = false;
  bool train = true;
  // IF NOT EXISTS on CREATE INDEX, IF EXISTS on DROP INDEX.
  bool if_clause = false;

  unique_ptr<FunctionData> Copy() const override {
    if (target_is_table) {
      return make_uniq<LanceIndexDdlBindData>(
          catalog, schema, table, index_name, columns, index_type, params_json,
          replace, train, if_clause);
    }
    return make_uniq<LanceIndexDdlBindData>(dataset_uri, index_name, columns,
                                            index_type, params_json, replace,
                                            train, if_clause);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LanceIndexDdlBindData>();
    if (target_is_table != other.target_is_table) {
      return false;
    }
    if (target_is_table) {
      return catalog == other.catalog && schema == other.schema &&
             table == other.table && index_name == other.index_name &&
             columns == other.columns && index_type == other.index_type &&
             params_json == other.params_json && replace == other.replace &&
             train == other.train && if_clause == other.if_clause;
    }
    return dataset_uri == other.dataset_uri && index_name == other.index_name &&
           columns == other.columns && index_type == other.index_type &&
           params_json == other.params_json && replace == other.replace &&
           train == other.train && if_clause == other.if_clause;
  }
};

struct LanceIndexDdlGlobalState final : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<FunctionData>
LanceCreateIndexBind(ClientContext &, TableFunctionBindInput &input,
                     vector<LogicalType> &return_types,
                     vector<Identifier> &names) {
  if (input.inputs.size() != 8) {
    throw BinderException("__lance_create_index requires 8 inputs");
  }
  for (idx_t i = 0; i < input.inputs.size(); i++) {
    if (input.inputs[i].IsNull()) {
      throw BinderException("__lance_create_index inputs cannot be NULL");
    }
  }

  auto dataset_uri = input.inputs[0].GetValue<string>();
  auto index_name = input.inputs[1].GetValue<string>();
  auto column = input.inputs[2].GetValue<string>();
  auto index_type = input.inputs[3].GetValue<string>();
  auto params_json = input.inputs[4].GetValue<string>();
  auto replace =
      input.inputs[5].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  auto train =
      input.inputs[6].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  auto if_clause =
      input.inputs[7].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();

  if (dataset_uri.empty()) {
    throw BinderException("__lance_create_index dataset uri cannot be empty");
  }
  if (column.empty()) {
    throw BinderException("__lance_create_index column cannot be empty");
  }
  if (index_type.empty()) {
    throw BinderException("__lance_create_index index type cannot be empty");
  }

  return_types = {LogicalType::BIGINT};
  names = {"Count"};
  vector<string> columns;
  columns.push_back(std::move(column));
  return make_uniq<LanceIndexDdlBindData>(
      std::move(dataset_uri), std::move(index_name), std::move(columns),
      NormalizeIndexType(std::move(index_type)), std::move(params_json),
      replace, train, if_clause);
}

static unique_ptr<FunctionData>
LanceCreateIndexTableBind(ClientContext &context, TableFunctionBindInput &input,
                          vector<LogicalType> &return_types,
                          vector<Identifier> &names) {
  if (input.inputs.size() != 10) {
    throw BinderException("__lance_create_index_table requires 10 inputs");
  }
  for (idx_t i = 0; i < input.inputs.size(); i++) {
    if (input.inputs[i].IsNull()) {
      throw BinderException("__lance_create_index_table inputs cannot be NULL");
    }
  }

  auto catalog = input.inputs[0].GetValue<string>();
  auto schema = input.inputs[1].GetValue<string>();
  auto table = input.inputs[2].GetValue<string>();
  auto index_name = input.inputs[3].GetValue<string>();
  auto column = input.inputs[4].GetValue<string>();
  auto index_type = input.inputs[5].GetValue<string>();
  auto params_json = input.inputs[6].GetValue<string>();
  auto replace =
      input.inputs[7].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  auto train =
      input.inputs[8].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  auto if_clause =
      input.inputs[9].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();

  if (catalog.empty() || schema.empty() || table.empty()) {
    throw BinderException(
        "__lance_create_index_table catalog/schema/table cannot be empty");
  }
  if (column.empty()) {
    throw BinderException("__lance_create_index_table column cannot be empty");
  }
  if (index_type.empty()) {
    throw BinderException(
        "__lance_create_index_table index type cannot be empty");
  }

  LookupIndexTable(context, catalog, schema, table);

  return_types = {LogicalType::BIGINT};
  names = {"Count"};
  vector<string> columns;
  columns.push_back(std::move(column));
  return make_uniq<LanceIndexDdlBindData>(
      std::move(catalog), std::move(schema), std::move(table),
      std::move(index_name), std::move(columns),
      NormalizeIndexType(std::move(index_type)), std::move(params_json),
      replace, train, if_clause);
}

static unique_ptr<FunctionData>
LanceDropIndexBind(ClientContext &, TableFunctionBindInput &input,
                   vector<LogicalType> &return_types,
                   vector<Identifier> &names) {
  if (input.inputs.size() != 3) {
    throw BinderException("__lance_drop_index requires 3 inputs");
  }
  for (idx_t i = 0; i < input.inputs.size(); i++) {
    if (input.inputs[i].IsNull()) {
      throw BinderException("__lance_drop_index inputs cannot be NULL");
    }
  }
  auto dataset_uri = input.inputs[0].GetValue<string>();
  auto index_name = input.inputs[1].GetValue<string>();
  auto if_clause =
      input.inputs[2].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  if (dataset_uri.empty()) {
    throw BinderException("__lance_drop_index dataset uri cannot be empty");
  }
  if (index_name.empty()) {
    throw BinderException("__lance_drop_index index name cannot be empty");
  }

  return_types = {LogicalType::BIGINT};
  names = {"Count"};
  return make_uniq<LanceIndexDdlBindData>(
      std::move(dataset_uri), std::move(index_name), vector<string>{}, "", "{}",
      false, true, if_clause);
}

static unique_ptr<FunctionData>
LanceDropIndexTableBind(ClientContext &context, TableFunctionBindInput &input,
                        vector<LogicalType> &return_types,
                        vector<Identifier> &names) {
  if (input.inputs.size() != 5) {
    throw BinderException("__lance_drop_index_table requires 5 inputs");
  }
  for (idx_t i = 0; i < input.inputs.size(); i++) {
    if (input.inputs[i].IsNull()) {
      throw BinderException("__lance_drop_index_table inputs cannot be NULL");
    }
  }

  auto catalog = input.inputs[0].GetValue<string>();
  auto schema = input.inputs[1].GetValue<string>();
  auto table = input.inputs[2].GetValue<string>();
  auto index_name = input.inputs[3].GetValue<string>();
  auto if_clause =
      input.inputs[4].DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>();
  if (catalog.empty() || schema.empty() || table.empty()) {
    throw BinderException(
        "__lance_drop_index_table catalog/schema/table cannot be empty");
  }
  if (index_name.empty()) {
    throw BinderException(
        "__lance_drop_index_table index name cannot be empty");
  }

  LookupIndexTable(context, catalog, schema, table);

  return_types = {LogicalType::BIGINT};
  names = {"Count"};
  return make_uniq<LanceIndexDdlBindData>(
      std::move(catalog), std::move(schema), std::move(table),
      std::move(index_name), vector<string>{}, "", "{}", false, true,
      if_clause);
}

static unique_ptr<GlobalTableFunctionState>
LanceIndexDdlInitGlobal(ClientContext &, TableFunctionInitInput &) {
  return make_uniq<LanceIndexDdlGlobalState>();
}

struct LancePrewarmIndexData final : public TableFunctionData {
  string dataset_path;
  string index_name;

  unique_ptr<FunctionData> Copy() const override {
    return make_uniq<LancePrewarmIndexData>(*this);
  }

  bool Equals(const FunctionData &other_p) const override {
    auto &other = other_p.Cast<LancePrewarmIndexData>();
    return dataset_path == other.dataset_path && index_name == other.index_name;
  }
};

static unique_ptr<FunctionData>
LancePrewarmIndexBind(ClientContext &, TableFunctionBindInput &input,
                      vector<LogicalType> &return_types,
                      vector<Identifier> &names) {
  for (auto &arg : input.inputs) {
    if (arg.IsNull() || StringValue::Get(arg).empty() ||
        StringValue::Get(arg).find('\0') != string::npos) {
      throw InvalidInputException(
          "lance_prewarm_index requires a non-empty "
          "dataset path and index name without NUL bytes");
    }
  }
  auto result = make_uniq<LancePrewarmIndexData>();
  result->dataset_path = input.inputs[0].GetValue<string>();
  result->index_name = input.inputs[1].GetValue<string>();
  names = {"success"};
  return_types = {LogicalType::BOOLEAN};
  return std::move(result);
}

static void LancePrewarmIndex(ClientContext &context, TableFunctionInput &data,
                              DataChunk &output) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  auto &bind = data.bind_data->Cast<LancePrewarmIndexData>();
  auto dataset = LanceGetOrOpenDatasetEntry(context, bind.dataset_path);
  if (!dataset) {
    throw IOException("Failed to open Lance dataset: " + bind.dataset_path +
                      LanceFormatErrorSuffix());
  }
  LanceInterruptScope interrupt_scope(context);
  if (lance_dataset_prewarm_index(dataset->Handle(), bind.index_name.c_str()) !=
      0) {
    auto error = LanceTakeError();
    context.BlockingInterruptCheck();
    constexpr int32_t INDEX_NOT_FOUND = 67; // rust/error.rs
    if (error.code == INDEX_NOT_FOUND) {
      throw CatalogException("Failed to prewarm Lance index" +
                             LanceFormatErrorSuffix(error));
    }
    throw IOException("Failed to prewarm Lance index" +
                      LanceFormatErrorSuffix(error));
  }
  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
}

static optional_ptr<LanceTableEntry>
GetIndexTarget(ClientContext &context, const LanceIndexDdlBindData &bind) {
  if (!bind.target_is_table) {
    return nullptr;
  }
  return &LookupIndexTable(context, bind.catalog, bind.schema, bind.table);
}

template <class MUTATION>
static void ExecuteIndexMutation(ClientContext &context,
                                 optional_ptr<LanceTableEntry> table,
                                 const string &path, const char *operation,
                                 MUTATION mutate) {
  const bool stage = table && !context.transaction.IsAutoCommit();
  if (stage) {
    LanceRejectWriteAfterPendingWrite(context, *table, LanceWriteKind::INDEX);
  }
  auto cache_key = table ? LanceBuildDatasetCacheKeyForTable(context, *table)
                         : LanceBuildPathDatasetCacheKey(context, path);
  auto write_ticket = LanceAcquireWriteTicket(
      context, cache_key, table != nullptr,
      table ? LanceFencePhysicalUriForTable(context, *table)
            : LanceFencePhysicalUriForPath(context, path));
  string uri = path;
  auto *handle = table ? LanceOpenDatasetForTable(context, *table, uri)
                       : LanceOpenDataset(context, path);
  if (!handle) {
    throw IOException("Failed to open Lance dataset: " + uri +
                      LanceFormatErrorSuffix());
  }
  auto dataset =
      make_shared_ptr<LanceDatasetCacheEntry>(LanceDatasetHandle(handle), uri);
  void *raw = nullptr;
  LanceInterruptScope interrupt_scope(context);
  auto status = mutate(handle, stage ? &raw : nullptr);
  LanceTransaction pending(raw);
  if (status == 1) {
    // IF [NOT] EXISTS did not create a version or a pending write.
    return;
  }
  if (stage) {
    if (status != 0 || !pending) {
      auto error = LanceTakeError();
      context.BlockingInterruptCheck();
      throw IOException("Failed to %s Lance index%s", operation,
                        LanceFormatErrorSuffix(error));
    }
    RegisterLancePinnedTransaction(context, *table, std::move(dataset),
                                   std::move(pending), LanceWriteKind::INDEX,
                                   std::move(write_ticket));
    return;
  }
  auto error = LanceFinishPublication(context, cache_key, status);
  if (!error.empty()) {
    LanceThrowPublicationError(
        context,
        StringUtil::Format("Failed to %s Lance index%s", operation, error));
  }
}

static void CreateLanceIndex(ClientContext &context,
                             optional_ptr<LanceTableEntry> table,
                             const string &path, const string &name,
                             const string &column, const string &type,
                             const string &params, bool replace, bool train,
                             bool if_clause) {
  const char *field = column.c_str();
  ExecuteIndexMutation(
      context, table, path, "create", [&](void *dataset, void **pending) {
        return lance_dataset_create_index(
            dataset, name.empty() ? nullptr : name.c_str(), &field, 1,
            type.c_str(), params.empty() ? nullptr : params.c_str(), replace,
            train, if_clause, pending);
      });
}

static void LanceCreateIndexFunc(ClientContext &context,
                                 TableFunctionInput &data, DataChunk &) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  const auto &bind = data.bind_data->Cast<LanceIndexDdlBindData>();
  auto table = GetIndexTarget(context, bind);
  auto column = table ? ResolveTableIndexColumnPath(*table, bind.columns.at(0))
                      : bind.columns.at(0);
  CreateLanceIndex(context, table, bind.dataset_uri, bind.index_name, column,
                   bind.index_type, bind.params_json, bind.replace, bind.train,
                   bind.if_clause);
}

static void LanceDropIndexFunc(ClientContext &context, TableFunctionInput &data,
                               DataChunk &) {
  auto &state = data.global_state->Cast<LanceIndexDdlGlobalState>();
  if (state.finished) {
    return;
  }
  state.finished = true;
  const auto &bind = data.bind_data->Cast<LanceIndexDdlBindData>();
  ExecuteIndexMutation(context, GetIndexTarget(context, bind), bind.dataset_uri,
                       "drop", [&](void *dataset, void **pending) {
                         return lance_dataset_drop_index(
                             dataset, bind.index_name.c_str(), bind.if_clause,
                             pending);
                       });
}

static TableFunction LanceCreateIndexTableFunction() {
  TableFunction function(
      "__lance_create_index",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
       LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BOOLEAN,
       LogicalType::BOOLEAN, LogicalType::BOOLEAN},
      LanceCreateIndexFunc, LanceCreateIndexBind, LanceIndexDdlInitGlobal);
  return function;
}

static TableFunction LanceCreateIndexTableTableFunction() {
  TableFunction function(
      "__lance_create_index_table",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
       LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
       LogicalType::VARCHAR, LogicalType::BOOLEAN, LogicalType::BOOLEAN,
       LogicalType::BOOLEAN},
      LanceCreateIndexFunc, LanceCreateIndexTableBind, LanceIndexDdlInitGlobal);
  return function;
}

static TableFunction LanceDropIndexTableFunction() {
  TableFunction function(
      "__lance_drop_index",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BOOLEAN},
      LanceDropIndexFunc, LanceDropIndexBind, LanceIndexDdlInitGlobal);
  return function;
}

static TableFunction LanceDropIndexTableTableFunction() {
  TableFunction function(
      "__lance_drop_index_table",
      {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
       LogicalType::VARCHAR, LogicalType::BOOLEAN},
      LanceDropIndexFunc, LanceDropIndexTableBind, LanceIndexDdlInitGlobal);
  return function;
}

// --- DuckDB CREATE INDEX integration (ON attached Lance tables) ---

class PhysicalLanceCreateIndex final : public PhysicalOperator {
public:
  static constexpr const PhysicalOperatorType TYPE =
      PhysicalOperatorType::EXTENSION;

  PhysicalLanceCreateIndex(PhysicalPlan &physical_plan,
                           vector<LogicalType> types, LanceTableEntry &table_p,
                           string index_name_p, string column_p,
                           string index_type_p, string params_json_p,
                           bool replace_p, bool train_p, bool if_clause_p,
                           idx_t estimated_cardinality)
      : PhysicalOperator(physical_plan, PhysicalOperatorType::EXTENSION,
                         std::move(types), estimated_cardinality),
        table(table_p), index_name(std::move(index_name_p)),
        column(std::move(column_p)), index_type(std::move(index_type_p)),
        params_json(std::move(params_json_p)), replace(replace_p),
        train(train_p), if_clause(if_clause_p) {}

  SourceResultType GetDataInternal(ExecutionContext &context, DataChunk &chunk,
                                   OperatorSourceInput &input) const override {
    (void)input;
    CreateLanceIndex(context.client, &table, string(), index_name, column,
                     index_type, params_json, replace, train, if_clause);
    return SourceResultType::FINISHED;
  }

  bool IsSource() const override { return true; }

private:
  LanceTableEntry &table;
  string index_name;
  string column;
  string index_type;
  string params_json;
  bool replace;
  bool train;
  bool if_clause;
};

static string GetSingleColumnNameOrThrow(const CreateIndexInfo &info,
                                         const TableCatalogEntry &table) {
  if (info.parsed_expressions.size() != 1) {
    throw NotImplementedException(
        "Lance CREATE INDEX currently supports a single column");
  }
  auto &expr = *info.parsed_expressions[0];
  if (expr.GetExpressionType() != ExpressionType::COLUMN_REF) {
    throw NotImplementedException(
        "Lance CREATE INDEX currently supports a single column");
  }
  auto &col_ref = expr.Cast<ColumnRefExpression>();
  if (col_ref.ColumnNames().empty()) {
    throw InternalException("column ref has no column names");
  }
  vector<string> table_qualifier = {
      table.catalog.GetName().GetIdentifierName(),
      table.ParentSchema().name.GetIdentifierName(),
      table.name.GetIdentifierName()};
  auto field_path_segments = StripMatchingColumnQualifier(
      IdentifiersToStrings(col_ref.ColumnNames()), table_qualifier);
  return FormatLanceFieldPath(field_path_segments);
}

static PhysicalOperator &LanceBtreeCreatePlan(PlanIndexInput &input) {
  auto &op = input.op;
  auto &planner = input.planner;

  auto *lance_table = dynamic_cast<LanceTableEntry *>(&op.table);
  if (!lance_table) {
    throw NotImplementedException(
        "BTREE index type is only supported for Lance tables");
  }

  auto column = GetSingleColumnNameOrThrow(*op.info, *lance_table);
  auto index_type = NormalizeIndexType(op.info->index_type);

  bool replace = false;
  bool train = true;
  string params_json;
  BuildLanceParamsJsonFromDuckdbWithOptions(op.info->options, replace, train,
                                            params_json);
  // DuckDB's own IF NOT EXISTS early-out only sees INDEX_ENTRYs in its catalog,
  // and Lance indexes are not registered there, so the clause must reach Rust.
  auto if_clause = op.info->on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT;

  return planner.Make<PhysicalLanceCreateIndex>(
      op.types, *lance_table, op.info->GetIndexName().GetIdentifierName(),
      std::move(column), std::move(index_type), std::move(params_json), replace,
      train, if_clause, op.estimated_cardinality);
}

// --- Parser extension ---

enum class LanceIndexStmtKind : uint8_t { Create = 0, Drop = 1, Show = 2 };

struct LanceIndexParseData final : public ParserExtensionParseData {
  explicit LanceIndexParseData(LanceIndexStmtKind kind_p) : kind(kind_p) {}

  LanceIndexStmtKind kind;

  string index_name;
  string target_sql;
  bool target_is_path = false;
  string dataset_uri;

  vector<string> columns;
  string index_type;
  string params_json;
  bool replace = false;
  bool train = true;
  // IF NOT EXISTS on CREATE INDEX, IF EXISTS on DROP INDEX.
  bool if_clause = false;
  bool with_coverage = false;

  unique_ptr<ParserExtensionParseData> Copy() const override {
    auto out = make_uniq<LanceIndexParseData>(kind);
    out->index_name = index_name;
    out->target_sql = target_sql;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->columns = columns;
    out->index_type = index_type;
    out->params_json = params_json;
    out->replace = replace;
    out->train = train;
    out->if_clause = if_clause;
    out->with_coverage = with_coverage;
    return std::move(out);
  }

  string ToString() const override {
    switch (kind) {
    case LanceIndexStmtKind::Create:
      return "CREATE INDEX " + string(if_clause ? "IF NOT EXISTS " : "") +
             index_name + " ON " + target_sql + " (" +
             StringUtil::Join(columns, ", ") + ") USING " + index_type;
    case LanceIndexStmtKind::Drop:
      return "DROP INDEX " + string(if_clause ? "IF EXISTS " : "") +
             index_name + " ON " + target_sql;
    case LanceIndexStmtKind::Show:
      return "SHOW INDEXES ON " + target_sql +
             (with_coverage ? " WITH COVERAGE" : "");
    default:
      return "LANCE INDEX STMT";
    }
  }
};

static ParserExtensionParseResult LanceIndexParse(ParserExtensionInfo *,
                                                  const string &query) {
  auto trimmed = TrimTrailingSemicolons(query);
  if (trimmed.empty()) {
    return ParserExtensionParseResult();
  }
  auto lower = StringUtil::Lower(trimmed);

  // CREATE INDEX ... USING <type> ...
  if (HasKeywordPrefix(lower, "create")) {
    auto rest = TrimCopy(trimmed.substr(strlen("create")));
    auto rest_lower = StringUtil::Lower(rest);
    if (!HasKeywordPrefix(rest_lower, "index")) {
      return ParserExtensionParseResult();
    }
    rest = TrimCopy(rest.substr(strlen("index")));
    bool if_clause = ConsumeKeyword(rest, "if not exists");

    string index_name;
    idx_t consumed = 0;
    if (!TryParseLanceIdentifier(rest, index_name, consumed)) {
      return ParserExtensionParseResult("CREATE INDEX requires an index name");
    }
    rest = TrimCopy(rest.substr(consumed));
    if (!ConsumeKeyword(rest, "on")) {
      return ParserExtensionParseResult("CREATE INDEX requires ON <dataset>");
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    if (StartsWithQuotedString(rest)) {
      string lit;
      idx_t lit_consumed = 0;
      if (!TryParseSqlStringLiteral(rest, lit, lit_consumed)) {
        return ParserExtensionParseResult(
            "invalid dataset path string literal");
      }
      dataset_uri = lit;
      target_sql = rest.substr(0, lit_consumed);
      rest = TrimCopy(rest.substr(lit_consumed));
      target_is_path = true;
    } else {
      if (!TryParseLanceIdentifier(rest, target_sql, consumed, true)) {
        return ParserExtensionParseResult("CREATE INDEX requires ON <dataset>");
      }
      rest = TrimCopy(rest.substr(consumed));
    }

    // Note: Parser extensions are only invoked when DuckDB fails to parse a
    // statement. We accept both dataset path literals and table identifiers
    // (for tables in ATTACH TYPE LANCE namespaces). For non-Lance tables, the
    // binder will reject the statement with a clear error.

    vector<string> columns;
    idx_t paren_consumed = 0;
    if (!TryParseParenList(rest, columns, paren_consumed) || columns.empty()) {
      return ParserExtensionParseResult(
          "CREATE INDEX requires a non-empty column list");
    }
    rest = TrimCopy(rest.substr(paren_consumed));

    // If there is no USING clause then this is likely a DuckDB table index.
    if (!ConsumeKeyword(rest, "using")) {
      return ParserExtensionParseResult();
    }
    string index_type;
    if (!TryParseLanceIdentifier(rest, index_type, consumed)) {
      return ParserExtensionParseResult("CREATE INDEX requires USING <type>");
    }
    rest = TrimCopy(rest.substr(consumed));
    index_type = NormalizeIndexType(index_type);

    bool replace = false;
    bool train = true;
    bool retrain = false;
    string params_json;
    if (!rest.empty()) {
      string err;
      if (!TryBuildParamsJsonFromWithClause(rest, replace, train, retrain,
                                            params_json, err)) {
        return ParserExtensionParseResult(err);
      }
      if (retrain) {
        return ParserExtensionParseResult(
            "CREATE INDEX does not accept retrain");
      }
    }

    auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Create);
    out->index_name = index_name;
    out->target_sql = target_sql;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->columns = columns;
    out->index_type = index_type;
    out->params_json = params_json;
    out->replace = replace;
    out->train = train;
    out->if_clause = if_clause;
    return ParserExtensionParseResult(std::move(out));
  }

  // DROP INDEX <name> ON <dataset>
  if (HasKeywordPrefix(lower, "drop")) {
    auto rest = TrimCopy(trimmed.substr(strlen("drop")));
    auto rest_lower = StringUtil::Lower(rest);
    if (!HasKeywordPrefix(rest_lower, "index")) {
      return ParserExtensionParseResult();
    }
    rest = TrimCopy(rest.substr(strlen("index")));
    bool if_clause = ConsumeKeyword(rest, "if exists");

    string index_name;
    idx_t consumed = 0;
    if (!TryParseLanceIdentifier(rest, index_name, consumed)) {
      return ParserExtensionParseResult("DROP INDEX requires an index name");
    }
    rest = TrimCopy(rest.substr(consumed));
    if (!ConsumeKeyword(rest, "on")) {
      return ParserExtensionParseResult();
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    if (StartsWithQuotedString(rest)) {
      string lit;
      idx_t lit_consumed = 0;
      if (!TryParseSqlStringLiteral(rest, lit, lit_consumed)) {
        return ParserExtensionParseResult(
            "invalid dataset path string literal");
      }
      dataset_uri = lit;
      target_sql = rest.substr(0, lit_consumed);
      rest = TrimCopy(rest.substr(lit_consumed));
      target_is_path = true;
    } else {
      if (!TryParseLanceIdentifier(rest, target_sql, consumed, true)) {
        return ParserExtensionParseResult();
      }
      rest = TrimCopy(rest.substr(consumed));
    }

    if (!rest.empty()) {
      return ParserExtensionParseResult();
    }

    auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Drop);
    out->index_name = index_name;
    out->target_sql = target_sql;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    out->if_clause = if_clause;
    return ParserExtensionParseResult(std::move(out));
  }

  // SHOW INDEXES ON <dataset>
  if (HasKeywordPrefix(lower, "show")) {
    auto rest = TrimCopy(trimmed.substr(strlen("show")));
    auto rest_lower = StringUtil::Lower(rest);
    if (!HasKeywordPrefix(rest_lower, "indexes")) {
      return ParserExtensionParseResult();
    }
    rest = TrimCopy(rest.substr(strlen("indexes")));
    auto rest_lower2 = StringUtil::Lower(rest);
    if (HasKeywordPrefix(rest_lower2, "on")) {
      rest = TrimCopy(rest.substr(strlen("on")));
    } else if (HasKeywordPrefix(rest_lower2, "from")) {
      rest = TrimCopy(rest.substr(strlen("from")));
    } else {
      return ParserExtensionParseResult();
    }

    bool target_is_path = false;
    string dataset_uri;
    string target_sql;
    idx_t consumed = 0;
    if (StartsWithQuotedString(rest)) {
      string lit;
      idx_t lit_consumed = 0;
      if (!TryParseSqlStringLiteral(rest, lit, lit_consumed)) {
        return ParserExtensionParseResult(
            "invalid dataset path string literal");
      }
      dataset_uri = lit;
      target_sql = rest.substr(0, lit_consumed);
      rest = TrimCopy(rest.substr(lit_consumed));
      target_is_path = true;
    } else {
      if (!TryParseLanceIdentifier(rest, target_sql, consumed, true)) {
        return ParserExtensionParseResult();
      }
      rest = TrimCopy(rest.substr(consumed));
    }

    const bool with_coverage = ConsumeKeyword(rest, "with");
    if ((with_coverage && !ConsumeKeyword(rest, "coverage")) || !rest.empty()) {
      return ParserExtensionParseResult();
    }

    auto out = make_uniq<LanceIndexParseData>(LanceIndexStmtKind::Show);
    out->with_coverage = with_coverage;
    out->target_sql = target_sql;
    out->target_is_path = target_is_path;
    out->dataset_uri = dataset_uri;
    return ParserExtensionParseResult(std::move(out));
  }

  return ParserExtensionParseResult();
}

static ParserExtensionPlanResult
LanceIndexPlan(ParserExtensionInfo *, ClientContext &context,
               unique_ptr<ParserExtensionParseData> parse_data_p) {
  auto *parse_data = dynamic_cast<LanceIndexParseData *>(parse_data_p.get());
  if (!parse_data) {
    throw InternalException("LanceIndexPlan received unexpected parse data");
  }

  ParserExtensionPlanResult result;
  optional_ptr<QualifiedName> qname;
  QualifiedName parsed;
  if (!parse_data->target_is_path) {
    string error;
    if (!QualifiedName::TryParse(parse_data->target_sql, parsed, error)) {
      throw ParserException(error);
    }
    Binder::BindSchemaOrCatalog(context, parsed);
    auto &entry = LookupIndexTable(context, parsed);
    if (parse_data->kind != LanceIndexStmtKind::Show) {
      StatementProperties properties;
      properties.RegisterDBModify(
          entry.ParentCatalog(), context,
          parse_data->kind == LanceIndexStmtKind::Create
              ? DatabaseModificationType::CREATE_INDEX
              : DatabaseModificationType::DROP_CATALOG_ENTRY);
      result.modified_databases = std::move(properties.modified_databases);
    }
    parsed = entry.schema.GetQualifiedName(entry.name);
    qname = &parsed;
  }
  switch (parse_data->kind) {
  case LanceIndexStmtKind::Create: {
    if (parse_data->columns.size() != 1) {
      throw NotImplementedException(
          "Lance CREATE INDEX currently supports a single column");
    }
    if (parse_data->target_is_path) {
      if (parse_data->dataset_uri.empty()) {
        throw BinderException("dataset uri cannot be empty");
      }
      auto column = NormalizeLanceFieldPath(parse_data->columns[0]);
      result.function = LanceCreateIndexTableFunction();
      result.parameters = {
          Value(parse_data->dataset_uri),
          Value(parse_data->index_name),
          Value(std::move(column)),
          Value(parse_data->index_type),
          Value(parse_data->params_json),
          Value::BOOLEAN(parse_data->replace),
          Value::BOOLEAN(parse_data->train),
          Value::BOOLEAN(parse_data->if_clause),
      };
    } else {
      if (!qname) {
        throw InternalException("CREATE INDEX is missing a target");
      }
      auto column =
          NormalizeTableIndexColumnPath(parse_data->columns[0], *qname);
      result.function = LanceCreateIndexTableTableFunction();
      result.parameters = {
          Value(qname->Catalog().GetIdentifierName()),
          Value(qname->Schema().GetIdentifierName()),
          Value(qname->Name().GetIdentifierName()),
          Value(parse_data->index_name),
          Value(std::move(column)),
          Value(parse_data->index_type),
          Value(parse_data->params_json),
          Value::BOOLEAN(parse_data->replace),
          Value::BOOLEAN(parse_data->train),
          Value::BOOLEAN(parse_data->if_clause),
      };
    }
    result.return_type = StatementReturnType::NOTHING;
    break;
  }
  case LanceIndexStmtKind::Drop: {
    if (parse_data->target_is_path) {
      if (parse_data->dataset_uri.empty()) {
        throw BinderException("dataset uri cannot be empty");
      }
      result.function = LanceDropIndexTableFunction();
      result.parameters = {Value(parse_data->dataset_uri),
                           Value(parse_data->index_name),
                           Value::BOOLEAN(parse_data->if_clause)};
    } else {
      if (!qname) {
        throw InternalException("DROP INDEX is missing a target");
      }
      result.function = LanceDropIndexTableTableFunction();
      result.parameters = {Value(qname->Catalog().GetIdentifierName()),
                           Value(qname->Schema().GetIdentifierName()),
                           Value(qname->Name().GetIdentifierName()),
                           Value(parse_data->index_name),
                           Value::BOOLEAN(parse_data->if_clause)};
    }
    result.return_type = StatementReturnType::NOTHING;
    break;
  }
  case LanceIndexStmtKind::Show: {
    if (parse_data->target_is_path) {
      if (parse_data->dataset_uri.empty()) {
        throw BinderException("dataset uri cannot be empty");
      }
      result.function = LanceInternalIndexesTableFunction();
      result.parameters = {Value(parse_data->dataset_uri),
                           Value::BOOLEAN(parse_data->with_coverage)};
    } else {
      if (!qname) {
        throw InternalException("SHOW INDEX is missing a target");
      }
      result.function = LanceInternalIndexesTableTableFunction();
      result.parameters = {Value(qname->Catalog().GetIdentifierName()),
                           Value(qname->Schema().GetIdentifierName()),
                           Value(qname->Name().GetIdentifierName()),
                           Value::BOOLEAN(parse_data->with_coverage)};
    }
    result.return_type = StatementReturnType::QUERY_RESULT;
    break;
  }
  default:
    throw InternalException("unknown Lance index statement kind");
  }

  return result;
}

void RegisterLanceIndex(DBConfig &config, ExtensionLoader &loader) {
  loader.RegisterFunction(TableFunction(
      "lance_prewarm_index", {LogicalType::VARCHAR, LogicalType::VARCHAR},
      LancePrewarmIndex, LancePrewarmIndexBind, LanceIndexDdlInitGlobal));
  ParserExtension extension;
  extension.parse_function = [](ParserExtensionInfo *info,
                                const vector<SimpleToken> &tokens) {
    return ParseLanceStatement(info, tokens, LanceIndexParse);
  };
  extension.plan_function = LanceIndexPlan;
  extension.parser_info = make_shared_ptr<ParserExtensionInfo>();
  ParserExtension::Register(config, std::move(extension));

  // Register DuckDB index types that should route to Lance index DDL when used
  // on tables in ATTACH TYPE LANCE namespaces.
  if (!config.GetIndexTypes().FindByName("BTREE")) {
    IndexType btree;
    btree.name = "BTREE";
    btree.create_plan = LanceBtreeCreatePlan;
    config.GetIndexTypes().RegisterIndexType(btree);
  }
}

} // namespace duckdb
