#pragma once

#include "duckdb.hpp"

struct ArrowSchema;
struct LanceNamespaceQueryConfig;
struct LanceStringList;

namespace duckdb {

class LogicalTopN;
void LancePushdownVersionHistoryTopN(LogicalTopN &top);
bool LanceNamespaceQueryTableEnabled(ClientContext &context);

constexpr int32_t LANCE_FFI_PANIC = 70;
constexpr int32_t LANCE_FFI_TAG_REJECTED = 71;
// Mirrored by ErrorCode::NamespaceQueryRejected in rust/error.rs.
constexpr int32_t LANCE_FFI_NAMESPACE_QUERY_REJECTED = 72;
struct LanceErrorSnapshot {
  int32_t code;
  string message;
};

// Keeps a panic distinguishable through local catches that skip ordinary
// unreadable datasets. DuckDB still sees an IO error.
class LancePanicIOException final : public IOException {
public:
  explicit LancePanicIOException(const string &message)
      : IOException(message) {}
};

LanceErrorSnapshot LanceTakeError();
// Before reclassifying, delaying or discarding an error, propagate a panic
// as IO and return the original snapshot for ordinary failures.
LanceErrorSnapshot LanceTakeCheckedError(const string &context);
string LanceConsumeLastError(const LanceErrorSnapshot &error);
string LanceConsumeLastError();
string LanceFormatErrorSuffix(const LanceErrorSnapshot &error);
// Takes ownership of schema. The caller supplies an empty Arrow wrapper.
void LanceExportSchema(void *schema, ArrowSchema &out, const char *context);
string LanceFormatErrorSuffix();
vector<string> LanceConsumeStringList(LanceStringList &list);

// While alive, Lance calls on this thread fail once the query is interrupted.
// Call context.BlockingInterruptCheck() after such a failure to raise DuckDB's
// InterruptException instead of a Lance error. Nesting restores the enclosing
// scope's hook instead of clearing it.
class LanceInterruptScope {
public:
  explicit LanceInterruptScope(ClientContext &context);
  ~LanceInterruptScope();
  LanceInterruptScope(const LanceInterruptScope &) = delete;
  LanceInterruptScope &operator=(const LanceInterruptScope &) = delete;

private:
  ClientContext *previous;
};

// After a Lance call under a scope failed: rethrow DuckDB's interrupt while
// consuming the Lance error (a panic still wins). Otherwise return and leave
// the Lance error for the caller.
void LanceThrowIfInterrupted(ClientContext &context, const string &what);
// lance_stream_next under the query's interrupt hook; same 0/1/-1 contract.
int32_t LanceStreamNext(ClientContext &context, void *stream, void **out_batch);

void ApplyDuckDBFilters(ClientContext &context, TableFilterSet &filters,
                        DataChunk &chunk, SelectionVector &sel);

void *LanceOpenDataset(ClientContext &context, const string &path);
idx_t LanceParseNumericVersion(const Value &value, const char *selector);
void *LanceOpenDatasetAtVersion(ClientContext &context, const string &path,
                                const optional_idx &version);

void ValidateLanceFfiString(const string &value, const char *label);
void ValidateLanceRestNamespaceStrings(
    const string &endpoint, const string &identifier,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, const string &expected_managed_uri = {});

string LanceNormalizeS3Scheme(const string &path);
void LanceFillStorageOptionsFromSecrets(ClientContext &context,
                                        const string &path,
                                        vector<string> &out_keys,
                                        vector<string> &out_values);
void ResolveLanceStorageOptions(ClientContext &context, const string &path,
                                string &out_open_path,
                                vector<string> &out_option_keys,
                                vector<string> &out_option_values);
void ResolveLanceDirectoryStorageOptions(ClientContext &context,
                                         const string &path,
                                         string &out_open_path,
                                         vector<string> &out_option_keys,
                                         vector<string> &out_option_values);
void AppendStorageOptionPointers(const vector<string> &option_keys,
                                 const vector<string> &option_values,
                                 vector<const char *> &out_key_ptrs,
                                 vector<const char *> &out_value_ptrs);
void BuildStorageOptionPointerArrays(const vector<string> &option_keys,
                                     const vector<string> &option_values,
                                     vector<const char *> &out_key_ptrs,
                                     vector<const char *> &out_value_ptrs);

static constexpr uint64_t LANCE_DEFAULT_MAX_ROWS_PER_FILE = 1024ULL * 1024ULL;
static constexpr uint64_t LANCE_DEFAULT_MAX_ROWS_PER_GROUP = 1024ULL;
static constexpr uint64_t LANCE_DEFAULT_MAX_BYTES_PER_FILE =
    90ULL * 1024ULL * 1024ULL * 1024ULL;
static constexpr const char *LANCE_DEFAULT_DATA_STORAGE_VERSION = "2.2";
// A write that does not request stable row ids leaves the setting to the
// dataset: false for a new one, unchanged for an existing one.
static constexpr int8_t LANCE_STABLE_ROW_IDS_UNSPECIFIED = -1;

// Lance's row id, which table scans and search functions expose as the
// virtual column `_rowid`.
static constexpr column_t LANCE_COLUMN_IDENTIFIER_ROW_ID =
    UINT64_C(9223372036854775900);
static constexpr const char *LANCE_ROW_ID_COLUMN_NAME = "_rowid";

// Lance's row address and row lineage columns, exposed by table scans as
// virtual columns. The version columns need a dataset with stable row ids.
static constexpr column_t LANCE_COLUMN_IDENTIFIER_ROW_ADDR =
    UINT64_C(9223372036854775901);
static constexpr column_t LANCE_COLUMN_IDENTIFIER_ROW_CREATED_AT_VERSION =
    UINT64_C(9223372036854775902);
static constexpr column_t LANCE_COLUMN_IDENTIFIER_ROW_LAST_UPDATED_AT_VERSION =
    UINT64_C(9223372036854775903);
static constexpr const char *LANCE_ROW_ADDR_COLUMN_NAME = "_rowaddr";
static constexpr const char *LANCE_ROW_CREATED_AT_VERSION_COLUMN_NAME =
    "_row_created_at_version";
static constexpr const char *LANCE_ROW_LAST_UPDATED_AT_VERSION_COLUMN_NAME =
    "_row_last_updated_at_version";

void ResolveLanceNamespaceAuth(ClientContext &context, const string &endpoint,
                               const unordered_map<string, Value> &options,
                               string &out_bearer_token, string &out_api_key);
void ResolveLanceNamespaceAuth(ClientContext &context, const string &endpoint,
                               const named_argument_map_t &options,
                               string &out_bearer_token, string &out_api_key);
void ResolveLanceNamespaceAuthOverrides(
    const unordered_map<string, Value> &options, string &out_bearer_token,
    string &out_api_key);

bool TryLanceNamespaceListTables(ClientContext &context, const string &endpoint,
                                 const string &namespace_id,
                                 const string &bearer_token,
                                 const string &api_key, const string &delimiter,
                                 const string &headers_tsv,
                                 vector<string> &out_tables, string &out_error);

bool TryLanceDirNamespaceListTables(ClientContext &context, const string &root,
                                    vector<string> &out_tables,
                                    string &out_error);

// Consume both outputs, including a URI returned without a dataset.
void *LanceTakeDatasetWithUri(void *dataset, const char *uri, string &out_uri);

void *LanceOpenDatasetInNamespace(
    ClientContext &context, const string &endpoint, const string &table_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, string &out_table_uri, optional_idx version = {},
    const char *tag = nullptr);

bool TryLanceNamespaceDescribeTable(
    ClientContext &context, const string &endpoint, const string &table_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, string &out_location,
    vector<string> &out_option_keys, vector<string> &out_option_values,
    string &out_error, const string &expected_managed_uri = {});

bool TryLanceNamespaceDropTable(ClientContext &context, const string &endpoint,
                                const string &table_id,
                                const string &bearer_token,
                                const string &api_key, const string &delimiter,
                                const string &headers_tsv, bool if_exists,
                                string &out_error);

struct LanceNamespaceTableConfig;
bool TryLanceListManagedTableTags(ClientContext &context,
                                  const LanceNamespaceTableConfig &config,
                                  LanceStringList &tags);
class LanceTableEntry;

void FillLanceNamespaceQueryConfig(
    ClientContext &context, const LanceNamespaceTableConfig &cfg, uint64_t k,
    bool prefilter, const string &filter, const vector<string> &columns,
    vector<const char *> &option_key_ptrs,
    vector<const char *> &option_value_ptrs, vector<const char *> &column_ptrs,
    string &bearer_token, string &api_key,
    ::LanceNamespaceQueryConfig &out_config);

string LanceDirectoryNamespaceDatasetUri(const LanceNamespaceTableConfig &cfg);

void *LanceOpenDirectoryDataset(void *session, const string &root,
                                const string &table_id,
                                const vector<string> &option_keys,
                                const vector<string> &option_values,
                                string &out_table_uri, uint64_t version = 0);

void *LanceOpenDatasetForTable(ClientContext &context,
                               const LanceTableEntry &table,
                               string &out_display_uri);

// Opens the table's dataset pinned to `version`. Null when it cannot be opened;
// details via LanceFormatErrorSuffix().
void *LanceOpenDatasetForTableAtVersion(ClientContext &context,
                                        const LanceTableEntry &table,
                                        uint64_t version,
                                        string &out_display_uri,
                                        const string &expected_managed_uri);

void ResolveLanceStorageOptionsForTable(
    ClientContext &context, const LanceTableEntry &table, string &out_open_path,
    vector<string> &out_option_keys, vector<string> &out_option_values,
    string &out_display_uri, const string &expected_managed_uri = {});

// Where UPDATE and MERGE spill buffered new values: DuckDB's temp directory
// (empty when it has none, or when temp_file_encryption is on, since the spill
// files are plain Arrow IPC) and the bytes they may write there, which is what
// max_temp_directory_size leaves when the statement starts (UINT64_MAX when it
// is unset). The limit is not a reservation: concurrent statements and
// DuckDB's own spills do not see these bytes.
struct LanceDmlSpillTarget {
  string directory;
  uint64_t limit;
};
LanceDmlSpillTarget LanceGetDmlSpillTarget(ClientContext &context);

} // namespace duckdb
