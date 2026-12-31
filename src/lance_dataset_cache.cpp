#include "lance_dataset_cache.hpp"

#include "lance_common.hpp"
#include "lance_ffi.hpp"
#include "lance_session_state.hpp"
#include "lance_source_resolver.hpp"
#include "lance_storage.hpp"
#include "lance_table_entry.hpp"

#include "duckdb/common/types/hash.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/secret/secret_manager.hpp"

#include <algorithm>
#include <functional>

namespace duckdb {

static constexpr const char *LANCE_DATASET_CACHE_STATE_KEY =
    "lance_dataset_cache_state";

// All methods take the state lock per-call; compound sequences (Get +
// revalidate + Replace, or the memo check followed by PinStatementSource) run
// unlocked in between. Statement binds are single-threaded, so those
// check-then-act windows are benign; the per-call lock keeps the individual
// container accesses safe against execution-time users of the same
// connection-local state (e.g. maintenance table functions invalidating
// entries from executor threads).
class LanceDatasetCacheState final : public ClientContextState {
public:
  shared_ptr<LanceDatasetCacheEntry> Get(const string &key) {
    lock_guard<mutex> guard(lock);
    auto entry = entries.find(key);
    if (entry == entries.end()) {
      return nullptr;
    }
    return entry->second;
  }

  shared_ptr<LanceDatasetCacheEntry>
  PutOrGetExisting(const string &key,
                   shared_ptr<LanceDatasetCacheEntry> entry) {
    lock_guard<mutex> guard(lock);
    auto existing = entries.find(key);
    if (existing != entries.end()) {
      return existing->second;
    }
    entries[key] = entry;
    return entry;
  }

  void Replace(const string &key, shared_ptr<LanceDatasetCacheEntry> entry) {
    lock_guard<mutex> guard(lock);
    entries[key] = std::move(entry);
  }

  void RecordHit() {
    lock_guard<mutex> guard(lock);
    query_hits++;
  }

  void RecordMiss() {
    lock_guard<mutex> guard(lock);
    query_misses++;
  }

  void RecordRevalidation() {
    lock_guard<mutex> guard(lock);
    query_revalidations++;
  }

  // Statement-scoped revalidation memo. Invariant: within one statement,
  // every reference to the same cache key shares one immutable dataset
  // generation - the first reference revalidates (or freshly opens) the
  // entry and pins it for the statement; later references reuse the pinned
  // generation. External commits landing mid-statement are observed by the
  // next statement, whose StatementBegin clears the memo.
  shared_ptr<LanceDatasetCacheEntry> StatementSource(const string &key) {
    lock_guard<mutex> guard(lock);
    auto it = statement_sources.find(key);
    return it == statement_sources.end() ? nullptr : it->second;
  }

  void PinStatementSource(const string &key,
                          shared_ptr<LanceDatasetCacheEntry> entry) {
    lock_guard<mutex> guard(lock);
    statement_sources.emplace(key, std::move(entry));
  }

  void PinForWrite(idx_t query_id, const string &key,
                   shared_ptr<LanceDatasetCacheEntry> entry) {
    lock_guard<mutex> guard(lock);
    if (write_query_id != query_id) {
      write_datasets.clear();
      write_query_id = query_id;
    }
    write_datasets[key] = std::move(entry);
  }

  shared_ptr<LanceDatasetCacheEntry> GetPinnedForWrite(idx_t query_id,
                                                       const string &key) {
    lock_guard<mutex> guard(lock);
    if (write_query_id != query_id) {
      return nullptr;
    }
    auto entry = write_datasets.find(key);
    return entry == write_datasets.end() ? nullptr : entry->second;
  }

  bool HasPinnedForWrite(idx_t query_id) {
    lock_guard<mutex> guard(lock);
    return write_query_id == query_id && !write_datasets.empty();
  }

  shared_ptr<LanceDatasetCacheEntry> GetSnapshot(idx_t query_id,
                                                 const string &key) {
    lock_guard<mutex> guard(lock);
    if (query_id != snapshot_query_id) {
      snapshots.clear();
      snapshot_query_id = query_id;
    }
    auto found = snapshots.find(key);
    return found == snapshots.end() ? nullptr : found->second;
  }

  void PinSnapshot(const string &key,
                   shared_ptr<LanceDatasetCacheEntry> entry) {
    lock_guard<mutex> guard(lock);
    snapshots.emplace(key, std::move(entry));
  }

  void Invalidate(const string &key) {
    lock_guard<mutex> guard(lock);
    entries.erase(key);
    // A key without a cached entry has no pinned generation: the next access
    // in this statement takes the miss path and pins whatever it opens.
    statement_sources.erase(key);
  }

  void QueryBegin(ClientContext &) override {
    lock_guard<mutex> guard(lock);
    query_hits = 0;
    query_misses = 0;
    query_revalidations = 0;
    write_datasets.clear();
  }

  void StatementBegin(ClientContext &) override {
    lock_guard<mutex> guard(lock);
    statement_sources.clear();
  }

  void QueryEnd() override {
    lock_guard<mutex> guard(lock);
    statement_sources.clear();
    write_datasets.clear();
    snapshots.clear();
  }

  void WriteProfilingInformation(std::ostream &ss) override {
    lock_guard<mutex> guard(lock);
    ss << "Lance Dataset Cache: entries=" << entries.size()
       << " hits=" << query_hits << " misses=" << query_misses
       << " revalidations=" << query_revalidations << "\n";
  }

private:
  mutex lock;
  unordered_map<string, shared_ptr<LanceDatasetCacheEntry>> entries;
  // Named snapshots can bind a source without adding it to the persistent
  // cache. All subsequent readers in the statement use that same source.
  unordered_map<string, shared_ptr<LanceDatasetCacheEntry>> statement_sources;
  // Retained independently of the cache map so invalidation cannot change a
  // write's target generation while other pipelines in the statement read it.
  unordered_map<string, shared_ptr<LanceDatasetCacheEntry>> write_datasets;
  // QueryBegin/QueryEnd may span a submission expanded into several statements.
  // DuckDB's active query number distinguishes those statement boundaries.
  idx_t write_query_id = DConstants::INVALID_INDEX;
  // A writer can replace a dataset or move a named reference between
  // statements.
  unordered_map<string, shared_ptr<LanceDatasetCacheEntry>> snapshots;
  idx_t snapshot_query_id = DConstants::INVALID_INDEX;
  idx_t query_hits = 0;
  idx_t query_misses = 0;
  idx_t query_revalidations = 0;
};

void LanceDatasetCloser::operator()(void *dataset) const {
  lance_close_dataset(dataset);
}

static shared_ptr<LanceDatasetCacheState>
GetOrCreateLanceDatasetCacheState(ClientContext &context) {
  return context.registered_state->GetOrCreate<LanceDatasetCacheState>(
      LANCE_DATASET_CACHE_STATE_KEY);
}

void LancePinDatasetForWrite(ClientContext &context,
                             const LanceTableEntry &table,
                             shared_ptr<LanceDatasetCacheEntry> dataset) {
  GetOrCreateLanceDatasetCacheState(context)->PinForWrite(
      context.transaction.GetActiveQuery(),
      LanceBuildDatasetCacheKeyForTable(context, table), std::move(dataset));
}

shared_ptr<LanceDatasetCacheEntry>
LanceGetDatasetPinnedForWrite(ClientContext &context,
                              const LanceTableEntry &table) {
  return GetOrCreateLanceDatasetCacheState(context)->GetPinnedForWrite(
      context.transaction.GetActiveQuery(),
      LanceBuildDatasetCacheKeyForTable(context, table));
}

bool LanceHasDatasetPinnedForWrite(ClientContext &context) {
  auto state = context.registered_state->Get<LanceDatasetCacheState>(
      LANCE_DATASET_CACHE_STATE_KEY);
  return state &&
         state->HasPinnedForWrite(context.transaction.GetActiveQuery());
}

static void AppendCacheKeyPart(string &key, const string &value) {
  key += to_string(value.size());
  key += ':';
  key += value;
  key += ';';
}

static void AppendCacheKeyPart(string &key, idx_t value) {
  AppendCacheKeyPart(key, to_string(value));
}

static string FingerprintCacheKeyPart(const string &value) {
  return to_string(Hash(value.c_str(), value.size()));
}

string
LanceBuildResolvedPathDatasetCacheKey(const string &open_path,
                                      const vector<string> &option_keys,
                                      const vector<string> &option_values) {
  if (option_keys.size() != option_values.size()) {
    throw InternalException(
        "Storage option keys/values size mismatch for Lance dataset cache");
  }

  string key = "path|";
  AppendCacheKeyPart(key, open_path);
  AppendCacheKeyPart(key, option_keys.size());
  for (idx_t i = 0; i < option_keys.size(); i++) {
    AppendCacheKeyPart(key, option_keys[i]);
    AppendCacheKeyPart(key, option_values[i]);
  }
  return key;
}

string LanceBuildSnapshotDatasetCacheKey(const string &locator,
                                         const vector<string> &option_keys,
                                         const vector<string> &option_values) {
  vector<const char *> key_ptrs, value_ptrs;
  BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                  value_ptrs);
  // An ordinary scan may retain the caller's s3a:// or s3n:// display URI.
  auto open_path = LanceNormalizeS3Scheme(locator);
  std::unique_ptr<const char, decltype(&lance_free_string)> identity(
      lance_snapshot_identity(open_path.c_str(), key_ptrs.data(),
                              value_ptrs.data(), key_ptrs.size()),
      lance_free_string);
  if (!identity) {
    throw IOException("Failed to identify Lance dataset%s",
                      LanceFormatErrorSuffix());
  }
  return LanceBuildResolvedPathDatasetCacheKey(identity.get(), option_keys,
                                               option_values);
}

string LanceBuildPathDatasetCacheKey(ClientContext &context,
                                     const string &path) {
  string open_path;
  vector<string> option_keys;
  vector<string> option_values;
  ResolveLanceStorageOptions(context, path, open_path, option_keys,
                             option_values);
  return LanceBuildResolvedPathDatasetCacheKey(open_path, option_keys,
                                               option_values);
}

static string LanceNamespaceSecretsFingerprint(ClientContext &context) {
  // The namespace table's physical location is only known after describe, so
  // the matching secret cannot be resolved while building the namespace cache
  // key. Include the complete LANCE secret snapshot instead, so rotating a
  // fallback secret gets a fresh entry. Namespace-vended options keep using
  // the dynamic provider installed by the builder.
  auto &secret_manager = SecretManager::Get(context);
  auto transaction = CatalogTransaction::GetSystemCatalogTransaction(context);
  auto secrets = secret_manager.AllSecrets(transaction);

  vector<string> secret_parts;
  for (auto &entry : secrets) {
    if (!entry.secret ||
        !StringUtil::CIEquals(entry.secret->GetType().GetIdentifierName(),
                              "lance")) {
      continue;
    }
    auto *secret = dynamic_cast<const KeyValueSecret *>(entry.secret.get());
    if (!secret) {
      continue;
    }

    vector<pair<string, string>> options;
    for (auto &kv : secret->secret_map) {
      if (!kv.second.IsNull()) {
        options.emplace_back(kv.first.GetIdentifierName(),
                             kv.second.ToString());
      }
    }
    std::sort(options.begin(), options.end());

    string part;
    AppendCacheKeyPart(part, entry.storage_mode);
    AppendCacheKeyPart(part, secret->GetName().GetIdentifierName());
    AppendCacheKeyPart(part, secret->GetProvider().GetIdentifierName());
    AppendCacheKeyPart(part, secret->GetType().GetIdentifierName());
    AppendCacheKeyPart(part, secret->GetScope().size());
    for (auto &scope : secret->GetScope()) {
      AppendCacheKeyPart(part, scope);
    }
    AppendCacheKeyPart(part, options.size());
    for (auto &option : options) {
      AppendCacheKeyPart(part, option.first);
      AppendCacheKeyPart(part, option.second);
    }
    secret_parts.push_back(std::move(part));
  }
  std::sort(secret_parts.begin(), secret_parts.end());

  string snapshot;
  for (auto &part : secret_parts) {
    AppendCacheKeyPart(snapshot, part);
  }
  return FingerprintCacheKeyPart(snapshot);
}

string LanceBuildNamespaceDatasetCacheKey(
    ClientContext &context, const string &endpoint, const string &table_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv) {
  string key = "namespace|";
  AppendCacheKeyPart(key, endpoint);
  AppendCacheKeyPart(key, table_id);
  AppendCacheKeyPart(key, FingerprintCacheKeyPart(bearer_token));
  AppendCacheKeyPart(key, FingerprintCacheKeyPart(api_key));
  AppendCacheKeyPart(key, delimiter);
  AppendCacheKeyPart(key, FingerprintCacheKeyPart(headers_tsv));
  AppendCacheKeyPart(key, LanceNamespaceSecretsFingerprint(context));
  return key;
}

static string
LanceBuildDirNamespaceDatasetCacheKey(const LanceNamespaceTableConfig &cfg) {
  return LanceBuildResolvedPathDatasetCacheKey(
      LanceDirectoryNamespaceDatasetUri(cfg), cfg.option_keys,
      cfg.option_values);
}

static unordered_map<string, Value>
BuildNamespaceAuthOverrideOptions(const string &bearer_token_override,
                                  const string &api_key_override) {
  unordered_map<string, Value> options;
  if (!bearer_token_override.empty()) {
    options["bearer_token"] = Value(bearer_token_override);
  }
  if (!api_key_override.empty()) {
    options["api_key"] = Value(api_key_override);
  }
  return options;
}

static void *OpenResolvedPathDataset(void *session, const string &open_path,
                                     const vector<string> &option_keys,
                                     const vector<string> &option_values) {
  if (option_keys.empty()) {
    return lance_open_dataset_with_session(open_path.c_str(), session);
  }

  vector<const char *> key_ptrs;
  vector<const char *> value_ptrs;
  BuildStorageOptionPointerArrays(option_keys, option_values, key_ptrs,
                                  value_ptrs);
  return lance_open_dataset_with_storage_options_and_session(
      open_path.c_str(), key_ptrs.data(), value_ptrs.data(), option_keys.size(),
      session);
}

static void *
OpenNamespaceDataset(void *session, const string &endpoint,
                     const string &table_id, const string &bearer_token,
                     const string &api_key, const string &delimiter,
                     const string &headers_tsv, string &out_table_uri) {
  out_table_uri.clear();
  const char *bearer_ptr =
      bearer_token.empty() ? nullptr : bearer_token.c_str();
  const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
  const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
  const char *headers_ptr = headers_tsv.empty() ? nullptr : headers_tsv.c_str();

  const char *uri_ptr = nullptr;
  auto *dataset = lance_open_dataset_in_namespace_with_session(
      endpoint.c_str(), table_id.c_str(), bearer_ptr, api_key_ptr,
      delimiter_ptr, headers_ptr, session, &uri_ptr);
  return LanceTakeDatasetWithUri(dataset, uri_ptr, out_table_uri);
}

// Revalidation callback for cache hits: given the cached dataset handle,
// writes a refreshed handle (or nullptr when the cached handle is current) to
// `out_new_dataset` and optionally a new display URI when the dataset moved.
// Returns 0 on success and -1 on error (details via lance_last_error_*).
using LanceDatasetRevalidateFn = std::function<int32_t(
    void *dataset, void **out_new_dataset, string &out_new_display_uri)>;

// Default revalidation: compare the cached handle's manifest identity with the
// latest committed manifest at the dataset's resolved URI.
static int32_t RevalidateDatasetHandle(void *dataset, void **out_new_dataset,
                                       string &out_new_display_uri) {
  out_new_display_uri.clear();
  return lance_dataset_checkout_latest_if_stale(dataset, out_new_dataset);
}

// Revalidate a cached dataset against the latest committed version. Writes
// through this connection invalidate the touched entries eagerly, but commits
// made by external writers (another process or another connection) would
// otherwise never be observed and the cached entry would serve stale data
// forever. The check is metadata-only (it resolves the latest manifest
// version) and therefore cheap relative to a scan, so it is performed on the
// first cache hit per key per statement: correctness of latest-intent reads
// takes precedence over the micro-cost of one version lookup per query,
// while the statement-scoped memo (see GetOrOpenDatasetCacheEntry) keeps all
// references within one statement on a single dataset generation.
// Returns the (possibly refreshed) entry, or throws if the latest version
// cannot be determined.
static shared_ptr<LanceDatasetCacheEntry> RevalidateDatasetCacheEntry(
    LanceDatasetCacheState &state, const string &cache_key,
    shared_ptr<LanceDatasetCacheEntry> entry,
    const LanceDatasetRevalidateFn &revalidate, bool &out_refreshed) {
  // Counted even when the check fails below: the version lookup did run.
  // The counter makes the statement-scoped memoization observable in tests
  // (a self-join must report one revalidation, not one per reference).
  state.RecordRevalidation();
  void *refreshed_dataset = nullptr;
  string refreshed_display_uri;
  try {
    if (revalidate(entry->Handle(), &refreshed_dataset,
                   refreshed_display_uri) != 0) {
      auto context = "Failed to check latest version of Lance dataset: " +
                     entry->DisplayUri();
      auto error = LanceTakeCheckedError(context);
      throw IOException(context + LanceFormatErrorSuffix(error));
    }
  } catch (...) {
    // A failed check, including failure to create a source session, leaves
    // the cached version unverified. A retry must open it afresh.
    state.Invalidate(cache_key);
    throw;
  }
  if (!refreshed_dataset) {
    // Already at the latest committed version.
    out_refreshed = false;
    return entry;
  }
  // A newer version was committed externally: replace the cached entry with
  // the refreshed handle. The old entry stays alive for existing holders via
  // shared ownership. The display URI only changes when the revalidation
  // resolved a new physical location (namespace-backed tables).
  auto refreshed_entry = make_shared_ptr<LanceDatasetCacheEntry>(
      LanceDatasetHandle(refreshed_dataset), refreshed_display_uri.empty()
                                                 ? entry->DisplayUri()
                                                 : refreshed_display_uri);
  state.Replace(cache_key, refreshed_entry);
  out_refreshed = true;
  return refreshed_entry;
}

static shared_ptr<LanceDatasetCacheEntry> GetOrOpenDatasetCacheEntry(
    ClientContext &context, const string &cache_key,
    const std::function<shared_ptr<LanceDatasetCacheEntry>()> &open_dataset,
    bool *out_cache_hit,
    const LanceDatasetRevalidateFn &revalidate = RevalidateDatasetHandle) {
  auto state = GetOrCreateLanceDatasetCacheState(context);
  if (auto pinned = state->StatementSource(cache_key)) {
    state->RecordHit();
    if (out_cache_hit) {
      *out_cache_hit = true;
    }
    return pinned;
  }
  auto entry = state->Get(cache_key);
  if (entry) {
    bool refreshed = false;
    entry = RevalidateDatasetCacheEntry(*state, cache_key, std::move(entry),
                                        revalidate, refreshed);
    // Mark only after a successful revalidation: the failure path above
    // drops the entry and throws, and the next access must retry a fresh
    // open instead of trusting a memo for an entry that no longer exists.
    state->PinStatementSource(cache_key, entry);
    // A stale hit had to be refreshed from storage, so report it as a miss
    // both in the profiling counters and in the per-scan cache-hit flag.
    if (refreshed) {
      state->RecordMiss();
    } else {
      state->RecordHit();
    }
    if (out_cache_hit) {
      *out_cache_hit = !refreshed;
    }
    return entry;
  }

  state->RecordMiss();
  auto opened = open_dataset();
  if (!opened) {
    return nullptr;
  }
  if (out_cache_hit) {
    *out_cache_hit = false;
  }
  auto result = state->PutOrGetExisting(cache_key, opened);
  // A dataset opened by this statement is already the statement's pinned
  // generation for its key: later references in the same statement must
  // reuse it rather than revalidate it against storage (which could observe
  // a newer external commit and split the statement across two versions).
  state->PinStatementSource(cache_key, result);
  return result;
}

static shared_ptr<LanceDatasetCacheEntry> GetOrOpenPathDataset(
    ClientContext &context, const string &open_path, const string &display_uri,
    const vector<string> &option_keys, const vector<string> &option_values,
    const string &cache_key, bool *out_cache_hit) {
  return GetOrOpenDatasetCacheEntry(
      context, cache_key,
      [&]() {
        auto source_resolver = LanceCreateSourceResolver(context);
        auto *dataset = LanceOpenDatasetWithSourceSession(
            context, source_resolver, [&](void *session) {
              return OpenResolvedPathDataset(session, open_path, option_keys,
                                             option_values);
            });
        if (!dataset) {
          return shared_ptr<LanceDatasetCacheEntry>();
        }
        return make_shared_ptr<LanceDatasetCacheEntry>(
            LanceDatasetHandle(dataset), display_uri);
      },
      out_cache_hit);
}

shared_ptr<LanceDatasetCacheEntry>
LanceGetOrOpenDatasetEntry(ClientContext &context, const string &path,
                           bool *out_cache_hit) {
  string open_path;
  vector<string> option_keys, option_values;
  ResolveLanceStorageOptions(context, path, open_path, option_keys,
                             option_values);
  auto key = LanceBuildResolvedPathDatasetCacheKey(open_path, option_keys,
                                                   option_values);
  return GetOrOpenPathDataset(context, open_path, path, option_keys,
                              option_values, key, out_cache_hit);
}

shared_ptr<LanceDatasetCacheEntry> LanceGetOrOpenDatasetEntryInNamespace(
    ClientContext &context, const string &endpoint, const string &table_id,
    const string &bearer_token, const string &api_key, const string &delimiter,
    const string &headers_tsv, string &out_display_uri, bool *out_cache_hit) {
  ValidateLanceRestNamespaceStrings(endpoint, table_id, bearer_token, api_key,
                                    delimiter, headers_tsv);
  auto cache_key = LanceBuildNamespaceDatasetCacheKey(
      context, endpoint, table_id, bearer_token, api_key, delimiter,
      headers_tsv);
  // Namespace tables are cached by endpoint/table id rather than by physical
  // URI, so cache hits must be revalidated through the namespace: an external
  // drop/re-create can re-point the table to a new location, which a checkout
  // against the already-resolved handle would never observe. The re-describe
  // costs one namespace round trip per hit — the same order as the namespace
  // open path itself, which also starts with a describe.
  auto namespace_revalidate = [&](void *dataset, void **out_new_dataset,
                                  string &out_new_display_uri) -> int32_t {
    out_new_display_uri.clear();
    const char *bearer_ptr =
        bearer_token.empty() ? nullptr : bearer_token.c_str();
    const char *api_key_ptr = api_key.empty() ? nullptr : api_key.c_str();
    const char *delimiter_ptr = delimiter.empty() ? nullptr : delimiter.c_str();
    const char *headers_ptr =
        headers_tsv.empty() ? nullptr : headers_tsv.c_str();
    const char *uri_ptr = nullptr;
    int32_t rc = 0;
    // A moved namespace table needs a fresh source registry. Reusing the
    // cached dataset's registry would mutate state retained by old handles.
    auto source_resolver = LanceCreateSourceResolver(context);
    auto *reopened = LanceOpenDatasetWithSourceSession(
        context, source_resolver, [&](void *session) {
          rc = lance_dataset_namespace_checkout_latest_if_stale(
              dataset, endpoint.c_str(), table_id.c_str(), bearer_ptr,
              api_key_ptr, delimiter_ptr, headers_ptr, session, out_new_dataset,
              &uri_ptr);
          return rc == 0 ? *out_new_dataset : nullptr;
        });
    *out_new_dataset =
        LanceTakeDatasetWithUri(reopened, uri_ptr, out_new_display_uri);
    return rc;
  };
  auto entry = GetOrOpenDatasetCacheEntry(
      context, cache_key,
      [&]() {
        auto source_resolver = LanceCreateSourceResolver(context);
        string table_uri;
        auto *dataset = LanceOpenDatasetWithSourceSession(
            context, source_resolver, [&](void *session) {
              return OpenNamespaceDataset(session, endpoint, table_id,
                                          bearer_token, api_key, delimiter,
                                          headers_tsv, table_uri);
            });
        if (!dataset) {
          return shared_ptr<LanceDatasetCacheEntry>();
        }

        LanceDatasetHandle handle(dataset);
        if (table_uri.empty()) {
          table_uri = endpoint + "/" + table_id;
        }
        return make_shared_ptr<LanceDatasetCacheEntry>(std::move(handle),
                                                       std::move(table_uri));
      },
      out_cache_hit, namespace_revalidate);
  if (entry) {
    out_display_uri = entry->DisplayUri();
  } else {
    out_display_uri.clear();
  }
  return entry;
}

shared_ptr<LanceDatasetCacheEntry> LanceGetOrOpenDatasetEntryForTable(
    ClientContext &context, const LanceTableEntry &table,
    string &out_display_uri, bool *out_cache_hit) {
  if (table.IsHistorical()) {
    // A historical view is bound to the one version it opened; the cache only
    // tracks the latest.
    out_display_uri = table.HistoricalDataset()->DisplayUri();
    return table.HistoricalDataset();
  }
  out_display_uri = table.DatasetUri();
  if (!table.IsNamespaceBacked()) {
    auto entry =
        LanceGetOrOpenDatasetEntry(context, table.DatasetUri(), out_cache_hit);
    if (entry) {
      out_display_uri = entry->DisplayUri();
    }
    return entry;
  }

  auto &cfg = table.NamespaceConfig();
  if (cfg.IsDirectory()) {
    auto display_uri = LanceDirectoryNamespaceDatasetUri(cfg);
    auto cache_key = LanceBuildDirNamespaceDatasetCacheKey(cfg);
    auto entry = GetOrOpenDatasetCacheEntry(
        context, cache_key,
        [&]() {
          auto source_resolver = LanceCreateSourceResolver(context);
          string table_uri;
          auto *dataset = LanceOpenDatasetWithSourceSession(
              context, source_resolver, [&](void *session) {
                return LanceOpenDirectoryDataset(session, cfg.root,
                                                 cfg.table_id, cfg.option_keys,
                                                 cfg.option_values, table_uri);
              });
          if (!dataset) {
            return shared_ptr<LanceDatasetCacheEntry>();
          }
          LanceDatasetHandle handle(dataset);
          return make_shared_ptr<LanceDatasetCacheEntry>(
              std::move(handle), table_uri.empty()
                                     ? display_uri
                                     : LanceNormalizeS3Scheme(table_uri));
        },
        out_cache_hit);
    if (entry) {
      out_display_uri = entry->DisplayUri();
    } else {
      out_display_uri.clear();
    }
    return entry;
  }

  auto overrides = BuildNamespaceAuthOverrideOptions(cfg.bearer_token_override,
                                                     cfg.api_key_override);

  string bearer_token;
  string api_key;
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);
  return LanceGetOrOpenDatasetEntryInNamespace(
      context, cfg.endpoint, cfg.table_id, bearer_token, api_key, cfg.delimiter,
      cfg.headers_tsv, out_display_uri, out_cache_hit);
}

string LanceBuildDatasetCacheKeyForTable(ClientContext &context,
                                         const LanceTableEntry &table) {
  if (!table.IsNamespaceBacked()) {
    return LanceBuildPathDatasetCacheKey(context, table.DatasetUri());
  }

  auto &cfg = table.NamespaceConfig();
  if (cfg.IsDirectory()) {
    return LanceBuildDirNamespaceDatasetCacheKey(cfg);
  }

  auto overrides = BuildNamespaceAuthOverrideOptions(cfg.bearer_token_override,
                                                     cfg.api_key_override);
  string bearer_token;
  string api_key;
  ResolveLanceNamespaceAuth(context, cfg.endpoint, overrides, bearer_token,
                            api_key);
  return LanceBuildNamespaceDatasetCacheKey(context, cfg.endpoint, cfg.table_id,
                                            bearer_token, api_key,
                                            cfg.delimiter, cfg.headers_tsv);
}

static void *CheckoutNamedSnapshot(void *source, const string &reference,
                                   const string &uri) {
  if (reference.find('\0') != string::npos) {
    throw BinderException(
        "Lance snapshot references cannot contain a NUL byte");
  }
  void *snapshot = nullptr;
  if (lance_dataset_checkout_named_ref(source, reference.c_str(), &snapshot) <
      0) {
    auto error = LanceTakeCheckedError("Failed to open Lance snapshot");
    throw IOException("Failed to open snapshot '%s' of Lance dataset %s%s",
                      reference, uri, LanceFormatErrorSuffix(error));
  }
  return snapshot;
}

template <class OpenSource>
static shared_ptr<LanceDatasetCacheEntry>
GetNamedSnapshot(ClientContext &context, string key, const string &reference,
                 OpenSource open_source) {
  AppendCacheKeyPart(key, reference);
  auto state = GetOrCreateLanceDatasetCacheState(context);
  if (auto pinned =
          state->GetSnapshot(context.transaction.GetActiveQuery(), key)) {
    return pinned;
  }
  auto source = open_source();
  auto *snapshot =
      CheckoutNamedSnapshot(source->Handle(), reference, source->DisplayUri());
  auto pinned = make_shared_ptr<LanceDatasetCacheEntry>(
      LanceDatasetHandle(snapshot), source->DisplayUri());
  state->PinSnapshot(key, pinned);
  return pinned;
}

shared_ptr<LanceDatasetCacheEntry>
LanceGetNamedSnapshotForPath(ClientContext &context, const string &path,
                             const string &reference) {
  string open_path;
  vector<string> keys, values;
  ResolveLanceStorageOptions(context, path, open_path, keys, values);
  // Keep credentials from the requested URI when resolving a local alias.
  open_path = LanceStatementSnapshotPath(context, open_path);
  auto snapshot_key =
      LanceBuildSnapshotDatasetCacheKey(open_path, keys, values);
  return GetNamedSnapshot(context, snapshot_key, reference, [&] {
    auto source_key =
        LanceBuildResolvedPathDatasetCacheKey(open_path, keys, values);
    auto source = GetOrOpenPathDataset(context, open_path, open_path, keys,
                                       values, source_key, nullptr);
    if (!source) {
      throw IOException("Failed to open Lance dataset: " + path +
                        LanceFormatErrorSuffix());
    }
    return source;
  });
}

shared_ptr<LanceDatasetCacheEntry>
LanceGetNamedSnapshotForTable(ClientContext &context,
                              const LanceTableEntry &table,
                              const string &reference) {
  return GetNamedSnapshot(
      context, LanceBuildDatasetCacheKeyForTable(context, table), reference,
      [&] {
        string uri;
        auto source = LanceGetOrOpenDatasetEntryForTable(context, table, uri);
        if (!source) {
          throw IOException("Failed to open Lance dataset: " + uri +
                            LanceFormatErrorSuffix());
        }
        return source;
      });
}

shared_ptr<LanceDatasetCacheEntry> LanceGetDirectorySnapshot(
    ClientContext &context, const LanceNamespaceTableConfig &table,
    const string &binding_key, const string &resolved_root,
    const BoundAtClause &at, bool pinned_only) {
  auto reference = LanceTableEntry::NamedAtReference(at);
  auto version = reference ? 0 : LanceTableEntry::ParseNumericAtVersion(at);
  auto table_key = binding_key;
  AppendCacheKeyPart(table_key, table.table_id);
  auto key = "directory-version|" + table_key;
  AppendCacheKeyPart(key, reference ? *reference : to_string(version));
  auto state = GetOrCreateLanceDatasetCacheState(context);
  auto query = context.transaction.GetActiveQuery();
  auto pinned = state->GetSnapshot(query, key);
  if ((!reference && pinned) || (!pinned && pinned_only)) {
    return pinned;
  }

  auto open = [&]() -> shared_ptr<LanceDatasetCacheEntry> {
    string uri;
    auto *dataset = LanceOpenDatasetWithSourceSession(
        context, LanceCreateSourceResolver(context), [&](void *session) {
          return LanceOpenDirectoryDataset(session, resolved_root,
                                           table.table_id, table.option_keys,
                                           table.option_values, uri, version);
        });
    return dataset ? make_shared_ptr<LanceDatasetCacheEntry>(
                         LanceDatasetHandle(dataset), std::move(uri))
                   : nullptr;
  };
  if (reference) {
    auto source_key = "directory-source|" + table_key;
    auto attachment_key = LanceBuildDirNamespaceDatasetCacheKey(table);
    auto source = state->GetSnapshot(query, source_key);
    if (!source) {
      if (table.root == resolved_root) {
        source = state->StatementSource(attachment_key);
      }
      if (!source) {
        source = open();
      }
      if (!source) {
        return nullptr;
      }
      state->PinSnapshot(source_key, source);
    }
    // Ordinary and scalar timestamp bindings use the attached locator or the
    // URI returned by the directory namespace. Pin the live source for both.
    state->PinStatementSource(attachment_key, source);
    state->PinStatementSource(
        LanceBuildResolvedPathDatasetCacheKey(
            source->DisplayUri(), table.option_keys, table.option_values),
        source);
    if (pinned) {
      return pinned;
    }
    auto snapshot_key = LanceBuildSnapshotDatasetCacheKey(
        LanceStatementSnapshotPath(context, source->DisplayUri()),
        table.option_keys, table.option_values);
    pinned = GetNamedSnapshot(context, snapshot_key, *reference,
                              [&] { return source; });
  } else {
    pinned = open();
    if (!pinned) {
      return nullptr;
    }
  }
  state->PinSnapshot(key, pinned);
  return pinned;
}

string LanceRestVersionKey(ClientContext &context, const string &namespace_key,
                           const string &selector) {
  auto key = "rest-version|" + namespace_key;
  AppendCacheKeyPart(key, LanceNamespaceSecretsFingerprint(context));
  AppendCacheKeyPart(key, selector);
  return key;
}

shared_ptr<LanceDatasetCacheEntry>
LanceGetPinnedSnapshot(ClientContext &context, const string &key) {
  return GetOrCreateLanceDatasetCacheState(context)->GetSnapshot(
      context.transaction.GetActiveQuery(), key);
}

void LancePinSnapshot(ClientContext &context, const string &key,
                      shared_ptr<LanceDatasetCacheEntry> snapshot) {
  GetOrCreateLanceDatasetCacheState(context)->PinSnapshot(key,
                                                          std::move(snapshot));
}

string LanceFinishPublication(ClientContext &context, const string &cache_key,
                              int32_t status, const char *retry_hint) {
  // A failure can follow a successful manifest write. Never replay it.
  auto error = status == 0 ? LanceErrorSnapshot{} : LanceTakeError();
  string cleanup;
  try {
    LanceInvalidateDatasetCache(context, cache_key);
  } catch (const std::exception &ex) {
    ErrorData error(ex);
    if (error.Type() == ExceptionType::FATAL ||
        error.Type() == ExceptionType::INTERNAL) {
      throw;
    }
    cleanup = " (cache invalidation failed: " + error.Message() + ")";
  }
  if (status != 0) {
    auto message = LanceFormatErrorSuffix(error);
    if (error.code != LANCE_FFI_TAG_REJECTED) {
      message += ". Publication may have completed. ";
      message += retry_hint;
    }
    return message + cleanup;
  }
  return cleanup.empty() ? string() : " (publication succeeded)" + cleanup;
}

void LanceThrowPublicationError(ClientContext &context, const string &message) {
  try {
    context.BlockingInterruptCheck();
  } catch (const InterruptException &ex) {
    // Keep DuckDB's cancellation type and deadline message, but a caller
    // deciding whether to retry also needs the outcome of the write.
    throw InterruptException(ErrorData(ex).RawMessage() + " " + message);
  }
  throw IOException(message);
}

void LanceInvalidateDatasetCache(ClientContext &context,
                                 const string &cache_key) {
  auto state = context.registered_state->Get<LanceDatasetCacheState>(
      LANCE_DATASET_CACHE_STATE_KEY);
  if (state) {
    state->Invalidate(cache_key);
  }
}

void LanceInvalidateDatasetCacheForPath(ClientContext &context,
                                        const string &path) {
  LanceInvalidateDatasetCache(context,
                              LanceBuildPathDatasetCacheKey(context, path));
}

void LanceInvalidateDatasetCacheForTable(ClientContext &context,
                                         const LanceTableEntry &table) {
  LanceInvalidateDatasetCache(
      context, LanceBuildDatasetCacheKeyForTable(context, table));
}

} // namespace duckdb
