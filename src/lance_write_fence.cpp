#include "lance_write_fence.hpp"

#include "duckdb/common/file_system.hpp"
#include "duckdb/common/string_util.hpp"

#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
#include "lance_ffi.hpp"
#include "lance_resolver.hpp"
#include "lance_table_entry.hpp"

#include <chrono>
#include <cstdlib>

namespace duckdb {

static constexpr const char *LANCE_WRITE_FENCE_CACHE_KEY =
    "lance.write_fence.v1";

string LanceWriteFenceEntry::ObjectType() { return "lance_write_fence"; }

string LanceWriteFenceEntry::GetObjectType() { return ObjectType(); }

optional_idx LanceWriteFenceEntry::GetEstimatedCacheMemory() const {
  return optional_idx{};
}

shared_ptr<LanceWriteFenceEntry>
GetOrCreateLanceWriteFence(ClientContext &context) {
  return ObjectCache::GetObjectCache(context).GetOrCreate<LanceWriteFenceEntry>(
      LANCE_WRITE_FENCE_CACHE_KEY);
}

// The barrier is scoped to one test dataset via a marker in the physical URI,
// and to an exact number of windows, so no other test or dataset is paused.
static bool LanceFenceTestBarrier(const string &identity, idx_t &expected) {
  const char *env = std::getenv("LANCE_FENCE_TEST_BARRIER");
  if (!env || !*env) {
    return false;
  }
  string spec(env);
  auto sep = spec.rfind(':');
  if (sep == string::npos) {
    return false;
  }
  auto marker = spec.substr(0, sep);
  if (marker.empty() || !StringUtil::Contains(identity, marker)) {
    return false;
  }
  try {
    expected = std::stoull(spec.substr(sep + 1));
  } catch (const std::exception &) {
    return false;
  }
  return expected > 0;
}

void LanceFenceTestWriterWindow(ClientContext &context,
                                const string &identity) {
  idx_t expected;
  if (!LanceFenceTestBarrier(identity, expected)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  unique_lock<mutex> guard(fence->test_lock);
  if (fence->test_windows_opened >= expected) {
    return;
  }
  auto generation = ++fence->test_windows_opened;
  fence->test_open_windows++;
  fence->test_cv.notify_all();
  bool conflicted =
      fence->test_cv.wait_for(guard, std::chrono::seconds(15), [&] {
        return fence->test_conflicts >= generation;
      });
  fence->test_open_windows--;
  if (!conflicted) {
    throw InternalException("fence test barrier: no destructive cleanup was "
                            "attempted in a pre-publication window");
  }
}

void LanceFenceTestCleanupArrive(ClientContext &context,
                                 const string &identity) {
  idx_t expected;
  if (!LanceFenceTestBarrier(identity, expected)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  unique_lock<mutex> guard(fence->test_lock);
  if (fence->test_windows_opened >= expected ||
      fence->test_arrivals >= expected) {
    return;
  }
  // Each cleanup claims exactly one window generation, so the ordering does
  // not depend on which concurrentloop thread starts first. Surplus cleanups
  // run normally after both windows have been observed.
  auto generation = fence->test_arrivals++;
  fence->test_cv.wait_for(guard, std::chrono::seconds(15), [&] {
    return fence->test_windows_opened > generation;
  });
}

// Only a cleanup on an identity carrying the marker arms the barrier, so
// setting the variable in CI cannot pause unrelated tests. Once armed, every
// writer of that database instance participates, letting the test prove that
// a second, differently spelled dataset is not excluded by the cleanup.
static bool ParseLanceFenceTestHold(string &marker, idx_t &expected) {
  const char *env = std::getenv("LANCE_FENCE_CLEANUP_HOLD");
  if (!env || !*env) {
    return false;
  }
  string spec(env);
  auto sep = spec.rfind(':');
  if (sep == string::npos) {
    return false;
  }
  marker = spec.substr(0, sep);
  if (marker.empty()) {
    return false;
  }
  try {
    expected = std::stoull(spec.substr(sep + 1));
  } catch (const std::exception &) {
    return false;
  }
  return expected > 0;
}

void LanceFenceTestCleanupArm(ClientContext &context, const string &identity) {
  string marker;
  idx_t expected;
  if (!ParseLanceFenceTestHold(marker, expected) ||
      !StringUtil::Contains(identity, marker)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  lock_guard<mutex> guard(fence->test_lock);
  if (!fence->test_hold_completed) {
    fence->test_hold_armed = true;
  }
}

void LanceFenceTestCleanupHold(ClientContext &context, const string &identity) {
  string marker;
  idx_t expected;
  if (!ParseLanceFenceTestHold(marker, expected) ||
      !StringUtil::Contains(identity, marker)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  unique_lock<mutex> guard(fence->test_lock);
  if (fence->test_hold_completed || !fence->test_hold_armed) {
    return;
  }
  // The ticket is already reserved. Release the writers that had to wait for
  // this point, then keep the ticket until enough of both datasets' writers
  // have made their reservation decision against it.
  fence->test_writers_go = true;
  fence->test_cv.notify_all();
  bool covered = fence->test_cv.wait_for(guard, std::chrono::seconds(15), [&] {
    return fence->test_writer_departures >= expected &&
           fence->test_writer_identities.size() >= 2;
  });
  fence->test_writers_go = false;
  fence->test_hold_completed = true;
  fence->test_cv.notify_all();
  if (!covered) {
    throw InternalException("fence test hold: writers did not reserve while "
                            "destructive cleanup held its ticket");
  }
}

void LanceFenceTestWriterArrive(ClientContext &context,
                                const string &identity) {
  string marker;
  idx_t expected;
  if (!ParseLanceFenceTestHold(marker, expected)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  unique_lock<mutex> guard(fence->test_lock);
  // Setup writes before any cleanup and every test without an armed cleanup
  // are unaffected: the barrier is armed at the start of the cleanup path.
  if (fence->test_hold_completed || !fence->test_hold_armed) {
    return;
  }
  fence->test_writer_arrivals++;
  fence->test_writer_identities.insert(identity);
  fence->test_cv.notify_all();
  if (!fence->test_cv.wait_for(guard, std::chrono::seconds(15), [&] {
        return fence->test_writers_go || fence->test_hold_completed;
      })) {
    throw InternalException("fence test hold: cleanup did not reserve its "
                            "ticket before the writers");
  }
}

void LanceFenceTestWriterDepart(ClientContext &context,
                                const string &identity) {
  (void)identity;
  string marker;
  idx_t expected;
  if (!ParseLanceFenceTestHold(marker, expected)) {
    return;
  }
  auto fence = GetOrCreateLanceWriteFence(context);
  lock_guard<mutex> guard(fence->test_lock);
  if (fence->test_hold_armed && !fence->test_hold_completed) {
    fence->test_writer_departures++;
  }
  fence->test_cv.notify_all();
}

bool LanceWriteFenceEntry::IdentitiesConflict(const string &cleanup_uri,
                                              const string &writer_uri) {
  // The canonical physical URI is credentials-, spelling- and
  // attachment-independent, so it decides equivalence in both directions.
  // An identity that cannot be proven (REST namespace, object store) excludes
  // every writer rather than trusting a cache key.
  return cleanup_uri.empty() || writer_uri.empty() || cleanup_uri == writer_uri;
}

void LanceWriteFenceEntry::NotifyTestConflict(const string &identity) {
  idx_t expected;
  if (!LanceFenceTestBarrier(identity, expected)) {
    return;
  }
  lock_guard<mutex> guard(test_lock);
  if (test_open_windows > 0 && test_conflicts < test_windows_opened &&
      test_conflicts < expected) {
    test_conflicts++;
  }
  test_cv.notify_all();
}

// Use Lance's own local URI equivalence: uri_to_url -> to_file_path ->
// canonicalize, the same identity the directory namespace uses for statement
// snapshots. A plain path, file://, .. components and symlinks name one
// dataset. Object-store spellings cannot be proven equivalent without the
// storage options that select their provider, so they stay unknown: both
// directions then fall back to instance-wide exclusion.
static string NormalizeFenceUri(ClientContext &context, const string &uri) {
  (void)context;
  auto normalized = LanceNormalizeS3Scheme(uri);
  bool local = normalized.find("://") == string::npos ||
               StringUtil::StartsWith(normalized, "file:");
  if (!local) {
    return {};
  }
  unique_ptr<const char, decltype(&lance_free_string)> value(
      lance_directory_snapshot_root(normalized.c_str(), true),
      lance_free_string);
  if (!value) {
    LanceTakeCheckedError("Failed to resolve Lance write fence identity");
    return {};
  }
  return value.get();
}

string LanceFencePhysicalUriForTable(ClientContext &context,
                                     const LanceTableEntry &table) {
  if (!table.IsNamespaceBacked()) {
    return NormalizeFenceUri(context, table.DatasetUri());
  }
  auto &cfg = table.NamespaceConfig();
  if (cfg.IsDirectory()) {
    return NormalizeFenceUri(context, LanceDirectoryNamespaceDatasetUri(cfg));
  }
  // A REST table's physical location is only known after a namespace
  // describe. An empty identity makes the fence fail closed instead of
  // trusting a cache key that varies with endpoint spelling and secrets.
  return {};
}

string LanceFencePhysicalUriForResolved(ClientContext &context,
                                        const LanceResolvedDataset &target) {
  if (target.table) {
    return LanceFencePhysicalUriForTable(context, *target.table);
  }
  return LanceFencePhysicalUriForPath(context, target.path);
}

string LanceFencePhysicalUriForPath(ClientContext &context,
                                    const string &path) {
  return NormalizeFenceUri(context, path);
}

LanceWriteFenceTicket::LanceWriteFenceTicket(
    shared_ptr<LanceWriteFenceEntry> fence_p, string key_p, bool cleanup_p,
    bool authoritative_p, string physical_uri_p)
    : fence(std::move(fence_p)), key(std::move(key_p)), cleanup(cleanup_p),
      authoritative(authoritative_p), physical_uri(std::move(physical_uri_p)) {
  if (cleanup) {
    fence->ReserveCleanup(key, authoritative, physical_uri);
  } else {
    fence->ReserveWriter(key, authoritative, physical_uri);
  }
}

LanceWriteFenceTicket::~LanceWriteFenceTicket() {
  if (fence) {
    fence->Release(key, cleanup, authoritative, physical_uri);
  }
}

void LanceWriteFenceEntry::ReserveWriter(const string &cache_key,
                                         bool authoritative,
                                         const string &physical_uri) {
  lock_guard<mutex> guard(lock);
  if (active_cleanups > 0 &&
      IdentitiesConflict(active_cleanup_uri, physical_uri)) {
    throw InvalidInputException("A Lance write cannot start while "
                                "delete_unverified cleanup is running");
  }
  if (!authoritative) {
    path_writers++;
  }
  if (physical_uri.empty()) {
    unknown_identity_writers++;
  } else {
    physical_writers[physical_uri]++;
  }
  writers[cache_key]++;
}

void LanceWriteFenceEntry::ReserveCleanup(const string &cache_key,
                                          bool authoritative,
                                          const string &physical_uri) {
  lock_guard<mutex> guard(lock);
  if (active_cleanups > 0) {
    throw InvalidInputException(
        "delete_unverified cleanup is already running on this database");
  }
  auto it = writers.find(cache_key);
  bool conflict = authoritative ? ((it != writers.end() && it->second > 0) ||
                                   path_writers > 0)
                                : !writers.empty();
  if (!conflict) {
    if (physical_uri.empty()) {
      // Unknown target identity: any writer may be on this dataset.
      conflict = !writers.empty();
    } else {
      auto physical = physical_writers.find(physical_uri);
      conflict = (physical != physical_writers.end() && physical->second > 0) ||
                 unknown_identity_writers > 0;
    }
  }
  if (conflict) {
    NotifyTestConflict(physical_uri);
    // Keep the #410 contract: the rejection aborts the transaction it runs in.
    throw InvalidInputException(
        "delete_unverified cannot run while a transaction has uncommitted "
        "Lance writes");
  }
  active_cleanups++;
  active_cleanup_uri = physical_uri;
}

void LanceWriteFenceEntry::Release(const string &cache_key, bool cleanup,
                                   bool authoritative,
                                   const string &physical_uri) {
  lock_guard<mutex> guard(lock);
  if (cleanup) {
    active_cleanups--;
    if (active_cleanups == 0) {
      active_cleanup_uri.clear();
    }
    return;
  }
  if (!authoritative) {
    path_writers--;
  }
  if (physical_uri.empty()) {
    unknown_identity_writers--;
  } else {
    auto physical = physical_writers.find(physical_uri);
    if (physical != physical_writers.end() && --physical->second == 0) {
      physical_writers.erase(physical);
    }
  }
  auto it = writers.find(cache_key);
  if (it != writers.end() && --it->second == 0) {
    writers.erase(it);
  }
}

LanceWriteTicketPtr LanceAcquireWriteTicket(ClientContext &context,
                                            const string &cache_key,
                                            bool authoritative,
                                            const string &physical_uri) {
  auto identity = physical_uri.empty() ? cache_key : physical_uri;
  LanceFenceTestWriterArrive(context, identity);
  try {
    auto ticket = shared_ptr<LanceWriteFenceTicket>(new LanceWriteFenceTicket(
        GetOrCreateLanceWriteFence(context), cache_key, false, authoritative,
        physical_uri));
    LanceFenceTestWriterDepart(context, identity);
    return ticket;
  } catch (...) {
    LanceFenceTestWriterDepart(context, identity);
    throw;
  }
}

LanceWriteTicketPtr LanceAcquireCleanupTicket(ClientContext &context,
                                              const string &cache_key,
                                              bool authoritative,
                                              const string &physical_uri) {
  return shared_ptr<LanceWriteFenceTicket>(
      new LanceWriteFenceTicket(GetOrCreateLanceWriteFence(context), cache_key,
                                true, authoritative, physical_uri));
}

} // namespace duckdb
