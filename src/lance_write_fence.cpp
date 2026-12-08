#include "lance_write_fence.hpp"

#include "duckdb/common/file_system.hpp"
#include "duckdb/common/string_util.hpp"

#include "lance_common.hpp"
#include "lance_dataset_cache.hpp"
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

// Object-store URLs are already absolute identities. Local paths need the same
// canonicalization DuckDB uses for file access, so two attachments with
// different spellings (or through a symlink) name one physical dataset.
static string NormalizeFenceUri(ClientContext &context, const string &uri) {
  auto normalized = LanceNormalizeS3Scheme(uri);
  if (normalized.find("://") != string::npos) {
    return normalized;
  }
  try {
    return FileSystem::GetFileSystem(context).CanonicalizePath(normalized);
  } catch (const std::exception &) {
    return normalized;
  }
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
  if (active_cleanups > 0) {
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
}

void LanceWriteFenceEntry::Release(const string &cache_key, bool cleanup,
                                   bool authoritative,
                                   const string &physical_uri) {
  lock_guard<mutex> guard(lock);
  if (cleanup) {
    active_cleanups--;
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
  return shared_ptr<LanceWriteFenceTicket>(
      new LanceWriteFenceTicket(GetOrCreateLanceWriteFence(context), cache_key,
                                false, authoritative, physical_uri));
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
