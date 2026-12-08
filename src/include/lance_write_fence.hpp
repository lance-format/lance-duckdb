#pragma once

#include "duckdb.hpp"
#include "duckdb/storage/object_cache.hpp"

#include <condition_variable>

namespace duckdb {

class LanceTableEntry;
struct LanceResolvedDataset;
class LanceWriteFenceEntry;

// Keeps one side of the fence reserved for as long as it is alive. The
// destructor releases the reservation, so an aborted pipeline or a failed
// COMMIT cannot leave a dataset permanently blocked.
class LanceWriteFenceTicket {
public:
  ~LanceWriteFenceTicket();

  LanceWriteFenceTicket(const LanceWriteFenceTicket &) = delete;
  LanceWriteFenceTicket &operator=(const LanceWriteFenceTicket &) = delete;

private:
  friend shared_ptr<LanceWriteFenceTicket>
  LanceAcquireWriteTicket(ClientContext &, const string &, bool,
                          const string &);
  friend shared_ptr<LanceWriteFenceTicket>
  LanceAcquireCleanupTicket(ClientContext &, const string &, bool,
                            const string &);
  LanceWriteFenceTicket(shared_ptr<LanceWriteFenceEntry> fence_p, string key_p,
                        bool cleanup_p, bool authoritative_p,
                        string physical_uri_p);

  shared_ptr<LanceWriteFenceEntry> fence;
  string key;
  bool cleanup;
  bool authoritative;
  // Secret-, credentials- and spelling-independent identity of the physical
  // dataset. Empty when it cannot be determined locally (REST namespace),
  // which makes the fence fail closed.
  string physical_uri;
};

using LanceWriteTicketPtr = shared_ptr<LanceWriteFenceTicket>;

// Shared by every connection of a database instance through ObjectCache.
// `writers` is keyed by canonical dataset cache keys; `physical_writers` is a
// second, independent identity so two bindings of the same dataset with
// different spellings or secret snapshots still conflict.
class LanceWriteFenceEntry final : public ObjectCacheEntry {
public:
  static string ObjectType();
  string GetObjectType() override;
  optional_idx GetEstimatedCacheMemory() const override;

private:
  friend class LanceWriteFenceTicket;
  friend void LanceFenceTestWriterWindow(ClientContext &, const string &);
  friend void LanceFenceTestCleanupArrive(ClientContext &, const string &);

  void ReserveWriter(const string &cache_key, bool authoritative,
                     const string &physical_uri);
  void ReserveCleanup(const string &cache_key, bool authoritative,
                      const string &physical_uri);
  void Release(const string &cache_key, bool cleanup, bool authoritative,
               const string &physical_uri);

  mutex lock;
  // Cleanup is exclusive: a single destructive cleanup runs at a time. A
  // writer is blocked by any cleanup in flight, because a path-spelled
  // cleanup target may alias a dataset that a writer knows by another key.
  idx_t active_cleanups = 0;
  // A writer whose key was built from a path spelling has no catalog identity:
  // its key may disagree with a namespace or secret-scoped cleanup key for the
  // same physical dataset. Authoritative cleanup fails closed against these.
  idx_t path_writers = 0;
  idx_t unknown_identity_writers = 0;
  unordered_map<string, idx_t> writers;
  unordered_map<string, idx_t> physical_writers;

  // Test-only deterministic ordering of the two pre-publication windows. Kept
  // under a separate mutex so ReserveCleanup can notify a waiting writer while
  // still holding `lock`. Enabled only by LANCE_FENCE_TEST_BARRIER.
  mutex test_lock;
  std::condition_variable test_cv;
  idx_t test_windows_opened = 0;
  idx_t test_conflicts = 0;
  idx_t test_arrivals = 0;
  idx_t test_open_windows = 0;
  void NotifyTestConflict(const string &identity);
};

shared_ptr<LanceWriteFenceEntry>
GetOrCreateLanceWriteFence(ClientContext &context);

// Physical identity of the dataset behind a catalog table, a maintenance
// target or a path spelling. Empty means unknown (REST namespace).
string LanceFencePhysicalUriForTable(ClientContext &context,
                                     const LanceTableEntry &table);
string LanceFencePhysicalUriForResolved(ClientContext &context,
                                        const LanceResolvedDataset &target);
string LanceFencePhysicalUriForPath(ClientContext &context, const string &path);

// Reserve a writer for `cache_key` before its first external file write and
// keep the ticket until the write's manifest has been published.
// `authoritative` says the key came from a catalog table, so it is the same
// identity a table-bound cleanup uses; a path-derived key stays untrusted.
LanceWriteTicketPtr LanceAcquireWriteTicket(ClientContext &context,
                                            const string &cache_key,
                                            bool authoritative,
                                            const string &physical_uri);

// Reserve destructive cleanup for its whole execution. `authoritative` says
// the target was bound to a catalog table, so its key is the same identity
// writers use; an unknown (path-only) identity is checked against all writers.
// Any path-derived or unknown-identity writer also forces a table-bound
// cleanup to fail closed.
LanceWriteTicketPtr LanceAcquireCleanupTicket(ClientContext &context,
                                              const string &cache_key,
                                              bool authoritative,
                                              const string &physical_uri);

// Deterministic ordering for sqllogictest, enabled by
// LANCE_FENCE_TEST_BARRIER=<uri-marker>:<window-count>. A writer announces a
// pre-publication window and waits for one destructive cleanup to be rejected;
// each cleanup waits for its own window generation. Both calls are no-ops when
// the variable is unset and affect only identities containing the marker.
void LanceFenceTestWriterWindow(ClientContext &context, const string &identity);
void LanceFenceTestCleanupArrive(ClientContext &context,
                                 const string &identity);

} // namespace duckdb
