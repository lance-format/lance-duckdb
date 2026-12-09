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
  friend void LanceFenceTestCleanupArm(ClientContext &, const string &);
  friend void LanceFenceTestCleanupHold(ClientContext &, const string &);
  friend void LanceFenceTestWriterArrive(ClientContext &, const string &);
  friend void LanceFenceTestWriterDepart(ClientContext &, const string &);

  void ReserveWriter(const string &cache_key, bool authoritative,
                     const string &physical_uri);
  void ReserveCleanup(const string &cache_key, bool authoritative,
                      const string &physical_uri);
  void Release(const string &cache_key, bool cleanup, bool authoritative,
               const string &physical_uri);

  static bool IdentitiesConflict(const string &cleanup_uri,
                                 const string &writer_uri);

  mutex lock;
  // Cleanup is exclusive: a single destructive cleanup runs at a time. Its
  // physical identity is stored so a writer is only rejected when both sides
  // name the same dataset; an identity that cannot be proven fails closed.
  idx_t active_cleanups = 0;
  string active_cleanup_uri;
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
  // LANCE_FENCE_CLEANUP_HOLD: hold a destructive cleanup while writers reserve
  // the other side, so cleanup-first ordering is deterministic.
  bool test_hold_armed = false;
  bool test_writers_go = false;
  bool test_hold_completed = false;
  idx_t test_writer_arrivals = 0;
  idx_t test_writer_departures = 0;
  unordered_set<string> test_writer_identities;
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

// Deterministic cleanup-first ordering, enabled by
// LANCE_FENCE_CLEANUP_HOLD=<uri-marker>:<writer-count>. Arm before taking the
// cleanup ticket: writers reaching the marked datasets then wait until the
// ticket is held. Hold returns only after that many writers have reserved
// against the live ticket, from at least two distinct physical datasets.
// Only identities containing the marker participate; no-ops when unset.
void LanceFenceTestCleanupArm(ClientContext &context, const string &identity);
void LanceFenceTestCleanupHold(ClientContext &context, const string &identity);
void LanceFenceTestWriterArrive(ClientContext &context, const string &identity);
void LanceFenceTestWriterDepart(ClientContext &context, const string &identity);

} // namespace duckdb
