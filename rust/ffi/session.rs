use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use lance::dataset::{DEFAULT_INDEX_CACHE_SIZE, DEFAULT_METADATA_CACHE_SIZE};
use lance::session::{CacheSpec, Session};
use lance_core::cache::{CacheBackend, QuickCacheBackend, QuickCacheShardPolicy};

use crate::error::{clear_last_error, set_last_error, ErrorCode};

use super::source_resolver::{create_source_session, SourceResolverCallbacks};
use super::types::SessionHandle;
use super::util::{optional_session_handle, u64_to_usize, FfiError, FfiResult};

static DATASET_OPEN_COUNT: AtomicU64 = AtomicU64::new(0);
static NAMESPACE_DESCRIBE_COUNT: AtomicU64 = AtomicU64::new(0);
static COMMIT_COUNT: AtomicU64 = AtomicU64::new(0);

/// The debug counters above are process-global, so unit tests that either
/// assert on them or mutate them (e.g. by opening datasets through the FFI)
/// must be serialized against each other to stay deterministic under the
/// parallel test runner.
#[cfg(test)]
pub(crate) fn debug_counter_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // A poisoned lock only means another test failed while holding it; the
    // guarded state is just the counters, so continuing is safe.
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LanceSessionStats {
    pub size_bytes: u64,
    pub approx_num_items: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LanceDebugCounters {
    pub dataset_open_count: u64,
    pub namespace_describe_count: u64,
    pub commit_count: u64,
}

pub(crate) fn record_dataset_open() {
    DATASET_OPEN_COUNT.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_namespace_describe() {
    NAMESPACE_DESCRIBE_COUNT.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_commit() {
    COMMIT_COUNT.fetch_add(1, Ordering::Relaxed);
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_session(
    index_cache_size_bytes: u64,
    metadata_cache_size_bytes: u64,
) -> *mut c_void {
    match create_session_inner(index_cache_size_bytes, metadata_cache_size_bytes) {
        Ok(handle) => {
            clear_last_error();
            Box::into_raw(Box::new(handle)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

fn create_session_inner(
    index_cache_size_bytes: u64,
    metadata_cache_size_bytes: u64,
) -> FfiResult<SessionHandle> {
    let (index_cache_size_bytes, metadata_cache_size_bytes) =
        if index_cache_size_bytes == 0 && metadata_cache_size_bytes == 0 {
            (DEFAULT_INDEX_CACHE_SIZE, DEFAULT_METADATA_CACHE_SIZE)
        } else {
            (
                u64_to_usize(index_cache_size_bytes, "index_cache_size_bytes")?,
                u64_to_usize(metadata_cache_size_bytes, "metadata_cache_size_bytes")?,
            )
        };
    let index_cache: Arc<dyn CacheBackend> = Arc::new(QuickCacheBackend::with_shard_policy(
        index_cache_size_bytes,
        QuickCacheShardPolicy::Single,
    ));
    let metadata_cache: Arc<dyn CacheBackend> = Arc::new(QuickCacheBackend::with_shard_policy(
        metadata_cache_size_bytes,
        QuickCacheShardPolicy::Recommended,
    ));
    let session = Arc::new(Session::with_cache_backends(
        CacheSpec::Backend(index_cache.clone()),
        CacheSpec::Backend(metadata_cache.clone()),
        Default::default(),
    ));
    Ok(SessionHandle {
        session,
        index_cache,
        metadata_cache,
        source_resolution: None,
        clear_caches_on_close: true,
    })
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_source_session(
    parent_session: *mut c_void,
    callbacks: *const SourceResolverCallbacks,
) -> *mut c_void {
    if callbacks.is_null() {
        set_last_error(
            ErrorCode::InvalidArgument,
            "source resolver callbacks is null",
        );
        return ptr::null_mut();
    }
    // SAFETY: the caller transfers ownership of this table on every path.
    // Read it before validating the parent so early returns also destroy it.
    let callbacks = unsafe { ptr::read(callbacks) };
    #[cfg(lance_ffi_fault)]
    super::fault::hit(2);
    let result = (|| {
        if parent_session.is_null() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "parent session is null",
            ));
        }
        // SAFETY: the caller keeps the parent session alive for this call.
        let parent = unsafe { &*(parent_session as *const SessionHandle) };
        create_source_session(parent, callbacks)
            .map_err(|message| FfiError::new(ErrorCode::Runtime, message))
    })();
    match result {
        Ok(handle) => {
            clear_last_error();
            Box::into_raw(Box::new(handle)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

fn clear_session_caches(handle: &SessionHandle) {
    // Skip during process teardown: a C++ static destructor can close a session after
    // this thread's TLS is destroyed, and `block_on` would then panic inside tokio's
    // context thread-local and wedge shutdown. The caches die with the process anyway.
    if let Err(err) = tokio::runtime::Handle::try_current() {
        if err.is_thread_local_destroyed() {
            return;
        }
    }
    if let Some(runtime) = crate::runtime::initialized_runtime() {
        runtime.block_on(async {
            handle.index_cache.clear().await;
            handle.metadata_cache.clear().await;
        });
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_close_session(session: *mut c_void) {
    if !session.is_null() {
        let handle = unsafe { Box::from_raw(session as *mut SessionHandle) };
        if handle.clear_caches_on_close {
            clear_session_caches(&handle);
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_session_get_stats(
    session: *mut c_void,
    out_stats: *mut LanceSessionStats,
) -> i32 {
    if !out_stats.is_null() {
        unsafe {
            std::ptr::write_unaligned(out_stats, LanceSessionStats::default());
        }
    }

    match session_get_stats_inner(session) {
        Ok(stats) => {
            clear_last_error();
            if !out_stats.is_null() {
                unsafe {
                    std::ptr::write_unaligned(out_stats, stats);
                }
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn session_get_stats_inner(session: *mut c_void) -> FfiResult<LanceSessionStats> {
    let Some(session) = (unsafe { optional_session_handle(session)? }) else {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "session is null"));
    };
    Ok(LanceSessionStats {
        size_bytes: session.size_bytes(),
        approx_num_items: session.approx_num_items() as u64,
    })
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_debug_get_counters(out_counters: *mut LanceDebugCounters) -> i32 {
    if out_counters.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_counters is null");
        return -1;
    }

    clear_last_error();
    let counters = LanceDebugCounters {
        dataset_open_count: DATASET_OPEN_COUNT.load(Ordering::Relaxed),
        namespace_describe_count: NAMESPACE_DESCRIBE_COUNT.load(Ordering::Relaxed),
        commit_count: COMMIT_COUNT.load(Ordering::Relaxed),
    };
    unsafe {
        std::ptr::write_unaligned(out_counters, counters);
    }
    0
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(fail_stop)]
pub unsafe extern "C" fn lance_debug_reset_counters() {
    DATASET_OPEN_COUNT.store(0, Ordering::Relaxed);
    NAMESPACE_DESCRIBE_COUNT.store(0, Ordering::Relaxed);
    COMMIT_COUNT.store(0, Ordering::Relaxed);
    clear_last_error();
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::fs;
    use std::sync::Arc;

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use lance::dataset::WriteParams;
    use lance::Dataset;

    use crate::runtime;

    use super::super::dataset::{lance_close_dataset, lance_open_dataset_with_session};
    use super::*;

    #[test]
    fn test_create_session_uses_quick_cache_for_index_and_metadata() {
        let handle = create_session_inner(0, 0).unwrap();
        assert_eq!(
            handle.index_cache.diagnostics().kind,
            lance_core::cache::CacheBackendKind::Quick
        );
        assert_eq!(
            handle.metadata_cache.diagnostics().kind,
            lance_core::cache::CacheBackendKind::Quick
        );
    }

    #[test]
    fn test_create_session_and_get_stats() {
        unsafe {
            let session = lance_create_session(0, 0);
            assert!(!session.is_null());

            let mut stats = LanceSessionStats::default();
            assert_eq!(lance_session_get_stats(session, &mut stats), 0);
            assert_eq!(stats.approx_num_items, 0);

            lance_close_session(session);
        }
    }

    #[test]
    fn test_open_dataset_with_session_records_debug_counters() {
        let _counter_guard = debug_counter_test_lock();
        let dataset_dir =
            std::env::temp_dir().join(format!("ffi-session-{}", rand::random::<u64>()));
        let uri = dataset_dir.to_string_lossy().to_string();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);

        unsafe {
            lance_debug_reset_counters();
            let session = lance_create_session(0, 0);
            assert!(!session.is_null());

            runtime::block_on(Dataset::write(reader, &uri, Some(WriteParams::default())))
                .unwrap()
                .unwrap();

            let uri_c = CString::new(uri.clone()).unwrap();
            let first = lance_open_dataset_with_session(uri_c.as_ptr(), session);
            assert!(!first.is_null());
            lance_close_dataset(first);

            let second = lance_open_dataset_with_session(uri_c.as_ptr(), session);
            assert!(!second.is_null());
            lance_close_dataset(second);

            let mut counters = LanceDebugCounters::default();
            assert_eq!(lance_debug_get_counters(&mut counters), 0);
            assert_eq!(counters.dataset_open_count, 2);

            let mut stats = LanceSessionStats::default();
            assert_eq!(lance_session_get_stats(session, &mut stats), 0);

            lance_close_session(session);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }
}
