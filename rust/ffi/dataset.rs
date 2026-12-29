use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema};
use futures::stream::FuturesOrdered;
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::refs::Ref;
use lance::dataset::statistics::DatasetStatisticsExt;

use crate::constants::{
    ROW_ADDR_COLUMN, ROW_CREATED_AT_VERSION_COLUMN, ROW_ID_COLUMN,
    ROW_LAST_UPDATED_AT_VERSION_COLUMN,
};
use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;

use super::session::record_dataset_open;
use super::source_resolver::activate_source_resolution_for_session;
use super::types::DatasetHandle;
use super::util::{
    cstr_to_str, dataset_handle, optional_session_handle, slice_from_ptr, FfiError, FfiResult,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LanceFieldStats {
    pub field_id: u32,
    pub bytes_on_disk: u64,
}

/// Manifest string of the legacy (V1) data storage format.
const LEGACY_FILE_FORMAT_VERSION: &str = "0.1";

/// Whether Lance can scan physical row ranges (`FragmentSlice`) of this
/// dataset's fragments. Lance rejects them on legacy (V1) storage.
pub(super) fn supports_fragment_slices(dataset: &lance::Dataset) -> bool {
    dataset
        .manifest
        .data_storage_format
        .lance_file_format()
        .to_manifest_string()
        != LEGACY_FILE_FORMAT_VERSION
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LanceFragmentStats {
    pub fragment_id: u64,
    /// Number of rows in the fragment. `-1` means unknown.
    pub num_rows: i64,
    /// Physical row slots, deleted rows included. `-1` means unknown or that the
    /// dataset's storage format cannot scan a fragment in physical slices.
    pub physical_rows: i64,
    /// Sum of known data file sizes in bytes. Missing/unknown sizes are treated as 0.
    pub bytes_on_disk: u64,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset(path: *const c_char) -> *mut c_void {
    match open_dataset_inner(path, ptr::null_mut()) {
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

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_with_session(
    path: *const c_char,
    session: *mut c_void,
) -> *mut c_void {
    match open_dataset_inner(path, session) {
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

fn open_dataset_inner(path: *const c_char, session: *mut c_void) -> FfiResult<DatasetHandle> {
    let session_ptr = session;
    let path_str = unsafe { cstr_to_str(path, "path")? };
    let session = unsafe { optional_session_handle(session)? };
    let dataset = match runtime::block_on(async {
        let mut builder = DatasetBuilder::from_uri(path_str);
        if let Some(session) = session {
            builder = builder.with_session(session.clone());
        }
        builder.load().await
    }) {
        Ok(Ok(ds)) => Arc::new(ds),
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetOpen,
                format!("dataset open '{path_str}': {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };
    unsafe {
        activate_source_resolution_for_session(session_ptr, &dataset);
    }
    record_dataset_open();
    Ok(DatasetHandle::new(dataset))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_with_storage_options(
    path: *const c_char,
    option_keys: *const *const c_char,
    option_values: *const *const c_char,
    options_len: usize,
) -> *mut c_void {
    match open_dataset_with_storage_options_inner(
        path,
        option_keys,
        option_values,
        options_len,
        ptr::null_mut(),
        None,
    ) {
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

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_with_storage_options_and_session(
    path: *const c_char,
    option_keys: *const *const c_char,
    option_values: *const *const c_char,
    options_len: usize,
    session: *mut c_void,
) -> *mut c_void {
    match open_dataset_with_storage_options_inner(
        path,
        option_keys,
        option_values,
        options_len,
        session,
        None,
    ) {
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

/// Open a dataset checked out at an explicit version.
///
/// `has_version` distinguishes "latest" from a real version number so callers
/// never need to reserve a sentinel version value.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_with_storage_options_and_version(
    path: *const c_char,
    option_keys: *const *const c_char,
    option_values: *const *const c_char,
    options_len: usize,
    session: *mut c_void,
    has_version: u8,
    version: u64,
) -> *mut c_void {
    let requested_version = if has_version != 0 {
        Some(version)
    } else {
        None
    };
    match open_dataset_with_storage_options_inner(
        path,
        option_keys,
        option_values,
        options_len,
        session,
        requested_version,
    ) {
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

fn open_dataset_with_storage_options_inner(
    path: *const c_char,
    option_keys: *const *const c_char,
    option_values: *const *const c_char,
    options_len: usize,
    session: *mut c_void,
    version: Option<u64>,
) -> FfiResult<DatasetHandle> {
    let session_ptr = session;
    let path_str = unsafe { cstr_to_str(path, "path")? };
    let session = unsafe { optional_session_handle(session)? };

    if options_len > 0 && (option_keys.is_null() || option_values.is_null()) {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "option_keys/option_values is null with non-zero length",
        ));
    }

    let keys = if options_len == 0 {
        &[][..]
    } else {
        unsafe { slice_from_ptr(option_keys, options_len, "option_keys")? }
    };
    let values = if options_len == 0 {
        &[][..]
    } else {
        unsafe { slice_from_ptr(option_values, options_len, "option_values")? }
    };

    let mut storage_options = HashMap::<String, String>::new();
    for (idx, (&key_ptr, &val_ptr)) in keys.iter().zip(values.iter()).enumerate() {
        if key_ptr.is_null() || val_ptr.is_null() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                format!("option key/value is null at index {idx}"),
            ));
        }
        let key = unsafe { CStr::from_ptr(key_ptr) }.to_str().map_err(|err| {
            FfiError::new(ErrorCode::Utf8, format!("option_keys[{idx}] utf8: {err}"))
        })?;
        let value = unsafe { CStr::from_ptr(val_ptr) }.to_str().map_err(|err| {
            FfiError::new(ErrorCode::Utf8, format!("option_values[{idx}] utf8: {err}"))
        })?;
        storage_options.insert(key.to_string(), value.to_string());
    }

    let dataset = match runtime::block_on(async {
        let mut builder = DatasetBuilder::from_uri(path_str).with_storage_options(storage_options);
        if let Some(version) = version {
            builder = builder.with_version(version);
        }
        if let Some(session) = session {
            builder = builder.with_session(session);
        }
        builder.load().await
    }) {
        Ok(Ok(ds)) => Arc::new(ds),
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetOpen,
                format!("dataset open '{path_str}': {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    unsafe {
        activate_source_resolution_for_session(session_ptr, &dataset);
    }
    record_dataset_open();
    Ok(DatasetHandle::new(dataset))
}

/// Report the version the dataset handle is pinned to.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_version(dataset: *mut c_void, out_version: *mut u64) -> i32 {
    if out_version.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_version must not be null");
        return -1;
    }
    match unsafe { dataset_handle(dataset) } {
        Ok(handle) => {
            clear_last_error();
            unsafe {
                *out_version = handle.dataset.manifest.version;
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

struct TimestampCutoff {
    seconds: i64,
    nanos: u32,
}

impl TimestampCutoff {
    fn new(micros: i64, submicro_nanos: u16) -> Self {
        Self {
            seconds: micros.div_euclid(1_000_000),
            nanos: micros.rem_euclid(1_000_000) as u32 * 1_000 + u32::from(submicro_nanos),
        }
    }

    fn includes(&self, timestamp: chrono::DateTime<chrono::Utc>) -> bool {
        (timestamp.timestamp(), timestamp.timestamp_subsec_nanos()) <= (self.seconds, self.nanos)
    }

    fn newest_before_head(&self, versions: &[lance::dataset::Version], head: u64) -> Option<u64> {
        versions
            .iter()
            .filter(|v| v.version < head && self.includes(v.timestamp))
            .map(|v| v.version)
            .max()
    }
}

// Directory attachments use the URI's native commit handler. Read metadata
// from the bound branch and store without caching a speculative checkout.
struct DirectoryManifestReader<'a> {
    dataset: &'a lance::Dataset,
    store: Arc<lance_io::object_store::ObjectStore>,
    handler: Arc<dyn lance_table::io::commit::CommitHandler>,
}

impl<'a> DirectoryManifestReader<'a> {
    async fn new(dataset: &'a lance::Dataset) -> lance::Result<Self> {
        let store = dataset.object_store(None).await?;
        let handler = lance_table::io::commit::commit_handler_from_url(
            dataset.uri(),
            &dataset.store_params().cloned(),
        )
        .await?;
        Ok(Self {
            dataset,
            store,
            handler,
        })
    }

    /// Attached manifest locations of the bound branch, ascending by version.
    /// This only lists paths; no manifest is read.
    async fn locations(
        &self,
    ) -> lance::Result<BTreeMap<u64, lance_table::io::commit::ManifestLocation>> {
        self.handler
            .list_manifest_locations(self.dataset.refs.base(), &self.store, false)
            .map_ok(|location| (location.version, location))
            .try_collect()
            .await
    }

    async fn resolve(
        &self,
        version: u64,
    ) -> lance::Result<lance_table::io::commit::ManifestLocation> {
        self.handler
            .resolve_version_location(self.dataset.refs.base(), version, &self.store.inner)
            .await
    }

    /// Commit time of `version` read from `location`; a manifest of another
    /// version or branch is an error.
    async fn timestamp_at(
        &self,
        version: u64,
        location: &lance_table::io::commit::ManifestLocation,
    ) -> lance::Result<chrono::DateTime<chrono::Utc>> {
        let manifest =
            lance_table::io::manifest::read_manifest(&self.store, &location.path, location.size)
                .await?;
        if manifest.version != version || manifest.branch != self.dataset.manifest().branch {
            return Err(lance::Error::internal(format!(
                "version {version} resolved a different manifest (version {}, branch {:?})",
                manifest.version, manifest.branch
            )));
        }
        Ok(manifest.timestamp())
    }

    async fn timestamp(&self, version: u64) -> lance::Result<chrono::DateTime<chrono::Utc>> {
        let location = self.resolve(version).await?;
        self.timestamp_at(version, &location).await
    }
}

/// Match the same attached locations as Dataset::versions. A missing version
/// is an empty result, while a listed but unreadable manifest is an error.
pub(super) async fn version_timestamps(
    dataset: &lance::Dataset,
    version: u64,
) -> lance::Result<Vec<(u64, Option<chrono::DateTime<chrono::Utc>>)>> {
    let reader = DirectoryManifestReader {
        dataset,
        store: dataset.object_store(None).await?,
        handler: dataset.commit_handler(),
    };
    let mut locations =
        reader
            .handler
            .list_manifest_locations(dataset.refs.base(), &reader.store, false);
    let mut rows = Vec::new();
    while let Some(location) = locations.try_next().await? {
        if location.version == version {
            rows.push((
                version,
                Some(reader.timestamp_at(version, &location).await?),
            ));
        }
    }
    Ok(rows)
}

/// Manifests read concurrently per step of the newest-first timestamp scan.
const TIMESTAMP_SCAN_CHUNK: usize = 16;

/// Newest attached version below `head` that the cutoff includes, reading
/// commit timestamps newest first and stopping at the first chunk with a hit.
///
/// Commit clocks need not be monotonic across concurrent writers, so the result
/// is the greatest qualifying version, exactly what a full listing would pick,
/// without waiting for older speculative reads that cannot change it.
/// `versions` must be ascending.
async fn newest_version_at_cutoff<E, F, Fut>(
    versions: &[u64],
    cutoff: &TimestampCutoff,
    head: u64,
    read_timestamp: F,
) -> Result<Option<u64>, E>
where
    F: Fn(u64) -> Fut,
    Fut: std::future::Future<Output = Result<chrono::DateTime<chrono::Utc>, E>>,
{
    let end = versions.partition_point(|&version| version < head);
    for chunk in versions[..end].rchunks(TIMESTAMP_SCAN_CHUNK) {
        let mut stamps: FuturesOrdered<_> = chunk
            .iter()
            .rev()
            .map(|&version| {
                let read = read_timestamp(version);
                async move { read.await.map(|timestamp| (version, timestamp)) }
            })
            .collect();
        while let Some((version, timestamp)) = stamps.try_next().await? {
            if cutoff.includes(timestamp) {
                return Ok(Some(version));
            }
        }
    }
    Ok(None)
}

/// Resolve the newest version committed at or before a UTC cutoff, given as
/// whole microseconds since the Unix epoch plus 0–999 nanoseconds.
///
/// Returns `0` and writes `out_version` when such a version exists, `1` when
/// every version is newer than the timestamp (`out_version` is untouched), and
/// `-1` on error. An eligible attached head is already pinned and needs no history lookup.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_version_at_timestamp(
    dataset: *mut c_void,
    timestamp_micros: i64,
    submicro_nanos: u16,
    directory: bool,
    out_version: *mut u64,
) -> i32 {
    if out_version.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_version must not be null");
        return -1;
    }
    let handle = match unsafe { dataset_handle(dataset) } {
        Ok(handle) => handle,
        Err(err) => {
            set_last_error(err.code, err.message);
            return -1;
        }
    };
    let cutoff = TimestampCutoff::new(timestamp_micros, submicro_nanos);
    let head = handle.dataset.version_id();
    if !lance_table::format::is_detached_version(head)
        && cutoff.includes(handle.dataset.manifest().timestamp())
    {
        // The bound head is the greatest attached version visible to this statement.
        clear_last_error();
        // SAFETY: out_version was checked above and is writable for this call.
        unsafe { *out_version = head };
        return 0;
    }
    let selected = match runtime::block_on(async {
        let dataset = &handle.dataset;
        if directory && !lance_table::format::is_detached_version(head) {
            let reader = DirectoryManifestReader::new(dataset).await?;
            if head > 1 {
                let previous = head - 1;
                if let Ok(timestamp) = reader.timestamp(previous).await {
                    if cutoff.includes(timestamp) {
                        return Ok(Some(previous));
                    }
                }
            }
            let locations = reader.locations().await?;
            let versions: Vec<u64> = locations.keys().copied().collect();
            return newest_version_at_cutoff(&versions, &cutoff, head, |version| {
                reader.timestamp_at(version, &locations[&version])
            })
            .await;
        }
        dataset
            .versions()
            .await
            .map(|versions| cutoff.newest_before_head(&versions, head))
    }) {
        Ok(Ok(selected)) => selected,
        Ok(Err(err)) => {
            set_last_error(
                ErrorCode::DatasetOpen,
                format!("list dataset versions: {err}"),
            );
            return -1;
        }
        Err(err) => {
            set_last_error(ErrorCode::Runtime, format!("runtime: {err}"));
            return -1;
        }
    };
    clear_last_error();
    match selected {
        Some(version) => {
            unsafe {
                *out_version = version;
            }
            0
        }
        None => 1,
    }
}

/// Check out a version from the same dataset handle, preserving its location,
/// branch, object store and session instead of resolving the namespace again.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_checkout_version(
    dataset: *mut c_void,
    version: u64,
    out_dataset: *mut *mut c_void,
) -> i32 {
    // SAFETY: The caller supplies a live dataset handle and a writable output slot.
    unsafe { checkout_ref(dataset, || Ok(Ref::from(version)), out_dataset) }
}

fn parse_named_ref(reference: &str) -> FfiResult<Ref> {
    if let Some(tag) = reference.strip_prefix("tag:") {
        return Ok(Ref::from(tag));
    }
    let selector = reference
        .strip_prefix("branch:")
        .filter(|selector| !selector.is_empty() && !selector.starts_with(':'))
        .ok_or_else(|| {
            FfiError::new(
                ErrorCode::InvalidArgument,
                "expected branch:<name> or branch:<name>:<version>",
            )
        })?;
    let Some((branch, version)) = selector.split_once(':') else {
        return Ok(Ref::from((selector, None)));
    };
    // Only one decimal spelling per version, since the SQL reference also keys
    // the statement's pinned dataset.
    let version = match version.as_bytes().first() {
        Some(b'1'..=b'9') => version.parse::<u64>().ok(),
        _ => None,
    }
    .ok_or_else(|| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            "branch version must be a positive decimal integer without leading zeros",
        )
    })?;
    Ok(Ref::from((branch, version)))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_checkout_named_ref(
    dataset: *mut c_void,
    reference: *const c_char,
    out_dataset: *mut *mut c_void,
) -> i32 {
    let reference = || {
        // SAFETY: the caller supplies a NUL-terminated reference for this call.
        unsafe { cstr_to_str(reference, "snapshot reference") }.and_then(parse_named_ref)
    };
    // SAFETY: Both handles follow the same contract as numeric checkout.
    unsafe { checkout_ref(dataset, reference, out_dataset) }
}

unsafe fn checkout_ref(
    dataset: *mut c_void,
    reference: impl FnOnce() -> FfiResult<Ref>,
    out_dataset: *mut *mut c_void,
) -> i32 {
    if out_dataset.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_dataset must not be null");
        return -1;
    }
    // SAFETY: The non-null output slot is writable even on failure.
    unsafe {
        ptr::write_unaligned(out_dataset, ptr::null_mut());
    }
    // SAFETY: The caller keeps the input handle alive throughout checkout.
    let handle = match unsafe { dataset_handle(dataset) } {
        Ok(handle) => handle,
        Err(err) => {
            set_last_error(err.code, err.message);
            return -1;
        }
    };
    let reference = match reference() {
        Ok(reference) => reference,
        Err(err) => {
            set_last_error(err.code, err.message);
            return -1;
        }
    };
    let checked_out = match runtime::block_on(async {
        // Lance can retain a branch's manifests after deleting its ref, e.g.
        // when a nested branch still uses the directory. The ref owns the name.
        let reference = match &reference {
            Ref::Tag(tag) => super::versions::resolve_tag(&handle.dataset, tag).await?,
            Ref::Version(Some(branch), _) => {
                handle.dataset.branches().get(branch).await?;
                reference
            }
            _ => reference,
        };
        handle.dataset.checkout_version(reference).await
    }) {
        Ok(Ok(dataset)) => dataset,
        Ok(Err(err)) => {
            set_last_error(
                ErrorCode::DatasetOpen,
                format!("checkout dataset reference: {err}"),
            );
            return -1;
        }
        Err(err) => {
            set_last_error(ErrorCode::Runtime, format!("runtime: {err}"));
            return -1;
        }
    };
    let new_handle = Box::new(handle.with_dataset(checked_out));
    clear_last_error();
    #[cfg(lance_ffi_fault)]
    super::fault::hit(3);
    // SAFETY: transfer the new handle into the validated output slot.
    unsafe { ptr::write_unaligned(out_dataset, Box::into_raw(new_handle).cast()) };
    0
}

/// Report whether the dataset manifest enables stable row ids.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_uses_stable_row_ids(
    dataset: *mut c_void,
    out_uses_stable_row_ids: *mut u8,
) -> i32 {
    if out_uses_stable_row_ids.is_null() {
        set_last_error(
            ErrorCode::InvalidArgument,
            "out_uses_stable_row_ids must not be null",
        );
        return -1;
    }
    match unsafe { dataset_handle(dataset) } {
        Ok(handle) => {
            clear_last_error();
            unsafe {
                *out_uses_stable_row_ids = u8::from(handle.dataset.manifest.uses_stable_row_ids());
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

/// Refresh a dataset handle to the latest committed version if it is stale.
///
/// Compares the handle's checked-out manifest identity against the latest
/// committed manifest on storage (a metadata-only lookup). The identity is
/// version + naming scheme + manifest e-tag, mirroring Lance's own
/// `already_checked_out` semantics: a bare version-id comparison would treat
/// a dataset that was dropped and re-created at the same URI (whose history
/// restarts at the same version id) as fresh. A missing e-tag on either side
/// is conservatively treated as stale.
///
/// If the cached manifest is stale, a *new* dataset handle checked out at the
/// latest version is written to `out_new_dataset`; the input handle is left
/// untouched so that concurrent readers of the old handle stay valid. If the
/// handle is already at the latest version, `out_new_dataset` is set to null.
///
/// Returns `0` on success and `-1` on error.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_checkout_latest_if_stale(
    dataset: *mut c_void,
    out_new_dataset: *mut *mut c_void,
) -> i32 {
    if out_new_dataset.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_new_dataset is null");
        return -1;
    }
    // SAFETY: the caller provides writable storage even on failure.
    unsafe { ptr::write_unaligned(out_new_dataset, ptr::null_mut()) };
    match checkout_latest_if_stale_inner(dataset) {
        Ok(refreshed) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if let Some(handle) = refreshed {
                // SAFETY: the validated slot receives sole ownership of the new handle.
                unsafe { ptr::write_unaligned(out_new_dataset, Box::into_raw(handle).cast()) };
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

/// Refresh `dataset` to the latest committed version if its checked-out
/// manifest is no longer the current one. Shared by the plain and the
/// namespace-aware revalidation FFI entry points.
///
/// Returns `Ok(None)` when the dataset is already at the latest version and
/// `Ok(Some(refreshed))` when a newer (or re-created) manifest was found.
pub(crate) async fn refresh_dataset_if_stale(
    dataset: &Arc<lance::Dataset>,
) -> Result<Option<lance::Dataset>, String> {
    let (_, latest_location) = dataset
        .latest_manifest()
        .await
        .map_err(|err| format!("latest manifest lookup: {err}"))?;
    let cached_location = dataset.manifest_location();
    // Compare the full manifest identity, not just the version id: a
    // dataset dropped and re-created at the same URI restarts its history
    // at the same version id, so only the e-tag distinguishes it from the
    // cached manifest. Like Lance's own `already_checked_out`, a missing
    // e-tag on either side means the identity cannot be confirmed and the
    // entry is treated as stale.
    let is_current = latest_location.version == cached_location.version
        && latest_location.naming_scheme == cached_location.naming_scheme
        && latest_location.e_tag.as_ref().is_some_and(|latest_e_tag| {
            cached_location
                .e_tag
                .as_ref()
                .is_some_and(|cached_e_tag| latest_e_tag == cached_e_tag)
        });
    if is_current {
        return Ok(None);
    }
    // A different manifest was committed, possibly by an external writer.
    // Check out the latest version on a clone so the original handle
    // remains usable by existing holders. `checkout_latest` re-reads the
    // manifest keyed by (version, e-tag), so re-created datasets are
    // loaded fresh rather than served from the metadata cache.
    let mut refreshed_dataset = (**dataset).clone();
    refreshed_dataset
        .checkout_latest()
        .await
        .map_err(|err| format!("checkout latest: {err}"))?;
    Ok(Some(refreshed_dataset))
}

fn checkout_latest_if_stale_inner(dataset: *mut c_void) -> FfiResult<Option<Box<DatasetHandle>>> {
    // SAFETY: the caller keeps the input handle alive for this call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };

    let refreshed = match runtime::block_on(refresh_dataset_if_stale(&handle.dataset)) {
        Ok(Ok(v)) => v,
        Ok(Err(message)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetCheckoutLatest,
                format!("dataset checkout latest if stale: {message}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    Ok(refreshed.map(|dataset| Box::new(handle.with_dataset(dataset))))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_close_dataset(dataset: *mut c_void) {
    if !dataset.is_null() {
        unsafe {
            let _ = Box::from_raw(dataset as *mut DatasetHandle);
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_count_rows(dataset: *mut c_void) -> i64 {
    match dataset_count_rows_inner(dataset) {
        Ok(v) => {
            clear_last_error();
            v
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn dataset_count_rows_inner(dataset: *mut c_void) -> FfiResult<i64> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };

    let rows = match runtime::block_on(handle.dataset.count_rows(None)) {
        Ok(Ok(rows)) => rows,
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetCountRows,
                format!("dataset count_rows: {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    i64::try_from(rows)
        .map_err(|_| FfiError::new(ErrorCode::DatasetCountRows, "row count overflow"))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_get_schema(dataset: *mut c_void) -> *mut c_void {
    match get_schema_inner(dataset) {
        Ok(schema) => {
            clear_last_error();
            Box::into_raw(Box::new(schema)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

fn get_schema_inner(dataset: *mut c_void) -> FfiResult<super::types::SchemaHandle> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    Ok(handle.read_schema.clone())
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_get_schema_for_scan(dataset: *mut c_void) -> *mut c_void {
    match get_schema_for_scan_inner(dataset) {
        Ok(schema) => {
            clear_last_error();
            Box::into_raw(Box::new(schema)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

fn get_schema_for_scan_inner(dataset: *mut c_void) -> FfiResult<super::types::SchemaHandle> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };

    let mut schema: Schema = (*handle.read_schema).clone();
    let has_row_id = schema.fields.iter().any(|f| f.name() == ROW_ID_COLUMN);
    if !has_row_id {
        let mut fields = schema.fields.iter().cloned().collect::<Vec<_>>();
        fields.push(Arc::new(Field::new(ROW_ID_COLUMN, DataType::UInt64, false)));
        // Row address and row lineage columns follow `_rowid`, in the order the C++ scan
        // expects: internal column indexes are the table width plus 0..=3.
        for name in [
            ROW_ADDR_COLUMN,
            ROW_CREATED_AT_VERSION_COLUMN,
            ROW_LAST_UPDATED_AT_VERSION_COLUMN,
        ] {
            fields.push(Arc::new(Field::new(name, DataType::UInt64, true)));
        }
        schema.fields = fields.into();
    }

    Ok(Arc::new(schema))
}

/// Keep every element owned until the array and its error state are final.
unsafe fn export_dataset_list<T>(
    out_len: *mut usize,
    produce: impl FnOnce() -> FfiResult<Vec<T>>,
) -> *mut T {
    if out_len.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_len is null");
        return ptr::null_mut();
    }
    // SAFETY: the caller supplies writable length storage even on failure.
    unsafe { ptr::write_unaligned(out_len, 0) };
    let items = match produce() {
        Ok(items) => items.into_boxed_slice(),
        Err(err) => {
            set_last_error(err.code, err.message);
            return ptr::null_mut();
        }
    };
    clear_last_error();
    #[cfg(lance_ffi_fault)]
    super::fault::hit(3);
    // SAFETY: the length slot was initialized above. The matching free function
    // reconstructs the boxed slice with exactly this length, including zero.
    unsafe { ptr::write_unaligned(out_len, items.len()) };
    Box::into_raw(items).cast()
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_fragments(
    dataset: *mut c_void,
    out_len: *mut usize,
) -> *mut u64 {
    // SAFETY: the caller provides a null or writable length slot.
    unsafe { export_dataset_list(out_len, || dataset_list_fragments_inner(dataset)) }
}

fn dataset_list_fragments_inner(dataset: *mut c_void) -> FfiResult<Vec<u64>> {
    // SAFETY: the caller keeps the dataset alive for this call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ids: Vec<u64> = handle.dataset.fragments().iter().map(|f| f.id).collect();

    Ok(ids)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_fragment_stats(
    dataset: *mut c_void,
    out_len: *mut usize,
) -> *mut LanceFragmentStats {
    // SAFETY: the caller provides a null or writable length slot.
    unsafe { export_dataset_list(out_len, || dataset_list_fragment_stats_inner(dataset)) }
}

fn dataset_list_fragment_stats_inner(dataset: *mut c_void) -> FfiResult<Vec<LanceFragmentStats>> {
    // SAFETY: the caller keeps the dataset alive for this call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };

    let sliceable = supports_fragment_slices(&handle.dataset);

    let mut out: Vec<LanceFragmentStats> = Vec::with_capacity(handle.dataset.fragments().len());
    for frag in handle.dataset.fragments().iter() {
        let mut bytes_on_disk = 0u64;
        for file in frag.files.iter() {
            if let Some(sz) = file.file_size_bytes.get() {
                bytes_on_disk = bytes_on_disk.saturating_add(sz.get());
            }
        }
        let num_rows = match frag.num_rows() {
            Some(v) => i64::try_from(v).unwrap_or(-1),
            None => -1,
        };
        let physical_rows = match frag.physical_rows {
            Some(v) if sliceable => i64::try_from(v).unwrap_or(-1),
            _ => -1,
        };
        out.push(LanceFragmentStats {
            fragment_id: frag.id,
            num_rows,
            physical_rows,
            bytes_on_disk,
        });
    }

    Ok(out)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_fragment_list(ptr: *mut u64, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = Box::<[u64]>::from_raw(slice);
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_fragment_stats_list(ptr: *mut LanceFragmentStats, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = Box::<[LanceFragmentStats]>::from_raw(slice);
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_field_stats(
    dataset: *mut c_void,
    out_len: *mut usize,
) -> *mut LanceFieldStats {
    // SAFETY: the caller provides a null or writable length slot.
    unsafe { export_dataset_list(out_len, || dataset_list_field_stats_inner(dataset)) }
}

macro_rules! fetch_data_stats {
    ($dataset:expr) => {
        match runtime::block_on($dataset.calculate_data_stats()) {
            Ok(Ok(stats)) => stats,
            Ok(Err(err)) => {
                return Err(FfiError::new(
                    ErrorCode::DatasetCalculateDataStats,
                    format!("dataset calculate_data_stats: {err}"),
                ))
            }
            Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    };
}

fn dataset_list_field_stats_inner(dataset: *mut c_void) -> FfiResult<Vec<LanceFieldStats>> {
    // SAFETY: the caller keeps the dataset alive for this call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let stats = fetch_data_stats!(handle.dataset);

    let out: Vec<LanceFieldStats> = stats
        .fields
        .into_iter()
        .map(|field| LanceFieldStats {
            field_id: field.id,
            bytes_on_disk: field.bytes_on_disk,
        })
        .collect();

    Ok(out)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_field_stats_list(ptr: *mut LanceFieldStats, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = Box::<[LanceFieldStats]>::from_raw(slice);
    }
}

#[repr(C)]
pub struct LanceNamedFieldStats {
    name: *const c_char,
    bytes_on_disk: u64,
}

// Elements own their names during construction as well as in the published
// array. Dropping a partially collected Vec releases every completed name.
impl Drop for LanceNamedFieldStats {
    fn drop(&mut self) {
        if !self.name.is_null() {
            // SAFETY: every name was transferred once from CString::into_raw.
            unsafe { drop(std::ffi::CString::from_raw(self.name.cast_mut())) };
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_named_field_stats(
    dataset: *mut c_void,
    paths: *const *const c_char,
    paths_len: usize,
    out_len: *mut usize,
) -> *mut LanceNamedFieldStats {
    // SAFETY: the caller provides a null or writable length slot.
    unsafe {
        export_dataset_list(out_len, || {
            dataset_list_named_field_stats_inner(dataset, paths, paths_len)
        })
    }
}

// Lance reads the metadata of every data file for its statistics. A sample of
// the fragments is enough to tell wide columns from narrow ones.
const STATS_SAMPLE_FRAGMENTS: usize = 16;

/// The dataset reduced to evenly spaced fragments, and the factor from its size
/// to the size of the whole dataset.
fn sample_fragments(dataset: &Arc<lance::Dataset>) -> (Arc<lance::Dataset>, f64) {
    let fragments = dataset.fragments();
    let whole = || (dataset.clone(), 1.0);
    if fragments.len() <= STATS_SAMPLE_FRAGMENTS {
        return whole();
    }
    let sampled: Vec<_> = (0..STATS_SAMPLE_FRAGMENTS)
        .map(|i| fragments[i * fragments.len() / STATS_SAMPLE_FRAGMENTS].clone())
        .collect();
    let total: Option<usize> = fragments.iter().map(|f| f.physical_rows).sum();
    let part: Option<usize> = sampled.iter().map(|f| f.physical_rows).sum();
    let (Some(total), Some(part @ 1..)) = (total, part) else {
        return whole();
    };
    let mut reduced = dataset.as_ref().clone();
    Arc::make_mut(&mut reduced.manifest).fragments = Arc::new(sampled);
    (Arc::new(reduced), total as f64 / part as f64)
}

fn dataset_list_named_field_stats_inner(
    dataset: *mut c_void,
    paths: *const *const c_char,
    paths_len: usize,
) -> FfiResult<Vec<LanceNamedFieldStats>> {
    // SAFETY: the caller keeps the dataset alive for this call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let (sample, scale) = sample_fragments(&handle.dataset);
    let stats = fetch_data_stats!(sample);

    // Lance accounts bytes by field ID. Sum only the requested descendants
    // of each root, even when unrelated roots have identically named children.
    let paths = unsafe { super::util::optional_cstr_array(paths, paths_len, "paths")? };
    let projected;
    let schema = if paths.is_empty() {
        handle.dataset.schema()
    } else {
        projected = handle
            .dataset
            .schema()
            .project_preserve_system_columns(&paths)
            .map_err(|err| FfiError::new(ErrorCode::DatasetCalculateDataStats, err.to_string()))?;
        &projected
    };
    let bytes: HashMap<_, _> = stats
        .fields
        .into_iter()
        .map(|field| {
            let bytes = field.bytes_on_disk as f64 * scale;
            (field.id as i32, bytes as u64)
        })
        .collect();
    fn field_bytes(field: &lance_core::datatypes::Field, bytes: &HashMap<i32, u64>) -> u64 {
        field.children.iter().fold(
            bytes.get(&field.id).copied().unwrap_or(0),
            |total, child| total.saturating_add(field_bytes(child, bytes)),
        )
    }
    let mut out = Vec::with_capacity(schema.fields.len());
    for field in schema
        .fields
        .iter()
        .filter(|field| bytes.contains_key(&field.id))
    {
        out.push(LanceNamedFieldStats {
            bytes_on_disk: field_bytes(field, &bytes),
            name: super::util::to_c_string(&field.name).into_raw(),
        });
        #[cfg(lance_ffi_fault)]
        if out.len() == 1 {
            super::fault::hit(2);
        }
    }
    Ok(out)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_named_field_stats_list(
    ptr: *mut LanceNamedFieldStats,
    len: usize,
) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: the caller returns the unique boxed slice with its original length.
    unsafe { drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len))) };
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::fs;

    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance::dataset::{WriteMode, WriteParams};
    use lance::Dataset;

    use super::*;

    /// Commit a batch to `uri` through the Lance Rust API, bypassing any FFI
    /// dataset handle (i.e. acting as an external writer).
    fn external_write(uri: &str, ids: Vec<i32>, mode: WriteMode) {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
        let params = WriteParams {
            mode,
            ..Default::default()
        };
        runtime::block_on(Dataset::write(reader, uri, Some(params)))
            .unwrap()
            .unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn tag_lookup_only_needs_search_permission_on_the_directory() {
        use std::os::unix::fs::PermissionsExt;

        let dir = lance_core::utils::tempfile::TempDir::default();
        external_write(&dir.path_str(), vec![1], WriteMode::Create);
        let ds = runtime::block_on(Dataset::open(&dir.path_str()))
            .unwrap()
            .unwrap();
        runtime::block_on(ds.tags().create("Release", 1))
            .unwrap()
            .unwrap();
        let tags = dir.std_path().join("_refs/tags");
        let original = fs::metadata(&tags).unwrap().permissions();
        fs::set_permissions(&tags, fs::Permissions::from_mode(0o111)).unwrap();
        let result = runtime::block_on(crate::ffi::versions::resolve_tag(&ds, "Release"));
        fs::set_permissions(&tags, original).unwrap();
        assert!(matches!(
            result.unwrap().unwrap(),
            Ref::Version(None, Some(1))
        ));
    }

    #[test]
    fn tag_reads_survive_concurrent_metadata_replacement() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        external_write(&dir.path_str(), vec![1], WriteMode::Create);
        runtime::block_on(async {
            let ds = Dataset::open(&dir.path_str()).await.unwrap();
            let tags = ds.tags();
            tags.create("release", 1).await.unwrap();
            let writer = async {
                for i in 0..32 {
                    let metadata = [("sequence".to_owned(), i.to_string())].into();
                    tags.replace_metadata("release", metadata).await.unwrap();
                }
            };
            let reader = async {
                for _ in 0..64 {
                    let tag = crate::ffi::versions::resolve_tag(&ds, "release")
                        .await
                        .unwrap();
                    assert!(matches!(tag, Ref::Version(None, Some(1))));
                }
            };
            tokio::join!(writer, reader);
        })
        .unwrap();
    }

    #[test]
    fn interrupted_tag_lookup_preserves_the_tag() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        unsafe extern "C" fn interrupt_during_lookup(ctx: *mut c_void) -> i32 {
            // Allow the first poll, then interrupt before the result can be used.
            let polls = unsafe { &*ctx.cast::<AtomicUsize>() };
            i32::from(polls.fetch_add(1, Ordering::SeqCst) >= 2)
        }

        let dir = std::env::temp_dir().join(format!("ffi-tag-drop-{}", rand::random::<u64>()));
        let uri = dir.to_str().unwrap();
        external_write(uri, vec![1], WriteMode::Create);
        let ds = runtime::block_on(Dataset::open(uri)).unwrap().unwrap();
        let mut handle = DatasetHandle::new(Arc::new(ds));
        let handle_ptr = (&mut handle as *mut DatasetHandle).cast();
        let tag = c"release";
        let mutate = crate::ffi::versions::lance_dataset_mutate_tag;
        assert_eq!(
            unsafe { mutate(handle_ptr, tag.as_ptr(), c"".as_ptr(), &1) },
            0
        );
        let mut polls = AtomicUsize::new(0);
        runtime::set_interrupt_hook(Some(runtime::InterruptHook::new(
            interrupt_during_lookup,
            (&mut polls as *mut AtomicUsize).cast(),
        )));
        let status = unsafe { mutate(handle_ptr, tag.as_ptr(), c"".as_ptr(), std::ptr::null()) };
        runtime::set_interrupt_hook(None);
        assert_eq!(status, -1);
        assert_eq!(
            runtime::block_on(handle.dataset.tags().get_version("release"))
                .unwrap()
                .unwrap(),
            1
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_checkout_latest_if_stale_sees_external_commits() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir =
            std::env::temp_dir().join(format!("ffi-dataset-revalidate-{}", rand::random::<u64>()));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![1, 2, 3], WriteMode::Create);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // Already at the latest version: no refreshed handle is produced.
            let mut refreshed: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(handle, &mut refreshed),
                0
            );
            assert!(refreshed.is_null());

            // External append committed behind the open handle's back.
            external_write(&uri, vec![4, 5], WriteMode::Append);

            // The stale handle still serves the old version...
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // ...but revalidation yields a refreshed handle at the latest
            // version while leaving the original handle untouched.
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(handle, &mut refreshed),
                0
            );
            assert!(!refreshed.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed), 5);
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // External delete on top of the refreshed handle.
            {
                let mut ds = runtime::block_on(Dataset::open(&uri)).unwrap().unwrap();
                runtime::block_on(ds.delete("id = 1")).unwrap().unwrap();
            }
            let mut refreshed_again: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(refreshed, &mut refreshed_again),
                0
            );
            assert!(!refreshed_again.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed_again), 4);

            lance_close_dataset(refreshed_again);
            lance_close_dataset(refreshed);
            lance_close_dataset(handle);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }

    #[test]
    fn test_checkout_latest_if_stale_sees_recreated_dataset_with_same_version_id() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir = std::env::temp_dir().join(format!(
            "ffi-dataset-revalidate-recreate-{}",
            rand::random::<u64>()
        ));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![1, 2, 3], WriteMode::Create);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // External drop + re-create at the same URI: the new dataset's
            // history restarts at the same version id as the cached handle,
            // so only the manifest e-tag distinguishes the two tables.
            fs::remove_dir_all(&dataset_dir).unwrap();
            external_write(&uri, vec![10, 20], WriteMode::Create);

            let mut refreshed: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(handle, &mut refreshed),
                0
            );
            assert!(!refreshed.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed), 2);

            lance_close_dataset(refreshed);
            lance_close_dataset(handle);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }

    #[test]
    fn dataset_arrays_reset_lengths_on_error() {
        let mut len = 42;
        // SAFETY: null datasets are rejected. Each length slot is writable.
        unsafe {
            assert!(lance_dataset_list_fragments(ptr::null_mut(), &mut len).is_null());
            assert_eq!(len, 0);
            len = 42;
            assert!(lance_dataset_list_fragment_stats(ptr::null_mut(), &mut len).is_null());
            assert_eq!(len, 0);
            len = 42;
            assert!(lance_dataset_list_field_stats(ptr::null_mut(), &mut len).is_null());
            assert_eq!(len, 0);
            len = 42;
            assert!(lance_dataset_list_named_field_stats(
                ptr::null_mut(),
                ptr::null(),
                0,
                &mut len
            )
            .is_null());
            assert_eq!(len, 0);
        }
    }

    #[test]
    fn test_checkout_latest_if_stale_rejects_invalid_arguments() {
        unsafe {
            // A valid output slot is cleared even on a null dataset handle.
            let mut sentinel = 0u8;
            let mut refreshed = ptr::addr_of_mut!(sentinel).cast();
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(ptr::null_mut(), &mut refreshed),
                -1
            );
            assert!(refreshed.is_null());
            // Null output pointer.
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(ptr::null_mut(), ptr::null_mut()),
                -1
            );
        }
    }

    #[test]
    fn test_checkout_latest_if_stale_errors_when_dataset_removed() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir = std::env::temp_dir().join(format!(
            "ffi-dataset-revalidate-removed-{}",
            rand::random::<u64>()
        ));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![1, 2, 3], WriteMode::Create);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());

            // The dataset vanishing from storage must surface as an error,
            // not as a silent stale read.
            fs::remove_dir_all(&dataset_dir).unwrap();
            let mut refreshed: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_checkout_latest_if_stale(handle, &mut refreshed),
                -1
            );
            assert!(refreshed.is_null());

            lance_close_dataset(handle);
        }
    }

    #[test]
    fn test_version_at_timestamp_preserves_submicrosecond_precision() {
        let newest_version_at_timestamp = |versions: &[lance::dataset::Version], micros, nanos| {
            TimestampCutoff::new(micros, nanos).newest_before_head(versions, u64::MAX)
        };
        let version = |version: u64, seconds: i64, nanos: u32| lance::dataset::Version {
            version,
            timestamp: chrono::DateTime::from_timestamp(seconds, nanos).unwrap(),
            metadata: Default::default(),
            manifest_size: None,
        };
        let versions = vec![version(1, 0, 0), version(2, 1, 999), version(3, 2, 0)];

        // Version 2 commits 999ns after this cutoff and must not be selected.
        assert_eq!(
            newest_version_at_timestamp(&versions, 1_000_000, 0),
            Some(1)
        );
        assert_eq!(
            newest_version_at_timestamp(&versions, 1_000_000, 998),
            Some(1)
        );
        assert_eq!(
            newest_version_at_timestamp(&versions, 1_000_000, 999),
            Some(2)
        );
        assert_eq!(
            newest_version_at_timestamp(&versions, 1_000_001, 0),
            Some(2)
        );
        assert_eq!(
            newest_version_at_timestamp(&versions, 2_000_000, 0),
            Some(3)
        );

        // Euclidean cutoff decomposition also keeps pre-epoch timestamps exact.
        let pre_epoch = vec![version(1, -1, 999_999_999)]; // one ns before epoch
        assert_eq!(newest_version_at_timestamp(&pre_epoch, -1, 998), None);
        assert_eq!(newest_version_at_timestamp(&pre_epoch, -1, 999), Some(1));
        assert_eq!(newest_version_at_timestamp(&pre_epoch, 0, 0), Some(1));

        // Concurrently visible versions can have earlier clocks. The bound
        // head and later versions cannot enter the search for an older snapshot.
        let irregular = vec![
            version(2, 1, 0),
            version(1, 2, 0),
            version(3, 0, 0),
            version(4, 1, 0),
        ];
        assert_eq!(
            TimestampCutoff::new(2_000_000, 0).newest_before_head(&irregular, 3),
            Some(2)
        );
    }

    #[test]
    fn branch_history_rejects_a_recreated_branch_at_the_same_version() {
        let _guard = crate::ffi::session::debug_counter_test_lock();
        let dir =
            std::env::temp_dir().join(format!("ffi-branch-history-{}", rand::random::<u64>()));
        let uri = dir.to_str().unwrap();
        external_write(uri, vec![1], WriteMode::Create);
        let stale = runtime::block_on(async {
            let mut main = Dataset::open(uri).await.unwrap();
            let old = main.create_branch("dev", 1, None).await.unwrap();
            main.delete_branch("dev").await.unwrap();
            main.create_branch("dev", 1, None).await.unwrap();
            old
        })
        .unwrap();
        let mut handle = DatasetHandle::new(Arc::new(stale));
        let mut out = crate::ffi::util::empty_string_list();
        let status = unsafe {
            crate::ffi::versions::lance_dataset_list_versions(
                (&mut handle as *mut DatasetHandle).cast(),
                false,
                false,
                false,
                0,
                0,
                &mut out,
            )
        };
        assert_eq!(status, -1);
        assert_eq!(out.count, 0);
        let error = crate::error::lance_last_error_message();
        assert!(!error.is_null());
        // SAFETY: lance_last_error_message transfers ownership of the CString.
        let error = unsafe { CString::from_raw(error.cast_mut()) };
        assert!(error.to_string_lossy().contains("deleted and recreated"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn branch_head_observes_external_commits_without_moving_pinned_snapshots() {
        let _guard = crate::ffi::session::debug_counter_test_lock();
        let dir = std::env::temp_dir().join(format!("ffi-branch-head-{}", rand::random::<u64>()));
        let uri = dir.to_str().unwrap();
        external_write(uri, vec![1, 2, 3], WriteMode::Create);
        let mut writer = runtime::block_on(async {
            Dataset::open(uri)
                .await?
                .create_branch("dev", 1, None)
                .await
        })
        .unwrap()
        .unwrap();

        unsafe {
            let source = lance_open_dataset(CString::new(uri).unwrap().as_ptr());
            assert!(!source.is_null());
            let checkout = || {
                let mut snapshot = ptr::null_mut();
                assert_eq!(
                    lance_dataset_checkout_named_ref(source, c"branch:dev".as_ptr(), &mut snapshot),
                    0
                );
                snapshot
            };
            let before = checkout();
            runtime::block_on(writer.delete("id = 1")).unwrap().unwrap();
            let after = checkout();
            assert_eq!(lance_dataset_count_rows(before), 3);
            assert_eq!(lance_dataset_count_rows(after), 2);
            assert_eq!(lance_dataset_count_rows(source), 3);
            lance_close_dataset(after);
            lance_close_dataset(before);
            lance_close_dataset(source);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn test_checkout_version_preserves_source_dataset_identity() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir = std::env::temp_dir().join(format!(
            "ffi-dataset-at-ts-identity-{}",
            rand::random::<u64>()
        ));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![1, 2, 3], WriteMode::Create);
        external_write(&uri, vec![4], WriteMode::Append);
        let source = runtime::block_on(Dataset::open(&uri)).unwrap().unwrap();
        let versions = runtime::block_on(source.versions()).unwrap().unwrap();
        let first_timestamp = versions
            .iter()
            .find(|version| version.version == 1)
            .unwrap()
            .timestamp;
        let mut first_cutoff = first_timestamp.timestamp_micros();
        if first_timestamp.timestamp_subsec_nanos() % 1_000 != 0 {
            first_cutoff += 1;
        }
        drop(versions);
        drop(source);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());
            let mut version = 0u64;
            assert_eq!(
                lance_dataset_version_at_timestamp(handle, first_cutoff, 0, true, &mut version),
                0
            );
            assert_eq!(version, 1);

            let mut checked_out: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_checkout_version(handle, version, &mut checked_out),
                0
            );
            assert!(!checked_out.is_null());
            assert_eq!(lance_dataset_count_rows(checked_out), 3);
            assert_eq!(lance_dataset_count_rows(handle), 4);

            let source_handle = dataset_handle(handle).unwrap();
            let checked_out_handle = dataset_handle(checked_out).unwrap();
            assert_eq!(
                checked_out_handle.dataset.uri(),
                source_handle.dataset.uri()
            );
            assert_eq!(
                checked_out_handle.dataset.manifest.branch,
                source_handle.dataset.manifest.branch
            );
            assert!(Arc::ptr_eq(
                &checked_out_handle.dataset.session(),
                &source_handle.dataset.session()
            ));

            lance_close_dataset(checked_out);
            lance_close_dataset(handle);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }

    #[test]
    fn test_version_at_timestamp_picks_newest_version_not_after_timestamp() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir =
            std::env::temp_dir().join(format!("ffi-dataset-at-ts-{}", rand::random::<u64>()));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![1], WriteMode::Create);
        std::thread::sleep(std::time::Duration::from_millis(20));
        external_write(&uri, vec![2], WriteMode::Append);
        std::thread::sleep(std::time::Duration::from_millis(20));
        external_write(&uri, vec![3], WriteMode::Append);

        let timestamp = |version: u64| {
            let ds = runtime::block_on(lance::Dataset::open(&uri))
                .unwrap()
                .unwrap();
            let versions = runtime::block_on(ds.versions()).unwrap().unwrap();
            versions
                .iter()
                .find(|v| v.version == version)
                .unwrap()
                .timestamp
        };
        let (commit1, commit2, commit3) = (timestamp(1), timestamp(2), timestamp(3));
        let inclusive_micros = |timestamp: chrono::DateTime<chrono::Utc>| {
            timestamp.timestamp_micros()
                + i64::from(timestamp.timestamp_subsec_nanos() % 1_000 != 0)
        };
        let (ts1, ts2, ts3) = (
            commit1.timestamp_micros(),
            inclusive_micros(commit2),
            commit3.timestamp_micros(),
        );
        assert!(ts1 < ts2 && ts2 < ts3);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());

            let resolve = |ts: i64, directory: bool| {
                let mut version = 0u64;
                let rc = lance_dataset_version_at_timestamp(handle, ts, 0, directory, &mut version);
                (rc, version)
            };
            // The first microsecond containing the full commit time includes
            // it; one microsecond earlier does not, even within the same
            // truncated microsecond as the commit.
            for directory in [true, false] {
                assert_eq!(resolve(ts2, directory), (0, 2));
                assert_eq!(resolve(ts2 - 1, directory), (0, 1));
                assert_eq!(resolve(ts3 + 1_000_000, directory), (0, 3));
                assert_eq!(resolve(ts1 - 1, directory), (1, 0));
            }

            let mut version = 0u64;
            assert_eq!(
                lance_dataset_version_at_timestamp(handle, ts2, 0, true, ptr::null_mut()),
                -1
            );
            assert_eq!(
                lance_dataset_version_at_timestamp(ptr::null_mut(), ts2, 0, true, &mut version),
                -1
            );

            lance_close_dataset(handle);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }

    fn scan_stamp(seconds: i64) -> chrono::DateTime<chrono::Utc> {
        chrono::DateTime::from_timestamp(seconds, 0).unwrap()
    }

    #[test]
    fn newest_version_scan_stops_at_the_first_chunk_with_a_hit() {
        let versions: Vec<u64> = (1..=100).collect();
        let reads = std::sync::Mutex::new(Vec::new());
        let cutoff = TimestampCutoff::new(95_000_000, 0);
        let selected = runtime::block_on(newest_version_at_cutoff(
            &versions,
            &cutoff,
            100,
            |version| {
                reads.lock().unwrap().push(version);
                async move { Ok::<_, std::io::Error>(scan_stamp(version as i64)) }
            },
        ))
        .unwrap()
        .unwrap();
        assert_eq!(selected, Some(95));
        let reads = reads.into_inner().unwrap();
        assert_eq!(reads.len(), TIMESTAMP_SCAN_CHUNK);
        assert!(reads.iter().all(|version| *version >= 84 && *version < 100));
    }

    #[test]
    fn newest_version_scan_only_waits_for_reads_that_can_change_the_answer() {
        use futures::FutureExt;

        let cutoff = TimestampCutoff::new(2_000_000, 0);
        let lookup = |pending_version| {
            newest_version_at_cutoff(&[1, 2, 3], &cutoff, 4, move |version| async move {
                if version == pending_version {
                    std::future::pending::<()>().await;
                }
                Ok::<_, std::io::Error>(scan_stamp(version as i64))
            })
        };
        assert_eq!(lookup(1).now_or_never().unwrap().unwrap(), Some(2));
        assert!(lookup(3).now_or_never().is_none());
    }

    #[test]
    fn newest_version_scan_matches_the_full_listing_for_irregular_clocks() {
        let versions: Vec<u64> = (1..=64).collect();
        // Concurrent writers can stamp a newer version with an earlier clock.
        let stamp = |version: u64| match version {
            60 => 5,
            30 => 90,
            other => other as i64,
        };
        for cutoff_seconds in [0, 4, 5, 29, 30, 45, 59, 61, 90, 1_000] {
            let cutoff = TimestampCutoff::new(cutoff_seconds * 1_000_000, 0);
            for head in [1_u64, 2, 31, 61, 65] {
                let expected = versions
                    .iter()
                    .filter(|v| **v < head && stamp(**v) <= cutoff_seconds)
                    .max()
                    .copied();
                let selected = runtime::block_on(newest_version_at_cutoff(
                    &versions,
                    &cutoff,
                    head,
                    |version| async move { Ok::<_, std::io::Error>(scan_stamp(stamp(version))) },
                ))
                .unwrap()
                .unwrap();
                assert_eq!(selected, expected, "cutoff {cutoff_seconds} head {head}");
            }
        }
    }

    #[test]
    fn newest_version_scan_surfaces_a_failed_manifest_read() {
        let versions: Vec<u64> = (1..=40).collect();
        let cutoff = TimestampCutoff::new(10_000_000, 0);
        let failure = runtime::block_on(newest_version_at_cutoff(
            &versions,
            &cutoff,
            41,
            |version| async move {
                if version == 38 {
                    Err(std::io::Error::other("manifest unreadable"))
                } else {
                    Ok(scan_stamp(version as i64))
                }
            },
        ))
        .unwrap();
        assert!(failure.is_err());
    }

    #[test]
    fn test_version_at_timestamp_directory_scan_matches_full_listing_on_deep_history() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let dataset_dir =
            std::env::temp_dir().join(format!("ffi-dataset-at-ts-deep-{}", rand::random::<u64>()));
        let uri = dataset_dir.to_string_lossy().to_string();

        external_write(&uri, vec![0], WriteMode::Create);
        for id in 1..40 {
            std::thread::sleep(std::time::Duration::from_millis(3));
            external_write(&uri, vec![id], WriteMode::Append);
        }
        let versions = runtime::block_on(async { Dataset::open(&uri).await?.versions().await })
            .unwrap()
            .unwrap();
        assert_eq!(versions.len(), 40);

        unsafe {
            let uri_c = CString::new(uri.clone()).unwrap();
            let handle = lance_open_dataset(uri_c.as_ptr());
            assert!(!handle.is_null());
            for version in &versions {
                let micros = version.timestamp.timestamp_micros()
                    + i64::from(version.timestamp.timestamp_subsec_nanos() % 1_000 != 0);
                let (mut scanned, mut listed) = (0u64, 0u64);
                let scanned_rc =
                    lance_dataset_version_at_timestamp(handle, micros, 0, true, &mut scanned);
                let listed_rc =
                    lance_dataset_version_at_timestamp(handle, micros, 0, false, &mut listed);
                assert_eq!(scanned_rc, listed_rc, "version {}", version.version);
                assert_eq!(scanned, listed, "version {}", version.version);
            }
            let before_first = versions[0].timestamp.timestamp_micros() - 1;
            let mut out = 0u64;
            assert_eq!(
                lance_dataset_version_at_timestamp(handle, before_first, 0, true, &mut out),
                1
            );
            lance_close_dataset(handle);
        }

        let _ = fs::remove_dir_all(dataset_dir);
    }
}
