use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void};

use lance::dataset::refs::{Ref, Refs, TagContents};
use lance_io::object_store::ObjectStore;
use object_store::{GetResult, ObjectStoreExt};

use crate::error::ErrorCode;
use crate::runtime;

use super::types::DatasetHandle;
use super::util::{
    cstr_to_str, dataset_handle, export_string_list_with, mutation_status, FfiError, FfiResult,
    LanceStringList,
};

fn version_error(message: String) -> FfiError {
    FfiError::new(ErrorCode::DatasetVersions, message)
}

async fn check_local_tag_name(
    store: &ObjectStore,
    root: &object_store::path::Path,
    tag: &str,
) -> lance::Result<object_store::ObjectMeta> {
    let path = lance::dataset::refs::tag_path(root, tag);
    let dir = lance::dataset::refs::base_tags_path(root);
    let entries = store.list_with_delimiter(Some(&dir)).await?;
    entries
        .objects
        .into_iter()
        .find(|e| e.location.filename() == path.filename())
        .ok_or_else(|| lance::Error::RefNotFound {
            message: format!("tag {tag} does not exist"),
        })
}

pub(super) async fn resolve_tag(dataset: &lance::Dataset, tag: &str) -> lance::Result<Ref> {
    let store = dataset.object_store(None).await?;
    if !store.is_local() && store.scheme() != "file-object-store" {
        return Ok(Ref::from(tag));
    }
    let contents = local_tag_contents(&dataset.refs, &store, tag).await?;
    Ok(Ref::Version(contents.branch, Some(contents.version)))
}

pub(super) async fn physical_tag_target(
    refs: &Refs,
    store: &ObjectStore,
    tag: &str,
) -> FfiResult<(Option<String>, i64)> {
    let contents = if store.is_local() || store.scheme() == "file-object-store" {
        local_tag_contents(refs, store, tag).await
    } else {
        refs.tags().get(tag).await
    }
    .map_err(|err| version_error(format!("dataset tag {tag}: {err}")))?;
    let version = i64::try_from(contents.version)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| version_error("invalid physical tag version".to_owned()))?;
    Ok((
        branch_of(contents.branch.as_deref()).map(str::to_owned),
        version,
    ))
}

async fn local_tag_contents(
    refs: &Refs,
    store: &ObjectStore,
    tag: &str,
) -> lance::Result<TagContents> {
    lance::dataset::refs::check_valid_tag(tag)?;
    let root = refs.root()?.path;
    let path = lance::dataset::refs::tag_path(&root, tag);
    let missing = || lance::Error::RefNotFound {
        message: format!("tag {tag} does not exist"),
    };
    let object = loop {
        let object = match store.inner.get(&path).await {
            Ok(object) => object,
            Err(object_store::Error::NotFound { .. }) => return Err(missing()),
            Err(err) => return Err(err.into()),
        };
        if let Some(name) = opened_tag_name(&object) {
            if Some(name.as_str()) != path.filename() {
                return Err(missing());
            }
            break object;
        }
        // A wrapped store may return a stream. A differently cased extension
        // cannot resolve on a case-sensitive volume, even in a search-only directory.
        let dir = lance::dataset::refs::base_tags_path(&root);
        let entry = if store.exists(&dir.join(format!("{tag}.JSON"))).await? {
            check_local_tag_name(store, &root, tag).await?
        } else {
            // A case-insensitive alias can also disappear due to a concurrent
            // delete. Verify that the original object still exists.
            match store.inner.head(&path).await {
                Ok(entry) => entry,
                Err(object_store::Error::NotFound { .. }) => continue,
                Err(err) => return Err(err.into()),
            }
        };
        if object.meta.e_tag.is_none() || entry.e_tag.is_none() {
            return Err(lance::Error::io(
                "The local store did not return an ETag for the tag file",
            ));
        }
        if entry.e_tag == object.meta.e_tag {
            break object;
        }
        // An atomic replacement between GET and listing invalidates the name
        // check. Read the current object with the next poll.
    };
    let bytes = object.bytes().await?;
    Ok(serde_json::from_slice(&bytes)?)
}

// The name and the bytes come from the same open file even across an atomic
// tag update. The path supplied by GET itself is merely the requested spelling.
fn opened_tag_name(_object: &GetResult) -> Option<String> {
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios", windows))]
    if let object_store::GetResultPayload::File(file, _) = &_object.payload {
        use filepath::FilePath;
        let path = file.path().ok()?;
        let name = path.file_name()?.to_str()?;
        #[cfg(target_os = "linux")]
        let name = name.strip_suffix(" (deleted)").unwrap_or(name);
        if name.ends_with(".json") {
            return Some(name.to_owned());
        }
    }
    None
}

/// Create a tag at the supplied version, or delete it when version is null.
///
/// # Safety
/// The dataset handle, NUL-terminated tag and source branch, and optional
/// version must be valid for this call. An empty branch uses the open dataset.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_mutate_tag(
    dataset: *mut c_void,
    tag: *const c_char,
    from_branch: *const c_char,
    version: *const i64,
) -> i32 {
    mutation_status(mutate_tag_inner(dataset, tag, from_branch, version))
}

fn mutate_tag_inner(
    dataset: *mut c_void,
    tag: *const c_char,
    from_branch: *const c_char,
    version: *const i64,
) -> FfiResult<()> {
    // Only a definite rejection lets the caller rule out publication.
    fn rejected(message: impl ToString) -> FfiError {
        FfiError::new(ErrorCode::TagRejected, message.to_string())
    }
    // SAFETY: The caller keeps all inputs alive until the operation completes.
    let handle = unsafe { dataset_handle(dataset) }.map_err(|e| rejected(e.message))?;
    let tag = unsafe { cstr_to_str(tag, "tag") }.map_err(|e| rejected(e.message))?;
    let branch =
        unsafe { cstr_to_str(from_branch, "source branch") }.map_err(|e| rejected(e.message))?;
    let version = unsafe { version.as_ref() }.copied();
    lance::dataset::refs::check_valid_tag(tag).map_err(rejected)?;
    match version {
        // Lance 14.0.3 re-encodes non-ASCII tag filenames while listing them.
        Some(_) if !tag.is_ascii() => {
            return Err(rejected("CREATE TAG requires an ASCII tag name"))
        }
        Some(v) if v <= 0 => return Err(rejected("tag version must be positive")),
        _ => {}
    }
    let (target, local) = runtime::block_on(async {
        let store = handle.dataset.object_store(None).await?;
        let local = store.is_local() || store.scheme() == "file-object-store";
        if let Some(v) = version {
            if branch.is_empty() {
                return Ok((Some(Ref::from(v as u64)), local));
            }
            // Tags::create checks the manifest path. Checkout also verifies the
            // live branch ref and that the manifest belongs to that branch.
            let reference = Ref::from((branch, v as u64));
            handle.dataset.checkout_version(reference.clone()).await?;
            return Ok((Some(reference), local));
        }
        if local {
            check_local_tag_name(&store, &handle.dataset.refs.root()?.path, tag).await?;
        }
        Ok::<_, lance::Error>((None, local))
    })
    .map_err(rejected)?
    .map_err(rejected)?;
    let rt = runtime::runtime().map_err(rejected)?;
    // Check again after the read-only work. Once dispatched, a store write can
    // outlive a cancelled future, so retain the catalog lock until Lance returns.
    if runtime::interrupt_hook().is_some_and(|hook| hook.interrupted()) {
        return Err(rejected("interrupted"));
    }
    let tags = handle.dataset.tags();
    rt.block_on(async {
        match target {
            Some(reference) => tags.create(tag, reference).await,
            None => tags.delete(tag).await,
        }
    })
    .map_err(|err| match err {
        // A remote store can retry a successful conditional PUT after a lost
        // response and report a conflict on the second attempt.
        lance::Error::RefConflict { .. } if local => rejected(err),
        lance::Error::RefNotFound { .. }
        | lance::Error::VersionNotFound { .. }
        | lance::Error::InvalidRef { .. } => rejected(err),
        _ => version_error(err.to_string()),
    })
}

/// The branch a dataset handle or tag belongs to; `None` is the main branch.
pub(super) fn branch_of(branch: Option<&str>) -> Option<&str> {
    branch.filter(|name| !name.is_empty() && *name != "main")
}

fn timestamp_micros(timestamp: chrono::DateTime<chrono::Utc>) -> i64 {
    timestamp.timestamp_micros()
}

/// Each version contributes version, timestamp micros, timestamp nanos, tag count,
/// and that many tag names. Unrequested and unrepresentable timestamps are empty.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_versions(
    dataset: *mut c_void,
    include_timestamp: bool,
    include_tags: bool,
    include_timestamp_ns: bool,
    recent_count: u64,
    requested_version: u64,
    out: *mut LanceStringList,
) -> i32 {
    let rows = || {
        dataset_list_versions_inner(
            dataset,
            include_timestamp,
            include_tags,
            include_timestamp_ns,
            recent_count,
            requested_version,
        )
    };
    // SAFETY: out is the caller's writable list storage.
    unsafe { export_string_list_with(out, rows) }
}

async fn dataset_tags(handle: &DatasetHandle) -> FfiResult<HashMap<String, TagContents>> {
    match &handle.managed_tags {
        Some(authority) => {
            let mut tags = authority.catalog_tags().await?;
            authority
                .overlay_physical(&mut tags, &handle.dataset.refs)
                .await?;
            Ok(tags)
        }
        None => handle
            .dataset
            .tags()
            .list()
            .await
            .map_err(|err| version_error(format!("dataset tags: {err}"))),
    }
}

fn dataset_list_versions_inner(
    dataset: *mut c_void,
    include_timestamp: bool,
    include_tags: bool,
    include_timestamp_ns: bool,
    recent_count: u64,
    requested_version: u64,
) -> FfiResult<Vec<String>> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ds = (*handle.dataset).clone();

    let versions: Vec<_> = match runtime::block_on(async {
        if include_timestamp || include_timestamp_ns {
            if requested_version > 0 {
                return super::dataset::version_timestamps(&ds, requested_version).await;
            }
            let versions = if recent_count > 0 {
                let limit = usize::try_from(recent_count).unwrap_or(usize::MAX);
                ds.versions_with_options(0, Some(limit), true).await?
            } else {
                ds.versions().await?
            };
            Ok::<_, lance::Error>(
                versions
                    .into_iter()
                    .map(|v| (v.version, Some(v.timestamp)))
                    .collect(),
            )
        } else {
            Ok(ds
                .version_refs()
                .await?
                .into_iter()
                .map(|v| (v.version, None))
                .collect())
        }
    }) {
        Ok(Ok(versions)) => versions,
        Ok(Err(err)) => return Err(version_error(format!("dataset versions: {err}"))),
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };
    let tags = if include_tags {
        runtime::block_on(dataset_tags(handle))
            .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??
    } else {
        HashMap::new()
    };

    // Tags are global to the dataset root and carry a branch; only the ones on
    // this handle's branch name one of its versions.
    let current = ds.branch_location().branch;
    if current.is_some() {
        // History and tags are live reads. Check that the branch name still
        // identifies the instance opened at bind time before publishing rows.
        runtime::block_on(ds.branch_identifier())
            .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
            .map_err(|err| version_error(format!("dataset branch: {err}")))?;
    }
    let mut tags_by_version: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for (name, contents) in tags {
        if branch_of(contents.branch.as_deref()) != branch_of(current.as_deref()) {
            continue;
        }
        tags_by_version
            .entry(contents.version)
            .or_default()
            .push(name);
    }
    for names in tags_by_version.values_mut() {
        names.sort();
    }

    let mut out = Vec::new();
    for (version, timestamp) in versions {
        let tags = tags_by_version.remove(&version).unwrap_or_default();
        let micros = timestamp
            .filter(|_| include_timestamp)
            .map(|t| t.timestamp_micros().to_string())
            .unwrap_or_default();
        let nanos = timestamp
            .filter(|_| include_timestamp_ns)
            .and_then(|t| t.timestamp_nanos_opt())
            .map(|n| n.to_string())
            .unwrap_or_default();
        out.extend([version.to_string(), micros, nanos, tags.len().to_string()]);
        out.extend(tags);
    }
    Ok(out)
}

/// Each tag contributes its name, version, branch, created micros and updated
/// micros as five separate fields. Main and unavailable timestamps are empty.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_tags(
    dataset: *mut c_void,
    out: *mut LanceStringList,
) -> i32 {
    // SAFETY: out is the caller's writable list storage.
    unsafe { export_string_list_with(out, || dataset_list_tags_inner(dataset)) }
}

fn dataset_list_tags_inner(dataset: *mut c_void) -> FfiResult<Vec<String>> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let tags = runtime::block_on(dataset_tags(handle))
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??;
    Ok(tag_fields(tags))
}

pub(super) fn tag_fields(tags: HashMap<String, TagContents>) -> Vec<String> {
    let mut tags = tags.into_iter().collect::<Vec<_>>();
    tags.sort_by(|a, b| a.1.version.cmp(&b.1.version).then_with(|| a.0.cmp(&b.0)));

    let micros = |timestamp: Option<chrono::DateTime<chrono::Utc>>| {
        timestamp
            .map(|t| timestamp_micros(t).to_string())
            .unwrap_or_default()
    };
    let mut out = Vec::with_capacity(tags.len() * 5);
    for (name, contents) in tags {
        out.extend([
            name,
            contents.version.to_string(),
            branch_of(contents.branch.as_deref())
                .unwrap_or_default()
                .to_owned(),
            micros(contents.created_at),
            micros(contents.updated_at),
        ]);
    }
    out
}

/// List the dataset's branches as a positional string stream.
///
/// Each branch emits six fields followed by `metadata_count` key/value pairs:
/// `name, parent_branch, parent_version, created_micros, manifest_size,
/// metadata_count, key, value, ...`. An empty `parent_branch` means the main
/// branch. Fields are separate strings so nested branch names and metadata
/// containing tabs or newlines never need escaping.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_branches(
    dataset: *mut c_void,
    out: *mut LanceStringList,
) -> i32 {
    // SAFETY: out is the caller's writable list storage.
    unsafe { export_string_list_with(out, || dataset_list_branches_inner(dataset)) }
}

fn dataset_list_branches_inner(dataset: *mut c_void) -> FfiResult<Vec<String>> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ds = (*handle.dataset).clone();
    let mut branches = match runtime::block_on(async { ds.branches().list().await }) {
        Ok(Ok(branches)) => branches.into_iter().collect::<Vec<_>>(),
        Ok(Err(err)) => return Err(version_error(format!("dataset branches: {err}"))),
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };
    branches.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::new();
    for (name, contents) in branches {
        // BTreeMap gives a stable order for both the row stream and MAP values.
        let metadata: BTreeMap<_, _> = contents.metadata.iter().collect();
        out.push(name);
        out.push(
            branch_of(contents.parent_branch.as_deref())
                .unwrap_or_default()
                .to_owned(),
        );
        out.push(contents.parent_version.to_string());
        // `create_at` is a Unix timestamp in seconds; the SQL surface uses micros.
        out.push(contents.create_at.saturating_mul(1_000_000).to_string());
        out.push(contents.manifest_size.to_string());
        out.push(metadata.len().to_string());
        for (key, value) in metadata {
            out.push(key.to_string());
            out.push(value.to_string());
        }
    }
    Ok(out)
}
