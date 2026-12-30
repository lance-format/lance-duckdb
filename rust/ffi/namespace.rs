use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow::ffi::FFI_ArrowSchema;
use async_trait::async_trait;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::refs::Refs;
use lance::io::commit::namespace_manifest::LanceNamespaceExternalManifestStore;
use lance::session::Session;
use lance_core::Error as LanceError;
use lance_io::object_store::{
    LanceNamespaceStorageOptionsProvider, ObjectStore, StorageOptionsAccessor,
    StorageOptionsProvider,
};
use lance_table::io::commit::{
    external_manifest::ExternalManifestCommitHandler, CommitHandler, ManifestLocation,
    ManifestNamingScheme,
};
use lance_table_runtime::branch_location::BranchLocation;
use object_store::path::Path as ObjectPath;

use lance_namespace::models::{
    CreateNamespaceRequest, CreateTableVersionRequest, CreateTableVersionResponse,
    DeclareTableRequest, DescribeTableRequest, DescribeTableResponse, DescribeTableVersionRequest,
    DescribeTableVersionResponse, DropNamespaceRequest, DropTableRequest, ListNamespacesRequest,
    ListTableVersionsRequest, ListTableVersionsResponse, ListTablesRequest, TableVersion,
};
use lance_namespace::schema::convert_json_arrow_schema;
use lance_namespace::{LanceNamespace, NamespaceError};
use lance_namespace_impls::RestNamespaceBuilder;

use crate::error::{
    clear_last_error, downcast_namespace_error, namespace_error_code, set_last_error, ErrorCode,
};
use crate::runtime;

use super::namespace_tags::ManagedTags;
use super::session::{record_dataset_open, record_namespace_describe};
use super::source_resolver::{
    activate_source_resolution_for_session, normalize_s3_uri,
    resolve_dataset_storage_options_for_session,
};
use super::types::DatasetHandle;
use super::util::{
    cstr_to_str, export_string_list_with, mutation_status, optional_session_handle,
    schema_to_ffi_arrow_schema, to_c_string, FfiError, FfiResult, LanceStringList,
};

unsafe fn optional_cstr_to_string(
    ptr: *const c_char,
    what: &'static str,
) -> FfiResult<Option<String>> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { cstr_to_str(ptr, what)? };
    if s.is_empty() {
        return Ok(None);
    }
    Ok(Some(s.to_string()))
}

fn parse_headers_tsv(headers_tsv: Option<&str>) -> Vec<(String, String)> {
    headers_tsv
        .map(|tsv| {
            tsv.lines()
                .filter_map(|line| {
                    let mut parts = line.splitn(2, '\t');
                    match (parts.next(), parts.next()) {
                        (Some(k), Some(v)) if !k.is_empty() => Some((k.to_string(), v.to_string())),
                        _ => None,
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn request_headers(
    bearer_token: Option<&str>,
    api_key: Option<&str>,
    headers_tsv: Option<&str>,
) -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    if let Some(token) = bearer_token {
        headers.insert("authorization".to_owned(), format!("Bearer {token}"));
    }
    if let Some(key) = api_key {
        headers.insert("x-api-key".to_owned(), key.to_owned());
    }
    for (key, value) in parse_headers_tsv(headers_tsv) {
        headers.insert(key.to_ascii_lowercase(), value);
    }
    headers
}

pub(super) fn build_config(
    endpoint: &str,
    bearer_token: Option<&str>,
    api_key: Option<&str>,
    headers_tsv: Option<&str>,
) -> RestNamespaceBuilder {
    let mut builder = RestNamespaceBuilder::new(endpoint);
    for (key, value) in request_headers(bearer_token, api_key, headers_tsv) {
        builder = builder.header(key, value);
    }
    builder
}

#[derive(Clone, Debug)]
struct NamespaceDescribeObservation {
    location: Option<String>,
    has_vended_storage_options: bool,
    managed_tags: Option<ManagedTags>,
}

#[derive(Debug)]
pub(super) struct RegisteredManifest {
    path: ObjectPath,
    size: Option<u64>,
}

impl RegisteredManifest {
    pub(super) fn parse(record: &TableVersion, version: i64) -> Result<Self, String> {
        if record.version != version {
            return Err("namespace returned a different version".into());
        }
        let path = ObjectPath::parse(&record.manifest_path)
            .map_err(|err| format!("invalid registered manifest path: {err}"))?;
        let size = record
            .manifest_size
            .map(u64::try_from)
            .transpose()
            .map_err(|_| "invalid registered manifest size".to_string())?;
        if path.extension() != Some("manifest") {
            let filename = path.filename().unwrap_or_default();
            let scheme = ManifestNamingScheme::detect_scheme_staging(filename);
            let valid = filename
                .split_once(".manifest-")
                .is_some_and(|(base, suffix)| {
                    !suffix.is_empty()
                        && base.parse::<u64>().is_ok()
                        && scheme.parse_version(filename) == Some(version as u64)
                });
            if !valid {
                return Err("invalid registered manifest path".into());
            }
        }
        Ok(Self { path, size })
    }

    pub(super) fn matches(&self, location: &ManifestLocation) -> bool {
        self.path == location.path && self.size.is_none_or(|size| Some(size) == location.size)
    }

    pub(super) fn is_final(&self) -> bool {
        self.path.extension() == Some("manifest")
    }
}

#[derive(Debug)]
pub(super) enum InitialPublication {
    Pending,
    Acknowledged,
    Conflict(Option<RegisteredManifest>),
    Failed(String),
}

#[derive(Debug)]
enum NamespaceSnapshot {
    Latest,
    Storage(i64),
    PhysicalTags {
        uri: String,
        managed: bool,
    },
    Creating {
        uri: String,
        publication: Arc<Mutex<InitialPublication>>,
    },
    Registered {
        uri: String,
        record: DescribeTableVersionResponse,
        branch: Option<String>,
    },
}

/// Observes the single describe performed by `DatasetBuilder::from_namespace`.
/// The builder remains the owner of namespace-managed versioning and dynamic
/// storage-option refresh, so all other namespace operations are delegated.
#[derive(Debug)]
struct DescribeObservingNamespace {
    inner: Arc<dyn LanceNamespace>,
    observation: Arc<Mutex<Option<NamespaceDescribeObservation>>>,
    snapshot: NamespaceSnapshot,
}

impl DescribeObservingNamespace {
    fn new(inner: Arc<dyn LanceNamespace>, snapshot: NamespaceSnapshot) -> Self {
        Self {
            inner,
            observation: Arc::new(Mutex::new(None)),
            snapshot,
        }
    }

    fn observation_handle(&self) -> Arc<Mutex<Option<NamespaceDescribeObservation>>> {
        self.observation.clone()
    }
}

#[async_trait]
impl LanceNamespace for DescribeObservingNamespace {
    async fn describe_table(
        &self,
        mut request: DescribeTableRequest,
    ) -> lance_core::Result<DescribeTableResponse> {
        request.with_table_uri = Some(true);
        if !matches!(self.snapshot, NamespaceSnapshot::Latest) {
            if let NamespaceSnapshot::Storage(version) = self.snapshot {
                request.version = Some(version);
            }
            request.load_detailed_metadata = Some(false);
            request.vend_credentials = Some(true);
        }
        let table_id = request.id.clone().unwrap_or_default();
        let mut response = self.inner.describe_table(request).await?;
        response.location = response
            .location
            .map(|location| normalize_s3_uri(&location));
        response.table_uri = response
            .table_uri
            .map(|table_uri| normalize_s3_uri(&table_uri));
        let managed = response.managed_versioning == Some(true);
        // The native builder reads location. A service can return a relative
        // location and supply its complete storage address in table_uri.
        if let Some(uri) = response.table_uri.as_ref().filter(|uri| !uri.is_empty()) {
            response.location = Some(uri.clone());
        }
        let expected = match &self.snapshot {
            NamespaceSnapshot::Registered { uri, .. } | NamespaceSnapshot::Creating { uri, .. } => {
                Some((uri, true))
            }
            NamespaceSnapshot::PhysicalTags { uri, managed } => Some((uri, *managed)),
            _ => None,
        };
        if let Some((uri, expected_managed)) = expected {
            if managed != expected_managed || response.location.as_ref() != Some(uri) {
                return Err(LanceError::io(
                    "namespace table changed while binding a managed snapshot",
                ));
            }
        }
        let mut prior = self.observation.lock().unwrap();
        if !matches!(self.snapshot, NamespaceSnapshot::Latest)
            && prior.as_ref().is_some_and(|old| {
                old.location != response.location || old.managed_tags.is_some() != managed
            })
        {
            return Err(LanceError::io(
                "namespace table changed while refreshing snapshot credentials",
            ));
        }
        *prior = Some(NamespaceDescribeObservation {
            location: response.location.clone(),
            managed_tags: managed.then(|| ManagedTags::new(self.inner.clone(), table_id)),
            has_vended_storage_options: response
                .storage_options
                .as_ref()
                .is_some_and(|options| !options.is_empty()),
        });
        Ok(response)
    }

    async fn describe_table_version(
        &self,
        request: DescribeTableVersionRequest,
    ) -> lance_core::Result<DescribeTableVersionResponse> {
        if let NamespaceSnapshot::Registered { record, branch, .. } = &self.snapshot {
            if request.version == Some(record.version.version) && request.branch == *branch {
                // Load exactly the registration already selected for this bind. A
                // second lookup could return staging and trigger write-side recovery.
                return Ok(record.clone());
            }
        }
        let requested = request.version;
        let result = self.inner.describe_table_version(request).await;
        if let NamespaceSnapshot::Creating { publication, .. } = &self.snapshot {
            if !matches!(*publication.lock().unwrap(), InitialPublication::Pending) {
                // During recovery a canonical manifest alone cannot confirm a catalog commit.
                return result
                    .and_then(|record| {
                        if requested != Some(1) {
                            return Err(LanceError::io("expected the initial version"));
                        }
                        let registered = RegisteredManifest::parse(&record.version, 1)
                            .map_err(LanceError::io)?;
                        if let InitialPublication::Conflict(target) =
                            &mut *publication.lock().unwrap()
                        {
                            *target = Some(registered);
                        }
                        Ok(record)
                    })
                    .map_err(|err| match downcast_namespace_error(&err) {
                        Some(
                            NamespaceError::TableNotFound { .. }
                            | NamespaceError::TableBranchNotFound { .. }
                            | NamespaceError::TableVersionNotFound { .. },
                        ) => LanceError::io(format!(
                            "cannot confirm initial version registration: {err}"
                        )),
                        _ => err,
                    });
            }
        }
        result
    }

    async fn list_table_versions(
        &self,
        request: ListTableVersionsRequest,
    ) -> lance_core::Result<ListTableVersionsResponse> {
        self.inner.list_table_versions(request).await
    }

    async fn create_table_version(
        &self,
        request: CreateTableVersionRequest,
    ) -> lance_core::Result<CreateTableVersionResponse> {
        let NamespaceSnapshot::Creating { publication, .. } = &self.snapshot else {
            return self.inner.create_table_version(request).await;
        };
        let staged_size = request.manifest_size;
        let result = self
            .inner
            .create_table_version(request)
            .await
            .and_then(|response| {
                if response.version.as_ref().is_some_and(|v| {
                    v.version == 1
                        && !v.manifest_path.is_empty()
                        && v.manifest_size
                            .is_none_or(|size| size >= 0 && Some(size) == staged_size)
                }) {
                    Ok(response)
                } else {
                    Err(LanceError::io(
                        "namespace did not acknowledge the first version",
                    ))
                }
            });
        // The external manifest handler maps every failed namespace put to a conflict.
        *publication.lock().unwrap() = match &result {
            Ok(_) => InitialPublication::Acknowledged,
            Err(err)
                if matches!(
                    downcast_namespace_error(err),
                    Some(NamespaceError::ConcurrentModification { .. })
                ) =>
            {
                InitialPublication::Conflict(None)
            }
            Err(err) => InitialPublication::Failed(err.to_string()),
        };
        result
    }

    fn namespace_id(&self) -> String {
        self.inner.namespace_id()
    }
}

async fn load_dataset_from_namespace(
    namespace: Arc<dyn LanceNamespace>,
    table_id_segments: Vec<String>,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
) -> FfiResult<DatasetHandle> {
    let (builder, binding) =
        describe_namespace_dataset(namespace, table_id_segments, NamespaceSnapshot::Latest).await?;
    load_namespace_builder(builder, binding, session, session_ptr).await
}

fn namespace_describe_error(err: LanceError) -> FfiError {
    FfiError::new(
        namespace_error_code(&err, ErrorCode::NamespaceDescribeTable),
        format!("namespace describe_table: {err}"),
    )
}

// Only an initial describe returning TableNotFound can trigger DuckDB's
// retry under a different spelling of a case-sensitive namespace table ID.
fn after_table_discovery(mut err: FfiError) -> FfiError {
    if matches!(err.code, ErrorCode::NamespaceTableNotFound) {
        err.code = ErrorCode::DatasetOpen;
    }
    err
}

async fn describe_namespace_dataset(
    namespace: Arc<dyn LanceNamespace>,
    table_id_segments: Vec<String>,
    snapshot: NamespaceSnapshot,
) -> FfiResult<(DatasetBuilder, NamespaceDescribeObservation)> {
    record_namespace_describe();
    let namespace = Arc::new(DescribeObservingNamespace::new(namespace, snapshot));
    let observation = namespace.observation_handle();
    let builder = DatasetBuilder::from_namespace(namespace, table_id_segments)
        .await
        .map_err(namespace_describe_error)?;
    let binding = observation.lock().unwrap().clone().ok_or_else(|| {
        FfiError::new(
            ErrorCode::NamespaceDescribeTable,
            "namespace builder did not describe the table",
        )
    })?;
    Ok((builder, binding))
}

fn configure_namespace_builder(
    mut builder: DatasetBuilder,
    observation: &NamespaceDescribeObservation,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
) -> FfiResult<DatasetBuilder> {
    if let Some(session) = session {
        builder = builder.with_session(session);
    }

    // A non-empty namespace response is authoritative. Static DuckDB
    // secrets only fill the gap when the namespace did not vend options.
    if !observation.has_vended_storage_options {
        if let Some(location) = observation.location.as_deref() {
            let fallback =
                unsafe { resolve_dataset_storage_options_for_session(session_ptr, location) }
                    .map_err(|err| {
                        FfiError::new(
                            ErrorCode::DatasetOpen,
                            format!("namespace dataset storage option fallback: {err}"),
                        )
                    })?;
            if let Some(options) = fallback {
                builder = builder.with_storage_options(options);
            }
        }
    }
    Ok(builder)
}

async fn load_namespace_builder(
    builder: DatasetBuilder,
    observation: NamespaceDescribeObservation,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
) -> FfiResult<DatasetHandle> {
    let builder = configure_namespace_builder(builder, &observation, session, session_ptr)?;
    let dataset = builder.load().await.map_err(|err| {
        after_table_discovery(FfiError::new(
            namespace_error_code(&err, ErrorCode::DatasetOpen),
            format!("namespace dataset open: {err}"),
        ))
    })?;
    unsafe {
        activate_source_resolution_for_session(session_ptr, &dataset);
    }
    record_dataset_open();
    Ok(DatasetHandle {
        managed_tags: observation.managed_tags,
        ..DatasetHandle::new(Arc::new(dataset))
    })
}

fn storage_options_to_tsv(storage_options: std::collections::HashMap<String, String>) -> String {
    if storage_options.is_empty() {
        return String::new();
    }
    let mut items: Vec<(String, String)> = storage_options.into_iter().collect();
    items.sort_by(|(a, _), (b, _)| a.cmp(b));
    items
        .into_iter()
        .map(|(k, v)| format!("{k}\t{v}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn split_id(id: &str, delimiter: &str) -> Vec<String> {
    if id.is_empty() || id == delimiter {
        Vec::new()
    } else {
        id.split(delimiter).map(ToString::to_string).collect()
    }
}

struct NamespaceConnection {
    endpoint: String,
    bearer_token: Option<String>,
    api_key: Option<String>,
    delimiter: String,
    headers_tsv: Option<String>,
    namespace_parts: Vec<String>,
}

/// # Safety
/// Each pointer must be null or point to a valid NUL-terminated string.
unsafe fn parse_namespace_connection(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
) -> FfiResult<NamespaceConnection> {
    // SAFETY: the outer FFI contract keeps all input C strings valid for this call.
    let endpoint = unsafe { cstr_to_str(endpoint, "endpoint")?.to_string() };
    // SAFETY: this input follows the same live C-string contract.
    let namespace_id = unsafe { cstr_to_str(namespace_id, "namespace_id")? };
    // SAFETY: this input follows the same live C-string contract.
    let bearer_token = unsafe { optional_cstr_to_string(bearer_token, "bearer_token")? };
    // SAFETY: this input follows the same live C-string contract.
    let api_key = unsafe { optional_cstr_to_string(api_key, "api_key")? };
    // SAFETY: this input follows the same live C-string contract.
    let delimiter = unsafe { optional_cstr_to_string(delimiter, "delimiter")? };
    // SAFETY: this input follows the same live C-string contract.
    let headers_tsv = unsafe { optional_cstr_to_string(headers_tsv, "headers_tsv")? };

    let delimiter = delimiter.unwrap_or_else(|| "$".to_string());
    let namespace_parts = split_id(namespace_id, &delimiter);
    Ok(NamespaceConnection {
        endpoint,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        namespace_parts,
    })
}

fn build_namespace(connection: &NamespaceConnection) -> impl LanceNamespace {
    build_config(
        &connection.endpoint,
        connection.bearer_token.as_deref(),
        connection.api_key.as_deref(),
        connection.headers_tsv.as_deref(),
    )
    .delimiter(connection.delimiter.clone())
    .build()
}

fn normalize_listed_tables(
    tables: Vec<String>,
    namespace_id: &str,
    delimiter: &str,
) -> Vec<String> {
    let effective_namespace_id = if namespace_id == delimiter {
        ""
    } else {
        namespace_id
    };
    let namespace_prefix = if effective_namespace_id.is_empty() {
        None
    } else {
        Some(format!("{effective_namespace_id}{delimiter}"))
    };
    let mut seen = HashSet::new();
    tables
        .into_iter()
        .filter_map(|table| {
            let relative = match namespace_prefix.as_deref() {
                Some(prefix) if table.starts_with(prefix) => table[prefix.len()..].to_string(),
                _ if !table.contains(delimiter) => table,
                _ => return None,
            };
            if relative.is_empty() || relative.contains(delimiter) {
                None
            } else {
                Some(relative)
            }
        })
        .filter(|relative| seen.insert(relative.clone()))
        .collect()
}

fn list_tables_inner(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
) -> FfiResult<Vec<String>> {
    let endpoint = unsafe { cstr_to_str(endpoint, "endpoint")? };
    let namespace_id = unsafe { cstr_to_str(namespace_id, "namespace_id")?.to_string() };
    let delimiter = unsafe { optional_cstr_to_string(delimiter, "delimiter")? };
    let bearer_token = unsafe { optional_cstr_to_string(bearer_token, "bearer_token")? };
    let api_key = unsafe { optional_cstr_to_string(api_key, "api_key")? };
    let headers_tsv = unsafe { optional_cstr_to_string(headers_tsv, "headers_tsv")? };

    #[cfg(lance_ffi_fault)]
    super::fault::hit(1);

    let delimiter = delimiter.unwrap_or_else(|| "$".to_string());
    let namespace_parts = split_id(&namespace_id, &delimiter);
    let namespace = build_config(
        endpoint,
        bearer_token.as_deref(),
        api_key.as_deref(),
        headers_tsv.as_deref(),
    )
    .delimiter(delimiter.clone())
    .build();

    let tables = runtime::block_on(async move {
        let mut out = Vec::new();
        let mut page_token: Option<String> = None;
        let mut seen_page_tokens = HashSet::new();
        loop {
            let mut req = ListTablesRequest::new();
            req.id = Some(namespace_parts.clone());
            req.page_token = page_token.clone();
            req.limit = Some(1000);
            let resp = namespace.list_tables(req).await.map_err(|err| {
                FfiError::new(
                    ErrorCode::NamespaceListTables,
                    format!("namespace list_tables: {err}"),
                )
            })?;
            out.extend(resp.tables);
            match resp.page_token {
                Some(token) if !token.is_empty() => {
                    if !seen_page_tokens.insert(token.clone()) {
                        return Err(FfiError::new(
                            ErrorCode::NamespaceListTables,
                            "namespace list_tables: repeated page token",
                        ));
                    }
                    page_token = Some(token);
                }
                _ => break,
            }
        }
        Ok::<_, FfiError>(out)
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??;

    Ok(normalize_listed_tables(tables, &namespace_id, &delimiter))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_list_tables(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    out: *mut LanceStringList,
) -> i32 {
    // SAFETY: caller keeps input C strings live; `out` is null or writable
    // `LanceStringList` storage.
    unsafe {
        export_string_list_with(out, || {
            list_tables_inner(
                endpoint,
                namespace_id,
                bearer_token,
                api_key,
                delimiter,
                headers_tsv,
            )
        })
    }
}

fn list_namespaces_inner(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
) -> FfiResult<Vec<String>> {
    // SAFETY: the exported caller requires valid C strings for the duration of this call.
    let connection = unsafe {
        parse_namespace_connection(
            endpoint,
            namespace_id,
            bearer_token,
            api_key,
            delimiter,
            headers_tsv,
        )
    }?;

    #[cfg(lance_ffi_fault)]
    super::fault::hit(1);

    let namespace = build_namespace(&connection);

    let values = runtime::block_on(async move {
        let mut out = Vec::new();
        let mut page_token: Option<String> = None;
        let mut seen_page_tokens = HashSet::new();
        loop {
            let mut req = ListNamespacesRequest::new();
            req.id = Some(connection.namespace_parts.clone());
            req.page_token = page_token.clone();
            req.limit = Some(1000);
            let resp = namespace.list_namespaces(req).await.map_err(|err| {
                FfiError::new(
                    namespace_error_code(&err, ErrorCode::NamespaceListNamespaces),
                    format!("namespace list_namespaces: {err}"),
                )
            })?;
            out.extend(resp.namespaces);
            match resp.page_token {
                Some(token) if !token.is_empty() => {
                    if !seen_page_tokens.insert(token.clone()) {
                        return Err(FfiError::new(
                            ErrorCode::NamespaceListNamespaces,
                            "namespace list_namespaces: repeated page token",
                        ));
                    }
                    page_token = Some(token);
                }
                _ => break,
            }
        }
        Ok::<_, FfiError>(out)
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??;

    let mut seen = HashSet::with_capacity(values.len());
    Ok(values
        .into_iter()
        .filter(|value| seen.insert(value.clone()))
        .collect())
}

/// List direct child namespaces for a REST namespace.
///
/// # Safety
/// Each input pointer must be null or point to a valid NUL-terminated string.
/// `out` must be null or point to writable storage for a `LanceStringList`.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_list_namespaces(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    out: *mut LanceStringList,
) -> i32 {
    // SAFETY: caller keeps input C strings live; `out` is null or writable
    // `LanceStringList` storage promised by this function's contract.
    unsafe {
        export_string_list_with(out, || {
            list_namespaces_inner(
                endpoint,
                namespace_id,
                bearer_token,
                api_key,
                delimiter,
                headers_tsv,
            )
        })
    }
}

fn create_namespace_inner(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_not_exists: bool,
) -> FfiResult<()> {
    // SAFETY: the exported caller requires valid C strings for the duration of this call.
    let connection = unsafe {
        parse_namespace_connection(
            endpoint,
            namespace_id,
            bearer_token,
            api_key,
            delimiter,
            headers_tsv,
        )
    }?;
    let namespace = build_namespace(&connection);
    let mut req = CreateNamespaceRequest::new();
    req.id = Some(connection.namespace_parts.clone());
    req.mode = Some(if if_not_exists {
        "ExistOk".to_string()
    } else {
        "Create".to_string()
    });

    runtime::block_on(async move { namespace.create_namespace(req).await })
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
        .map(|_| ())
        .or_else(|err| {
            if if_not_exists
                && matches!(
                    downcast_namespace_error(&err),
                    Some(NamespaceError::NamespaceAlreadyExists { .. })
                )
            {
                Ok(())
            } else {
                Err(FfiError::new(
                    namespace_error_code(&err, ErrorCode::NamespaceCreateNamespace),
                    format!("namespace create_namespace: {err}"),
                ))
            }
        })
}

/// Create a namespace through the REST namespace API.
///
/// # Safety
/// Each input pointer must be null or point to a valid NUL-terminated string.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_create_namespace(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_not_exists: bool,
) -> i32 {
    mutation_status(create_namespace_inner(
        endpoint,
        namespace_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        if_not_exists,
    ))
}

fn drop_namespace_inner(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_exists: bool,
    cascade: bool,
) -> FfiResult<()> {
    // SAFETY: the exported caller requires valid C strings for the duration of this call.
    let connection = unsafe {
        parse_namespace_connection(
            endpoint,
            namespace_id,
            bearer_token,
            api_key,
            delimiter,
            headers_tsv,
        )
    }?;
    let namespace = build_namespace(&connection);
    let mut req = DropNamespaceRequest::new();
    req.id = Some(connection.namespace_parts.clone());
    req.mode = Some(if if_exists {
        "Skip".to_string()
    } else {
        "Fail".to_string()
    });
    req.behavior = Some(if cascade {
        "Cascade".to_string()
    } else {
        "Restrict".to_string()
    });

    runtime::block_on(async move { namespace.drop_namespace(req).await })
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
        .map(|_| ())
        .or_else(|err| {
            if if_exists
                && matches!(
                    downcast_namespace_error(&err),
                    Some(NamespaceError::NamespaceNotFound { .. })
                )
            {
                Ok(())
            } else {
                Err(FfiError::new(
                    namespace_error_code(&err, ErrorCode::NamespaceDropNamespace),
                    format!("namespace drop_namespace: {err}"),
                ))
            }
        })
}

/// Drop a namespace through the REST namespace API.
///
/// # Safety
/// Each input pointer must be null or point to a valid NUL-terminated string.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_drop_namespace(
    endpoint: *const c_char,
    namespace_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_exists: bool,
    cascade: bool,
) -> i32 {
    mutation_status(drop_namespace_inner(
        endpoint,
        namespace_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        if_exists,
        cascade,
    ))
}

fn describe_table_info_inner(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    expected_managed_uri: *const c_char,
) -> FfiResult<(String, String)> {
    let expected_managed_uri =
        unsafe { optional_cstr_to_string(expected_managed_uri, "expected managed table URI")? };
    let endpoint = unsafe { cstr_to_str(endpoint, "endpoint")? };
    let table_id = unsafe { cstr_to_str(table_id, "table_id")? };
    let delimiter = unsafe { optional_cstr_to_string(delimiter, "delimiter")? };
    let bearer_token = unsafe { optional_cstr_to_string(bearer_token, "bearer_token")? };
    let api_key = unsafe { optional_cstr_to_string(api_key, "api_key")? };
    let headers_tsv = unsafe { optional_cstr_to_string(headers_tsv, "headers_tsv")? };

    let delimiter = delimiter.unwrap_or_else(|| "$".to_string());
    let namespace = build_config(
        endpoint,
        bearer_token.as_deref(),
        api_key.as_deref(),
        headers_tsv.as_deref(),
    )
    .delimiter(delimiter.clone())
    .build();

    let (location, storage_options_tsv) = runtime::block_on(async move {
        record_namespace_describe();
        let mut req = DescribeTableRequest::new();
        // FIX: a qualified table id (e.g. "catalog.schema.table") must be sent as
        // its multi-segment namespace path, not a single segment. Split on the
        // delimiter so the server sees the full 3-level id instead of "got: 1".
        req.id = Some(
            table_id
                .split(delimiter.as_str())
                .map(|s| s.to_string())
                .collect(),
        );
        req.with_table_uri = Some(true);
        let resp = namespace.describe_table(req).await.map_err(|err| {
            FfiError::new(
                namespace_error_code(&err, ErrorCode::NamespaceDescribeTableInfo),
                format!("namespace describe_table: {err}"),
            )
        })?;
        let location = resp.table_uri.or(resp.location).ok_or_else(|| {
            FfiError::new(
                ErrorCode::NamespaceDescribeTableInfo,
                "namespace describe_table: missing location and table_uri",
            )
        })?;
        let storage_options_tsv = storage_options_to_tsv(resp.storage_options.unwrap_or_default());
        if let Some(uri) = expected_managed_uri {
            if resp.managed_versioning != Some(true) || normalize_s3_uri(&location) != uri {
                return Err(FfiError::new(
                    ErrorCode::NamespaceDescribeTableInfo,
                    "namespace table changed while binding a managed snapshot; retry the query",
                ));
            }
        }
        Ok::<_, FfiError>((location, storage_options_tsv))
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??;

    Ok((location, storage_options_tsv))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_describe_table(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    out_location: *mut *const c_char,
    out_storage_options_tsv: *mut *const c_char,
    expected_managed_uri: *const c_char,
) -> i32 {
    if !out_location.is_null() {
        unsafe {
            std::ptr::write_unaligned(out_location, ptr::null());
        }
    }
    if !out_storage_options_tsv.is_null() {
        unsafe {
            std::ptr::write_unaligned(out_storage_options_tsv, ptr::null());
        }
    }

    match describe_table_info_inner(
        endpoint,
        table_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        expected_managed_uri,
    ) {
        Ok((location, storage_options_tsv)) => {
            let location = (!out_location.is_null()).then(|| {
                CString::new(location).unwrap_or_else(|_| to_c_string("invalid location"))
            });
            let options = (!out_storage_options_tsv.is_null()).then(|| {
                CString::new(storage_options_tsv)
                    .unwrap_or_else(|_| to_c_string("invalid storage options"))
            });
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: each prepared string has a distinct writable output slot.
            unsafe {
                if let Some(location) = location {
                    ptr::write_unaligned(out_location, location.into_raw());
                }
                if let Some(options) = options {
                    ptr::write_unaligned(out_storage_options_tsv, options.into_raw());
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

#[repr(C)]
pub struct LanceNamespaceCreateTarget {
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
}

// The native provider refreshes credentials through the authenticated namespace.
// Each declaration needs its own object-store cache identity in a shared DuckDB session.
#[derive(Debug)]
struct DeclaredCredentials {
    inner: LanceNamespaceStorageOptionsProvider,
    id: u64,
}

#[async_trait]
impl StorageOptionsProvider for DeclaredCredentials {
    async fn fetch_storage_options(&self) -> lance_core::Result<Option<HashMap<String, String>>> {
        self.inner.fetch_storage_options().await
    }

    fn provider_id(&self) -> String {
        format!("duckdb-lance-create-{}", self.id)
    }
}

fn declared_credentials(
    namespace: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    options: HashMap<String, String>,
) -> Arc<StorageOptionsAccessor> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let provider = DeclaredCredentials {
        inner: LanceNamespaceStorageOptionsProvider::new(namespace, table_id),
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
    };
    Arc::new(StorageOptionsAccessor::with_initial_and_provider(
        options,
        Arc::new(provider),
    ))
}

pub(super) struct DeclaredTable {
    pub uri: String,
    pub publication: Option<Arc<Mutex<InitialPublication>>>,
    pub credentials: Option<Arc<StorageOptionsAccessor>>,
    pub commit_handler: Option<Arc<dyn CommitHandler>>,
}

impl LanceNamespaceCreateTarget {
    pub(super) fn declare(&self) -> FfiResult<DeclaredTable> {
        // The writer's FFI call owns the input strings until declaration returns.
        let connection = unsafe {
            parse_namespace_connection(
                self.endpoint,
                self.table_id,
                self.bearer_token,
                self.api_key,
                self.delimiter,
                self.headers_tsv,
            )?
        };
        let namespace: Arc<dyn LanceNamespace> = Arc::new(build_namespace(&connection));
        let table_id = connection.namespace_parts;
        let response = runtime::block_on(namespace.declare_table(DeclareTableRequest {
            id: Some(table_id.clone()),
            ..Default::default()
        }))
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
        .map_err(|err| {
            FfiError::new(
                ErrorCode::NamespaceCreateEmptyTable,
                format!("namespace declare_table: {err}"),
            )
        })?;
        let uri = response
            .location
            .filter(|s| !s.is_empty())
            .map(|s| normalize_s3_uri(&s))
            .ok_or_else(|| {
                FfiError::new(
                    ErrorCode::NamespaceCreateEmptyTable,
                    "namespace declare_table: missing location",
                )
            })?;
        let managed = response.managed_versioning == Some(true);
        let publication = managed.then(|| Arc::new(Mutex::new(InitialPublication::Pending)));
        let namespace: Arc<dyn LanceNamespace> = if let Some(state) = &publication {
            Arc::new(DescribeObservingNamespace::new(
                namespace,
                NamespaceSnapshot::Creating {
                    uri: uri.clone(),
                    publication: state.clone(),
                },
            ))
        } else {
            namespace
        };
        let commit_handler = if managed {
            let store = LanceNamespaceExternalManifestStore::for_table_uri(
                namespace.clone(),
                table_id.clone(),
                &uri,
            )
            .map_err(|err| FfiError::new(ErrorCode::DatasetWriteOpen, err.to_string()))?;
            Some(Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(store),
            }) as Arc<dyn CommitHandler>)
        } else {
            None
        };
        let credentials = response
            .storage_options
            .map(|options| declared_credentials(namespace, table_id, options));
        Ok(DeclaredTable {
            uri,
            publication,
            credentials,
            commit_handler,
        })
    }
}

fn drop_table_inner(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_exists: bool,
) -> FfiResult<()> {
    let endpoint = unsafe { cstr_to_str(endpoint, "endpoint")? };
    let table_id = unsafe { cstr_to_str(table_id, "table_id")? };
    let delimiter = unsafe { optional_cstr_to_string(delimiter, "delimiter")? };
    let bearer_token = unsafe { optional_cstr_to_string(bearer_token, "bearer_token")? };
    let api_key = unsafe { optional_cstr_to_string(api_key, "api_key")? };
    let headers_tsv = unsafe { optional_cstr_to_string(headers_tsv, "headers_tsv")? };

    let delimiter = delimiter.unwrap_or_else(|| "$".to_string());
    let namespace = build_config(
        endpoint,
        bearer_token.as_deref(),
        api_key.as_deref(),
        headers_tsv.as_deref(),
    )
    .delimiter(delimiter.clone())
    .build();

    let table_id_segments: Vec<String> = table_id
        .split(delimiter.as_str())
        .map(|s| s.to_string())
        .collect();
    runtime::block_on(async move {
        let mut req = DropTableRequest::new();
        req.id = Some(table_id_segments);
        match namespace.drop_table(req).await {
            Ok(_) => Ok(()),
            Err(err)
                if if_exists
                    && matches!(
                        downcast_namespace_error(&err),
                        Some(NamespaceError::TableNotFound { .. })
                    ) =>
            {
                Ok(())
            }
            Err(err) => Err(FfiError::new(
                ErrorCode::NamespaceDropTable,
                format!("namespace drop_table '{table_id}': {err}"),
            )),
        }
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_drop_table(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    if_exists: bool,
) -> i32 {
    mutation_status(drop_table_inner(
        endpoint,
        table_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        if_exists,
    ))
}

/// Catalog lookup requests the schema only when the caller needs to bind columns.
fn describe_table_with_schema_inner(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    include_schema: bool,
) -> FfiResult<Option<String>> {
    // SAFETY: the calling FFI operation keeps every C string live.
    let connection = unsafe {
        parse_namespace_connection(
            endpoint,
            table_id,
            bearer_token,
            api_key,
            delimiter,
            headers_tsv,
        )
    }?;
    let namespace = build_namespace(&connection);
    runtime::block_on(async move {
        let resp = namespace
            .describe_table(DescribeTableRequest {
                id: Some(connection.namespace_parts),
                with_table_uri: Some(true),
                load_detailed_metadata: Some(include_schema),
                ..Default::default()
            })
            .await
            .map_err(namespace_describe_error)?;

        let Some(schema) = resp.schema.filter(|_| include_schema) else {
            return Ok(None);
        };

        serde_json::to_string(&schema).map(Some).map_err(|err| {
            FfiError::new(
                ErrorCode::SchemaExport,
                format!("failed to serialize schema: {err}"),
            )
        })
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_describe_table_with_schema(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    out_schema_json: *mut *const c_char,
) -> i32 {
    if !out_schema_json.is_null() {
        unsafe {
            std::ptr::write_unaligned(out_schema_json, ptr::null());
        }
    }

    match describe_table_with_schema_inner(
        endpoint,
        table_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        !out_schema_json.is_null(),
    ) {
        Ok(schema_json) => {
            let schema = schema_json.map(|json| {
                CString::new(json).unwrap_or_else(|_| to_c_string("invalid schema json"))
            });
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if let Some(schema) = schema {
                // SAFETY: a schema was requested only with a writable output.
                unsafe { ptr::write_unaligned(out_schema_json, schema.into_raw()) };
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

/// Identify the REST table and effective request credentials across attachments.
///
/// # Safety
/// Inputs must be live C strings under the same contract as a namespace open.
/// The caller releases the returned string with `lance_free_string`.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_request_identity(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
) -> *const c_char {
    // SAFETY: the caller owns the inputs until this call returns.
    let result = unsafe {
        parse_namespace_connection(
            endpoint,
            table_id,
            bearer_token,
            api_key,
            delimiter,
            headers,
        )
    }
    .and_then(|connection| {
        // The REST SDK appends the operation path before reqwest parses the URL.
        let route = format!("{}/v1/table/", connection.endpoint);
        let route = url::Url::parse(&route)
            .map(|url| url.to_string())
            .unwrap_or(route);
        let headers = request_headers(
            connection.bearer_token.as_deref(),
            connection.api_key.as_deref(),
            connection.headers_tsv.as_deref(),
        );
        serde_json::to_vec(&(
            route,
            connection.delimiter,
            connection.namespace_parts,
            headers,
        ))
        .map(|bytes| blake3::hash(&bytes).to_hex().to_string())
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, err.to_string()))
    });
    match result {
        Ok(identity) => to_c_string(identity).into_raw(),
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null()
        }
    }
}

async fn open_registered_version(
    namespace: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    uri: String,
    version: i64,
    branch: Option<String>,
    allow_storage_fallback: bool,
    session_ptr: *mut c_void,
) -> FfiResult<(Option<DatasetHandle>, String)> {
    let record = namespace
        .describe_table_version(DescribeTableVersionRequest {
            id: Some(table_id.clone()),
            version: Some(version),
            branch: branch.clone(),
            ..Default::default()
        })
        .await
        .map_err(|err| {
            FfiError::new(
                namespace_error_code(&err, ErrorCode::DatasetOpen),
                format!("namespace describe_table_version: {err}"),
            )
        })?;
    let registered = RegisteredManifest::parse(&record.version, version)
        .map_err(|message| FfiError::new(ErrorCode::DatasetOpen, message))?;
    if !registered.is_final() {
        // Older registries expose Lance staging names. Native recovery can
        // issue a COPY. Preserve their existing numeric storage-only read.
        if allow_storage_fallback {
            return Ok((None, uri));
        }
        return Err(FfiError::new(
            ErrorCode::DatasetOpen,
            "tag registration points to a pending manifest",
        ));
    }
    let (builder, binding) = describe_namespace_dataset(
        namespace,
        table_id,
        NamespaceSnapshot::Registered {
            uri: uri.clone(),
            record,
            branch: branch.clone(),
        },
    )
    .await?;
    // SAFETY: the calling FFI operation keeps the optional session live.
    let snapshot_session = unsafe { session_ptr.cast::<super::types::SessionHandle>().as_ref() }
        .map(super::snapshot_cache::snapshot_session);
    let builder = match branch.as_deref() {
        Some(branch) => builder.with_branch(branch, Some(version as u64)),
        None => builder.with_version(version as u64),
    };
    let handle = load_namespace_builder(builder, binding, snapshot_session, session_ptr).await?;
    let location = handle.dataset.manifest_location();
    if handle.dataset.version_id() != version as u64
        || handle.dataset.manifest.branch != branch
        || !registered.matches(location)
    {
        return Err(FfiError::new(
            ErrorCode::DatasetOpen,
            format!("opened manifest does not match the registration for version {version}"),
        ));
    }
    Ok((Some(handle), uri))
}

/// Resolve a table's manifest authority without requesting the current schema.
async fn snapshot_discovery(
    namespace: &dyn LanceNamespace,
    table_id: &[String],
) -> FfiResult<DescribeTableResponse> {
    record_namespace_describe();
    namespace
        .describe_table(DescribeTableRequest {
            id: Some(table_id.to_vec()),
            with_table_uri: Some(true),
            load_detailed_metadata: Some(false),
            ..Default::default()
        })
        .await
        .map_err(namespace_describe_error)
}

fn snapshot_uri(discovery: DescribeTableResponse) -> Option<String> {
    discovery
        .table_uri
        .filter(|uri| !uri.is_empty())
        .or_else(|| discovery.location.filter(|uri| !uri.is_empty()))
        .map(|uri| normalize_s3_uri(&uri))
}

/// A physical tag is a root reference. Reading it needs storage access but
/// does not need the current dataset's schema, manifest, or data files.
async fn physical_tag_refs(
    namespace: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    uri: &str,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
) -> FfiResult<Option<(Arc<ObjectStore>, Refs)>> {
    let (builder, binding) = describe_namespace_dataset(
        namespace,
        table_id,
        NamespaceSnapshot::PhysicalTags {
            uri: uri.to_owned(),
            managed: true,
        },
    )
    .await?;
    let builder = configure_namespace_builder(builder, &binding, session, session_ptr)?;
    let (store, path, handler) = match builder.build_object_store().await {
        Ok(parts) => parts,
        Err(err) if super::namespace_tags::storage_access_denied(&err) => return Ok(None),
        Err(err) => {
            return Err(FfiError::new(
                ErrorCode::DatasetOpen,
                format!("namespace tag storage: {err}"),
            ))
        }
    };
    let refs = Refs::new(
        store.clone(),
        handler,
        BranchLocation {
            path,
            uri: uri.to_owned(),
            branch: None,
        },
    );
    Ok(Some((store, refs)))
}

/// List the authorized tags of a managed REST table without opening its HEAD.
/// Returns 1 for storage-managed tables, 0 for a managed result, and -1 on error.
///
/// # Safety
/// Inputs must be valid C strings or null. The optional session remains live
/// for the call, and `out` is writable storage for a `LanceStringList`.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_namespace_list_tags(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
    session: *mut c_void,
    out: *mut LanceStringList,
) -> i32 {
    let mut unmanaged = false;
    let produce = || {
        // SAFETY: the caller keeps strings and the optional session live.
        let (connection, handle) = unsafe {
            (
                parse_namespace_connection(
                    endpoint,
                    table_id,
                    bearer_token,
                    api_key,
                    delimiter,
                    headers,
                )?,
                optional_session_handle(session)?,
            )
        };
        runtime::block_on(async {
            let namespace = Arc::new(build_namespace(&connection));
            let table_id = connection.namespace_parts;
            let discovery = snapshot_discovery(namespace.as_ref(), &table_id).await?;
            if discovery.managed_versioning != Some(true) {
                unmanaged = true;
                return Ok(Vec::new());
            }
            let authority = ManagedTags::new(namespace.clone(), table_id.clone());
            let mut tags = authority.catalog_tags().await?;
            if let Some(uri) = snapshot_uri(discovery) {
                if let Some((_, refs)) =
                    physical_tag_refs(namespace, table_id, &uri, handle, session).await?
                {
                    authority.overlay_physical(&mut tags, &refs).await?;
                }
            }
            Ok(super::versions::tag_fields(tags))
        })
        .map_err(|err| FfiError::new(ErrorCode::Runtime, err.to_string()))?
    };
    // SAFETY: out is the writable list storage promised by this function's contract.
    let rc = unsafe { export_string_list_with(out, produce) };
    if rc == 0 && unmanaged {
        1
    } else {
        rc
    }
}

async fn open_namespace_version(
    connection: NamespaceConnection,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
    version: i64,
    tag: Option<&str>,
) -> FfiResult<(Option<DatasetHandle>, String)> {
    let namespace = Arc::new(build_namespace(&connection));
    let table_id = connection.namespace_parts;
    if version == 0 && tag.is_none() {
        let handle = load_dataset_from_namespace(namespace, table_id, session, session_ptr).await?;
        let uri = handle.dataset.uri().to_owned();
        return Ok((Some(handle), uri));
    }
    if version < 0 {
        return Err(FfiError::new(
            ErrorCode::DatasetOpen,
            "Lance versions start at 1",
        ));
    }
    // Managed servers may expose fixed versions only through their registry.
    // A lightweight routing request avoids asking either authority to load HEAD.
    let discovery = snapshot_discovery(namespace.as_ref(), &table_id).await?;
    open_discovered_snapshot(
        namespace,
        table_id,
        discovery,
        version,
        tag,
        session,
        session_ptr,
    )
    .await
    .map_err(after_table_discovery)
}

async fn open_discovered_snapshot(
    namespace: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
    discovery: DescribeTableResponse,
    version: i64,
    tag: Option<&str>,
    session: Option<Arc<Session>>,
    session_ptr: *mut c_void,
) -> FfiResult<(Option<DatasetHandle>, String)> {
    let managed = discovery.managed_versioning == Some(true);
    let uri = snapshot_uri(discovery).ok_or_else(|| {
        FfiError::new(
            ErrorCode::NamespaceDescribeTable,
            "missing namespace table URI",
        )
    });
    if managed {
        let uri = uri?;
        let (branch, version) = if let Some(tag) = tag {
            let authority = ManagedTags::new(namespace.clone(), table_id.clone());
            match authority.resolve(tag).await? {
                Some(target) => target,
                None => {
                    let (store, refs) = physical_tag_refs(
                        namespace.clone(),
                        table_id.clone(),
                        &uri,
                        session,
                        session_ptr,
                    )
                    .await?
                    .ok_or_else(|| {
                        FfiError::new(ErrorCode::DatasetOpen, "access to physical tags denied")
                    })?;
                    super::versions::physical_tag_target(&refs, &store, tag).await?
                }
            }
        } else {
            (None, version)
        };
        return open_registered_version(
            namespace,
            table_id,
            uri,
            version,
            branch,
            tag.is_none(),
            session_ptr,
        )
        .await;
    }
    if let Some(tag) = tag {
        let uri = uri?;
        let (builder, binding) = describe_namespace_dataset(
            namespace,
            table_id,
            NamespaceSnapshot::PhysicalTags {
                uri: uri.clone(),
                managed: false,
            },
        )
        .await?;
        let handle = load_namespace_builder(builder, binding, session, session_ptr).await?;
        // An unmanaged namespace may expose a branch URI. Use its loaded
        // branch location to find the dataset root that owns the tag.
        let snapshot = async {
            let target = super::versions::resolve_tag(&handle.dataset, tag).await?;
            handle.dataset.checkout_version(target).await
        }
        .await
        .map_err(|err| {
            FfiError::new(
                ErrorCode::DatasetOpen,
                format!("checkout dataset reference: {err}"),
            )
        })?;
        return Ok((Some(handle.with_dataset(snapshot)), uri));
    }
    let (builder, binding) =
        describe_namespace_dataset(namespace, table_id, NamespaceSnapshot::Storage(version))
            .await?;
    if binding.managed_tags.is_some() {
        return Err(FfiError::new(
            ErrorCode::NamespaceDescribeTable,
            "namespace table changed to managed versioning while binding a storage snapshot",
        ));
    }
    let handle = load_namespace_builder(
        builder.with_version(version as u64),
        binding,
        session,
        session_ptr,
    )
    .await?;
    let uri = handle.dataset.uri().to_owned();
    Ok((Some(handle), uri))
}

/// An open may yield only a URI, and a refresh may yield only a dataset.
/// When uri is present, out_uri must point to an empty writable slot.
pub(super) unsafe fn publish_dataset(
    dataset: Option<DatasetHandle>,
    uri: Option<CString>,
    out_uri: *mut *const c_char,
) -> *mut c_void {
    let dataset = dataset.map(Box::new);
    clear_last_error();
    #[cfg(lance_ffi_fault)]
    super::fault::hit(3);
    if let Some(uri) = uri {
        // SAFETY: the caller requested this URI and owns the slot.
        unsafe { ptr::write_unaligned(out_uri, uri.into_raw()) };
    }
    dataset.map_or(ptr::null_mut(), |handle| Box::into_raw(handle).cast())
}

/// Open the latest dataset or a fixed snapshot. A null handle with a URI
/// keeps the storage-only compatibility path for pending registrations.
///
/// # Safety
/// The caller supplies live C strings, an optional live session, and a writable
/// URI pointer. It releases any returned URI and dataset with the FFI destructors.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_namespace_version(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
    session: *mut c_void,
    version: i64,
    tag: *const c_char,
    out_uri: *mut *const c_char,
) -> *mut c_void {
    // SAFETY: the caller's input lifetimes and writable output contract are unchanged.
    unsafe {
        open_namespace_dataset(
            endpoint,
            table_id,
            bearer_token,
            api_key,
            delimiter,
            headers,
            session,
            version,
            tag,
            out_uri,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn open_namespace_dataset(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
    session: *mut c_void,
    version: i64,
    tag: *const c_char,
    out_uri: *mut *const c_char,
) -> *mut c_void {
    if (version != 0 || !tag.is_null()) && out_uri.is_null() {
        set_last_error(
            ErrorCode::InvalidArgument,
            "missing namespace version URI output",
        );
        return ptr::null_mut();
    }
    // SAFETY: out_uri is checked and writable under the caller contract.
    if !out_uri.is_null() {
        unsafe { ptr::write_unaligned(out_uri, ptr::null()) };
    }
    #[cfg(lance_ffi_fault)]
    super::fault::hit(2);
    let result = (|| {
        // SAFETY: all C strings and the optional session remain live until this call returns.
        let (connection, handle) = unsafe {
            (
                parse_namespace_connection(
                    endpoint,
                    table_id,
                    bearer_token,
                    api_key,
                    delimiter,
                    headers,
                )?,
                optional_session_handle(session)?,
            )
        };
        // SAFETY: the optional tag is a live C string for the duration of this call.
        let tag = if tag.is_null() {
            None
        } else {
            Some(unsafe { cstr_to_str(tag, "tag")? })
        };
        if tag.is_some() && version != 0 {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "expected either a tag or a numeric version",
            ));
        }
        runtime::block_on(open_namespace_version(
            connection, handle, session, version, tag,
        ))
        .map_err(|err| FfiError::new(ErrorCode::Runtime, err.to_string()))?
    })();
    match result {
        Ok((dataset, uri)) => {
            let uri = (!out_uri.is_null()).then(|| to_c_string(uri));
            // SAFETY: the URI slot is writable when supplied.
            unsafe { publish_dataset(dataset, uri, out_uri) }
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_in_namespace(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
    out_uri: *mut *const c_char,
) -> *mut c_void {
    // SAFETY: forwards the caller's C strings and optional result pointer.
    unsafe {
        open_namespace_dataset(
            endpoint,
            table_id,
            bearer_token,
            api_key,
            delimiter,
            headers,
            ptr::null_mut(),
            0,
            ptr::null(),
            out_uri,
        )
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_open_dataset_in_namespace_with_session(
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers: *const c_char,
    session: *mut c_void,
    out_uri: *mut *const c_char,
) -> *mut c_void {
    // SAFETY: the session and C pointers satisfy the same caller contract.
    unsafe {
        open_namespace_dataset(
            endpoint,
            table_id,
            bearer_token,
            api_key,
            delimiter,
            headers,
            session,
            0,
            ptr::null(),
            out_uri,
        )
    }
}

/// Refresh a namespace-backed dataset handle if the table moved or is stale.
///
/// Namespace tables are cached by endpoint/table id rather than by physical
/// URI, so revalidating only the already-resolved handle would miss an
/// external drop/re-create that re-points the table to a new location. This
/// entry point first re-describes the table through the namespace (one
/// namespace round trip — the same order of cost as the namespace open path,
/// which itself starts with a describe) and reopens through the namespace when
/// the location or managed versioning changes. Otherwise, manifest-identity
/// revalidation detects ordinary commits and same-location re-creates (e-tag).
///
/// Namespace-vended credential rotation needs no handling here: the handle
/// was opened via `DatasetBuilder::from_namespace`, which installs Lance's
/// dynamic storage-options provider, so fresh credentials are fetched from
/// the namespace by the object store itself.
///
/// On success writes the refreshed handle (or null when the cached handle is
/// current) to `out_new_dataset`. `out_table_uri` receives the newly resolved
/// table URI only when the table moved; the caller frees it with
/// `lance_free_string`. A caller that installs source resolution must pass a
/// fresh derived session for the replacement dataset. Returns `0` on success
/// and `-1` on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_namespace_checkout_latest_if_stale(
    dataset: *mut c_void,
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    session: *mut c_void,
    out_new_dataset: *mut *mut c_void,
    out_table_uri: *mut *const c_char,
) -> i32 {
    if !out_table_uri.is_null() {
        unsafe {
            std::ptr::write_unaligned(out_table_uri, ptr::null());
        }
    }
    if out_new_dataset.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_new_dataset is null");
        return -1;
    }
    // SAFETY: the required handle slot is non-null and writable.
    unsafe { ptr::write_unaligned(out_new_dataset, ptr::null_mut()) };
    match namespace_checkout_latest_if_stale_inner(
        dataset,
        endpoint,
        table_id,
        bearer_token,
        api_key,
        delimiter,
        headers_tsv,
        session,
    ) {
        Ok((dataset, moved_uri)) => {
            let uri = moved_uri
                .filter(|_| !out_table_uri.is_null())
                .map(|uri| CString::new(uri).unwrap_or_else(|_| to_c_string("invalid uri")));
            // SAFETY: both requested outputs are writable and initialized empty.
            unsafe {
                let handle = publish_dataset(dataset, uri, out_table_uri);
                ptr::write_unaligned(out_new_dataset, handle);
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn namespace_checkout_latest_if_stale_inner(
    dataset: *mut c_void,
    endpoint: *const c_char,
    table_id: *const c_char,
    bearer_token: *const c_char,
    api_key: *const c_char,
    delimiter: *const c_char,
    headers_tsv: *const c_char,
    session: *mut c_void,
) -> FfiResult<(Option<DatasetHandle>, Option<String>)> {
    let session_ptr = session;

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let endpoint = unsafe { cstr_to_str(endpoint, "endpoint")? };
    let table_id = unsafe { cstr_to_str(table_id, "table_id")? };
    let delimiter = unsafe { optional_cstr_to_string(delimiter, "delimiter")? };
    let bearer_token = unsafe { optional_cstr_to_string(bearer_token, "bearer_token")? };
    let api_key = unsafe { optional_cstr_to_string(api_key, "api_key")? };
    let headers_tsv = unsafe { optional_cstr_to_string(headers_tsv, "headers_tsv")? };
    let session = unsafe { optional_session_handle(session)? };

    let delimiter = delimiter.unwrap_or_else(|| "$".to_string());
    let namespace = build_config(
        endpoint,
        bearer_token.as_deref(),
        api_key.as_deref(),
        headers_tsv.as_deref(),
    )
    .delimiter(delimiter.clone())
    .build();
    // FIX: split the qualified id into its namespace segments once (see
    // describe_table_info_inner) and reuse the vector for both the describe
    // below and the namespace reopen, so a multi-level table resolves under
    // the correct namespace during revalidation too.
    let table_id_segments: Vec<String> = table_id
        .split(delimiter.as_str())
        .map(|s| s.to_string())
        .collect();

    let (refreshed, moved_uri) = runtime::block_on(async move {
        // Re-resolve the table location through the namespace before trusting
        // the cached handle: an external drop/re-create can re-point the table
        // to a different physical URI.
        record_namespace_describe();
        let request = DescribeTableRequest {
            id: Some(table_id_segments.clone()),
            // Mirror the other describe paths: request the complete table URI
            // so namespaces that only report `table_uri` (the response model
            // allows omitting `location`) can still be revalidated.
            with_table_uri: Some(true),
            ..Default::default()
        };
        let response = namespace.describe_table(request).await.map_err(|err| {
            FfiError::new(
                namespace_error_code(&err, ErrorCode::NamespaceDescribeTable),
                format!("namespace describe_table: {err}"),
            )
        })?;
        // Match DescribeObservingNamespace at open. A relative location
        // can stay unchanged even when the complete table URI has moved.
        let resolved_uri = response
            .table_uri
            .as_deref()
            .filter(|uri| !uri.is_empty())
            .or(response.location.as_deref())
            .filter(|uri| !uri.is_empty())
            .ok_or_else(|| {
                FfiError::new(
                    ErrorCode::NamespaceDescribeTable,
                    "table location not found in namespace response",
                )
            })?;
        let cached_uri = handle.dataset.uri();
        if normalize_s3_uri(resolved_uri) != cached_uri
            || response.managed_versioning.unwrap_or(false) != handle.managed_tags.is_some()
        {
            // A new manifest authority can point at a different snapshot at
            // the same URI. Rebuild using the namespace's current binding.
            let reopened = load_dataset_from_namespace(
                Arc::new(namespace),
                table_id_segments,
                session,
                session_ptr,
            )
            .await?;
            let uri = reopened.dataset.uri();
            let moved_uri = (uri != cached_uri).then(|| uri.to_string());
            return Ok::<_, FfiError>((Some(reopened), moved_uri));
        }

        // This describe targets the latest commit on the main branch.
        let described_etag = response.e_tag.as_deref().filter(|etag| {
            !etag.is_empty()
                && response.is_only_declared != Some(true)
                && handle.dataset.manifest().branch.is_none()
        });
        // ETags identify a generation at one object path. Version and
        // naming scheme must also match before skipping Lance's lookup.
        if let Some(etag) = described_etag {
            let cached = handle.dataset.manifest_location();
            let scheme = match cached.naming_scheme {
                ManifestNamingScheme::V1 => "V1",
                ManifestNamingScheme::V2 => "V2",
            };
            if cached.e_tag.as_deref() == Some(etag)
                && response.version.and_then(|v| u64::try_from(v).ok()) == Some(cached.version)
                && response.naming_scheme.as_deref() == Some(scheme)
            {
                return Ok((None, None));
            }
        }
        // Rotated namespace-vended credentials do not require a reopen — the
        // handle's object store refreshes them through the dynamic
        // storage-options provider installed at open time.
        let refreshed = super::dataset::refresh_dataset_if_stale(&handle.dataset, described_etag)
            .await
            .map_err(|message| {
                FfiError::new(
                    ErrorCode::DatasetCheckoutLatest,
                    format!("dataset checkout latest if stale: {message}"),
                )
            })?;
        Ok((refreshed.map(|ds| handle.with_dataset(ds)), None))
    })
    .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))??;

    Ok((refreshed, moved_uri))
}

/// Convert a JSON Arrow schema string to Arrow C Data Interface ArrowSchema.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_json_arrow_schema_to_c(
    json_schema: *const c_char,
    out_schema: *mut FFI_ArrowSchema,
) -> i32 {
    if out_schema.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_schema is null");
        return -1;
    }
    let result = (|| {
        let json_str = unsafe { cstr_to_str(json_schema, "json_schema")? };
        let json_arrow: lance_namespace::models::JsonArrowSchema = serde_json::from_str(json_str)
            .map_err(|err| {
            FfiError::new(
                ErrorCode::SchemaExport,
                format!("failed to parse JSON arrow schema: {err}"),
            )
        })?;
        let arrow_schema = convert_json_arrow_schema(&json_arrow).map_err(|err| {
            FfiError::new(
                ErrorCode::SchemaExport,
                format!("failed to convert JSON arrow schema: {err}"),
            )
        })?;
        schema_to_ffi_arrow_schema(&arrow_schema)
    })();

    match result {
        Ok(ffi_schema) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: the caller provides a non-null, empty Arrow schema.
            unsafe { ptr::write_unaligned(out_schema, ffi_schema) };
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::ffi::{CStr, CString};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance::dataset::{WriteMode, WriteParams};
    use lance::Dataset;

    use super::super::dataset::{lance_close_dataset, lance_dataset_count_rows};
    use super::*;
    use crate::ffi::source_resolver::{create_source_session, SourceResolverCallbacks};
    use crate::ffi::types::SessionHandle;
    use crate::runtime;

    #[test]
    fn declared_writers_keep_separate_storage_credentials() {
        let accessor = |key: &str| {
            let namespace =
                Arc::new(build_config("http://localhost", None, Some(key), None).build());
            declared_credentials(
                namespace,
                vec!["db".into(), "t".into()],
                HashMap::from([("credential".into(), key.into())]),
            )
        };
        let first = accessor("first");
        let second = accessor("second");
        assert_ne!(first.accessor_id(), second.accessor_id());
        assert_eq!(first.accessor_id(), Arc::clone(&first).accessor_id());
        assert_eq!(
            first.initial_storage_options().unwrap()["credential"],
            "first"
        );
        assert_eq!(
            second.initial_storage_options().unwrap()["credential"],
            "second"
        );
    }

    #[derive(Default)]
    struct TestResolverBuffers {
        keys: Vec<CString>,
        values: Vec<CString>,
        key_ptrs: Vec<*const c_char>,
        value_ptrs: Vec<*const c_char>,
    }

    thread_local! {
        static TEST_RESOLVER_BUFFERS: RefCell<TestResolverBuffers> =
            RefCell::new(TestResolverBuffers::default());
    }

    struct TestSourceResolver {
        options: Vec<(String, String)>,
        calls: Arc<Mutex<Vec<String>>>,
    }

    unsafe extern "C" fn resolve_test_source(
        resolver: *mut c_void,
        uri: *const c_char,
        out_keys: *mut *const *const c_char,
        out_values: *mut *const *const c_char,
        out_count: *mut usize,
        _out_error: *mut *const c_char,
    ) -> i32 {
        if resolver.is_null() || uri.is_null() {
            return -1;
        }
        let resolver = unsafe { &*(resolver as *const TestSourceResolver) };
        let uri = unsafe { CStr::from_ptr(uri) }
            .to_string_lossy()
            .into_owned();
        resolver.calls.lock().unwrap().push(uri);
        TEST_RESOLVER_BUFFERS.with(|buffers| {
            let mut buffers = buffers.borrow_mut();
            *buffers = TestResolverBuffers {
                keys: resolver
                    .options
                    .iter()
                    .map(|(key, _)| CString::new(key.as_str()).unwrap())
                    .collect(),
                values: resolver
                    .options
                    .iter()
                    .map(|(_, value)| CString::new(value.as_str()).unwrap())
                    .collect(),
                ..Default::default()
            };
            let TestResolverBuffers {
                keys,
                values,
                key_ptrs,
                value_ptrs,
            } = &mut *buffers;
            key_ptrs.extend(keys.iter().map(|key| key.as_ptr()));
            value_ptrs.extend(values.iter().map(|value| value.as_ptr()));
            unsafe {
                *out_count = buffers.keys.len();
                if buffers.keys.is_empty() {
                    *out_keys = ptr::null();
                    *out_values = ptr::null();
                } else {
                    *out_keys = buffers.key_ptrs.as_ptr();
                    *out_values = buffers.value_ptrs.as_ptr();
                }
            }
        });
        0
    }

    unsafe extern "C" fn release_test_source(_: *mut c_void) {
        TEST_RESOLVER_BUFFERS.with(|buffers| {
            *buffers.borrow_mut() = TestResolverBuffers::default();
        });
    }

    unsafe extern "C" fn destroy_test_source(resolver: *mut c_void) {
        if !resolver.is_null() {
            drop(unsafe { Box::from_raw(resolver as *mut TestSourceResolver) });
        }
    }

    fn create_test_source_session(
        parent: &SessionHandle,
        options: Vec<(&str, &str)>,
    ) -> (SessionHandle, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let resolver = Box::new(TestSourceResolver {
            options: options
                .into_iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
            calls: calls.clone(),
        });
        let session = create_source_session(
            parent,
            SourceResolverCallbacks {
                resolver: Box::into_raw(resolver) as *mut c_void,
                resolve_source: Some(resolve_test_source),
                release_source: Some(release_test_source),
                destroy: Some(destroy_test_source),
            },
        )
        .unwrap();
        (session, calls)
    }

    fn dataset_storage_options(handle: *mut c_void) -> std::collections::HashMap<String, String> {
        let handle = unsafe { &*(handle as *const DatasetHandle) };
        handle
            .dataset
            .store_params()
            .and_then(|params| params.storage_options())
            .cloned()
            .unwrap_or_default()
    }

    fn create_parent_session() -> Box<SessionHandle> {
        unsafe {
            Box::from_raw(crate::ffi::session::lance_create_session(0, 0) as *mut SessionHandle)
        }
    }

    fn last_error_message() -> String {
        unsafe { CStr::from_ptr(crate::error::lance_last_error_message()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Commit a batch to `uri` through the Lance Rust API, bypassing any FFI
    /// dataset handle (i.e. acting as an external writer).
    fn external_write(uri: &str, ids: Vec<i32>, mode: WriteMode) {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids))]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
        let params = WriteParams {
            mode,
            ..Default::default()
        };
        runtime::block_on(Dataset::write(reader, uri, Some(params)))
            .unwrap()
            .unwrap();
    }

    /// (endpoint, stop flag, log of raw requests) handed out by
    /// `spawn_describe_server`.
    type MockServer = (String, Arc<Mutex<bool>>, Arc<Mutex<Vec<String>>>);

    /// Minimal REST namespace mock: answers every request with the
    /// `describe_table`-shaped JSON body currently stored in `body`, so tests
    /// can switch between location-only, table_uri-only, and re-pointed
    /// responses (emulating an external drop/re-create that moves the table).
    ///
    /// Every raw request (head + body) is appended to the returned log so
    /// tests can assert on what actually went over the wire. When
    /// `expected_id` is set, requests whose JSON body `id` array differs are
    /// rejected with a 404, emulating a server that resolves multi-level
    /// identifiers: the REST client joins the segments with the delimiter in
    /// the URL path (identical for one segment or many), so the body `id`
    /// array is where a qualified id sent as a single segment shows up.
    fn spawn_describe_server(
        body: Arc<Mutex<String>>,
        expected_id: Option<Vec<&'static str>>,
    ) -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(Mutex::new(false));
        let stop_flag = stop.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let requests_log = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if *stop_flag.lock().unwrap() {
                    break;
                }
                let Ok(mut stream) = stream else {
                    continue;
                };
                // Read the request head and the content-length body so the
                // client sees a complete exchange.
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                let header_end = loop {
                    let Ok(n) = stream.read(&mut chunk) else {
                        break None;
                    };
                    if n == 0 {
                        break None;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break Some(pos + 4);
                    }
                };
                let Some(header_end) = header_end else {
                    continue;
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let content_length = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        if name.eq_ignore_ascii_case("content-length") {
                            value.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                while buf.len() < header_end + content_length {
                    let Ok(n) = stream.read(&mut chunk) else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }

                let request_body = String::from_utf8_lossy(&buf[header_end..]).to_string();
                requests_log
                    .lock()
                    .unwrap()
                    .push(format!("{head}{request_body}"));

                let id_matches = expected_id.as_ref().is_none_or(|expected| {
                    serde_json::from_str::<serde_json::Value>(&request_body)
                        .ok()
                        .and_then(|request| request.get("id").and_then(|id| id.as_array()).cloned())
                        .is_some_and(|segments| {
                            segments
                                .iter()
                                .map(|segment| segment.as_str().unwrap_or_default())
                                .eq(expected.iter().copied())
                        })
                });
                let response = if id_matches {
                    let body = body.lock().unwrap().clone();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    // Spec-shaped error body: the numeric `code` field drives
                    // client-side error classification.
                    let error = "{\"code\": 404, \"error\": \"table not found\"}";
                    format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        error.len(),
                        error
                    )
                };
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (endpoint, stop, requests)
    }

    /// Replay `list_tables` pages in request order; a request beyond the
    /// sequence gets a 500 so an unguarded pagination loop fails loudly.
    fn spawn_paged_server(responses: Vec<&'static str>) -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(Mutex::new(false));
        let stop_flag = stop.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let requests_log = requests.clone();
        std::thread::spawn(move || {
            let mut index = 0;
            for stream in listener.incoming() {
                if *stop_flag.lock().unwrap() {
                    break;
                }
                let Ok(mut stream) = stream else {
                    continue;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                while !buf.windows(4).any(|window| window == b"\r\n\r\n") {
                    let Ok(n) = stream.read(&mut chunk) else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                requests_log
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).to_string());
                let response = match responses.get(index) {
                    Some(body) => format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    ),
                    None => {
                        let body = "{\"code\": 500, \"error\": \"no more pages\"}";
                        format!(
                            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                };
                index += 1;
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (endpoint, stop, requests)
    }

    fn list_tables_with_mock(endpoint: &str) -> FfiResult<Vec<String>> {
        let endpoint = CString::new(endpoint).unwrap();
        let namespace_id = CString::new("ns").unwrap();
        list_tables_inner(
            endpoint.as_ptr(),
            namespace_id.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
        )
    }

    #[test]
    fn list_tables_rejects_repeated_page_token() {
        let (endpoint, stop, requests) = spawn_paged_server(vec![
            r#"{"tables":["t1"],"page_token":"a"}"#,
            r#"{"tables":["t2"],"page_token":"a"}"#,
        ]);
        let err = list_tables_with_mock(&endpoint).unwrap_err();
        assert_eq!(err.code as i32, ErrorCode::NamespaceListTables as i32);
        assert!(
            err.message.contains("repeated page token"),
            "{}",
            err.message
        );
        let log = requests.lock().unwrap();
        assert_eq!(log.len(), 2, "{log:?}");
        assert!(log[1].contains("page_token=a"), "{}", log[1]);
        drop(log);
        *stop.lock().unwrap() = true;
    }

    #[test]
    fn list_tables_accepts_distinct_page_tokens() {
        let (endpoint, stop, requests) = spawn_paged_server(vec![
            r#"{"tables":["t1"],"page_token":"a"}"#,
            r#"{"tables":["t2"],"page_token":"b"}"#,
            r#"{"tables":["t3"],"page_token":""}"#,
        ]);
        assert_eq!(
            list_tables_with_mock(&endpoint).unwrap(),
            vec!["t1", "t2", "t3"]
        );
        assert_eq!(requests.lock().unwrap().len(), 3);
        *stop.lock().unwrap() = true;
    }

    #[test]
    fn test_namespace_checkout_latest_if_stale_rejects_invalid_arguments() {
        unsafe {
            let endpoint = CString::new("http://127.0.0.1:1").unwrap();
            let table_id = CString::new("t").unwrap();
            let mut marker = 0_u8;
            let mut refreshed = ptr::from_mut(&mut marker).cast();
            let mut location = table_id.as_ptr();
            // Null output pointer.
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    ptr::null_mut(),
                    endpoint.as_ptr(),
                    table_id.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                -1
            );
            // Null dataset handle.
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    ptr::null_mut(),
                    endpoint.as_ptr(),
                    table_id.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut location,
                ),
                -1
            );
            assert!(refreshed.is_null() && location.is_null());
        }
    }

    #[test]
    fn namespace_open_falls_back_to_duckdb_secret() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        for (case, storage_options) in [("missing", ""), ("empty", ",\"storage_options\":{}")] {
            let base = std::env::temp_dir().join(format!(
                "ffi-ns-secret-fallback-{case}-{}",
                rand::random::<u64>()
            ));
            let table = base.join("t.lance");
            let uri = table.to_string_lossy().to_string();
            external_write(&uri, vec![1, 2, 3], WriteMode::Create);

            let body = Arc::new(Mutex::new(format!(
                "{{\"location\": \"{uri}\"{storage_options}}}"
            )));
            let (endpoint, stop, requests) = spawn_describe_server(body, None);

            unsafe {
                let endpoint_c = CString::new(endpoint).unwrap();
                let table_id_c = CString::new("t").unwrap();
                let parent = create_parent_session();
                let (session, calls) =
                    create_test_source_session(&parent, vec![("test_option", "from-secret")]);

                let mut opened_uri: *const c_char = ptr::null();
                let handle = lance_open_dataset_in_namespace_with_session(
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &session as *const _ as *mut c_void,
                    &mut opened_uri,
                );
                assert!(!handle.is_null(), "{case}: {}", last_error_message());
                if !opened_uri.is_null() {
                    crate::error::lance_free_string(opened_uri);
                }
                assert_eq!(lance_dataset_count_rows(handle), 3);
                assert_eq!(
                    dataset_storage_options(handle)
                        .get("test_option")
                        .map(String::as_str),
                    Some("from-secret")
                );
                assert_eq!(*calls.lock().unwrap(), vec![uri.clone()]);
                assert_eq!(
                    requests.lock().unwrap().len(),
                    1,
                    "fallback must reuse the open's describe"
                );

                lance_close_dataset(handle);
            }

            *stop.lock().unwrap() = true;
            let _ = std::fs::remove_dir_all(base);
        }
    }

    #[test]
    fn namespace_open_prefers_vended_storage_options_over_duckdb_secret() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base = std::env::temp_dir().join(format!("ffi-ns-vended-{}", rand::random::<u64>()));
        let table = base.join("t.lance");
        let uri = table.to_string_lossy().to_string();
        external_write(&uri, vec![1, 2], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!(
            "{{\"location\": \"{uri}\", \"storage_options\": {{\"test_option\": \"vended\"}}}}"
        )));
        let (endpoint, stop, requests) = spawn_describe_server(body, None);

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("t").unwrap();
            let parent = create_parent_session();
            let (session, calls) =
                create_test_source_session(&parent, vec![("test_option", "from-secret")]);

            let mut opened_uri: *const c_char = ptr::null();
            let handle = lance_open_dataset_in_namespace_with_session(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &session as *const _ as *mut c_void,
                &mut opened_uri,
            );
            assert!(!handle.is_null(), "{}", last_error_message());
            if !opened_uri.is_null() {
                crate::error::lance_free_string(opened_uri);
            }
            assert_eq!(lance_dataset_count_rows(handle), 2);
            assert_eq!(
                dataset_storage_options(handle)
                    .get("test_option")
                    .map(String::as_str),
                Some("vended")
            );
            assert!(calls.lock().unwrap().is_empty());
            assert_eq!(requests.lock().unwrap().len(), 1);

            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn namespace_moved_reopen_uses_duckdb_secret_fallback() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base =
            std::env::temp_dir().join(format!("ffi-ns-moved-fallback-{}", rand::random::<u64>()));
        let table_a = base.join("a.lance");
        let table_b = base.join("b.lance");
        let uri_a = table_a.to_string_lossy().to_string();
        let uri_b = table_b.to_string_lossy().to_string();
        external_write(&uri_a, vec![1, 2, 3], WriteMode::Create);
        external_write(&uri_b, vec![10, 20], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri_a}\"}}")));
        let (endpoint, stop, requests) = spawn_describe_server(body.clone(), None);

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("t").unwrap();
            let parent = create_parent_session();
            let (initial_session, initial_calls) =
                create_test_source_session(&parent, vec![("test_option", "from-secret")]);

            let handle = lance_open_dataset_in_namespace_with_session(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &initial_session as *const _ as *mut c_void,
                ptr::null_mut(),
            );
            assert!(!handle.is_null(), "{}", last_error_message());
            assert_eq!(
                dataset_storage_options(handle)
                    .get("test_option")
                    .map(String::as_str),
                Some("from-secret")
            );

            *body.lock().unwrap() = format!("{{\"location\": \"{uri_b}\"}}");
            let (replacement_session, replacement_calls) =
                create_test_source_session(&parent, vec![("test_option", "from-secret")]);
            let mut replacement: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &replacement_session as *const _ as *mut c_void,
                    &mut replacement,
                    ptr::null_mut(),
                ),
                0,
                "{}",
                last_error_message()
            );
            assert!(!replacement.is_null());
            assert_eq!(lance_dataset_count_rows(replacement), 2);
            assert_eq!(
                dataset_storage_options(replacement)
                    .get("test_option")
                    .map(String::as_str),
                Some("from-secret")
            );
            assert_eq!(*initial_calls.lock().unwrap(), vec![uri_a]);
            assert_eq!(*replacement_calls.lock().unwrap(), vec![uri_b]);
            assert_eq!(
                requests.lock().unwrap().len(),
                3,
                "open, move check, and moved reopen each describe once"
            );

            lance_close_dataset(replacement);
            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn namespace_revalidation_uses_final_manifest_identity() {
        use object_store::ObjectStoreExt;
        use serde_json::Value::Null;

        let _counter_guard = crate::ffi::session::debug_counter_test_lock();
        let base = std::env::temp_dir().join(format!("ffi-ns-etag-{}", rand::random::<u64>()));
        let uri = base.join("t.lance").to_string_lossy().into_owned();
        // Serve both DescribeTable and ListTableVersions from the same snapshot.
        let snapshot = || {
            runtime::block_on(async {
                let dataset = Dataset::open(&uri).await.unwrap();
                let manifest = dataset.manifest_location();
                // Use the same final-object HEAD as the managed commit handler.
                let store = dataset.object_store(None).await.unwrap();
                let meta = store.inner.head(&manifest.path).await.unwrap();
                let scheme = match manifest.naming_scheme {
                    ManifestNamingScheme::V1 => "V1",
                    ManifestNamingScheme::V2 => "V2",
                };
                serde_json::json!({
                    "location": uri, "managed_versioning": true,
                    "version": manifest.version, "naming_scheme": scheme, "e_tag": meta.e_tag.unwrap(),
                    "versions": [{"version": manifest.version, "manifest_path": manifest.path.as_ref()}],
                })
            })
            .unwrap()
        };
        external_write(&uri, vec![1], WriteMode::Create);
        let first = snapshot();
        let body = Arc::new(Mutex::new(first.to_string()));
        let (endpoint, stop, requests) = spawn_describe_server(body.clone(), None);
        let endpoint = CString::new(endpoint).unwrap();

        // SAFETY: the endpoint, table ID, handle and writable output live across each call.
        unsafe {
            let handle = lance_open_dataset_in_namespace(
                endpoint.as_ptr(),
                c"t".as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
            );
            assert!(!handle.is_null(), "{}", last_error_message());
            let revalidate = |response: &serde_json::Value, lists: usize| {
                *body.lock().unwrap() = response.to_string();
                requests.lock().unwrap().clear();
                let mut refreshed = ptr::null_mut();
                assert_eq!(
                    lance_dataset_namespace_checkout_latest_if_stale(
                        handle,
                        endpoint.as_ptr(),
                        c"t".as_ptr(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        ptr::null_mut(),
                        &mut refreshed,
                        ptr::null_mut(),
                    ),
                    0,
                    "{}",
                    last_error_message()
                );
                let log = requests.lock().unwrap();
                assert_eq!(log.len(), 1 + lists, "response: {response}");
                assert!(log[0].contains("/t/describe"));
                assert!(log[1..].iter().all(|r| r.contains("/t/version/list")));
                refreshed
            };
            // Only a complete match can skip ListTableVersions. A misleading
            // response must not replace the handle when Lance sees no change.
            assert!(revalidate(&first, 0).is_null());
            let other = if first["naming_scheme"] == "V1" {
                "V2"
            } else {
                "V1"
            };
            for (field, value) in [
                ("version", Null),
                ("version", 2.into()),
                ("naming_scheme", Null),
                ("naming_scheme", other.into()),
                ("naming_scheme", "unknown".into()),
                ("e_tag", Null),
                ("e_tag", "".into()),
                ("e_tag", "different".into()),
                ("is_only_declared", true.into()),
            ] {
                let mut changed = first.clone();
                changed[field] = value;
                assert!(revalidate(&changed, 1).is_null());
            }

            external_write(&uri, vec![2], WriteMode::Append);
            let mut latest = snapshot();
            let refreshed = revalidate(&latest, 1);
            assert_eq!(lance_dataset_count_rows(refreshed), 2);
            assert_eq!(lance_dataset_count_rows(handle), 1);
            lance_close_dataset(refreshed);

            // A missing or matching ETag alone cannot prove that the handle is current.
            let mut missing = latest.clone();
            missing.as_object_mut().unwrap().remove("e_tag");
            latest["e_tag"] = first["e_tag"].clone();
            for response in [&missing, &latest] {
                let fallback = revalidate(response, 2);
                assert_eq!(lance_dataset_count_rows(fallback), 2);
                lance_close_dataset(fallback);
            }
            lance_close_dataset(handle);
        }
        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_namespace_checkout_latest_if_stale_ignores_storage_option_rotation() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base = std::env::temp_dir().join(format!("ffi-ns-opts-{}", rand::random::<u64>()));
        let table = base.join("t.lance");
        let uri = table.to_string_lossy().to_string();
        external_write(&uri, vec![1, 2, 3], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri}\"}}")));
        let (endpoint, stop, _requests) = spawn_describe_server(body.clone(), None);

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("t").unwrap();

            let mut opened_uri: *const c_char = ptr::null();
            let handle = lance_open_dataset_in_namespace(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut opened_uri,
            );
            assert!(!handle.is_null());
            if !opened_uri.is_null() {
                crate::error::lance_free_string(opened_uri);
            }
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // Same location, no external commit: current.
            let mut refreshed: *mut c_void = ptr::null_mut();
            let mut moved_uri: *const c_char = ptr::null();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());

            // The namespace now vends different storage options for the same
            // location (e.g. rotated credentials). That must NOT force a
            // reopen: the handle's object store refreshes credentials through
            // the dynamic storage-options provider installed at open time.
            *body.lock().unwrap() = format!(
                "{{\"location\": \"{uri}\", \"storage_options\": {{\"test_option\": \"v1\"}}}}"
            );
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());

            // Rotated options must not mask a real external commit: the
            // manifest-identity fallback still refreshes the handle.
            external_write(&uri, vec![4, 5], WriteMode::Append);
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(!refreshed.is_null());
            assert!(moved_uri.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed), 5);

            lance_close_dataset(refreshed);
            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_namespace_checkout_latest_if_stale_follows_moved_table() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base =
            std::env::temp_dir().join(format!("ffi-ns-revalidate-{}", rand::random::<u64>()));
        let table_a = base.join("a.lance");
        let table_b = base.join("b.lance");
        let uri_a = table_a.to_string_lossy().to_string();
        let uri_b = table_b.to_string_lossy().to_string();
        external_write(&uri_a, vec![1, 2, 3], WriteMode::Create);
        external_write(&uri_b, vec![10, 20], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri_a}\"}}")));
        let (endpoint, stop, _requests) = spawn_describe_server(body.clone(), None);

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("t").unwrap();

            let mut opened_uri: *const c_char = ptr::null();
            let handle = lance_open_dataset_in_namespace(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut opened_uri,
            );
            assert!(!handle.is_null());
            if !opened_uri.is_null() {
                crate::error::lance_free_string(opened_uri);
            }
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // Same location, no external commit: the cached handle is current.
            let mut refreshed: *mut c_void = ptr::null_mut();
            let mut moved_uri: *const c_char = ptr::null();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());

            // A namespace that reports only `table_uri` (no `location`) must
            // also revalidate cleanly instead of failing with "table location
            // not found".
            *body.lock().unwrap() = format!("{{\"table_uri\": \"{uri_a}\"}}");
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());
            *body.lock().unwrap() = format!("{{\"location\": \"{uri_a}\"}}");

            // Same location, external append: the manifest-identity fallback
            // must produce a refreshed handle.
            external_write(&uri_a, vec![4, 5], WriteMode::Append);
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(!refreshed.is_null());
            assert!(moved_uri.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed), 5);
            let refreshed_same_location = refreshed;

            // Revalidation must follow the same table_uri as open, even
            // when location still matches the old handle.
            *body.lock().unwrap() =
                serde_json::json!({"location": uri_a, "table_uri": uri_b}).to_string();
            let mut moved: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    refreshed_same_location,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut moved,
                    &mut moved_uri,
                ),
                0
            );
            assert!(!moved.is_null());
            assert_eq!(lance_dataset_count_rows(moved), 2);
            assert!(!moved_uri.is_null());
            let moved_uri_str = std::ffi::CStr::from_ptr(moved_uri)
                .to_string_lossy()
                .to_string();
            assert!(moved_uri_str.contains("b.lance"), "uri: {moved_uri_str}");
            crate::error::lance_free_string(moved_uri);

            lance_close_dataset(moved);
            lance_close_dataset(refreshed_same_location);
            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn namespace_repoint_uses_the_replacement_source_session() {
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base =
            std::env::temp_dir().join(format!("ffi-ns-source-session-{}", rand::random::<u64>()));
        let table_a = base.join("a.lance");
        let table_b = base.join("b.lance");
        let uri_a = table_a.to_string_lossy().to_string();
        let uri_b = table_b.to_string_lossy().to_string();
        external_write(&uri_a, vec![1], WriteMode::Create);
        external_write(&uri_b, vec![2], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri_a}\"}}")));
        let (endpoint, stop, _requests) = spawn_describe_server(body.clone(), None);

        unsafe extern "C" fn allow_primary_empty(
            resolver: *mut c_void,
            uri: *const c_char,
            out_keys: *mut *const *const c_char,
            out_values: *mut *const *const c_char,
            out_count: *mut usize,
            _: *mut *const c_char,
        ) -> i32 {
            if resolver.is_null() || uri.is_null() {
                return -1;
            }
            let allowed = unsafe { &*(resolver as *const [String; 2]) };
            let uri = unsafe { CStr::from_ptr(uri) }.to_string_lossy();
            if allowed.iter().any(|candidate| candidate == uri.as_ref()) {
                unsafe {
                    *out_keys = ptr::null();
                    *out_values = ptr::null();
                    *out_count = 0;
                }
                0
            } else {
                -1
            }
        }
        unsafe extern "C" fn noop(_: *mut c_void) {}
        unsafe extern "C" fn destroy_allowed(resolver: *mut c_void) {
            if !resolver.is_null() {
                unsafe {
                    drop(Box::from_raw(resolver as *mut [String; 2]));
                }
            }
        }

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("t").unwrap();
            let parent = Box::from_raw(
                crate::ffi::session::lance_create_session(0, 0) as *mut SessionHandle
            );
            let callbacks = || SourceResolverCallbacks {
                resolver: Box::into_raw(Box::new([uri_a.clone(), uri_b.clone()])) as *mut c_void,
                resolve_source: Some(allow_primary_empty),
                release_source: Some(noop),
                destroy: Some(destroy_allowed),
            };
            let original_session = create_source_session(&parent, callbacks()).unwrap();
            let replacement_session = create_source_session(&parent, callbacks()).unwrap();

            let original = lance_open_dataset_in_namespace_with_session(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &original_session as *const _ as *mut c_void,
                ptr::null_mut(),
            );
            assert!(!original.is_null());

            *body.lock().unwrap() = format!("{{\"location\": \"{uri_b}\"}}");
            let mut replacement: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    original,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &replacement_session as *const _ as *mut c_void,
                    &mut replacement,
                    ptr::null_mut(),
                ),
                0
            );
            assert!(!replacement.is_null());

            let replacement_handle = &*(replacement as *const crate::ffi::types::DatasetHandle);
            assert!(Arc::ptr_eq(
                &replacement_handle.dataset.session().store_registry(),
                &replacement_session.session.store_registry(),
            ));
            assert!(!Arc::ptr_eq(
                &replacement_handle.dataset.session().store_registry(),
                &parent.session.store_registry(),
            ));

            lance_close_dataset(replacement);
            lance_close_dataset(original);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_namespace_open_and_revalidate_multi_level_table_id() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base = std::env::temp_dir().join(format!("ffi-ns-multi-{}", rand::random::<u64>()));
        let table_a = base.join("a.lance");
        let table_b = base.join("b.lance");
        let uri_a = table_a.to_string_lossy().to_string();
        let uri_b = table_b.to_string_lossy().to_string();
        external_write(&uri_a, vec![1, 2, 3], WriteMode::Create);
        external_write(&uri_b, vec![10, 20], WriteMode::Create);

        // The server only answers for the parsed 3-segment id: a qualified id
        // sent as a single segment gets a 404, so every green assertion below
        // proves the multi-level identifier went over the wire.
        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri_a}\"}}")));
        let (endpoint, stop, requests) =
            spawn_describe_server(body.clone(), Some(vec!["parent", "child", "tbl"]));

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("parent$child$tbl").unwrap();

            let mut opened_uri: *const c_char = ptr::null();
            let handle = lance_open_dataset_in_namespace(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut opened_uri,
            );
            assert!(!handle.is_null());
            if !opened_uri.is_null() {
                crate::error::lance_free_string(opened_uri);
            }
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // The open path must issue exactly one describe (the one inside
            // `DatasetBuilder::from_namespace`), with the segments joined and
            // percent-encoded in the URL path ("$" form-encodes to "%24").
            {
                let log = requests.lock().unwrap();
                assert_eq!(log.len(), 1, "open must describe exactly once");
                assert!(
                    log[0].contains("/v1/table/parent%24child%24tbl/describe"),
                    "request: {}",
                    log[0]
                );
            }

            // Fresh cache hit: revalidation describes under the multi-level
            // id and reports the handle as current.
            let mut refreshed: *mut c_void = ptr::null_mut();
            let mut moved_uri: *const c_char = ptr::null();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());

            // New external commit at the same location: the manifest-identity
            // fallback refreshes the handle.
            external_write(&uri_a, vec![4, 5], WriteMode::Append);
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(!refreshed.is_null());
            assert!(moved_uri.is_null());
            assert_eq!(lance_dataset_count_rows(refreshed), 5);
            let refreshed_same_location = refreshed;

            // Re-point the multi-level table to a new location: revalidation
            // reopens through the namespace (again under the 3-segment id)
            // and reports the moved URI.
            *body.lock().unwrap() = format!("{{\"location\": \"{uri_b}\"}}");
            let mut moved: *mut c_void = ptr::null_mut();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    refreshed_same_location,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut moved,
                    &mut moved_uri,
                ),
                0
            );
            assert!(!moved.is_null());
            assert_eq!(lance_dataset_count_rows(moved), 2);
            assert!(!moved_uri.is_null());
            let moved_uri_str = std::ffi::CStr::from_ptr(moved_uri)
                .to_string_lossy()
                .to_string();
            assert!(moved_uri_str.contains("b.lance"), "uri: {moved_uri_str}");
            crate::error::lance_free_string(moved_uri);

            lance_close_dataset(moved);
            lance_close_dataset(refreshed_same_location);
            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_namespace_revalidate_multi_level_custom_delimiter() {
        // Opening datasets mutates the process-global debug counters, which
        // other tests assert on; serialize with them.
        let _counter_guard = crate::ffi::session::debug_counter_test_lock();

        let base = std::env::temp_dir().join(format!("ffi-ns-delim-{}", rand::random::<u64>()));
        let table = base.join("t.lance");
        let uri = table.to_string_lossy().to_string();
        external_write(&uri, vec![1, 2, 3], WriteMode::Create);

        let body = Arc::new(Mutex::new(format!("{{\"location\": \"{uri}\"}}")));
        let (endpoint, stop, _requests) =
            spawn_describe_server(body.clone(), Some(vec!["parent", "child", "tbl"]));

        unsafe {
            let endpoint_c = CString::new(endpoint).unwrap();
            let table_id_c = CString::new("parent.child.tbl").unwrap();
            let delimiter_c = CString::new(".").unwrap();

            // Without the matching delimiter the qualified id stays a single
            // segment, which does not name the same table: the open must fail.
            let mut opened_uri: *const c_char = ptr::null();
            let unsplit = lance_open_dataset_in_namespace(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(), // default "$" delimiter leaves "parent.child.tbl" whole
                ptr::null(),
                &mut opened_uri,
            );
            assert!(unsplit.is_null());

            // With the configured delimiter the id splits into three segments
            // and resolves.
            let handle = lance_open_dataset_in_namespace(
                endpoint_c.as_ptr(),
                table_id_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                delimiter_c.as_ptr(),
                ptr::null(),
                &mut opened_uri,
            );
            assert!(!handle.is_null());
            if !opened_uri.is_null() {
                crate::error::lance_free_string(opened_uri);
            }
            assert_eq!(lance_dataset_count_rows(handle), 3);

            // Cache-hit revalidation must parse with the same delimiter.
            let mut refreshed: *mut c_void = ptr::null_mut();
            let mut moved_uri: *const c_char = ptr::null();
            assert_eq!(
                lance_dataset_namespace_checkout_latest_if_stale(
                    handle,
                    endpoint_c.as_ptr(),
                    table_id_c.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    delimiter_c.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut refreshed,
                    &mut moved_uri,
                ),
                0
            );
            assert!(refreshed.is_null());
            assert!(moved_uri.is_null());

            lance_close_dataset(handle);
        }

        *stop.lock().unwrap() = true;
        let _ = std::fs::remove_dir_all(base);
    }
}
