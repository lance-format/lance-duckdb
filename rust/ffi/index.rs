use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::transaction::{Operation, Transaction};
use lance::index::scalar::IndexDetails;
use lance::index::vector::{IndexFileVersion, VectorIndexParams};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::IndexType;
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;
use lance_table::io::manifest::read_manifest_indexes;
use serde::{Deserialize, Serialize};

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;

use super::types::{SchemaHandle, StreamHandle};
use super::util::{
    canonicalize_lance_field_path, cstr_to_str, dataset_handle, export_metrics, mutation_status,
    to_c_string, FfiError, FfiResult,
};
use super::write::UncommittedTransaction;

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct OptimizeIndexOptionsInput {
    mode: Option<String>,
    retrain: Option<bool>,
    num_indices_to_merge: Option<usize>,
    enable_partition_rebalancing: Option<bool>,
}

#[derive(Debug, Serialize)]
struct OptimizeIndexMetricsOutput {
    /// `None` when every index of the table was optimized.
    index_name: Option<String>,
    mode: String,
    retrain: bool,
    num_indices_to_merge: Option<usize>,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub extern "C" fn lance_get_index_list_schema(with_coverage: u8) -> *mut c_void {
    clear_last_error();
    Box::into_raw(Box::new(index_list_schema(with_coverage != 0))) as *mut c_void
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_index_list_stream(
    dataset: *mut c_void,
    pending: *const c_void,
    with_coverage: u8,
) -> *mut c_void {
    // The SQL statement borrows its own transaction until the stream owns its batches.
    let pending = unsafe { pending.cast::<UncommittedTransaction>().as_ref() };
    match create_index_list_stream_inner(dataset, pending, with_coverage != 0) {
        Ok(stream) => {
            clear_last_error();
            Box::into_raw(Box::new(stream)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

enum ListedIndex {
    Native(Arc<dyn lance_index::IndexDescription>),
    Legacy(Vec<IndexMetadata>),
}

async fn surviving_indices(
    ds: &Dataset,
    removed: &[IndexMetadata],
) -> lance_core::Result<Vec<ListedIndex>> {
    // The extension stages one named mutation, including all segments of that name.
    let removed_name = removed.first().map(|m| m.name.as_str());
    let original_error = match ds.describe_indices(None).await {
        Ok(indices) => {
            return Ok(indices
                .into_iter()
                .filter(|index| Some(index.name()) != removed_name)
                .map(ListedIndex::Native)
                .collect())
        }
        Err(err) if removed.is_empty() => return Err(err),
        Err(err) => err,
    };
    // A group that the writer just dropped can itself be undescribable.
    // Work from the same query-visible metadata that native SHOW uses.
    let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
    for meta in ds.load_indices().await?.iter() {
        if Some(meta.name.as_str()) != removed_name {
            groups
                .entry(meta.name.clone())
                .or_default()
                .push(meta.clone());
        }
    }
    // Native descriptions require logical row counts for every fragment.
    if !groups.is_empty()
        && ds
            .manifest()
            .fragments
            .iter()
            .any(|f| f.num_rows().is_none())
    {
        return Err(original_error);
    }
    let mut result = Vec::with_capacity(groups.len());
    for (name, group) in groups {
        // Lance's named lookup skips segments without details. Native unfiltered
        // descriptions use the first segment's details and validate all fields.
        if group[0].index_details.is_none() {
            let first = &group[0];
            if group.iter().any(|m| {
                !m.declares_same_fields(first)
                    || (m.fragment_bitmap.is_none() && !lance_index::is_system_index(m))
            }) {
                return Err(original_error);
            }
            result.push(ListedIndex::Legacy(group));
        } else {
            let indices = ds
                .describe_indices(Some(lance_index::IndexCriteria::default().with_name(&name)))
                .await?;
            let mut indices = indices.into_iter();
            let Some(index) = indices.next() else {
                return Err(original_error);
            };
            if indices.next().is_some()
                || index
                    .metadata()
                    .iter()
                    .map(|m| m.uuid)
                    .ne(group.iter().map(|m| m.uuid))
            {
                return Err(original_error);
            }
            result.push(ListedIndex::Native(index));
        }
    }
    Ok(result)
}

struct IndexListRow {
    name: String,
    index_type: String,
    fields: String,
    stats: IndexListStats,
    details: Option<String>,
}

struct IndexListStats {
    rows_indexed: u64,
    segment_count: u64,
    fragments: Option<FragmentCounts>,
}

#[derive(Debug, PartialEq)]
struct FragmentCounts {
    covered: u64,
    current: u64,
    missing: u64,
    stale: u64,
}

fn create_index_list_stream_inner(
    dataset: *mut c_void,
    pending: Option<&UncommittedTransaction>,
    with_coverage: bool,
) -> FfiResult<StreamHandle> {
    let dataset = &unsafe { dataset_handle(dataset)? }.dataset;
    let (added, removed) = match pending.map(|p| &p.transaction.operation) {
        Some(Operation::CreateIndex {
            new_indices,
            removed_indices,
        }) => (new_indices.as_slice(), removed_indices.as_slice()),
        None => (&[][..], &[][..]),
        Some(_) => {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "expected an index transaction",
            ))
        }
    };
    let indices = runtime::block_on(surviving_indices(dataset, removed))
        .map_err(|e| FfiError::new(ErrorCode::Runtime, e.to_string()))?
        .map_err(|e| {
            FfiError::new(
                ErrorCode::DatasetDescribeIndices,
                format!("dataset describe_indices: {e}"),
            )
        })?;
    let mut frag_rows = std::collections::HashMap::<u32, u64>::new();
    let mut dataset_frag_ids = roaring::RoaringBitmap::new();
    for frag in dataset.get_fragments() {
        dataset_frag_ids.insert(frag.id() as u32);
        if let Some(rows) = frag.metadata().num_rows() {
            if let Ok(rows_u64) = u64::try_from(rows) {
                frag_rows.insert(frag.id() as u32, rows_u64);
            }
        }
    }
    let dataset_total_rows = match runtime::block_on(async { dataset.count_rows(None).await }) {
        Ok(Ok(v)) => u64::try_from(v).unwrap_or(u64::MAX),
        _ => u64::MAX,
    };

    let field = |id| {
        dataset
            .schema()
            .field_path(id)
            .unwrap_or_else(|_| format!("_field_id_{id}"))
    };
    let stats = |metadata: &[IndexMetadata],
                 description: Option<&dyn lance_index::IndexDescription>| {
        index_list_stats(
            dataset_total_rows,
            &dataset_frag_ids,
            &frag_rows,
            metadata,
            description,
            with_coverage,
        )
    };
    let mut rows: Vec<_> = indices
        .into_iter()
        .map(|index| match index {
            ListedIndex::Native(d) => IndexListRow {
                name: d.name().to_owned(),
                index_type: d.index_type().to_owned(),
                fields: d
                    .field_ids()
                    .iter()
                    .map(|&id| field(id as i32))
                    .collect::<Vec<_>>()
                    .join(","),
                stats: stats(d.segments(), Some(d.as_ref())),
                details: d.details().ok(),
            },
            ListedIndex::Legacy(group) => {
                let first = &group[0];
                let index_type = lance_index::infer_system_index_type(first)
                    .map(|t| t.to_string())
                    .unwrap_or_else(|| {
                        if first.files.as_ref().is_some_and(|files| {
                            files.iter().any(|f| f.path == lance_index::INDEX_FILE_NAME)
                        }) {
                            "Vector"
                        } else {
                            "Unknown"
                        }
                        .to_owned()
                    });
                IndexListRow {
                    name: first.name.clone(),
                    index_type,
                    fields: first
                        .keyed_fields()
                        .iter()
                        .copied()
                        .map(field)
                        .collect::<Vec<_>>()
                        .join(","),
                    stats: stats(&group, None),
                    details: Some("{}".to_owned()),
                }
            }
        })
        .collect();
    for meta in added {
        let detail = meta
            .index_details
            .clone()
            .map(IndexDetails)
            .ok_or_else(|| {
                FfiError::new(
                    ErrorCode::DatasetDescribeIndices,
                    "missing staged index details",
                )
            })?;
        let plugin = detail
            .get_plugin()
            .map_err(|e| FfiError::new(ErrorCode::DatasetDescribeIndices, e.to_string()))?;
        let position = rows.partition_point(|row| row.name < meta.name);
        rows.insert(
            position,
            IndexListRow {
                name: meta.name.clone(),
                index_type: plugin.name().to_owned(),
                fields: meta
                    .keyed_fields()
                    .iter()
                    .copied()
                    .map(field)
                    .collect::<Vec<_>>()
                    .join(","),
                stats: stats(std::slice::from_ref(meta), None),
                details: plugin
                    .details_as_json(&detail.0)
                    .ok()
                    .map(|v| v.to_string()),
            },
        );
    }

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| &r.name))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.index_type),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.fields),
        )),
        Arc::new(UInt64Array::from_iter_values(
            rows.iter().map(|r| r.stats.rows_indexed),
        )),
        Arc::new(StringArray::from_iter(
            rows.iter().map(|r| r.details.as_deref()),
        )),
    ];
    if with_coverage {
        columns.push(Arc::new(UInt64Array::from_iter_values(
            rows.iter().map(|r| r.stats.segment_count),
        )));
        let counts = |get: fn(&FragmentCounts) -> u64| -> ArrayRef {
            Arc::new(UInt64Array::from_iter(
                rows.iter().map(|r| r.stats.fragments.as_ref().map(get)),
            ))
        };
        columns.extend([
            counts(|f| f.covered),
            counts(|f| f.current),
            counts(|f| f.missing),
            counts(|f| f.stale),
        ]);
    }
    let batch = RecordBatch::try_new(index_list_schema(with_coverage), columns).map_err(|err| {
        FfiError::new(
            ErrorCode::IndexStreamCreate,
            format!("index list batch: {err}"),
        )
    })?;

    Ok(StreamHandle::Batches(vec![batch].into_iter()))
}

// The ABI sees a char **. Each element retains its CString ownership while
// the list is built, including if a later name fails to convert.
#[repr(transparent)]
struct ColumnName(*mut c_char);

impl Drop for ColumnName {
    fn drop(&mut self) {
        // SAFETY: each name is a unique CString transferred below.
        drop(unsafe { std::ffi::CString::from_raw(self.0) });
    }
}

/// Returns an array of column names that have scalar indices.
/// The caller must free the returned array with `lance_free_scalar_indexed_columns`.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_scalar_indexed_columns(
    dataset: *mut c_void,
    out_len: *mut usize,
) -> *mut *mut c_char {
    if out_len.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_len is null");
        return ptr::null_mut();
    }
    // SAFETY: the caller provides writable length storage.
    unsafe { ptr::write_unaligned(out_len, 0) };
    match list_scalar_indexed_columns_inner(dataset) {
        Ok(cols) => {
            let len = cols.len();
            let mut names = Vec::with_capacity(len);
            for col in cols {
                names.push(ColumnName(to_c_string(col).into_raw()));
                #[cfg(lance_ffi_fault)]
                if names.len() == 1 {
                    super::fault::hit(2);
                }
            }
            let names = names.into_boxed_slice();
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if len == 0 {
                return ptr::null_mut();
            }
            // SAFETY: the same writable output receives the published array length.
            unsafe { ptr::write_unaligned(out_len, len) };
            Box::into_raw(names).cast()
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_scalar_indexed_columns(ptr: *mut *mut c_char, len: usize) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: ColumnName has the layout of a single pointer. The caller
    // returns the array unmodified, exactly once, with the published length.
    let names = ptr::slice_from_raw_parts_mut(ptr.cast::<ColumnName>(), len);
    drop(unsafe { Box::from_raw(names) });
}

fn list_scalar_indexed_columns_inner(dataset: *mut c_void) -> FfiResult<Vec<String>> {
    let handle = unsafe { dataset_handle(dataset)? };
    let dataset = handle.dataset.as_ref().clone();

    let descs = match runtime::block_on(async { dataset.describe_indices(None).await }) {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetDescribeIndices,
                format!("dataset describe_indices: {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    let schema = dataset.schema();
    let mut cols = Vec::new();
    for d in descs {
        let idx_type = d.index_type().to_string();
        let normalized = normalize_index_type(&idx_type);
        if is_vector_index_type(&normalized) {
            continue;
        }
        for &field_id in d.field_ids() {
            if let Ok(path) = schema.field_path(field_id as i32) {
                cols.push(path);
            }
        }
    }
    Ok(cols)
}

// Used only when Lance has no description (a pending build or a legacy
// survivor of a pending drop). As in Lance's IndexDescription, an external
// plugin can manage its own coverage and leave an empty bitmap.
fn has_fragment_coverage(segment: &IndexMetadata) -> bool {
    if lance_index::is_system_index(segment) {
        return false;
    }
    let Some(bitmap) = &segment.fragment_bitmap else {
        return false;
    };
    if !bitmap.is_empty() {
        return true;
    }
    let Some(details) = &segment.index_details else {
        return true;
    };
    let details = IndexDetails(details.clone());
    details.is_vector()
        || details
            .get_plugin()
            .is_ok_and(|p| p.supports_optimization())
}

fn index_list_stats(
    dataset_total_rows: u64,
    dataset_frag_ids: &roaring::RoaringBitmap,
    frag_rows: &std::collections::HashMap<u32, u64>,
    metadata: &[IndexMetadata],
    description: Option<&dyn lance_index::IndexDescription>,
    with_coverage: bool,
) -> IndexListStats {
    let mut bitmap = roaring::RoaringBitmap::new();
    for meta in metadata {
        if let Some(b) = &meta.fragment_bitmap {
            bitmap |= b;
        }
    }
    let fragments = if !with_coverage {
        None
    } else if let Some(index) = description {
        // Lance describes the query view after fragment reuse. A missing
        // summary (including system indices) must remain unknown.
        index.fragment_coverage().map(|c| FragmentCounts {
            covered: c.covered_fragment_count,
            current: c.current_fragment_count,
            missing: c.missing_fragment_count,
            stale: c.stale_fragment_count,
        })
    } else if metadata.iter().all(has_fragment_coverage) {
        // A staged build or legacy survivor has no native description.
        // Reuse the union used for its row estimate, counting each ID once.
        let covered = bitmap.intersection_len(dataset_frag_ids);
        Some(FragmentCounts {
            covered,
            current: dataset_frag_ids.len(),
            missing: dataset_frag_ids.len() - covered,
            stale: bitmap.len() - covered,
        })
    } else {
        None
    };
    IndexListStats {
        rows_indexed: estimate_rows_indexed(
            dataset_total_rows,
            dataset_frag_ids,
            frag_rows,
            metadata,
            &bitmap,
            description.map_or(0, |d| d.rows_indexed()),
        ),
        segment_count: metadata.len() as u64,
        fragments,
    }
}

fn estimate_rows_indexed(
    dataset_total_rows: u64,
    dataset_frag_ids: &roaring::RoaringBitmap,
    frag_rows: &std::collections::HashMap<u32, u64>,
    metadata: &[IndexMetadata],
    bitmap: &roaring::RoaringBitmap,
    fallback_rows: u64,
) -> u64 {
    if bitmap.is_empty() {
        // Prefer an explicit 0 for indices without fragment coverage (e.g. untrained scalar).
        // Fall back to the description-provided value if we don't have any bitmap information.
        if metadata
            .iter()
            .all(|m| m.fragment_bitmap.as_ref().is_some_and(|b| b.is_empty()))
        {
            return 0;
        }
        return fallback_rows;
    }

    // If we can't get per-fragment row counts, but the index covers all fragments, then we can
    // still provide a reasonable estimate.
    if dataset_total_rows != u64::MAX && bitmap == dataset_frag_ids {
        return dataset_total_rows;
    }

    let mut total = 0u64;
    for frag_id in bitmap.iter() {
        if let Some(rows) = frag_rows.get(&frag_id) {
            total = total.saturating_add(*rows);
        }
    }
    if total > 0 {
        total
    } else {
        // If fragment row counts are unknown, fall back to whatever the plugin reports.
        // This can be approximate but should at least be non-zero for trained indices.
        fallback_rows
    }
}

/// Outcome of an index DDL mutation at the FFI boundary. `NoOp` is produced
/// only when an IF [NOT] EXISTS clause matches the name; storage and metadata
/// failures are still reported as errors, never as a no-op.
enum IndexMutation {
    Applied(Option<Transaction>),
    NoOp,
}

/// Apply an IF [NOT] EXISTS clause to a typed precondition. `condition` is
/// true when the name already exists (CREATE) or is missing (DROP). Without
/// the clause that condition becomes a distinct typed error; with it, a no-op.
/// All other failures stay errors at the call site.
fn apply_if_clause(
    if_clause: u8,
    condition: bool,
    code: ErrorCode,
    message: impl Into<String>,
) -> FfiResult<Option<IndexMutation>> {
    if !condition {
        return Ok(None);
    }
    if if_clause != 0 {
        return Ok(Some(IndexMutation::NoOp));
    }
    Err(FfiError::new(code, message))
}

/// Index mutations return 0 when applied, 1 for a no-op and -1 on error.
fn export_index_mutation(
    result: FfiResult<IndexMutation>,
    out_transaction: *mut *mut c_void,
) -> i32 {
    match result {
        Ok(IndexMutation::Applied(transaction)) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if let Some(transaction) = transaction {
                // SAFETY: only a non-null, writable slot selects staged mode.
                unsafe {
                    ptr::write_unaligned(
                        out_transaction,
                        UncommittedTransaction::new(transaction).into_raw(),
                    )
                };
            }
            0
        }
        Ok(IndexMutation::NoOp) => {
            clear_last_error();
            1
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_create_index(
    dataset: *mut c_void,
    index_name: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    index_type: *const c_char,
    params_json: *const c_char,
    replace: u8,
    train: u8,
    if_clause: u8,
    out_transaction: *mut *mut c_void,
) -> i32 {
    export_index_mutation(
        dataset_create_index_inner(
            dataset,
            index_name,
            columns,
            columns_len,
            index_type,
            params_json,
            replace,
            train,
            if_clause,
            !out_transaction.is_null(),
        ),
        out_transaction,
    )
}

#[allow(clippy::too_many_arguments)]
fn dataset_create_index_inner(
    dataset: *mut c_void,
    index_name: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    index_type: *const c_char,
    params_json: *const c_char,
    replace: u8,
    train: u8,
    if_clause: u8,
    stage: bool,
) -> FfiResult<IndexMutation> {
    let handle = unsafe { dataset_handle(dataset)? };

    if columns_len == 0 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "columns must be non-empty",
        ));
    }
    if columns.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "columns is null with non-zero length",
        ));
    }

    let index_type = unsafe { cstr_to_str(index_type, "index_type")? };
    let index_type_norm = normalize_index_type(index_type);
    let params_json = if params_json.is_null() {
        None
    } else {
        let s = unsafe { cstr_to_str(params_json, "params_json")? };
        if s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    };

    let columns = unsafe { super::util::optional_cstr_array(columns, columns_len, "columns")? };
    if columns.len() != 1 {
        return Err(FfiError::new(
            ErrorCode::DatasetCreateIndex,
            "only single-column indices are supported",
        ));
    }

    let index_name = if index_name.is_null() {
        None
    } else {
        let s = unsafe { cstr_to_str(index_name, "index_name")? };
        if s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    };

    let if_not_exists = if_clause != 0;
    let unsupported_stage = stage && index_type_norm != "BTREE";
    let staging_error = || {
        FfiError::new(
            ErrorCode::DatasetCreateIndex,
            "only BTREE creation is supported in explicit Lance transactions",
        )
    };
    // Only IF NOT EXISTS can avoid creation. Reject other unsupported
    // requests before reading the manifest.
    if unsupported_stage && !if_not_exists {
        return Err(staging_error());
    }
    let canonical_columns = canonicalize_index_columns(handle.dataset.schema(), &columns)?;

    let (lance_index_type, params) = build_index_params(&index_type_norm, params_json.as_deref())?;

    if if_not_exists && index_name.is_none() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "IF NOT EXISTS requires an index name",
        ));
    }

    let mut ds: Dataset = handle.dataset.as_ref().clone();
    let replace = replace != 0;
    let train = train != 0;
    // IF NOT EXISTS must never replace an existing index, including one a
    // concurrent writer creates between the check below and the builder.
    let effective_replace = replace && !if_not_exists;

    // Check the name on the same dataset handle as the builder, before any
    // replacement happens. This is the only IF NOT EXISTS predicate, so a
    // failure to read the manifest stays an error.
    if let Some(name) = index_name.as_deref() {
        let existing = runtime::block_on(named_index_segments(&ds, name))
            .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
            .map_err(|err| {
                FfiError::new(
                    ErrorCode::DatasetCreateIndex,
                    format!("dataset create_index: {err}"),
                )
            })?;
        if let Some(outcome) = apply_if_clause(
            if_clause,
            !existing.is_empty() && !effective_replace,
            ErrorCode::IndexAlreadyExists,
            format!("Lance index already exists: name={name}"),
        )? {
            return Ok(outcome);
        }
    }

    if unsupported_stage {
        return Err(staging_error());
    }

    let transaction = run_with_large_stack(move || {
        match runtime::block_on(async {
            let cols: [&str; 1] = [canonical_columns[0].as_str()];
            let mut builder = ds.create_index_builder(&cols, lance_index_type, params.as_ref());
            if let Some(name) = index_name {
                builder = builder.name(name);
            }
            let mut builder = builder.replace(effective_replace).train(train);
            if !stage {
                builder.await?;
                return Ok(None);
            }
            let index = builder.execute_uncommitted().await?;
            let removed_indices = if effective_replace {
                named_index_segments(&ds, &index.name).await?
            } else {
                Vec::new()
            };
            Ok::<_, lance_core::Error>(Some(Transaction::new(
                index.dataset_version,
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices,
                },
                None,
            )))
        }) {
            Ok(Ok(transaction)) => Ok(transaction),
            Ok(Err(err)) => Err(FfiError::new(
                ErrorCode::DatasetCreateIndex,
                format!("dataset create_index: {err}"),
            )),
            Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    })??;
    Ok(IndexMutation::Applied(transaction))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_drop_index(
    dataset: *mut c_void,
    index_name: *const c_char,
    if_clause: u8,
    out_transaction: *mut *mut c_void,
) -> i32 {
    export_index_mutation(
        dataset_drop_index_inner(dataset, index_name, if_clause, !out_transaction.is_null()),
        out_transaction,
    )
}

async fn named_index_segments(ds: &Dataset, name: &str) -> lance_core::Result<Vec<IndexMetadata>> {
    let store = ds.object_store(None).await?;
    let indices = read_manifest_indexes(&store, ds.manifest_location(), ds.manifest()).await?;
    Ok(indices
        .into_iter()
        .filter(|index| index.name == name)
        .collect())
}

fn dataset_drop_index_inner(
    dataset: *mut c_void,
    index_name: *const c_char,
    if_clause: u8,
    stage: bool,
) -> FfiResult<IndexMutation> {
    let handle = unsafe { dataset_handle(dataset)? };
    let index_name = unsafe { cstr_to_str(index_name, "index_name")? };
    if index_name.is_empty() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "index_name must be non-empty",
        ));
    }

    let mut ds: Dataset = handle.dataset.as_ref().clone();
    let if_exists = if_clause != 0;
    // A staged drop already needs the manifest segments. With IF EXISTS the
    // same read is the only predicate that may turn a missing name into a
    // no-op; a read failure stays an error.
    if if_exists || stage {
        let removed_indices = runtime::block_on(named_index_segments(&ds, index_name))
            .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))?
            .map_err(|err| {
                FfiError::new(
                    ErrorCode::DatasetDropIndex,
                    format!("dataset drop_index: {err}"),
                )
            })?;
        if let Some(outcome) = apply_if_clause(
            if_clause,
            removed_indices.is_empty(),
            ErrorCode::IndexNotFound,
            format!("Lance index not found: name={index_name}"),
        )? {
            return Ok(outcome);
        }
        if stage {
            return Ok(IndexMutation::Applied(Some(Transaction::new(
                ds.version_id(),
                Operation::CreateIndex {
                    new_indices: vec![],
                    removed_indices,
                },
                None,
            ))));
        }
    }

    match runtime::block_on(ds.drop_index(index_name)) {
        Ok(Ok(())) => Ok(IndexMutation::Applied(None)),
        Ok(Err(err)) => {
            let not_found = matches!(err, lance_core::Error::IndexNotFound { .. });
            if if_exists && not_found {
                return Ok(IndexMutation::NoOp);
            }
            let code = if not_found {
                ErrorCode::IndexNotFound
            } else {
                ErrorCode::DatasetDropIndex
            };
            Err(FfiError::new(code, format!("dataset drop_index: {err}")))
        }
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_prewarm_index(
    dataset: *mut c_void,
    index_name: *const c_char,
) -> i32 {
    match dataset_prewarm_index_inner(dataset, index_name) {
        Ok(()) => {
            clear_last_error();
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn dataset_prewarm_index_inner(dataset: *mut c_void, index_name: *const c_char) -> FfiResult<()> {
    let handle = unsafe { dataset_handle(dataset)? };
    let name = unsafe { cstr_to_str(index_name, "index_name")? };
    runtime::block_on(handle.dataset.prewarm_index(name))
        .map_err(|err| FfiError::new(ErrorCode::Runtime, err.to_string()))?
        .map_err(|err| {
            let code = match err {
                lance_core::Error::IndexNotFound { .. } => ErrorCode::IndexNotFound,
                _ => ErrorCode::DatasetPrewarmIndex,
            };
            FfiError::new(code, err.to_string())
        })
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_optimize_index(
    dataset: *mut c_void,
    index_name: *const c_char,
    retrain: u8,
) -> i32 {
    if index_name.is_null() {
        set_last_error(
            ErrorCode::InvalidArgument,
            "index_name must be non-null".to_string(),
        );
        return -1;
    }
    mutation_status(
        dataset_optimize_index_with_options_inner(dataset, index_name, ptr::null(), retrain != 0)
            .map(drop),
    )
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_optimize_index_with_options(
    dataset: *mut c_void,
    index_name: *const c_char,
    options_json: *const c_char,
    out_metrics_json: *mut *const c_char,
) -> i32 {
    // SAFETY: the optional report slot is writable for this call.
    unsafe {
        export_metrics(
            out_metrics_json,
            "optimize_index metrics_json",
            ErrorCode::DatasetOptimizeIndices,
            || dataset_optimize_index_with_options_inner(dataset, index_name, options_json, false),
        )
    }
}

fn parse_optimize_index_options_json(
    options_json: *const c_char,
    legacy_retrain: bool,
    table_wide: bool,
) -> FfiResult<(OptimizeOptions, String, bool, Option<usize>)> {
    let input = if options_json.is_null() {
        OptimizeIndexOptionsInput::default()
    } else {
        let text = unsafe { CStr::from_ptr(options_json) }
            .to_str()
            .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("options_json utf8: {err}")))?;
        if text.trim().is_empty() {
            OptimizeIndexOptionsInput::default()
        } else {
            serde_json::from_str(text).map_err(|err| {
                FfiError::new(
                    ErrorCode::InvalidArgument,
                    format!("optimize_index options_json parse: {err}"),
                )
            })?
        }
    };

    let mode = if let Some(mode) = input.mode.as_ref() {
        mode.trim().to_ascii_lowercase()
    } else if input.retrain.unwrap_or(false) || legacy_retrain {
        String::from("retrain")
    } else if table_wide {
        // Repeated append-only runs would leave one more segment per run and
        // never rebalance, so a table-wide run defaults to Lance's own choice.
        String::from("auto")
    } else {
        String::from("append")
    };

    let rebalancing = input.enable_partition_rebalancing.unwrap_or(false);
    if rebalancing && mode != "merge" {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "enable_partition_rebalancing is only valid for mode='merge'",
        ));
    }

    let (options, retrain, num_indices_to_merge) = match mode.as_str() {
        "append" => {
            if input.num_indices_to_merge.is_some() {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "num_indices_to_merge is only valid for mode='merge'",
                ));
            }
            (OptimizeOptions::append(), false, Some(0))
        }
        "auto" => {
            if input.num_indices_to_merge.is_some() {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "num_indices_to_merge is only valid for mode='merge'",
                ));
            }
            (OptimizeOptions::new(), false, None)
        }
        "merge" => {
            let num = input.num_indices_to_merge.unwrap_or(1);
            if num == 0 {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "num_indices_to_merge must be > 0 for mode='merge'",
                ));
            }
            let mut options = OptimizeOptions::merge(num);
            if rebalancing {
                options = options.with_partition_rebalancing();
            }
            (options, false, Some(num))
        }
        "retrain" => {
            if input.num_indices_to_merge.is_some() {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "num_indices_to_merge is invalid for mode='retrain'",
                ));
            }
            (OptimizeOptions::retrain(), true, None)
        }
        other => {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                format!("unsupported optimize mode: {other}"),
            ))
        }
    };

    Ok((options, mode, retrain, num_indices_to_merge))
}

fn dataset_optimize_index_with_options_inner(
    dataset: *mut c_void,
    index_name: *const c_char,
    options_json: *const c_char,
    legacy_retrain: bool,
) -> FfiResult<OptimizeIndexMetricsOutput> {
    let handle = unsafe { dataset_handle(dataset)? };
    // A null index_name optimizes every index of the table.
    let index_name_owned = if index_name.is_null() {
        None
    } else {
        let index_name = unsafe { cstr_to_str(index_name, "index_name")? };
        if index_name.is_empty() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "index_name must be non-empty",
            ));
        }
        Some(index_name.to_string())
    };

    let (mut options, mode, retrain, num_indices_to_merge) = parse_optimize_index_options_json(
        options_json,
        legacy_retrain,
        index_name_owned.is_none(),
    )?;
    if let Some(name) = index_name_owned.as_ref() {
        options = options.index_names(vec![name.clone()]);
    }

    let mut ds: Dataset = handle.dataset.as_ref().clone();
    run_with_large_stack(move || {
        match runtime::block_on(async {
            if let Some(name) = &index_name_owned {
                // Maintenance can see registered segments that load_indices() hides from queries.
                let store = ds.object_store(None).await?;
                let indices =
                    read_manifest_indexes(&store, ds.manifest_location(), ds.manifest()).await?;
                if !indices.iter().any(|index| &index.name == name) {
                    return Err(lance_core::Error::index_not_found(format!("name={name}")));
                }
            }
            ds.optimize_indices(&options).await
        }) {
            Ok(Ok(())) => Ok(OptimizeIndexMetricsOutput {
                index_name: index_name_owned,
                mode,
                retrain,
                num_indices_to_merge,
            }),
            Ok(Err(err)) => Err(FfiError::new(
                ErrorCode::DatasetOptimizeIndices,
                format!("dataset optimize_indices: {err}"),
            )),
            Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    })?
}

fn normalize_index_type(index_type: &str) -> String {
    index_type
        .trim()
        .to_ascii_uppercase()
        .replace(['-', ' '], "_")
}

fn canonicalize_index_columns(
    schema: &lance_core::datatypes::Schema,
    columns: &[String],
) -> FfiResult<Vec<String>> {
    columns
        .iter()
        .map(|column| canonicalize_lance_field_path(schema, column, "index column"))
        .collect()
}

fn build_index_params(
    index_type: &str,
    params_json: Option<&str>,
) -> FfiResult<(IndexType, Box<dyn lance_index::IndexParams + Send + Sync>)> {
    if is_vector_index_type(index_type) {
        let params = build_vector_params(index_type, params_json)?;
        return Ok((IndexType::Vector, Box::new(params)));
    }

    let scalar_type = match index_type {
        "BTREE" => IndexType::BTree,
        "BITMAP" => IndexType::Bitmap,
        "ZONEMAP" => IndexType::ZoneMap,
        "BLOOMFILTER" | "BLOOM_FILTER" => IndexType::BloomFilter,
        "INVERTED" => IndexType::Inverted,
        "NGRAM" | "N_GRAM" => IndexType::NGram,
        "LABELLIST" | "LABEL_LIST" => IndexType::LabelList,
        other => {
            return Err(FfiError::new(
                ErrorCode::DatasetCreateIndex,
                format!("unsupported index_type: {other}"),
            ))
        }
    };

    let mut params = ScalarIndexParams::for_builtin(scalar_type.try_into().map_err(|err| {
        FfiError::new(
            ErrorCode::DatasetCreateIndex,
            format!("scalar index type: {err}"),
        )
    })?);
    if let Some(json) = params_json {
        params.params = Some(json.to_string());
    } else if scalar_type == IndexType::Inverted {
        // lance-index's InvertedIndexParams requires at least `base_tokenizer` and `language`.
        // Provide a stable default that is also eligible for query acceleration.
        params.params =
            Some(r#"{"base_tokenizer":"simple","language":"English","stem":false}"#.to_string());
    }
    Ok((scalar_type, Box::new(params)))
}

fn is_vector_index_type(index_type: &str) -> bool {
    matches!(
        index_type,
        "IVF_FLAT"
            | "IVF_PQ"
            | "IVF_SQ"
            | "IVF_RQ"
            | "IVF_HNSW_FLAT"
            | "IVF_HNSW_PQ"
            | "IVF_HNSW_SQ"
    )
}

/// Options a vector index reads from `params_json`. An unknown name or a value
/// of the wrong type is an error instead of a silent default, as for the
/// index optimize options above.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct VectorIndexOptions {
    metric_type: Option<String>,
    version: Option<String>,
    num_partitions: Option<usize>,
    num_bits: Option<u8>,
    num_sub_vectors: Option<usize>,
    max_iterations: Option<usize>,
    sample_rate: Option<usize>,
    hnsw_m: Option<usize>,
    hnsw_ef_construction: Option<usize>,
    hnsw_max_level: Option<u16>,
    /// `null` disables prefetching; leaving the option out keeps Lance's default.
    #[serde(deserialize_with = "deserialize_present")]
    hnsw_prefetch_distance: Option<Option<usize>>,
}

/// Wraps a present value, `null` included, in `Some`; a missing field keeps
/// the container default (`None`).
fn deserialize_present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

impl VectorIndexOptions {
    /// The first option set here that `index_type` does not read. The
    /// destructuring names every field, so a new option does not compile until
    /// it is listed here.
    fn unused_by(&self, index_type: &str) -> Option<&'static str> {
        let Self {
            metric_type: _,
            version: _,
            num_partitions: _,
            num_bits,
            num_sub_vectors,
            max_iterations,
            sample_rate,
            hnsw_m,
            hnsw_ef_construction,
            hnsw_max_level,
            hnsw_prefetch_distance,
        } = self;
        let pq = matches!(index_type, "IVF_PQ" | "IVF_HNSW_PQ");
        let sq = matches!(index_type, "IVF_SQ" | "IVF_HNSW_SQ");
        let hnsw = index_type.starts_with("IVF_HNSW_");
        let reads_num_bits = pq || sq || index_type == "IVF_RQ";
        [
            ("num_bits", num_bits.is_some(), reads_num_bits),
            ("num_sub_vectors", num_sub_vectors.is_some(), pq),
            ("max_iterations", max_iterations.is_some(), pq),
            ("sample_rate", sample_rate.is_some(), sq),
            ("hnsw_m", hnsw_m.is_some(), hnsw),
            ("hnsw_ef_construction", hnsw_ef_construction.is_some(), hnsw),
            ("hnsw_max_level", hnsw_max_level.is_some(), hnsw),
            (
                "hnsw_prefetch_distance",
                hnsw_prefetch_distance.is_some(),
                hnsw,
            ),
        ]
        .into_iter()
        .find(|(_, set, read)| *set && !*read)
        .map(|(name, _, _)| name)
    }

    fn hnsw(&self) -> HnswBuildParams {
        let mut hnsw = HnswBuildParams::default();
        if let Some(m) = self.hnsw_m {
            hnsw.m = m;
        }
        if let Some(ef_construction) = self.hnsw_ef_construction {
            hnsw.ef_construction = ef_construction;
        }
        if let Some(max_level) = self.hnsw_max_level {
            hnsw.max_level = max_level;
        }
        if let Some(prefetch_distance) = self.hnsw_prefetch_distance {
            hnsw.prefetch_distance = prefetch_distance;
        }
        hnsw
    }

    fn sq(&self) -> lance_index::vector::sq::builder::SQBuildParams {
        lance_index::vector::sq::builder::SQBuildParams {
            num_bits: self.num_bits.unwrap_or(8).into(),
            sample_rate: self.sample_rate.unwrap_or(256),
        }
    }
}

fn build_vector_params(
    index_type: &str,
    params_json: Option<&str>,
) -> FfiResult<VectorIndexParams> {
    let options: VectorIndexOptions = match params_json {
        // serde also fills a struct from a JSON array, by field position, so
        // only an object names its options.
        Some(json) if !json.trim_start().starts_with('{') => {
            return Err(FfiError::new(
                ErrorCode::DatasetCreateIndex,
                format!("{index_type} options must be a JSON object"),
            ))
        }
        Some(json) => serde_json::from_str(json).map_err(|err| {
            FfiError::new(
                ErrorCode::DatasetCreateIndex,
                format!("{index_type} options: {err}"),
            )
        })?,
        None => VectorIndexOptions::default(),
    };
    if let Some(name) = options.unused_by(index_type) {
        return Err(FfiError::new(
            ErrorCode::DatasetCreateIndex,
            format!("{index_type} does not accept option '{name}'"),
        ));
    }

    let metric = options.metric_type.as_deref().unwrap_or("l2");
    let metric_type = DistanceType::try_from(metric).map_err(|err| {
        FfiError::new(ErrorCode::DatasetCreateIndex, format!("metric_type: {err}"))
    })?;
    let version = IndexFileVersion::try_from(options.version.as_deref().unwrap_or("v3"))
        .map_err(|err| FfiError::new(ErrorCode::DatasetCreateIndex, format!("version: {err}")))?;
    // Lance reads the file version only for IVF_PQ and builds V3 for the rest.
    if matches!(version, IndexFileVersion::Legacy) && index_type != "IVF_PQ" {
        return Err(FfiError::new(
            ErrorCode::DatasetCreateIndex,
            format!("{index_type} does not accept version 'legacy'"),
        ));
    }
    let num_partitions = options.num_partitions.unwrap_or(256);
    let ivf = || lance_index::vector::ivf::IvfBuildParams::new(num_partitions);

    let mut out = match index_type {
        "IVF_FLAT" => VectorIndexParams::ivf_flat(num_partitions, metric_type),
        "IVF_PQ" => VectorIndexParams::ivf_pq(
            num_partitions,
            options.num_bits.unwrap_or(8),
            options.num_sub_vectors.unwrap_or(16),
            metric_type,
            options.max_iterations.unwrap_or(50),
        ),
        "IVF_RQ" => {
            VectorIndexParams::ivf_rq(num_partitions, options.num_bits.unwrap_or(8), metric_type)
        }
        "IVF_SQ" => VectorIndexParams::with_ivf_sq_params(metric_type, ivf(), options.sq()),
        "IVF_HNSW_FLAT" => VectorIndexParams::ivf_hnsw(metric_type, ivf(), options.hnsw()),
        "IVF_HNSW_PQ" => {
            let mut pq = PQBuildParams::default();
            if let Some(num_bits) = options.num_bits {
                pq.num_bits = num_bits.into();
            }
            if let Some(num_sub_vectors) = options.num_sub_vectors {
                pq.num_sub_vectors = num_sub_vectors;
            }
            if let Some(max_iterations) = options.max_iterations {
                pq.max_iters = max_iterations;
            }
            VectorIndexParams::with_ivf_hnsw_pq_params(metric_type, ivf(), options.hnsw(), pq)
        }
        "IVF_HNSW_SQ" => VectorIndexParams::with_ivf_hnsw_sq_params(
            metric_type,
            ivf(),
            options.hnsw(),
            options.sq(),
        ),
        other => {
            return Err(FfiError::new(
                ErrorCode::DatasetCreateIndex,
                format!("unsupported vector index_type: {other}"),
            ))
        }
    };
    out.version(version);
    Ok(out)
}

fn run_with_large_stack<T>(f: impl FnOnce() -> T + Send + 'static) -> FfiResult<T>
where
    T: Send + 'static,
{
    const STACK_SIZE: usize = 32 * 1024 * 1024;
    let hook = runtime::interrupt_hook();
    let handle = std::thread::Builder::new()
        .name("lance_duckdb_index".to_string())
        .stack_size(STACK_SIZE)
        .spawn(move || {
            runtime::set_interrupt_hook(hook);
            f()
        })
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("spawn: {err}")))?;
    handle
        .join()
        .map_err(|_| FfiError::new(ErrorCode::Runtime, "thread panicked"))
}

fn index_list_schema(with_coverage: bool) -> SchemaHandle {
    let mut fields = vec![
        Field::new("index_name", DataType::Utf8, false),
        Field::new("index_type", DataType::Utf8, false),
        Field::new("fields", DataType::Utf8, false),
        Field::new("rows_indexed", DataType::UInt64, false),
        Field::new("details", DataType::Utf8, true),
    ];
    if with_coverage {
        fields.extend([
            Field::new("segment_count", DataType::UInt64, false),
            Field::new("covered_fragment_count", DataType::UInt64, true),
            Field::new("current_fragment_count", DataType::UInt64, true),
            Field::new("missing_fragment_count", DataType::UInt64, true),
            Field::new("stale_fragment_count", DataType::UInt64, true),
        ]);
    }
    Arc::new(Schema::new(fields))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};

    #[test]
    fn no_op_does_not_publish_a_pending_index() {
        let mut marker = 0_u8;
        let original = ptr::from_mut(&mut marker).cast();
        let mut pending = original;
        assert_eq!(
            export_index_mutation(Ok(IndexMutation::NoOp), &mut pending),
            1
        );
        assert_eq!(pending, original);
    }

    #[test]
    fn if_clause_turns_only_typed_preconditions_into_no_ops() {
        assert!(apply_if_clause(1, false, ErrorCode::IndexAlreadyExists, "")
            .unwrap()
            .is_none());
        assert!(matches!(
            apply_if_clause(1, true, ErrorCode::IndexAlreadyExists, "").unwrap(),
            Some(IndexMutation::NoOp)
        ));
        match apply_if_clause(0, true, ErrorCode::IndexAlreadyExists, "duplicate") {
            Err(err) => {
                assert!(matches!(err.code, ErrorCode::IndexAlreadyExists));
                assert_eq!(err.message, "duplicate");
            }
            _ => panic!("a duplicate name must stay a typed error"),
        }

        assert!(apply_if_clause(1, false, ErrorCode::IndexNotFound, "")
            .unwrap()
            .is_none());
        assert!(matches!(
            apply_if_clause(1, true, ErrorCode::IndexNotFound, "").unwrap(),
            Some(IndexMutation::NoOp)
        ));
        match apply_if_clause(0, true, ErrorCode::IndexNotFound, "missing") {
            Err(err) => assert!(matches!(err.code, ErrorCode::IndexNotFound)),
            _ => panic!("a missing name must stay a typed error"),
        }
    }

    #[tokio::test]
    async fn pending_drop_hides_an_undescribable_index_and_keeps_legacy_groups() {
        use arrow::array::{Int32Array, RecordBatchIterator};
        use lance::dataset::CommitBuilder;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))])
            .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let ds = Dataset::write(reader, "memory://pending-index-drop", None)
            .await
            .unwrap();
        let keep = IndexMetadata {
            uuid: "00000000-0000-0000-0000-000000000001".parse().unwrap(),
            name: "keep".to_owned(),
            fields: vec![ds.schema().field("id").unwrap().id],
            covering_fields: vec![],
            dataset_version: ds.version_id(),
            fragment_bitmap: Some([0u32].into_iter().collect()),
            index_version: 0,
            index_details: None,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
        };
        let drop = IndexMetadata {
            uuid: "00000000-0000-0000-0000-000000000002".parse().unwrap(),
            name: "drop".to_owned(),
            fragment_bitmap: None,
            ..keep.clone()
        };
        let txn = Transaction::new(
            ds.version_id(),
            Operation::CreateIndex {
                new_indices: vec![keep.clone(), drop.clone()],
                removed_indices: vec![],
            },
            None,
        );
        let ds = CommitBuilder::new(Arc::new(ds)).execute(txn).await.unwrap();
        assert!(ds.describe_indices(None).await.is_err());
        // The IF [NOT] EXISTS predicate reads the manifest, so it also sees an
        // index that cannot be described by this build.
        let named = named_index_segments(&ds, "keep").await.unwrap();
        assert!(matches!(named.as_slice(), [index] if index.uuid == keep.uuid));
        assert!(named_index_segments(&ds, "missing")
            .await
            .unwrap()
            .is_empty());
        let visible = surviving_indices(&ds, &[drop]).await.unwrap();
        assert!(
            matches!(visible.as_slice(), [ListedIndex::Legacy(group)] if group.len() == 1 && group[0].uuid == keep.uuid)
        );
        assert!(surviving_indices(&ds, std::slice::from_ref(&keep))
            .await
            .is_err());
        check_legacy_coverage(keep);
    }

    fn check_legacy_coverage(keep: IndexMetadata) {
        let current = [0u32, 1].into_iter().collect();
        let counts = |segments: &[IndexMetadata]| {
            index_list_stats(2, &current, &[(0, 1), (1, 1)].into(), segments, None, true)
        };
        let mut second = keep.clone();
        second.uuid = "00000000-0000-0000-0000-000000000003".parse().unwrap();
        second.fragment_bitmap = Some([0u32, 9].into_iter().collect());
        let stats = counts(&[keep.clone(), second.clone()]);
        assert_eq!(stats.rows_indexed, 1);
        assert_eq!(stats.segment_count, 2);
        assert_eq!(
            stats.fragments,
            Some(FragmentCounts {
                covered: 1,
                current: 2,
                missing: 1,
                stale: 1
            })
        );
        second.fragment_bitmap = Some([9u32].into_iter().collect());
        assert_eq!(
            counts(std::slice::from_ref(&second))
                .fragments
                .unwrap()
                .covered,
            0
        );
        second.fragment_bitmap = None;
        assert!(!has_fragment_coverage(&second));
        second.fragment_bitmap = Some(Default::default());
        assert!(has_fragment_coverage(&second));
        second.index_details = Some(Default::default());
        assert_eq!(counts(&[keep, second.clone()]).fragments, None);
        second.name = "__lance_frag_reuse".into();
        second.index_details = None;
        assert_eq!(counts(&[second]).fragments, None);
    }

    fn nested_schema() -> lance_core::datatypes::Schema {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new(
                "left_struct",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "value",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
            ArrowField::new(
                "right_struct",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "value",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
            ArrowField::new(
                "dotted",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "literal.dot",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
        ]);
        let mut schema = lance_core::datatypes::Schema::try_from(&arrow).unwrap();
        schema.set_field_id(None);
        schema
    }

    #[test]
    fn canonicalizes_nested_index_columns() {
        let schema = nested_schema();

        assert_eq!(
            canonicalize_lance_field_path(&schema, "left_struct.value", "index column").unwrap(),
            "left_struct.value"
        );
        assert_eq!(
            canonicalize_lance_field_path(&schema, "right_struct.value", "index column").unwrap(),
            "right_struct.value"
        );
        assert_eq!(
            canonicalize_lance_field_path(&schema, "dotted.`literal.dot`", "index column").unwrap(),
            "dotted.`literal.dot`"
        );
    }

    #[test]
    fn canonicalizes_case_insensitive_index_columns() {
        let schema = nested_schema();

        assert_eq!(
            canonicalize_lance_field_path(&schema, "LEFT_STRUCT.VALUE", "index column").unwrap(),
            "left_struct.value"
        );
        assert_eq!(
            canonicalize_lance_field_path(&schema, "DOTTED.`LITERAL.DOT`", "index column").unwrap(),
            "dotted.`literal.dot`"
        );
    }

    #[test]
    fn rejects_ambiguous_leaf_without_parent_path() {
        let schema = nested_schema();
        let err = canonicalize_lance_field_path(&schema, "value", "index column").unwrap_err();

        assert!(err.message.contains("index column not found"));
    }

    fn hnsw_values(hnsw: &HnswBuildParams) -> String {
        format!(
            "hnsw {} {} {} {:?}",
            hnsw.m, hnsw.ef_construction, hnsw.max_level, hnsw.prefetch_distance
        )
    }

    /// The option values each stage of `params` carries.
    fn stage_values(params: &VectorIndexParams) -> Vec<String> {
        use lance::index::vector::StageParams;
        params
            .stages
            .iter()
            .map(|stage| match stage {
                StageParams::Ivf(ivf) => format!("ivf {:?}", ivf.num_partitions),
                StageParams::PQ(pq) => {
                    format!("pq {} {} {}", pq.num_bits, pq.num_sub_vectors, pq.max_iters)
                }
                StageParams::SQ(sq) => format!("sq {} {}", sq.num_bits, sq.sample_rate),
                StageParams::RQ(rq) => format!("rq {}", rq.num_bits),
                StageParams::Hnsw(hnsw) => hnsw_values(hnsw),
            })
            .collect()
    }

    #[test]
    fn vector_index_options_are_applied() {
        let params = build_vector_params(
            "IVF_FLAT",
            Some(r#"{"metric_type":"cosine","num_partitions":2,"version":"v3"}"#),
        )
        .unwrap();
        assert_eq!(params.metric_type, DistanceType::Cosine);
        assert_eq!(stage_values(&params), ["ivf Some(2)"]);

        let params = build_vector_params("IVF_PQ", Some(r#"{"version":"legacy"}"#)).unwrap();
        assert!(matches!(params.version, IndexFileVersion::Legacy));

        // Every option a type reads reaches its stage, and an HNSW option left
        // out keeps Lance's default. `null` disables HNSW prefetching.
        let hnsw_default = hnsw_values(&HnswBuildParams::default());
        let hnsw_m8 = hnsw_values(&HnswBuildParams {
            m: 8,
            ..Default::default()
        });
        let hnsw_prefetch4 = hnsw_values(&HnswBuildParams {
            prefetch_distance: Some(4),
            ..Default::default()
        });
        for (index_type, json, expected) in [
            (
                "IVF_PQ",
                r#"{"num_partitions":2,"num_bits":4,"num_sub_vectors":4,"max_iterations":10}"#,
                &["ivf Some(2)", "pq 4 4 10"][..],
            ),
            ("IVF_RQ", r#"{"num_bits":1}"#, &["ivf Some(256)", "rq 1"]),
            (
                "IVF_SQ",
                r#"{"num_bits":4,"sample_rate":128}"#,
                &["ivf Some(256)", "sq 4 128"],
            ),
            (
                "IVF_HNSW_FLAT",
                "{}",
                &["ivf Some(256)", hnsw_default.as_str()],
            ),
            (
                "IVF_HNSW_FLAT",
                r#"{"hnsw_m":8,"hnsw_ef_construction":64,"hnsw_max_level":5,"hnsw_prefetch_distance":null}"#,
                &["ivf Some(256)", "hnsw 8 64 5 None"],
            ),
            (
                "IVF_HNSW_PQ",
                r#"{"hnsw_m":8,"num_bits":4,"num_sub_vectors":4,"max_iterations":10}"#,
                &["ivf Some(256)", hnsw_m8.as_str(), "pq 4 4 10"],
            ),
            (
                "IVF_HNSW_SQ",
                r#"{"hnsw_prefetch_distance":4,"num_bits":4,"sample_rate":128}"#,
                &["ivf Some(256)", hnsw_prefetch4.as_str(), "sq 4 128"],
            ),
        ] {
            let params = build_vector_params(index_type, Some(json))
                .unwrap_or_else(|err| panic!("{index_type} {json}: {}", err.message));
            assert_eq!(stage_values(&params), expected, "{index_type} {json}");
        }
    }

    #[test]
    fn vector_index_options_reject_values_they_would_ignore() {
        for (index_type, json, expected) in [
            (
                "IVF_FLAT",
                r#"{"version":"legacy"}"#,
                "IVF_FLAT does not accept version 'legacy'",
            ),
            (
                "IVF_FLAT",
                r#"{"metric":"cosine"}"#,
                "unknown field `metric`",
            ),
            (
                "IVF_FLAT",
                r#"{"num_partition":2}"#,
                "unknown field `num_partition`",
            ),
            (
                "IVF_FLAT",
                r#"{"num_sub_vectors":4}"#,
                "IVF_FLAT does not accept option 'num_sub_vectors'",
            ),
            (
                "IVF_HNSW_FLAT",
                r#"{"sample_rate":4}"#,
                "IVF_HNSW_FLAT does not accept option 'sample_rate'",
            ),
            (
                "IVF_FLAT",
                r#"{"num_partitions":"2"}"#,
                "invalid type: string \"2\", expected usize",
            ),
            (
                "IVF_FLAT",
                r#"{"num_partitions":-1}"#,
                "invalid value: integer `-1`, expected usize",
            ),
            (
                "IVF_FLAT",
                r#"{"metric_type":1}"#,
                "invalid type: integer `1`, expected a string",
            ),
            (
                "IVF_PQ",
                r#"{"num_bits":300}"#,
                "invalid value: integer `300`, expected u8",
            ),
            ("IVF_FLAT", "5", "IVF_FLAT options must be a JSON object"),
            ("IVF_FLAT", "[]", "IVF_FLAT options must be a JSON object"),
            (
                "IVF_FLAT",
                r#"["cosine", "v3", 1]"#,
                "IVF_FLAT options must be a JSON object",
            ),
            (
                "IVF_FLAT",
                r#"{"metric_type":"cosine","metric_type":"l2"}"#,
                "duplicate field `metric_type`",
            ),
        ] {
            let err = build_vector_params(index_type, Some(json)).unwrap_err();
            assert!(
                err.message.contains(expected),
                "{index_type} {json}: {}",
                err.message
            );
        }
    }

    fn parse_optimize(json: &str) -> FfiResult<(OptimizeOptions, String, bool, Option<usize>)> {
        let json = std::ffi::CString::new(json).unwrap();
        parse_optimize_index_options_json(json.as_ptr(), false, false)
    }

    fn parse_optimize_table_wide(
        json: &str,
    ) -> FfiResult<(OptimizeOptions, String, bool, Option<usize>)> {
        let json = std::ffi::CString::new(json).unwrap();
        parse_optimize_index_options_json(json.as_ptr(), false, true)
    }

    #[test]
    fn optimize_modes_map_to_lance_merge_counts() {
        let (opts, mode, _, merge) = parse_optimize("").unwrap();
        assert_eq!((mode.as_str(), merge), ("append", Some(0)));
        assert_eq!(opts.num_indices_to_merge, Some(0));

        // A table-wide run defaults to auto; an explicit mode still wins.
        let (_, mode, _, merge) = parse_optimize_table_wide("").unwrap();
        assert_eq!((mode.as_str(), merge), ("auto", None));
        let (_, mode, _, merge) = parse_optimize_table_wide(r#"{"mode":"append"}"#).unwrap();
        assert_eq!((mode.as_str(), merge), ("append", Some(0)));
        let (_, mode, _, _) = parse_optimize_table_wide(r#"{"retrain":true}"#).unwrap();
        assert_eq!(mode.as_str(), "retrain");

        // `auto` keeps Lance's default so partitions can rebalance.
        let (opts, mode, _, merge) = parse_optimize(r#"{"mode":"auto"}"#).unwrap();
        assert_eq!((mode.as_str(), merge), ("auto", None));
        assert_eq!(opts.num_indices_to_merge, None);
        assert!(opts.index_names.is_none());

        let (opts, _, _, merge) = parse_optimize(
            r#"{"mode":"merge","num_indices_to_merge":3,"enable_partition_rebalancing":true}"#,
        )
        .unwrap();
        assert_eq!(merge, Some(3));
        assert!(opts.enable_partition_rebalancing);
    }

    #[test]
    fn optimize_rejects_invalid_combinations() {
        for (json, expected) in [
            (
                r#"{"enable_partition_rebalancing":true}"#,
                "only valid for mode='merge'",
            ),
            (
                r#"{"mode":"auto","enable_partition_rebalancing":true}"#,
                "only valid for mode='merge'",
            ),
            (r#"{"max_rows_per_segment":10}"#, "unknown field"),
            (
                r#"{"mode":"auto","num_indices_to_merge":2}"#,
                "only valid for mode='merge'",
            ),
        ] {
            let err = parse_optimize(json).unwrap_err();
            assert!(err.message.contains(expected), "{json}: {}", err.message);
        }
    }
}
