use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;

use arrow::array::{Array, RecordBatch};
use arrow_array::builder::Float32Builder;
use arrow_array::{Float32Array, UInt64Array};
use futures::TryStreamExt;
use lance::dataset::scanner::{DatasetRecordBatchStream, Scanner};
use lance_datafusion::exec::{execute_plan, format_plan};
use lance_index::scalar::inverted::query::FtsQuery;
use lance_index::scalar::FullTextSearchQuery;

use crate::constants::{DISTANCE_COLUMN, ROW_ID_COLUMN, SCORE_COLUMN};
use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;
use crate::scanner::LanceStream;

use super::projection;
use super::query_vector::{validate_query_vector, LanceKnnQuery};
use super::types::{SchemaHandle, StreamHandle};
use super::util::{
    apply_scanner_filter, cstr_to_str, empty_string_list, export_string_list_with,
    nonzero_u64_to_i64, nonzero_u64_to_usize, optional_cstr_array, optional_cstr_to_str,
    optional_distance_type, parse_optional_filter_ir, prepare_string_list, publish_string_list,
    to_c_string, FfiError, FfiResult, LanceStringList, LanceStringView,
};

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_get_fts_schema(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    prefilter: u8,
) -> *mut c_void {
    match get_fts_schema_inner(dataset, text_column, query, k, prefilter) {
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

fn get_fts_schema_inner(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    prefilter: u8,
) -> FfiResult<SchemaHandle> {
    let text_column = unsafe { optional_cstr_to_str(text_column, "text_column")? };
    let query = unsafe { query.as_str("query")? };
    let k_i64 = nonzero_u64_to_i64(k, "k")?;

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let projection = handle.fts_projection.clone();

    let fts_query = build_fts_query(text_column, query)
        .map_err(|err| FfiError::new(ErrorCode::FtsSchema, format!("fts query: {err}")))?
        .limit(Some(k_i64));

    let mut scan = handle.dataset.scan();
    scan.prefilter(prefilter != 0);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    scan.full_text_search(fts_query)
        .map_err(|err| FfiError::new(ErrorCode::FtsSchema, format!("fts schema search: {err}")))?;
    scan.with_row_id();
    scan.disable_scoring_autoprojection();
    scan.project(projection.as_ref())
        .map_err(|err| FfiError::new(ErrorCode::FtsSchema, format!("fts schema project: {err}")))?;
    scan.scan_in_order(false);

    let schema = runtime::block_on(scan.schema())
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("fts schema runtime: {err}")))?
        .map_err(|err| FfiError::new(ErrorCode::FtsSchema, format!("fts schema: {err}")))?;
    Ok(schema)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_fts_stream_ir(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: LanceStringView,
    prefilter: u8,
    profile: u8,
) -> *mut c_void {
    match create_fts_stream_ir_inner(
        dataset,
        text_column,
        query,
        k,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
        profile,
    ) {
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

/// The scan behind `lance_fts`. Its stream and its EXPLAIN both build it here, so the
/// plan shown is the one that runs.
#[allow(clippy::too_many_arguments)]
fn fts_scanner(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: LanceStringView,
    prefilter: u8,
    code: ErrorCode,
) -> FfiResult<Scanner> {
    let text_column = unsafe { optional_cstr_to_str(text_column, "text_column")? };
    let query = unsafe { query.as_str("query")? };
    let mut projection_columns = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let filter =
        unsafe { parse_optional_filter_ir(filter_ir, filter_ir_len, code, "fts filter_ir")? };
    let k_i64 = nonzero_u64_to_i64(k, "k")?;

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let filter_sql = unsafe { filter_sql.filter_sql()? };
    let fts_query = build_fts_query(text_column, query)
        .map_err(|err| FfiError::new(code, format!("fts query: {err}")))?
        .limit(Some(k_i64));
    projection_columns.push(SCORE_COLUMN.to_string());
    projection_columns.push(ROW_ID_COLUMN.to_string());

    let mut scan = handle.dataset.scan();
    scan.prefilter(prefilter != 0);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    scan.full_text_search(fts_query)
        .map_err(|err| FfiError::new(code, format!("fts scan search: {err}")))?;
    scan.with_row_id();
    let filter = apply_scanner_filter(&mut scan, filter, filter_sql, code, "fts filter_sql")?;
    if let Some(filter) = &filter {
        projection_columns.extend(lance::io::exec::Planner::column_names_in_expr(filter));
    }
    projection_columns.sort();
    projection_columns.dedup();
    scan.disable_scoring_autoprojection();
    scan.project(&projection_columns)
        .map_err(|err| FfiError::new(code, format!("fts scan project: {err}")))?;
    scan.scan_in_order(false);
    Ok(scan)
}

#[allow(clippy::too_many_arguments)]
fn create_fts_stream_ir_inner(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: LanceStringView,
    prefilter: u8,
    profile: u8,
) -> FfiResult<StreamHandle> {
    let scan = fts_scanner(
        dataset,
        text_column,
        query,
        k,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
        ErrorCode::FtsStreamCreate,
    )?;
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let full_schema = projection::build_fts_schema(&handle.read_schema);
    let stream =
        LanceStream::from_scanner_with_schema(scan, full_schema, profile != 0).map_err(|err| {
            FfiError::new(
                ErrorCode::FtsStreamCreate,
                format!("fts stream create: {err}"),
            )
        })?;
    Ok(StreamHandle::Lance(stream))
}

/// Explains the scan `lance_create_fts_stream_ir` runs for the same arguments.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_explain_fts_scan_ir(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: LanceStringView,
    prefilter: u8,
) -> *const c_char {
    match explain_fts_scan_ir_inner(
        dataset,
        text_column,
        query,
        k,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
    ) {
        Ok(plan) => {
            clear_last_error();
            to_c_string(plan).into_raw() as *const c_char
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn explain_fts_scan_ir_inner(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: LanceStringView,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: LanceStringView,
    prefilter: u8,
) -> FfiResult<String> {
    let scan = fts_scanner(
        dataset,
        text_column,
        query,
        k,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
        ErrorCode::ExplainPlan,
    )?;
    match runtime::block_on(scan.explain_plan(false)) {
        Ok(Ok(plan)) => Ok(plan),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::ExplainPlan,
            format!("fts scan explain_plan: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_get_hybrid_schema(dataset: *mut c_void) -> *mut c_void {
    match get_hybrid_schema_inner(dataset) {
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

fn get_hybrid_schema_inner(dataset: *mut c_void) -> FfiResult<SchemaHandle> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    Ok(projection::build_hybrid_schema(&handle.read_schema))
}

#[repr(C)]
pub struct LanceHybridQuery {
    vector_column: *const c_char,
    vector: LanceKnnQuery,
    text_column: *const c_char,
    text_query: LanceStringView,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    prefilter: u8,
    use_index: u8,
    oversample_factor: u32,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_explain_hybrid_scan_ir(
    dataset: *mut c_void,
    query: LanceHybridQuery,
    filter_ir: *const u8,
    filter_ir_len: usize,
    plans: *mut LanceStringList,
) -> i32 {
    let produce = || {
        // SAFETY: the caller retains the dataset for the duration of the scan.
        let handle = unsafe { super::util::dataset_handle(dataset)? };
        let scans = hybrid_scanners(handle, query, filter_ir, filter_ir_len)?;
        runtime::block_on(async {
            let vector = scans.vector.explain_plan(false).await?;
            let text = scans.text.explain_plan(false).await?;
            Ok::<_, lance::Error>(vec![hybrid_plan_text(vector), hybrid_plan_text(text)])
        })
        .map_err(|err| FfiError::new(ErrorCode::Runtime, err.to_string()))?
        .map_err(|err| FfiError::new(ErrorCode::ExplainPlan, err.to_string()))
    };
    // SAFETY: plans is null or points to writable, empty list storage.
    unsafe { export_string_list_with(plans, produce) }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_hybrid_stream_ir(
    dataset: *mut c_void,
    query: LanceHybridQuery,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    alpha: f32,
    executed_plans: *mut LanceStringList,
) -> *mut c_void {
    let profile = !executed_plans.is_null();
    if profile {
        // SAFETY: the optional output is writable and does not own a prior list.
        unsafe { ptr::write_unaligned(executed_plans, empty_string_list()) };
    }
    let result = (|| {
        // SAFETY: the caller retains the dataset and requested columns throughout the scan.
        let handle = unsafe { super::util::dataset_handle(dataset)? };
        // SAFETY: columns covers columns_len live strings when non-null.
        let requested = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
        let scans = hybrid_scanners(handle, query, filter_ir, filter_ir_len)?;
        let mut plans = [String::new(), String::new()];
        let [vector_plan, text_plan] = &mut plans;
        let vector = collect_hybrid_candidates(
            scans.vector,
            DISTANCE_COLUMN,
            profile.then_some(vector_plan),
        );
        let text =
            collect_hybrid_candidates(scans.text, SCORE_COLUMN, profile.then_some(text_plan));
        // Keep vector errors first even when the text scan finishes earlier.
        // A vector failure or interrupt drops the other scan in place.
        let (vector_rows, fts_rows) =
            runtime::block_on(futures::future::try_join(vector, async { Ok(text.await) }))
                .map_err(|err| FfiError::new(ErrorCode::Runtime, err.to_string()))??;
        let fts_rows = fts_rows?;
        let ranked = rank_hybrid(vector_rows, fts_rows, alpha, scans.k);
        let stream = Box::new(hybrid_stream(handle, ranked, requested)?);
        let plans = profile.then(|| prepare_string_list(plans.into()));
        Ok::<_, FfiError>((stream, plans))
    })();
    match result {
        Ok((stream, plans)) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if let Some(plans) = plans {
                // SAFETY: plans was prepared only for a non-null, writable output.
                unsafe { publish_string_list(plans, executed_plans) };
            }
            Box::into_raw(stream) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

/// Parses a Lance `FtsQuery` from its JSON form, the format lancedb's `fts` SQL
/// table function takes.
pub(super) fn parse_fts_query_json(query: &str) -> Result<FtsQuery, String> {
    serde_json::from_str(query).map_err(|err| {
        format!(
            "invalid full-text query JSON: {err}; expected a Lance FtsQuery such as \
             {{\"match\": {{\"column\": \"text\", \"terms\": \"puppy\"}}}}"
        )
    })
}

/// The full-text query of a search: `query` matched against `text_column`, or,
/// without a column, a Lance `FtsQuery` in its JSON form.
fn build_fts_query(text_column: Option<&str>, query: &str) -> Result<FullTextSearchQuery, String> {
    match text_column {
        Some(column) => FullTextSearchQuery::new(query.to_string())
            .with_column(column.to_string())
            .map_err(|err| err.to_string()),
        None => parse_fts_query_json(query).map(FullTextSearchQuery::new_query),
    }
}

struct HybridScanners {
    vector: Scanner,
    text: Scanner,
    k: usize,
}

fn hybrid_scanners(
    handle: &super::types::DatasetHandle,
    options: LanceHybridQuery,
    filter_ir: *const u8,
    filter_ir_len: usize,
) -> FfiResult<HybridScanners> {
    let vector_column = unsafe { cstr_to_str(options.vector_column, "vector_column")? };
    let query = unsafe { options.vector.into_array()? };
    let text_column = unsafe { optional_cstr_to_str(options.text_column, "text_column")? };
    let text_query = unsafe { options.text_query.as_str("text_query")? };
    let distance_type = unsafe { optional_distance_type(options.distance_type)? };
    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::HybridStreamCreate,
            "hybrid filter_ir",
        )?
    };
    let k = nonzero_u64_to_usize(options.k, "k")?;
    let query = validate_query_vector(handle, vector_column, query, distance_type.as_ref())?;
    let oversample = k.saturating_mul(options.oversample_factor.max(1) as usize);

    let mut vector_scan = handle.dataset.scan();
    vector_scan.prefilter(options.prefilter != 0);
    vector_scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    if let Some(expr) = filter.clone() {
        vector_scan.filter_expr(expr);
    }
    vector_scan
        .nearest(vector_column, query.as_ref(), oversample)
        .map_err(|err| {
            FfiError::new(
                ErrorCode::HybridStreamCreate,
                format!("hybrid vector nearest: {err}"),
            )
        })?;
    if options.nprobes != 0 {
        let nprobes_usize = nonzero_u64_to_usize(options.nprobes, "nprobes")?;
        vector_scan.nprobes(nprobes_usize);
    }
    if options.refine_factor != 0 {
        let refine_factor_u32: u32 = options.refine_factor.try_into().map_err(|_| {
            FfiError::new(ErrorCode::InvalidArgument, "refine_factor must fit in u32")
        })?;
        vector_scan.refine(refine_factor_u32);
    }
    if options.ef != 0 {
        vector_scan.ef(nonzero_u64_to_usize(options.ef, "ef")?);
    }
    if let Some(distance_type) = distance_type {
        vector_scan.distance_metric(distance_type);
    }
    vector_scan.use_index(options.use_index != 0);
    vector_scan.with_row_id();
    vector_scan.disable_scoring_autoprojection();
    vector_scan
        .project(&[ROW_ID_COLUMN, DISTANCE_COLUMN])
        .map_err(|err| {
            FfiError::new(
                ErrorCode::HybridStreamCreate,
                format!("hybrid vector project: {err}"),
            )
        })?;
    vector_scan.scan_in_order(false);

    let oversample_i64 = i64::try_from(oversample).map_err(|err| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("invalid oversample: {err}"),
        )
    })?;

    let fts_query = build_fts_query(text_column, text_query)
        .map_err(|err| {
            FfiError::new(
                ErrorCode::HybridStreamCreate,
                format!("hybrid fts query: {err}"),
            )
        })?
        .limit(Some(oversample_i64));

    let mut fts_scan = handle.dataset.scan();
    fts_scan.prefilter(options.prefilter != 0);
    fts_scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    if let Some(expr) = filter {
        fts_scan.filter_expr(expr);
    }
    fts_scan.full_text_search(fts_query).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid fts search: {err}"),
        )
    })?;
    fts_scan.with_row_id();
    fts_scan.disable_scoring_autoprojection();
    fts_scan
        .project(&[ROW_ID_COLUMN, SCORE_COLUMN])
        .map_err(|err| {
            FfiError::new(
                ErrorCode::HybridStreamCreate,
                format!("hybrid fts project: {err}"),
            )
        })?;
    fts_scan.scan_in_order(false);

    Ok(HybridScanners {
        vector: vector_scan,
        text: fts_scan,
        k,
    })
}

// Start small for LIMIT, then amortize scanner setup for small inline values.
// Previous rows only estimate the next take. Bound both growth and row count
// because a run of tiny values can precede much larger payloads.
const HYBRID_BLOB_INITIAL_ROWS: usize = 16;

fn next_hybrid_blob_rows(rows: usize, bytes: usize) -> usize {
    const TARGET_BYTES: usize = 32 * 1024 * 1024;
    const MAX_ROWS: usize = 128;
    let bytes_per_row = bytes.div_ceil(rows).max(1);
    (TARGET_BYTES / bytes_per_row)
        .clamp(1, MAX_ROWS)
        .min(2 * rows)
}

pub(crate) struct HybridBlobStream {
    dataset: Arc<lance::Dataset>,
    full_schema: SchemaHandle,
    columns: Vec<String>,
    ranked: Vec<HybridRow>,
    pos: usize,
    batch_rows: usize,
}

impl HybridBlobStream {
    pub(super) fn next_batch(&mut self) -> anyhow::Result<Option<RecordBatch>> {
        if self.pos == self.ranked.len() {
            return Ok(None);
        }
        let end = (self.pos + self.batch_rows).min(self.ranked.len());
        let ranked = &self.ranked[self.pos..end];
        let row_ids = ranked.iter().map(|row| row.0).collect::<Vec<_>>();
        let rows = runtime::block_on(crate::scanner::take_rows_by_row_ids(
            self.dataset.clone(),
            &row_ids,
            &self.columns,
        ))??;
        let next_rows = next_hybrid_blob_rows(ranked.len(), rows.get_array_memory_size());
        let batch = hybrid_batch(rows, &self.full_schema, ranked, row_ids)?;
        self.pos = end;
        self.batch_rows = next_rows;
        Ok(Some(batch))
    }
}

fn hybrid_stream(
    handle: &super::types::DatasetHandle,
    ranked: Vec<HybridRow>,
    mut base_columns: Vec<String>,
) -> FfiResult<StreamHandle> {
    if base_columns.is_empty() {
        base_columns.push(ROW_ID_COLUMN.to_string());
    }
    let uses_blob_v2_scanner =
        projection::projection_contains_blob_v2(&handle.dataset, &base_columns)
            .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?;
    let full_schema = crate::scanner::nullable_output_schema(handle.read_schema.clone());
    if uses_blob_v2_scanner {
        return Ok(StreamHandle::HybridBlob(HybridBlobStream {
            dataset: handle.dataset.clone(),
            full_schema,
            columns: base_columns,
            ranked,
            pos: 0,
            batch_rows: HYBRID_BLOB_INITIAL_ROWS,
        }));
    }

    let row_ids: Vec<u64> = ranked.iter().map(|row| row.0).collect();
    let plan = Arc::new(
        projection::binary_projection_plan(handle.dataset.clone(), &base_columns)
            .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?,
    );
    let row_addrs =
        match runtime::block_on(projection::row_ids_to_addresses(&handle.dataset, &row_ids)) {
            Ok(Ok(addresses)) => addresses,
            Ok(Err(err)) => return Err(FfiError::new(ErrorCode::HybridStreamCreate, err)),
            Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        };
    let rows = match runtime::block_on(async {
        lance::dataset::TakeBuilder::try_new_from_addresses(
            handle.dataset.clone(),
            row_addrs,
            plan,
        )?
        .execute()
        .await
    }) {
        Ok(Ok(batch)) => batch,
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::HybridStreamCreate,
                format!("hybrid take_rows: {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };
    let batch = hybrid_batch(rows, &full_schema, &ranked, row_ids).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid batch: {err}"),
        )
    })?;
    Ok(StreamHandle::Batches(vec![batch].into_iter()))
}

fn hybrid_batch(
    rows: RecordBatch,
    full_schema: &SchemaHandle,
    ranked: &[HybridRow],
    row_ids: Vec<u64>,
) -> anyhow::Result<RecordBatch> {
    // The masked take restores input order but skips IDs it could not find.
    anyhow::ensure!(
        rows.num_rows() == ranked.len(),
        "hybrid take returned {} rows for {} ranked IDs",
        rows.num_rows(),
        ranked.len()
    );
    let rows = crate::scanner::fill_missing_columns(rows, full_schema)?;

    let mut dist_builder = Float32Builder::with_capacity(rows.num_rows());
    let mut score_builder = Float32Builder::with_capacity(rows.num_rows());
    let mut hybrid_builder = Float32Builder::with_capacity(rows.num_rows());
    for (_, dist, score, hybrid) in ranked {
        match dist {
            Some(v) if v.is_finite() => dist_builder.append_value(*v),
            _ => dist_builder.append_null(),
        }
        match score {
            Some(v) if v.is_finite() => score_builder.append_value(*v),
            _ => score_builder.append_null(),
        }
        if hybrid.is_finite() {
            hybrid_builder.append_value(*hybrid);
        } else {
            hybrid_builder.append_null();
        }
    }

    let mut cols: Vec<Arc<dyn Array>> = rows.columns().to_vec();
    cols.push(Arc::new(dist_builder.finish()) as Arc<dyn Array>);
    cols.push(Arc::new(score_builder.finish()) as Arc<dyn Array>);
    cols.push(Arc::new(hybrid_builder.finish()) as Arc<dyn Array>);
    cols.push(Arc::new(UInt64Array::from(row_ids)) as Arc<dyn Array>);

    let out_schema = projection::build_hybrid_schema(&rows.schema());
    Ok(RecordBatch::try_new(out_schema, cols)?)
}

type HybridRow = (u64, Option<f32>, Option<f32>, f32);

/// Merges the vector and FTS candidates and returns the top `k` by hybrid score.
/// Rows with equal scores are ordered by row id, so the same candidates always give the same top k.
fn rank_hybrid(
    vector_rows: Vec<(u64, f32)>,
    fts_rows: Vec<(u64, f32)>,
    alpha: f32,
    k: usize,
) -> Vec<HybridRow> {
    let alpha = f64::from(alpha.clamp(0.0, 1.0));

    let (dist_min, dist_max) = finite_min_max(vector_rows.iter().map(|(_, v)| *v));
    let (score_min, score_max) = finite_min_max(fts_rows.iter().map(|(_, v)| *v));

    let mut merged = std::collections::HashMap::<u64, (Option<f32>, Option<f32>)>::with_capacity(
        vector_rows.len() + fts_rows.len(),
    );
    for (rowid, dist) in vector_rows {
        merged
            .entry(rowid)
            .and_modify(|e| {
                e.0 = match e.0 {
                    Some(old) => Some(old.min(dist)),
                    None => Some(dist),
                }
            })
            .or_insert((Some(dist), None));
    }
    for (rowid, score) in fts_rows {
        merged
            .entry(rowid)
            .and_modify(|e| {
                e.1 = match e.1 {
                    Some(old) => Some(old.max(score)),
                    None => Some(score),
                }
            })
            .or_insert((None, Some(score)));
    }

    let mut ranked: Vec<HybridRow> = merged
        .into_iter()
        .map(|(rowid, (dist, score))| {
            let mut hybrid = 0.0;
            if let Some(d) = dist {
                hybrid += alpha * normalize_value(d, dist_max, dist_min);
            }
            if let Some(s) = score {
                hybrid += (1.0 - alpha) * normalize_value(s, score_min, score_max);
            }
            // Break ties on the same Float32 score that SQL returns.
            (rowid, dist, score, hybrid as f32)
        })
        .collect();

    // Apply the row ID tie-break at the cutoff as well as in the final order.
    let by_rank = |a: &HybridRow, b: &HybridRow| cmp_desc_f32(b.3, a.3).then_with(|| a.0.cmp(&b.0));
    if k < ranked.len() {
        ranked.select_nth_unstable_by(k, by_rank);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(by_rank);
    ranked
}

// Native plan text can include a SQL string literal with an embedded NUL.
// Escape it for display across the C string boundary, as to_c_string does.
fn hybrid_plan_text(plan: String) -> String {
    if plan.contains('\0') {
        plan.replace('\0', "\\0")
    } else {
        plan
    }
}

async fn collect_hybrid_candidates(
    scan: Scanner,
    value_col: &str,
    executed_plan: Option<&mut String>,
) -> FfiResult<Vec<(u64, f32)>> {
    async {
        // Both candidate scanners use Lance's default execution options. Render
        // the plan that produced the rows after its metrics are complete.
        let plan = scan.create_plan().await?;
        let mut stream =
            DatasetRecordBatchStream::new(execute_plan(plan.clone(), Default::default())?);
        let mut out = Vec::new();
        while let Some(batch) = stream.try_next().await? {
            let rowids = batch
                .column(batch.schema().index_of(ROW_ID_COLUMN)?)
                .as_any()
                .downcast_ref::<UInt64Array>();
            let values = batch
                .column(batch.schema().index_of(value_col)?)
                .as_any()
                .downcast_ref::<Float32Array>();
            let (Some(rowids), Some(values)) = (rowids, values) else {
                anyhow::bail!("batch has unexpected column types");
            };
            for i in 0..batch.num_rows() {
                if !rowids.is_null(i) && !values.is_null(i) {
                    out.push((rowids.value(i), values.value(i)));
                }
            }
        }
        if let Some(executed_plan) = executed_plan {
            *executed_plan = hybrid_plan_text(format_plan(plan));
        }
        Ok::<_, anyhow::Error>(out)
    }
    .await
    .map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid {value_col} scan: {err}"),
        )
    })
}

fn finite_min_max(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for v in values {
        if !v.is_finite() {
            continue;
        }
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if !min_v.is_finite() {
        (0.0, 0.0)
    } else {
        (min_v, max_v)
    }
}

fn normalize_value(v: f32, zero: f32, one: f32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    if zero == one {
        return 0.5;
    }
    let zero = f64::from(zero);
    (f64::from(v) - zero) / (f64::from(one) - zero)
}

fn cmp_desc_f32(a: f32, b: f32) -> std::cmp::Ordering {
    match a.partial_cmp(&b) {
        Some(ord) => ord,
        None => {
            if a.is_nan() && b.is_nan() {
                std::cmp::Ordering::Equal
            } else if a.is_nan() {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{normalize_value, rank_hybrid};

    #[test]
    fn hybrid_blob_windows_adapt_to_payload_size() {
        use super::next_hybrid_blob_rows;
        assert_eq!(next_hybrid_blob_rows(16, 80), 32);
        assert_eq!(next_hybrid_blob_rows(128, 0), 128);
        assert_eq!(next_hybrid_blob_rows(128, 256 * 1024 * 1024), 16);
        assert_eq!(next_hybrid_blob_rows(1, 64 * 1024 * 1024), 1);
    }

    #[test]
    fn hybrid_rejects_missing_ranked_rows() {
        let schema = std::sync::Arc::new(arrow::datatypes::Schema::empty());
        let rows = arrow::array::RecordBatch::new_empty(schema.clone());
        let err = super::hybrid_batch(rows, &schema, &[(7, None, None, 0.5)], vec![7]).unwrap_err();
        assert!(err.to_string().contains("0 rows for 1 ranked IDs"));
    }

    #[test]
    fn hybrid_normalizes_the_full_finite_component_range() {
        for (zero, one) in [(-f32::MAX, f32::MAX), (f32::MAX, -f32::MAX)] {
            assert_eq!(normalize_value(zero, zero, one), 0.0);
            assert_eq!(normalize_value(0.0, zero, one), 0.5);
            assert_eq!(normalize_value(one, zero, one), 1.0);
        }
        assert_eq!(normalize_value(1.0, 1.0, 1.0), 0.5);
        assert_eq!(normalize_value(f32::NAN, 1.0, 1.0), 0.0);
        assert_eq!(normalize_value(f32::INFINITY, 1.0, 0.0), 0.0);
        assert_eq!(normalize_value(-1e-9, 0.0, -1.0) as f32, 1e-9);
    }

    #[test]
    fn hybrid_selects_from_the_full_component_ranges() {
        // Row 8's discarded distance still sets the normalization range.
        let vector = vec![(8, 4.0), (1, 2.0), (8, 0.0), (5, 2.0), (9, f32::INFINITY)];
        let text = vec![
            (1, 4.0),
            (8, 0.0),
            (1, 0.0),
            (3, 4.0),
            (6, f32::NEG_INFINITY),
        ];
        let expected = [
            (1, Some(2.0), Some(4.0), 0.75),
            (3, None, Some(4.0), 0.5),
            (8, Some(0.0), Some(0.0), 0.5),
            (5, Some(2.0), None, 0.25),
            (6, None, Some(f32::NEG_INFINITY), 0.0),
            (9, Some(f32::INFINITY), None, 0.0),
        ];
        for k in 0..=expected.len() + 1 {
            let ranked = rank_hybrid(vector.clone(), text.clone(), 0.5, k);
            assert_eq!(ranked, &expected[..k.min(expected.len())]);
        }
    }

    #[test]
    fn hybrid_breaks_ties_on_the_returned_score() {
        let text = vec![(0, -1e-9), (1, 1e-9), (2, 1.0), (3, -1.0)];
        let ranked = rank_hybrid(Vec::new(), text, 0.0, 2);
        assert_eq!((ranked[0].0, ranked[0].3), (2, 1.0));
        assert_eq!((ranked[1].0, ranked[1].3), (0, 0.5));
    }

    #[test]
    fn hybrid_ties_are_ordered_by_row_id() {
        // alpha = 0 ignores distances: every vector-only row scores 0, and so does the lowest FTS hit.
        let vector_rows: Vec<(u64, f32)> = (0..8).map(|id| (id, id as f32)).collect();
        let fts_rows = vec![(7, 2.0), (6, 1.0)];
        let expected: Vec<u64> = vec![7, 0, 1, 2];
        // Each call builds its maps afresh, so an order that depends on hashing differs between calls.
        for _ in 0..50 {
            let ranked = rank_hybrid(vector_rows.clone(), fts_rows.clone(), 0.0, 4);
            let ids: Vec<u64> = ranked.iter().map(|row| row.0).collect();
            assert_eq!(ids, expected);
        }
        let mut reversed = vector_rows.clone();
        reversed.reverse();
        let ranked = rank_hybrid(reversed, fts_rows, 0.0, 4);
        assert_eq!(ranked.iter().map(|row| row.0).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn hybrid_scores_still_decide_before_row_id() {
        let vector_rows = vec![(1, 0.0), (2, 1.0), (3, 2.0)];
        let ranked = rank_hybrid(vector_rows, Vec::new(), 1.0, 3);
        assert_eq!(
            ranked.iter().map(|row| row.0).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }
}
