use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use arrow_array::builder::Float32Builder;
use arrow_array::{Float32Array, UInt64Array};
use lance::dataset::scanner::Scanner;
use lance_index::scalar::inverted::query::FtsQuery;
use lance_index::scalar::FullTextSearchQuery;
use lance_linalg::distance::DistanceType;

use crate::constants::{DISTANCE_COLUMN, HYBRID_SCORE_COLUMN, ROW_ID_COLUMN, SCORE_COLUMN};
use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;
use crate::scanner::LanceStream;

use super::projection;
use super::query_vector::{query_array, validate_query_vector};
use super::types::{SchemaHandle, StreamHandle};
use super::util::{
    apply_scanner_filter, cstr_to_str, nonzero_u64_to_i64, nonzero_u64_to_usize,
    optional_cstr_array, optional_cstr_to_str, optional_distance_type, parse_optional_filter_ir,
    to_c_string, FfiError, FfiResult,
};

#[no_mangle]
pub unsafe extern "C" fn lance_get_fts_schema(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: *const c_char,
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
    query: *const c_char,
    k: u64,
    prefilter: u8,
) -> FfiResult<SchemaHandle> {
    let text_column = unsafe { optional_cstr_to_str(text_column, "text_column")? };
    let query = unsafe { cstr_to_str(query, "query")? };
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
pub unsafe extern "C" fn lance_create_fts_stream_ir(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: *const c_char,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    read_ahead_bytes: u64,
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
        read_ahead_bytes,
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
    query: *const c_char,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    code: ErrorCode,
) -> FfiResult<Scanner> {
    let text_column = unsafe { optional_cstr_to_str(text_column, "text_column")? };
    let query = unsafe { cstr_to_str(query, "query")? };
    let mut projection_columns = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let filter =
        unsafe { parse_optional_filter_ir(filter_ir, filter_ir_len, code, "fts filter_ir")? };
    let k_i64 = nonzero_u64_to_i64(k, "k")?;

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let filter_sql = unsafe { optional_cstr_to_str(filter_sql, "filter_sql")? };
    let fts_query = build_fts_query(text_column, query)
        .map_err(|err| FfiError::new(code, format!("fts query: {err}")))?
        .limit(Some(k_i64));
    projection_columns.extend(fts_query.columns());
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
    query: *const c_char,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    read_ahead_bytes: u64,
) -> FfiResult<StreamHandle> {
    let mut scan = fts_scanner(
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
    crate::scanner::limit_read_ahead(&mut scan, read_ahead_bytes);
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let full_schema = projection::build_fts_schema(&handle.read_schema);
    let stream = LanceStream::from_scanner_with_schema(scan, full_schema).map_err(|err| {
        FfiError::new(
            ErrorCode::FtsStreamCreate,
            format!("fts stream create: {err}"),
        )
    })?;
    Ok(StreamHandle::Lance(stream))
}

/// Explains the scan `lance_create_fts_stream_ir` runs for the same arguments.
#[no_mangle]
pub unsafe extern "C" fn lance_explain_fts_scan_ir(
    dataset: *mut c_void,
    text_column: *const c_char,
    query: *const c_char,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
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
    query: *const c_char,
    k: u64,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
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

#[no_mangle]
pub unsafe extern "C" fn lance_create_hybrid_stream_ir(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query_values: *const c_void,
    query_len: usize,
    query_element_type: u8,
    text_column: *const c_char,
    text_query: *const c_char,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    prefilter: u8,
    use_index: u8,
    alpha: f32,
    oversample_factor: u32,
    read_ahead_bytes: u64,
) -> *mut c_void {
    match create_hybrid_stream_ir_inner(
        dataset,
        vector_column,
        query_values,
        query_len,
        query_element_type,
        text_column,
        text_query,
        k,
        nprobes,
        refine_factor,
        ef,
        distance_type,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        prefilter,
        use_index,
        alpha,
        oversample_factor,
        read_ahead_bytes,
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

#[allow(clippy::too_many_arguments)]
fn create_hybrid_stream_ir_inner(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query_values: *const c_void,
    query_len: usize,
    query_element_type: u8,
    text_column: *const c_char,
    text_query: *const c_char,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    prefilter: u8,
    use_index: u8,
    alpha: f32,
    oversample_factor: u32,
    read_ahead_bytes: u64,
) -> FfiResult<StreamHandle> {
    if query_len == 0 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "query vector must be non-empty",
        ));
    }
    let vector_column = unsafe { cstr_to_str(vector_column, "vector_column")? };
    let text_column = unsafe { optional_cstr_to_str(text_column, "text_column")? };
    let text_query = unsafe { cstr_to_str(text_query, "text_query")? };
    let query = unsafe { query_array(query_values, query_len, query_element_type)? };
    let requested_columns = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::HybridStreamCreate,
            "hybrid filter_ir",
        )?
    };
    let k_usize = nonzero_u64_to_usize(k, "k")?;
    let distance_type = unsafe { optional_distance_type(distance_type)? };

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let rows = create_hybrid_batch(
        handle,
        vector_column,
        query,
        text_column,
        text_query,
        k_usize,
        nprobes,
        refine_factor,
        ef,
        distance_type,
        filter,
        prefilter,
        use_index,
        alpha,
        oversample_factor,
        &requested_columns,
        read_ahead_bytes,
    )?;

    Ok(StreamHandle::Batches(vec![rows].into_iter()))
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

#[allow(clippy::too_many_arguments)]
fn create_hybrid_batch(
    handle: &super::types::DatasetHandle,
    vector_column: &str,
    query: ArrayRef,
    text_column: Option<&str>,
    text_query: &str,
    k: usize,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: Option<DistanceType>,
    filter: Option<datafusion_expr::Expr>,
    prefilter: u8,
    use_index: u8,
    alpha: f32,
    oversample_factor: u32,
    requested_columns: &[String],
    read_ahead_bytes: u64,
) -> FfiResult<RecordBatch> {
    let query = validate_query_vector(handle, vector_column, query, distance_type.as_ref())?;
    let oversample = k.saturating_mul(oversample_factor.max(1) as usize).max(k);

    let mut vector_scan = handle.dataset.scan();
    crate::scanner::limit_read_ahead(&mut vector_scan, read_ahead_bytes);
    vector_scan.prefilter(prefilter != 0);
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
    if nprobes != 0 {
        let nprobes_usize = nonzero_u64_to_usize(nprobes, "nprobes")?;
        vector_scan.nprobes(nprobes_usize);
    }
    if refine_factor != 0 {
        let refine_factor_u32: u32 = refine_factor.try_into().map_err(|_| {
            FfiError::new(ErrorCode::InvalidArgument, "refine_factor must fit in u32")
        })?;
        vector_scan.refine(refine_factor_u32);
    }
    if ef != 0 {
        vector_scan.ef(nonzero_u64_to_usize(ef, "ef")?);
    }
    if let Some(distance_type) = distance_type {
        vector_scan.distance_metric(distance_type);
    }
    vector_scan.use_index(use_index != 0);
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

    let mut vector_stream = LanceStream::from_scanner(vector_scan).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid vector stream: {err}"),
        )
    })?;

    let vector_rows = collect_row_f32_pairs(&mut vector_stream, ROW_ID_COLUMN, DISTANCE_COLUMN)
        .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?;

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
    crate::scanner::limit_read_ahead(&mut fts_scan, read_ahead_bytes);
    fts_scan.prefilter(prefilter != 0);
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

    let mut fts_stream = LanceStream::from_scanner(fts_scan).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid fts stream: {err}"),
        )
    })?;
    let fts_rows = collect_row_f32_pairs(&mut fts_stream, ROW_ID_COLUMN, SCORE_COLUMN)
        .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?;

    let ranked = rank_hybrid(vector_rows, fts_rows, alpha, k);

    let row_ids: Vec<u64> = ranked.iter().map(|(rowid, _, _, _)| *rowid).collect();
    let base_columns = requested_columns
        .iter()
        .filter(|column| {
            column.as_str() != DISTANCE_COLUMN
                && column.as_str() != SCORE_COLUMN
                && column.as_str() != HYBRID_SCORE_COLUMN
                && column.as_str() != ROW_ID_COLUMN
        })
        .cloned()
        .collect::<Vec<_>>();
    let base_columns = if base_columns.is_empty() {
        vec![ROW_ID_COLUMN.to_string()]
    } else {
        base_columns
    };
    let uses_blob_v2_scanner =
        projection::projection_contains_blob_v2(&handle.dataset, &base_columns)
            .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?;
    let rows = if uses_blob_v2_scanner {
        match runtime::block_on(crate::scanner::take_rows_by_row_ids(
            handle.dataset.clone(),
            &row_ids,
            &base_columns,
        )) {
            Ok(Ok(batch)) => batch,
            Ok(Err(err)) => {
                return Err(FfiError::new(
                    ErrorCode::HybridStreamCreate,
                    format!("hybrid take_rows: {err}"),
                ))
            }
            Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    } else {
        let plan = Arc::new(
            projection::binary_projection_plan(handle.dataset.clone(), &base_columns)
                .map_err(|err| FfiError::new(ErrorCode::HybridStreamCreate, err))?,
        );
        let row_addrs =
            match runtime::block_on(projection::row_ids_to_addresses(&handle.dataset, &row_ids)) {
                Ok(Ok(addresses)) => addresses,
                Ok(Err(err)) => return Err(FfiError::new(ErrorCode::HybridStreamCreate, err)),
                Err(err) => {
                    return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}")))
                }
            };
        match runtime::block_on(async {
            lance::dataset::TakeBuilder::try_new_from_addresses(
                handle.dataset.clone(),
                row_addrs,
                plan.clone(),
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
        }
    };
    let full_schema = crate::scanner::nullable_output_schema(handle.read_schema.clone());
    let rows = crate::scanner::fill_missing_columns(rows, &full_schema).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid fill projected columns: {err}"),
        )
    })?;

    let mut dist_builder = Float32Builder::with_capacity(rows.num_rows());
    let mut score_builder = Float32Builder::with_capacity(rows.num_rows());
    let mut hybrid_builder = Float32Builder::with_capacity(rows.num_rows());
    for (_, dist, score, hybrid) in &ranked {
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
    cols.push(Arc::new(UInt64Array::from(row_ids.clone())) as Arc<dyn Array>);

    let mut fields = rows.schema().fields().iter().cloned().collect::<Vec<_>>();
    fields.push(Arc::new(Field::new(
        DISTANCE_COLUMN,
        DataType::Float32,
        true,
    )));
    fields.push(Arc::new(Field::new(SCORE_COLUMN, DataType::Float32, true)));
    fields.push(Arc::new(Field::new(
        HYBRID_SCORE_COLUMN,
        DataType::Float32,
        true,
    )));
    fields.push(Arc::new(Field::new(ROW_ID_COLUMN, DataType::UInt64, false)));

    let out_schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(out_schema, cols).map_err(|err| {
        FfiError::new(
            ErrorCode::HybridStreamCreate,
            format!("hybrid batch: {err}"),
        )
    })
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
    let alpha = alpha.clamp(0.0, 1.0);

    let (dist_min, dist_max) = finite_min_max(vector_rows.iter().map(|(_, v)| *v));
    let (score_min, score_max) = finite_min_max(fts_rows.iter().map(|(_, v)| *v));

    // Ordered by row id, so the stable sort below breaks score ties by row id.
    let mut merged = std::collections::BTreeMap::<u64, (Option<f32>, Option<f32>)>::new();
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
            let mut hybrid = 0.0_f32;
            if let Some(d) = dist {
                hybrid += alpha * distance_similarity(d, dist_min, dist_max);
            }
            if let Some(s) = score {
                hybrid += (1.0 - alpha) * normalize_value(s, score_min, score_max);
            }
            (rowid, dist, score, hybrid)
        })
        .collect();

    ranked.sort_by(|a, b| cmp_desc_f32(b.3, a.3));
    ranked.truncate(k);
    ranked
}

fn collect_row_f32_pairs(
    stream: &mut LanceStream,
    rowid_col: &str,
    value_col: &str,
) -> Result<Vec<(u64, f32)>, String> {
    let mut out = Vec::<(u64, f32)>::new();
    loop {
        match stream.next() {
            Ok(Some(batch)) => {
                let idx_rowid = batch
                    .schema()
                    .index_of(rowid_col)
                    .map_err(|_| format!("batch missing {rowid_col}"))?;
                let idx_val = batch
                    .schema()
                    .index_of(value_col)
                    .map_err(|_| format!("batch missing {value_col}"))?;

                let rowids = batch
                    .column(idx_rowid)
                    .as_any()
                    .downcast_ref::<UInt64Array>();
                let values = batch
                    .column(idx_val)
                    .as_any()
                    .downcast_ref::<Float32Array>();
                let (Some(rowids), Some(values)) = (rowids, values) else {
                    return Err("batch has unexpected column types".to_string());
                };

                for i in 0..batch.num_rows() {
                    if rowids.is_null(i) || values.is_null(i) {
                        continue;
                    }
                    out.push((rowids.value(i), values.value(i)));
                }
            }
            Ok(None) => break,
            Err(err) => return Err(format!("stream next: {err}")),
        }
    }
    Ok(out)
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

fn normalize_value(v: f32, min_v: f32, max_v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    if (max_v - min_v).abs() < f32::EPSILON {
        return 0.5;
    }
    ((v - min_v) / (max_v - min_v)).clamp(0.0, 1.0)
}

fn distance_similarity(dist: f32, min_v: f32, max_v: f32) -> f32 {
    if !dist.is_finite() {
        return 0.0;
    }
    1.0 - normalize_value(dist, min_v, max_v)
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
    use super::rank_hybrid;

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
