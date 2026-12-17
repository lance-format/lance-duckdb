use std::ffi::{c_char, c_void};
use std::ptr;

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;
use crate::scanner::LanceStream;

use super::projection;
use super::query_vector::{validate_query_vector, LanceKnnQuery};
use super::types::{SchemaHandle, StreamHandle};
use super::util::{
    apply_scanner_filter, cstr_to_str, nonzero_u64_to_usize, optional_cstr_array,
    optional_cstr_to_str, optional_distance_type, parse_optional_filter_ir, to_c_string, FfiError,
    FfiResult,
};

/// Returns Lance's name for a vector search distance type, or null with the
/// last error set when Lance does not support it. The search table functions
/// call this at bind time, so every search path rejects such a value the same
/// way.
#[no_mangle]
pub unsafe extern "C" fn lance_normalize_distance_type(
    distance_type: *const c_char,
) -> *const c_char {
    match unsafe { optional_distance_type(distance_type) } {
        Ok(Some(distance_type)) => {
            clear_last_error();
            to_c_string(distance_type.to_string()).into_raw()
        }
        Ok(None) => {
            set_last_error(ErrorCode::InvalidArgument, "distance_type is null");
            ptr::null()
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn lance_get_knn_schema(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    prefilter: u8,
    use_index: u8,
) -> *mut c_void {
    match get_knn_schema_inner(
        dataset,
        vector_column,
        query,
        k,
        nprobes,
        refine_factor,
        ef,
        distance_type,
        prefilter,
        use_index,
    ) {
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

#[allow(clippy::too_many_arguments)]
fn get_knn_schema_inner(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    prefilter: u8,
    use_index: u8,
) -> FfiResult<SchemaHandle> {
    let vector_column = unsafe { cstr_to_str(vector_column, "vector_column")? };
    let query = unsafe { query.into_array()? };
    let k_usize = nonzero_u64_to_usize(k, "k")?;
    let distance_type = unsafe { optional_distance_type(distance_type)? };

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let projection = projection::build_knn_projection(&handle.base_projection);

    let mut scan = handle.dataset.scan();
    scan.prefilter(prefilter != 0);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    let query = validate_query_vector(handle, vector_column, query, distance_type.as_ref())?;
    scan.nearest(vector_column, query.as_ref(), k_usize)
        .map_err(|err| FfiError::new(ErrorCode::KnnSchema, format!("knn schema nearest: {err}")))?;
    if nprobes != 0 {
        let nprobes_usize = nonzero_u64_to_usize(nprobes, "nprobes")?;
        scan.nprobes(nprobes_usize);
    }
    if refine_factor != 0 {
        let refine_factor_u32: u32 = refine_factor.try_into().map_err(|_| {
            FfiError::new(ErrorCode::InvalidArgument, "refine_factor must fit in u32")
        })?;
        scan.refine(refine_factor_u32);
    }
    if ef != 0 {
        scan.ef(nonzero_u64_to_usize(ef, "ef")?);
    }
    if let Some(distance_type) = distance_type {
        scan.distance_metric(distance_type);
    }
    scan.use_index(use_index != 0);
    scan.with_row_id();
    scan.disable_scoring_autoprojection();
    scan.project(projection.as_ref())
        .map_err(|err| FfiError::new(ErrorCode::KnnSchema, format!("knn schema project: {err}")))?;
    scan.scan_in_order(false);

    let schema = runtime::block_on(scan.schema())
        .map_err(|err| FfiError::new(ErrorCode::Runtime, format!("knn schema runtime: {err}")))?
        .map_err(|err| FfiError::new(ErrorCode::KnnSchema, format!("knn schema: {err}")))?;
    Ok(schema)
}

#[no_mangle]
pub unsafe extern "C" fn lance_create_knn_stream_ir(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    use_index: u8,
    fast_search: u8,
) -> *mut c_void {
    match create_knn_stream_ir_inner(
        dataset,
        vector_column,
        query,
        k,
        nprobes,
        refine_factor,
        ef,
        distance_type,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
        use_index,
        fast_search,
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
fn create_knn_stream_ir_inner(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    use_index: u8,
    fast_search: u8,
) -> FfiResult<StreamHandle> {
    let vector_column = unsafe { cstr_to_str(vector_column, "vector_column")? };
    let query = unsafe { query.into_array()? };
    let mut projection_columns = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::KnnStreamCreate,
            "knn filter_ir",
        )?
    };
    let k_usize = nonzero_u64_to_usize(k, "k")?;
    let distance_type = unsafe { optional_distance_type(distance_type)? };

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let filter_sql = unsafe { optional_cstr_to_str(filter_sql, "filter_sql")? };
    projection_columns.push(crate::constants::DISTANCE_COLUMN.to_string());
    projection_columns.push(crate::constants::ROW_ID_COLUMN.to_string());

    let mut scan = handle.dataset.scan();
    scan.prefilter(prefilter != 0);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    let query = validate_query_vector(handle, vector_column, query, distance_type.as_ref())?;
    scan.nearest(vector_column, query.as_ref(), k_usize)
        .map_err(|err| {
            FfiError::new(
                ErrorCode::KnnStreamCreate,
                format!("knn scan nearest: {err}"),
            )
        })?;
    if nprobes != 0 {
        let nprobes_usize = nonzero_u64_to_usize(nprobes, "nprobes")?;
        scan.nprobes(nprobes_usize);
    }
    if refine_factor != 0 {
        let refine_factor_u32: u32 = refine_factor.try_into().map_err(|_| {
            FfiError::new(ErrorCode::InvalidArgument, "refine_factor must fit in u32")
        })?;
        scan.refine(refine_factor_u32);
    }
    if ef != 0 {
        scan.ef(nonzero_u64_to_usize(ef, "ef")?);
    }
    if let Some(distance_type) = distance_type {
        scan.distance_metric(distance_type);
    }
    scan.use_index(use_index != 0);
    if fast_search != 0 {
        scan.fast_search();
    }
    scan.with_row_id();
    let filter = apply_scanner_filter(
        &mut scan,
        filter,
        filter_sql,
        ErrorCode::KnnStreamCreate,
        "knn filter_sql",
    )?;
    if let Some(filter) = &filter {
        projection_columns.extend(lance::io::exec::Planner::column_names_in_expr(filter));
    }
    projection_columns.sort();
    projection_columns.dedup();
    scan.disable_scoring_autoprojection();
    scan.project(&projection_columns).map_err(|err| {
        FfiError::new(
            ErrorCode::KnnStreamCreate,
            format!("knn scan project: {err}"),
        )
    })?;
    scan.scan_in_order(false);

    let full_schema = projection::build_knn_schema(&handle.read_schema);
    let stream = LanceStream::from_scanner_with_schema(scan, full_schema).map_err(|err| {
        FfiError::new(
            ErrorCode::KnnStreamCreate,
            format!("knn stream create: {err}"),
        )
    })?;
    Ok(StreamHandle::Lance(stream))
}

#[no_mangle]
pub unsafe extern "C" fn lance_explain_knn_scan_ir(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    use_index: u8,
    fast_search: u8,
    verbose: u8,
) -> *const c_char {
    match explain_knn_scan_ir_inner(
        dataset,
        vector_column,
        query,
        k,
        nprobes,
        refine_factor,
        ef,
        distance_type,
        columns,
        columns_len,
        filter_ir,
        filter_ir_len,
        filter_sql,
        prefilter,
        use_index,
        fast_search,
        verbose,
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
fn explain_knn_scan_ir_inner(
    dataset: *mut c_void,
    vector_column: *const c_char,
    query: LanceKnnQuery,
    k: u64,
    nprobes: u64,
    refine_factor: u64,
    ef: u64,
    distance_type: *const c_char,
    columns: *const *const c_char,
    columns_len: usize,
    filter_ir: *const u8,
    filter_ir_len: usize,
    filter_sql: *const c_char,
    prefilter: u8,
    use_index: u8,
    fast_search: u8,
    verbose: u8,
) -> FfiResult<String> {
    let vector_column = unsafe { cstr_to_str(vector_column, "vector_column")? };
    let query = unsafe { query.into_array()? };
    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::ExplainPlan,
            "knn filter_ir",
        )?
    };
    let k_usize = nonzero_u64_to_usize(k, "k")?;
    let distance_type = unsafe { optional_distance_type(distance_type)? };

    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let filter_sql = unsafe { optional_cstr_to_str(filter_sql, "filter_sql")? };
    let mut scan = handle.dataset.scan();
    scan.prefilter(prefilter != 0);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    let query = validate_query_vector(handle, vector_column, query, distance_type.as_ref())?;
    scan.nearest(vector_column, query.as_ref(), k_usize)
        .map_err(|err| FfiError::new(ErrorCode::ExplainPlan, format!("knn scan nearest: {err}")))?;
    if nprobes != 0 {
        let nprobes_usize = nonzero_u64_to_usize(nprobes, "nprobes")?;
        scan.nprobes(nprobes_usize);
    }
    if refine_factor != 0 {
        let refine_factor_u32: u32 = refine_factor.try_into().map_err(|_| {
            FfiError::new(ErrorCode::InvalidArgument, "refine_factor must fit in u32")
        })?;
        scan.refine(refine_factor_u32);
    }
    if ef != 0 {
        scan.ef(nonzero_u64_to_usize(ef, "ef")?);
    }
    if let Some(distance_type) = distance_type {
        scan.distance_metric(distance_type);
    }
    scan.use_index(use_index != 0);
    if fast_search != 0 {
        scan.fast_search();
    }
    scan.with_row_id();
    let filter = apply_scanner_filter(
        &mut scan,
        filter,
        filter_sql,
        ErrorCode::ExplainPlan,
        "knn filter_sql",
    )?;
    // Bind-time EXPLAIN has no projection yet. At execution, an empty
    // projection (e.g. count(*)) still needs score, row id and filter columns.
    let projection = if columns.is_null() {
        if columns_len != 0 {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "columns is null with non-zero length",
            ));
        }
        projection::build_knn_projection(&handle.base_projection).to_vec()
    } else {
        let mut projection = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
        projection.push(crate::constants::DISTANCE_COLUMN.to_string());
        projection.push(crate::constants::ROW_ID_COLUMN.to_string());
        if let Some(filter) = &filter {
            projection.extend(lance::io::exec::Planner::column_names_in_expr(filter));
        }
        projection.sort();
        projection.dedup();
        projection
    };
    scan.disable_scoring_autoprojection();
    scan.project(projection.as_ref())
        .map_err(|err| FfiError::new(ErrorCode::ExplainPlan, format!("knn scan project: {err}")))?;
    scan.scan_in_order(false);

    match runtime::block_on(scan.explain_plan(verbose != 0)) {
        Ok(Ok(plan)) => Ok(plan),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::ExplainPlan,
            format!("knn scan explain_plan: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}
