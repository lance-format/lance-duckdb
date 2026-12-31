use std::ffi::{c_char, c_void};
use std::ptr;

use crate::constants::{ROW_ADDR_COLUMN, ROW_ID_COLUMN};
use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;
use crate::scanner::{LanceStream, LanceTakeStream};

use super::types::StreamHandle;
use super::util::{
    optional_cstr_array, parse_optional_filter_ir, slice_from_ptr, to_c_string, u64_to_usize,
    FfiError, FfiResult,
};

use datafusion_expr::Expr;
use lance::dataset::scanner::{FragmentSlice, Scanner};
use lance::dataset::ProjectionRequest;
use lance_core::datatypes::Schema;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::SeedableRng;

fn project_scan(
    scan: &mut Scanner,
    schema: &Schema,
    columns: &[String],
    nested: bool,
) -> lance::Result<()> {
    if columns.is_empty() {
        return Ok(());
    }
    if columns.iter().any(|c| c == ROW_ID_COLUMN) {
        scan.with_row_id();
    }
    if columns.iter().any(|c| c == ROW_ADDR_COLUMN) {
        scan.with_row_address();
    }
    if nested {
        // A schema projection retains the requested children under their parent.
        // An expression projection would emit a separate scalar for each path.
        scan.project_with_schema(&schema.project_preserve_system_columns(columns)?)?;
    } else {
        scan.project(columns)?;
    }
    Ok(())
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_fragment_stream_ir(
    dataset: *mut c_void,
    fragment_ids: *const u64,
    fragment_ids_len: usize,
    slice_offset: i64,
    slice_rows: i64,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: u8,
    filter_ir: *const u8,
    filter_ir_len: usize,
    conditional_columns: *const *const c_char,
    conditional_columns_len: usize,
    condition_ir: *const u8,
    condition_ir_len: usize,
    scan_in_order: u8,
) -> *mut c_void {
    match create_fragment_stream_ir_inner(
        dataset,
        fragment_ids,
        fragment_ids_len,
        slice_offset,
        slice_rows,
        columns,
        columns_len,
        nested_projection != 0,
        filter_ir,
        filter_ir_len,
        conditional_columns,
        conditional_columns_len,
        condition_ir,
        condition_ir_len,
        scan_in_order != 0,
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
fn create_fragment_stream_ir_inner(
    dataset: *mut c_void,
    fragment_ids: *const u64,
    fragment_ids_len: usize,
    slice_offset: i64,
    slice_rows: i64,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: bool,
    filter_ir: *const u8,
    filter_ir_len: usize,
    conditional_columns: *const *const c_char,
    conditional_columns_len: usize,
    condition_ir: *const u8,
    condition_ir_len: usize,
    scan_in_order: bool,
) -> FfiResult<StreamHandle> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let fragment_ids = unsafe { slice_from_ptr(fragment_ids, fragment_ids_len, "fragment_ids")? };
    let fragments = fragment_ids
        .iter()
        .map(|&id| {
            handle
                .dataset
                .get_fragment(u64_to_usize(id, "fragment_id")?)
                .map(|fragment| fragment.metadata().clone())
                .ok_or_else(|| {
                    FfiError::new(ErrorCode::FragmentScan, format!("fragment not found: {id}"))
                })
        })
        .collect::<FfiResult<Vec<_>>>()?;

    let mut scan = handle.dataset.scan();
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    scan.with_fragments(fragments);

    if slice_rows >= 0 {
        let &[fragment_id] = fragment_ids else {
            return Err(FfiError::new(
                ErrorCode::FragmentScan,
                "a slice needs exactly one fragment",
            ));
        };
        let slice = FragmentSlice {
            fragment_id: u32::try_from(fragment_id).map_err(|_| {
                FfiError::new(
                    ErrorCode::FragmentScan,
                    format!("fragment_id {fragment_id} does not fit in u32"),
                )
            })?,
            row_offset: u64::try_from(slice_offset).map_err(|_| {
                FfiError::new(ErrorCode::FragmentScan, "slice_offset must be non-negative")
            })?,
            row_count: slice_rows as u64,
        };
        runtime::block_on(scan.with_fragment_slices(&[slice]))
            .map_err(|err| FfiError::new(ErrorCode::FragmentScan, format!("runtime: {err}")))?
            .map_err(|err| {
                FfiError::new(
                    ErrorCode::FragmentScan,
                    format!("fragment scan slice: {err}"),
                )
            })?;
    }

    scan.scan_in_order(scan_in_order);

    let project = |scan: &mut Scanner, columns: &[String]| {
        project_scan(scan, handle.dataset.schema(), columns, nested_projection).map_err(|err| {
            FfiError::new(
                ErrorCode::FragmentScan,
                format!("fragment scan project: {err}"),
            )
        })
    };
    let projection = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let mut filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::FragmentScan,
            "fragment filter_ir",
        )?
    };
    let condition = unsafe {
        parse_optional_filter_ir(
            condition_ir,
            condition_ir_len,
            ErrorCode::FragmentScan,
            "fragment condition_ir",
        )?
    };

    // Lance reads wide columns after the filter. Give the rows that do not need
    // them a scan of their own, without the columns.
    let mut rest = None;
    if let Some(condition) = condition {
        let conditional = unsafe {
            optional_cstr_array(
                conditional_columns,
                conditional_columns_len,
                "conditional_columns",
            )?
        };
        let mut columns = projection.clone();
        columns.retain(|column| !conditional.contains(column));
        if columns.is_empty() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "a conditional scan needs an unconditional column",
            ));
        }
        let and_filter = |expr: Expr| match filter.clone() {
            Some(filter) => filter.and(expr),
            None => expr,
        };
        let mut scan = scan.clone();
        project(&mut scan, &columns)?;
        scan.filter_expr(and_filter(condition.clone().is_not_true()));
        rest = Some(scan);
        filter = Some(and_filter(condition));
    }

    project(&mut scan, &projection)?;
    if let Some(filter) = filter {
        scan.filter_expr(filter);
    }
    let stream = match rest {
        Some(rest) => LanceStream::from_disjoint_scanners(scan, rest),
        None => LanceStream::from_scanner(scan),
    }
    .map_err(|err| FfiError::new(ErrorCode::StreamCreate, format!("stream create: {err}")))?;
    Ok(StreamHandle::Lance(stream))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_dataset_stream_ir(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: u8,
    filter_ir: *const u8,
    filter_ir_len: usize,
    limit: i64,
    offset: i64,
    scan_in_order: u8,
) -> *mut c_void {
    match create_dataset_stream_ir_inner(
        dataset,
        columns,
        columns_len,
        nested_projection != 0,
        filter_ir,
        filter_ir_len,
        limit,
        offset,
        scan_in_order != 0,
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
fn create_dataset_stream_ir_inner(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: bool,
    filter_ir: *const u8,
    filter_ir_len: usize,
    limit: i64,
    offset: i64,
    scan_in_order: bool,
) -> FfiResult<StreamHandle> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };

    if offset < 0 {
        return Err(FfiError::new(
            ErrorCode::DatasetScan,
            "offset must be non-negative".to_string(),
        ));
    }
    if limit < -1 {
        return Err(FfiError::new(
            ErrorCode::DatasetScan,
            "limit must be >= -1".to_string(),
        ));
    }

    let mut scan = handle.dataset.scan();
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);

    let projection = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    project_scan(
        &mut scan,
        handle.dataset.schema(),
        &projection,
        nested_projection,
    )
    .map_err(|err| {
        FfiError::new(
            ErrorCode::DatasetScan,
            format!("dataset scan project: {err}"),
        )
    })?;

    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::DatasetScan,
            "dataset scan filter_ir",
        )?
    };
    if let Some(filter) = filter {
        scan.filter_expr(filter);
    }

    if limit != -1 || offset != 0 {
        let limit_opt = if limit == -1 { None } else { Some(limit) };
        let offset_opt = if offset == 0 { None } else { Some(offset) };
        scan.limit(limit_opt, offset_opt).map_err(|err| {
            FfiError::new(ErrorCode::DatasetScan, format!("dataset scan limit: {err}"))
        })?;
    }

    scan.scan_in_order(scan_in_order);
    let stream = LanceStream::from_scanner(scan)
        .map_err(|err| FfiError::new(ErrorCode::StreamCreate, format!("stream create: {err}")))?;
    Ok(StreamHandle::Lance(stream))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_dataset_sample_stream_ir(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    sample_percentage: f64,
    seed: i64,
    repeatable: u8,
) -> *mut c_void {
    match create_dataset_sample_stream_ir_inner(
        dataset,
        columns,
        columns_len,
        sample_percentage,
        seed,
        repeatable,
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

fn create_dataset_sample_stream_ir_inner(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    sample_percentage: f64,
    seed: i64,
    _repeatable: u8,
) -> FfiResult<StreamHandle> {
    const DEFAULT_TAKE_BATCH_SIZE: usize = 8192;

    if !sample_percentage.is_finite() {
        return Err(FfiError::new(
            ErrorCode::DatasetScan,
            "sample_percentage must be finite".to_string(),
        ));
    }

    let handle = unsafe { super::util::dataset_handle(dataset)? };

    let total_rows = match runtime::block_on(handle.dataset.count_rows(None)) {
        Ok(Ok(rows)) => rows,
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetScan,
                format!("dataset count_rows: {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    let mut pct = sample_percentage / 100.0;
    pct = pct.clamp(0.0, 1.0);
    let mut target = ((total_rows as f64) * pct).floor() as usize;
    if target > total_rows {
        target = total_rows;
    }

    if target == 0 {
        return Ok(StreamHandle::Batches(Vec::new().into_iter()));
    }

    let projection = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    let dataset_schema = handle.dataset.schema();
    let projection = if projection.is_empty() {
        ProjectionRequest::from_schema(dataset_schema.clone())
    } else {
        ProjectionRequest::from_columns(projection.iter(), dataset_schema)
    };

    let row_indices: Vec<u64> = if target == total_rows {
        (0..total_rows as u64).collect()
    } else {
        let mut rng = if seed >= 0 {
            StdRng::seed_from_u64(seed as u64)
        } else {
            StdRng::from_entropy()
        };
        sample(&mut rng, total_rows, target)
            .into_vec()
            .into_iter()
            .map(|v| v as u64)
            .collect()
    };

    let stream = LanceTakeStream::try_new(
        handle.dataset.clone(),
        projection,
        row_indices,
        DEFAULT_TAKE_BATCH_SIZE,
    )
    .map_err(|err| FfiError::new(ErrorCode::StreamCreate, format!("stream create: {err}")))?;
    Ok(StreamHandle::Take(stream))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_explain_dataset_scan_ir(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: u8,
    filter_ir: *const u8,
    filter_ir_len: usize,
    limit: i64,
    offset: i64,
    verbose: u8,
) -> *const c_char {
    match explain_dataset_scan_ir_inner(
        dataset,
        columns,
        columns_len,
        nested_projection != 0,
        filter_ir,
        filter_ir_len,
        limit,
        offset,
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
fn explain_dataset_scan_ir_inner(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
    nested_projection: bool,
    filter_ir: *const u8,
    filter_ir_len: usize,
    limit: i64,
    offset: i64,
    verbose: u8,
) -> FfiResult<String> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let mut scan = handle.dataset.scan();
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);

    let projection = unsafe { optional_cstr_array(columns, columns_len, "columns")? };
    project_scan(
        &mut scan,
        handle.dataset.schema(),
        &projection,
        nested_projection,
    )
    .map_err(|err| {
        FfiError::new(
            ErrorCode::ExplainPlan,
            format!("dataset scan project: {err}"),
        )
    })?;

    let filter = unsafe {
        parse_optional_filter_ir(
            filter_ir,
            filter_ir_len,
            ErrorCode::ExplainPlan,
            "dataset scan filter_ir",
        )?
    };
    if let Some(filter) = filter {
        scan.filter_expr(filter);
    }

    if offset < 0 {
        return Err(FfiError::new(
            ErrorCode::ExplainPlan,
            "offset must be non-negative".to_string(),
        ));
    }
    if limit < -1 {
        return Err(FfiError::new(
            ErrorCode::ExplainPlan,
            "limit must be >= -1".to_string(),
        ));
    }
    if limit != -1 || offset != 0 {
        let limit_opt = if limit == -1 { None } else { Some(limit) };
        let offset_opt = if offset == 0 { None } else { Some(offset) };
        scan.limit(limit_opt, offset_opt).map_err(|err| {
            FfiError::new(ErrorCode::ExplainPlan, format!("dataset scan limit: {err}"))
        })?;
    }

    scan.scan_in_order(false);
    match runtime::block_on(scan.explain_plan(verbose != 0)) {
        Ok(Ok(plan)) => Ok(plan),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::ExplainPlan,
            format!("dataset scan explain_plan: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}
#[cfg(test)]
mod tests {
    use arrow::array::{Array, Int64Array, RecordBatch, RecordBatchIterator};
    use arrow::datatypes::{DataType, Field, Schema};
    use lance::dataset::WriteParams;
    use lance::Dataset;
    use std::sync::Arc;

    use super::*;
    use crate::ffi::types::DatasetHandle;

    fn ids(handle: *mut c_void, fragment_ids: &[u64], offset: i64, rows: i64) -> Vec<i64> {
        let mut stream = create_fragment_stream_ir_inner(
            handle,
            fragment_ids.as_ptr(),
            fragment_ids.len(),
            offset,
            rows,
            ptr::null(),
            0,
            false,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            true,
        )
        .unwrap();
        let mut out = Vec::new();
        while let Some(batch) = stream.next_batch().unwrap() {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            out.extend(col.iter().flatten());
        }
        out
    }

    #[test]
    fn fragment_slice_uses_physical_offsets_and_skips_deleted_rows() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((0..10_i64).collect::<Vec<_>>()))],
        )
        .unwrap();
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let mut dataset = runtime::block_on(Dataset::write(
            batches,
            "memory://fragment-slice-physical",
            Some(WriteParams::default()),
        ))
        .unwrap()
        .unwrap();
        runtime::block_on(dataset.delete("id IN (2, 3, 7)"))
            .unwrap()
            .unwrap();

        let mut handle = Box::new(DatasetHandle::new(Arc::new(dataset)));
        let ptr = handle.as_mut() as *mut DatasetHandle as *mut c_void;

        // Deleted rows keep their physical slots, so [0, 4) holds only 0 and 1.
        assert_eq!(ids(ptr, &[0], 0, 4), vec![0, 1]);
        assert_eq!(ids(ptr, &[0], 4, 3), vec![4, 5, 6]);
        assert_eq!(ids(ptr, &[0], 7, 3), vec![8, 9]);
        // A negative row count scans the whole fragment.
        assert_eq!(ids(ptr, &[0], 0, -1), vec![0, 1, 4, 5, 6, 8, 9]);
    }
}
