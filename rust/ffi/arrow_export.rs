use std::ffi::c_void;
use std::sync::Arc;

use arrow::array::{Array, RecordBatch, StructArray};
use arrow::datatypes::DataType;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::builder::Float32Builder;
use arrow_array::Float32Array;
use lance_arrow::json::convert_lance_json_to_arrow;

use crate::constants::DISTANCE_COLUMN;
use crate::error::{clear_last_error, set_last_error, ErrorCode};

use super::types::SchemaHandle;
use super::util::{batch_handle, schema_handle, schema_to_ffi_arrow_schema, FfiError, FfiResult};

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_schema(schema: *mut c_void) {
    if !schema.is_null() {
        // SAFETY: this unique handle came from Box::into_raw.
        unsafe {
            let _ = Box::from_raw(schema as *mut SchemaHandle);
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_schema_to_arrow(
    schema: *mut c_void,
    out_schema: *mut FFI_ArrowSchema,
) -> i32 {
    match schema_to_arrow_inner(schema, out_schema) {
        Ok(ffi_schema) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: checked non-null below. The caller provides an empty output.
            unsafe { std::ptr::write_unaligned(out_schema, ffi_schema) };
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn schema_to_arrow_inner(
    schema: *mut c_void,
    out_schema: *mut FFI_ArrowSchema,
) -> FfiResult<FFI_ArrowSchema> {
    if out_schema.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_schema is null",
        ));
    }
    // SAFETY: the caller keeps the schema handle alive through the conversion.
    let schema = unsafe { schema_handle(schema)? };
    schema_to_ffi_arrow_schema(schema)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_batch(batch: *mut c_void) {
    if !batch.is_null() {
        // SAFETY: this unique handle came from Box::into_raw.
        unsafe {
            let _ = Box::from_raw(batch as *mut RecordBatch);
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_batch_to_arrow(
    batch: *mut c_void,
    out_array: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> i32 {
    match batch_to_arrow_inner(batch, out_array, out_schema) {
        Ok((array, schema)) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: both outputs are non-null, distinct, empty and writable.
            // Nothing can unwind between these two ownership transfers.
            unsafe {
                std::ptr::write_unaligned(out_array, array);
                std::ptr::write_unaligned(out_schema, schema);
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn batch_to_arrow_inner(
    batch: *mut c_void,
    out_array: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> FfiResult<(FFI_ArrowArray, FFI_ArrowSchema)> {
    if out_array.is_null() || out_schema.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_array/out_schema is null",
        ));
    }
    // SAFETY: the caller owns a live batch throughout conversion.
    let batch = unsafe { batch_handle(batch)? };
    let batch = normalize_distance_column(batch)?;
    let batch = convert_lance_json_to_arrow(&batch).map_err(|err| {
        FfiError::new(ErrorCode::BatchExport, format!("batch json export: {err}"))
    })?;

    let struct_array: Arc<dyn Array> = Arc::new(StructArray::from(batch));
    let data = struct_array.to_data();
    let array = FFI_ArrowArray::new(&data);
    #[cfg(lance_ffi_fault)]
    super::fault::hit(2);
    let schema = FFI_ArrowSchema::try_from(data.data_type())
        .map_err(|err| FfiError::new(ErrorCode::BatchExport, format!("batch export: {err}")))?;

    Ok((array, schema))
}

fn normalize_distance_column(batch: &RecordBatch) -> FfiResult<RecordBatch> {
    let schema = batch.schema();
    let idx = match schema.index_of(DISTANCE_COLUMN) {
        Ok(v) => v,
        Err(_) => return Ok(batch.clone()),
    };

    let col = batch.column(idx);
    if col.data_type() != &DataType::Float32 {
        return Ok(batch.clone());
    }

    let col = col
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| FfiError::new(ErrorCode::BatchExport, "distance column type mismatch"))?;

    let mut builder = Float32Builder::with_capacity(col.len());
    for i in 0..col.len() {
        if col.is_null(i) {
            builder.append_null();
        } else {
            builder.append_value(col.value(i));
        }
    }
    let normalized = Arc::new(builder.finish()) as Arc<dyn Array>;

    let mut cols: Vec<Arc<dyn Array>> = batch.columns().to_vec();
    cols[idx] = normalized;

    RecordBatch::try_new(schema.clone(), cols)
        .map_err(|err| FfiError::new(ErrorCode::BatchExport, format!("batch export: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::lance_last_error_code;
    use arrow_array::Int32Array;
    use std::ptr;

    #[test]
    fn arrow_outputs_are_published_together_and_outlive_the_batch() {
        let mut batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![1, 2])) as Arc<dyn Array>,
        )])
        .unwrap();
        let handle = ptr::from_mut(&mut batch).cast();
        let mut array = FFI_ArrowArray::empty();
        let mut schema = FFI_ArrowSchema::empty();
        // SAFETY: the batch is live. Null is an allowed invalid output.
        let rc = unsafe { lance_batch_to_arrow(handle, &mut array, ptr::null_mut()) };
        assert_eq!(rc, -1);
        assert!(array.is_released());
        assert_eq!(lance_last_error_code(), ErrorCode::InvalidArgument as i32);
        // SAFETY: the batch is live and both outputs are empty and distinct.
        let rc = unsafe { lance_batch_to_arrow(handle, &mut array, &mut schema) };
        assert_eq!((rc, lance_last_error_code()), (0, 0));
        drop(batch);
        assert!(!array.is_released());
        assert_eq!(array.len(), 2);
        assert_eq!(schema.child(0).name(), Some("id"));
    }
}
