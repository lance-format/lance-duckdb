use std::ffi::{c_char, c_void};
use std::ptr;

use crate::error::{clear_last_error, datafusion_error_code, set_last_error, ErrorCode};

use super::util::{stream_handle_mut, FfiError, FfiResult};

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_search_stream_plan(
    stream: *mut c_void,
    verbose: u8,
) -> *const c_char {
    // SAFETY: DuckDB finishes the local source before returning its stream.
    let plan = match unsafe { stream_handle_mut(stream) } {
        Ok(super::types::StreamHandle::Lance(stream)) => stream.search_plan(verbose != 0),
        _ => None,
    };
    match plan {
        Some(plan) => {
            clear_last_error();
            super::util::to_c_string(plan).into_raw()
        }
        None => {
            set_last_error(ErrorCode::ExplainPlan, "no profiled search plan");
            ptr::null()
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_stream_next(
    stream: *mut c_void,
    out_batch: *mut *mut c_void,
) -> i32 {
    if out_batch.is_null() {
        set_last_error(ErrorCode::InvalidArgument, "out_batch is null");
        return -1;
    }
    // SAFETY: the caller provides a writable slot even for EOF and errors.
    unsafe { ptr::write_unaligned(out_batch, ptr::null_mut()) };
    let result = stream_next_inner(stream);
    #[cfg(lance_ffi_fault)]
    let result = result.map(|batch| batch.or_else(super::fault::extra_batch));
    match result {
        Ok(Some(batch)) => {
            let batch = Box::new(batch);
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: transfer the batch exactly once into the validated slot.
            unsafe { ptr::write_unaligned(out_batch, Box::into_raw(batch).cast()) };
            0
        }
        Ok(None) => {
            clear_last_error();
            1
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn stream_next_inner(stream: *mut c_void) -> FfiResult<Option<arrow::array::RecordBatch>> {
    // SAFETY: the caller exclusively owns the stream during this poll.
    let stream = unsafe { stream_handle_mut(stream)? };
    stream.next_batch().map_err(|err| {
        let code = err
            .downcast_ref::<datafusion_common::DataFusionError>()
            .map(|e| datafusion_error_code(e, ErrorCode::StreamNext))
            .unwrap_or(ErrorCode::StreamNext);
        FfiError::new(code, format!("stream next: {err}"))
    })
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_close_stream(stream: *mut c_void) {
    if !stream.is_null() {
        // SAFETY: the caller returns its unique stream handle once.
        unsafe {
            let _ = Box::from_raw(stream as *mut super::types::StreamHandle);
        }
    }
}

#[cfg(all(test, panic = "unwind"))]
mod tests {
    use super::*;
    use crate::error::lance_last_error_code;
    use crate::ffi::types::StreamHandle;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use std::sync::Arc;

    #[test]
    fn panic_during_poll_returns_no_batch_and_allows_close() {
        let owner = Arc::new(());
        let held = owner.clone();
        let batches = futures::stream::poll_fn::<
            datafusion_common::Result<arrow_array::RecordBatch>,
            _,
        >(move |_| {
            let _ = &held;
            panic!("poll failed");
        });
        let stream =
            RecordBatchStreamAdapter::new(Arc::new(arrow_schema::Schema::empty()), batches);
        let stream = crate::datafusion_stream::DataFusionStream::try_new(Box::pin(stream)).unwrap();
        let stream = Box::into_raw(Box::new(StreamHandle::DataFusion(stream))).cast();
        let mut batch = stream;
        // SAFETY: poll a live stream once, then return the failed stream for cleanup.
        unsafe {
            assert_eq!(lance_stream_next(stream, &mut batch), -1);
            assert!(batch.is_null());
            assert_eq!(lance_last_error_code(), ErrorCode::FfiPanic as i32);
            assert_eq!(Arc::strong_count(&owner), 2);
            lance_close_stream(stream);
        }
        assert_eq!(Arc::strong_count(&owner), 1);
        assert_eq!(lance_last_error_code(), ErrorCode::FfiPanic as i32);
    }
}
