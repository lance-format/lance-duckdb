use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use anyhow::Context;
use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use datafusion_expr::Expr;
use lance::dataset::scanner::Scanner;
use lance::session::Session;
use lance_arrow::json::lance_json_to_arrow_json;
use lance_core::datatypes::Schema as LanceSchema;
use lance_linalg::distance::DistanceType;

use crate::error::{clear_last_error, set_last_error, ErrorCode};

use super::types::{DatasetHandle, SchemaHandle, SessionHandle, StreamHandle};

#[derive(Debug)]
pub(crate) struct FfiError {
    pub(crate) code: ErrorCode,
    pub(crate) message: String,
}

impl FfiError {
    pub(crate) fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

pub(crate) type FfiResult<T> = Result<T, FfiError>;

#[repr(C)]
pub struct LanceStringList {
    pub items: *mut *const c_char,
    pub count: usize,
    pub lengths: *mut usize,
}

/// Holds every boxed byte slice plus the pointer and length arrays until publication.
pub(super) struct PreparedStringList {
    bytes: Vec<Box<[u8]>>,
    items: Box<[*const c_char]>,
    lengths: Box<[usize]>,
}

pub(super) fn empty_string_list() -> LanceStringList {
    LanceStringList {
        items: ptr::null_mut(),
        count: 0,
        lengths: ptr::null_mut(),
    }
}

/// Convert values into owned boxed slices. Does not write `out` or touch TLS.
/// Input bytes are moved, never copied. Pointer slots stay null until publication.
pub(super) fn prepare_string_list(values: Vec<String>) -> PreparedStringList {
    let mut bytes = Vec::with_capacity(values.len());
    let mut lengths = Vec::with_capacity(values.len());
    for value in values {
        let boxed = value.into_bytes().into_boxed_slice();
        lengths.push(boxed.len());
        bytes.push(boxed);
        #[cfg(lance_ffi_fault)]
        if bytes.len() == 1 {
            super::fault::hit(2);
        }
    }
    PreparedStringList {
        items: vec![ptr::null(); bytes.len()].into_boxed_slice(),
        lengths: lengths.into_boxed_slice(),
        bytes,
    }
}

/// Transfer prepared owners to `out`. The last action is the raw write.
pub(super) unsafe fn publish_string_list(prepared: PreparedStringList, out: *mut LanceStringList) {
    let PreparedStringList {
        bytes,
        mut items,
        lengths,
    } = prepared;
    let count = lengths.len();
    if count == 0 {
        // SAFETY: caller checked `out` is writable. Empty lists stay null.
        unsafe {
            ptr::write_unaligned(out, empty_string_list());
        }
        return;
    }

    // `Box::into_raw` and writes into preallocated slots cannot panic. The zip
    // visits exactly the slots that match the prepared buffers.
    for (slot, boxed) in items.iter_mut().zip(bytes) {
        *slot = Box::into_raw(boxed) as *mut u8 as *const c_char;
    }
    let items = Box::into_raw(items) as *mut *const c_char;
    let lengths = Box::into_raw(lengths) as *mut usize;
    // SAFETY: caller checked `out` is writable; `items` and `lengths` now own
    // `count` leaked buffers, and this write is the last publication step.
    unsafe {
        ptr::write_unaligned(
            out,
            LanceStringList {
                items,
                count,
                lengths,
            },
        );
    }
}

/// Check `out`, initialize it empty, then run `produce` once and publish on success.
pub(crate) unsafe fn export_string_list_with(
    out: *mut LanceStringList,
    produce: impl FnOnce() -> FfiResult<Vec<String>>,
) -> i32 {
    if out.is_null() {
        let err = FfiError::new(ErrorCode::InvalidArgument, "string list output is null");
        set_last_error(err.code, err.message);
        return -1;
    }

    // Every call starts with a valid empty output, including all error paths.
    // SAFETY: caller provided a writable LanceStringList.
    unsafe {
        ptr::write_unaligned(out, empty_string_list());
    }

    match produce() {
        Ok(values) => {
            let prepared = prepare_string_list(values);
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: `out` is non-null, initialized empty, and TLS is already clear.
            unsafe { publish_string_list(prepared, out) };
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

pub(crate) unsafe fn export_string_list(
    result: FfiResult<Vec<String>>,
    out: *mut LanceStringList,
) -> i32 {
    // SAFETY: same `out` contract as `export_string_list_with`.
    unsafe { export_string_list_with(out, || result) }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_string_list(list: *mut LanceStringList) {
    if list.is_null() {
        return;
    }

    // SAFETY: `list` is non-null; the caller provided exclusive writable storage.
    let list = unsafe { &mut *list };
    if !list.items.is_null() && !list.lengths.is_null() {
        // SAFETY: a published list stores `count` items allocated as `Box<[*const c_char]>`.
        let items = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count)) };
        // SAFETY: the same publication stores `count` lengths as `Box<[usize]>`.
        let lengths =
            unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(list.lengths, list.count)) };
        for (item, len) in items.iter().copied().zip(lengths.iter().copied()) {
            if !item.is_null() {
                // SAFETY: each non-null item was leaked as `Box<[u8]>` with this length.
                unsafe {
                    drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                        item as *mut u8,
                        len,
                    )));
                }
            }
        }
    }
    // SAFETY: `list` remains exclusive writable storage after reclaiming owners.
    unsafe { ptr::write_unaligned(list, empty_string_list()) };
}

pub(crate) fn to_c_string(s: impl AsRef<str>) -> CString {
    match CString::new(s.as_ref()) {
        Ok(v) => v,
        Err(_) => CString::new(s.as_ref().replace('\0', "\\0"))
            .unwrap_or_else(|_| CString::new("invalid string").unwrap()),
    }
}

pub(crate) fn canonicalize_lance_field_path(
    schema: &LanceSchema,
    column: &str,
    what: &'static str,
) -> FfiResult<String> {
    let column = column.trim();
    if column.is_empty() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} cannot be empty"),
        ));
    }

    let field = schema.field_case_insensitive(column).ok_or_else(|| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} not found: '{column}'"),
        )
    })?;

    schema.field_path(field.id).map_err(|err| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} path normalize: {err}"),
        )
    })
}

#[repr(C)]
pub struct LanceStringView {
    data: *const c_char,
    len: usize,
}

impl LanceStringView {
    /// The caller keeps the complete byte range alive for the borrow.
    pub(super) unsafe fn as_str(&self, name: &'static str) -> FfiResult<&str> {
        let bytes = unsafe { slice_from_ptr(self.data.cast::<u8>(), self.len, name)? };
        std::str::from_utf8(bytes)
            .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("{name} utf8: {err}")))
    }

    pub(super) unsafe fn filter_sql(&self) -> FfiResult<Option<&str>> {
        if self.len == 0 {
            return Ok(None);
        }
        unsafe { self.as_str("filter") }.map(Some)
    }
}

pub(crate) unsafe fn cstr_to_str<'a>(ptr: *const c_char, what: &'static str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} is null"),
        ));
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .context("utf8 decode")
        .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("{what} utf8: {err}")))?;
    Ok(s)
}

pub(crate) unsafe fn optional_cstr_to_str<'a>(
    ptr: *const c_char,
    what: &'static str,
) -> FfiResult<Option<&'a str>> {
    if ptr.is_null() {
        Ok(None)
    } else {
        unsafe { cstr_to_str(ptr, what) }.map(Some)
    }
}

/// Parses an optional vector search distance type with Lance's parser, so it
/// accepts the names `CREATE INDEX ... metric_type` does.
pub(crate) unsafe fn optional_distance_type(ptr: *const c_char) -> FfiResult<Option<DistanceType>> {
    let Some(value) = (unsafe { optional_cstr_to_str(ptr, "distance_type")? }) else {
        return Ok(None);
    };
    DistanceType::try_from(value)
        .map(Some)
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, format!("distance_type: {err}")))
}

pub(crate) unsafe fn slice_from_ptr<'a, T>(
    ptr: *const T,
    len: usize,
    what: &'static str,
) -> FfiResult<&'a [T]> {
    if ptr.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} is null"),
        ));
    }
    // SAFETY: Caller guarantees ptr points to at least len elements.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

pub(crate) unsafe fn optional_cstr_array(
    ptr: *const *const c_char,
    len: usize,
    what: &'static str,
) -> FfiResult<Vec<String>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} is null with non-zero length"),
        ));
    }

    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let mut out = Vec::with_capacity(len);
    for (idx, &item) in slice.iter().enumerate() {
        if item.is_null() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                format!("{what}[{idx}] is null"),
            ));
        }
        let s = unsafe { CStr::from_ptr(item) }
            .to_str()
            .context("utf8 decode")
            .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("{what}[{idx}] utf8: {err}")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

pub(crate) unsafe fn parse_optional_filter_ir(
    filter_ir: *const u8,
    filter_ir_len: usize,
    code: ErrorCode,
    what: &'static str,
) -> FfiResult<Option<Expr>> {
    if filter_ir_len == 0 {
        return Ok(None);
    }
    if filter_ir.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} is null with non-zero length"),
        ));
    }

    let bytes = unsafe { std::slice::from_raw_parts(filter_ir, filter_ir_len) };
    crate::filter_ir::parse_filter_ir(bytes)
        .map(Some)
        .map_err(|err| FfiError::new(code, format!("{what} parse: {err}")))
}

/// Apply named SQL and pushed IR filters after configuring the search so Lance can
/// resolve system fields such as `_rowid`, `_distance`, and `_score`.
pub(crate) fn apply_scanner_filter(
    scanner: &mut Scanner,
    filter_ir: Option<Expr>,
    filter_sql: Option<&str>,
    code: ErrorCode,
    what: &'static str,
) -> FfiResult<Option<Expr>> {
    let filter = if let Some(filter_sql) = filter_sql {
        scanner
            .filter(filter_sql)
            .map_err(|err| FfiError::new(code, format!("{what} parse: {err}")))?;
        let sql_filter = scanner
            .get_expr_filter()
            .map_err(|err| FfiError::new(code, format!("{what} optimize: {err}")))?
            .ok_or_else(|| FfiError::new(code, format!("{what} produced no expression")))?;
        Some(match filter_ir {
            Some(filter_ir) => filter_ir.and(sql_filter),
            None => sql_filter,
        })
    } else {
        filter_ir
    };
    if let Some(filter) = &filter {
        scanner.filter_expr(filter.clone());
    }
    Ok(filter)
}

pub(crate) fn u64_to_usize(v: u64, what: &'static str) -> FfiResult<usize> {
    usize::try_from(v)
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, format!("invalid {what}: {err}")))
}

pub(crate) fn nonzero_u64_to_usize(v: u64, what: &'static str) -> FfiResult<usize> {
    let v = u64_to_usize(v, what)?;
    if v == 0 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} must be > 0"),
        ));
    }
    Ok(v)
}

pub(crate) fn nonzero_u64_to_i64(v: u64, what: &'static str) -> FfiResult<i64> {
    let v = i64::try_from(v).map_err(|err| {
        FfiError::new(ErrorCode::InvalidArgument, format!("invalid {what}: {err}"))
    })?;
    if v <= 0 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} must be > 0"),
        ));
    }
    Ok(v)
}

pub(crate) unsafe fn dataset_handle<'a>(dataset: *mut c_void) -> FfiResult<&'a DatasetHandle> {
    if dataset.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "dataset is null"));
    }
    // SAFETY: Caller guarantees dataset points to a valid DatasetHandle.
    Ok(unsafe { &*(dataset as *const DatasetHandle) })
}

pub(crate) unsafe fn optional_session_handle(
    session: *mut c_void,
) -> FfiResult<Option<Arc<Session>>> {
    if session.is_null() {
        return Ok(None);
    }
    let handle = unsafe { &*(session as *const SessionHandle) };
    Ok(Some(handle.session.clone()))
}

pub(crate) unsafe fn stream_handle_mut<'a>(stream: *mut c_void) -> FfiResult<&'a mut StreamHandle> {
    if stream.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "stream is null"));
    }
    // SAFETY: Caller guarantees stream points to a valid StreamHandle.
    Ok(unsafe { &mut *(stream as *mut StreamHandle) })
}

pub(crate) unsafe fn schema_handle<'a>(schema: *mut c_void) -> FfiResult<&'a SchemaHandle> {
    if schema.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "schema is null"));
    }
    // SAFETY: Caller guarantees schema points to a valid SchemaHandle.
    Ok(unsafe { &*(schema as *const SchemaHandle) })
}

pub(crate) unsafe fn batch_handle<'a>(batch: *mut c_void) -> FfiResult<&'a RecordBatch> {
    if batch.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "batch is null"));
    }
    // SAFETY: Caller guarantees batch points to a valid RecordBatch.
    Ok(unsafe { &*(batch as *const RecordBatch) })
}

pub(crate) fn schema_to_ffi_arrow_schema(
    schema: &Schema,
) -> FfiResult<arrow::ffi::FFI_ArrowSchema> {
    let fields = schema
        .fields()
        .iter()
        .map(|field| Arc::new(lance_json_to_arrow_json(field)))
        .collect::<Vec<_>>();
    let data_type = arrow::datatypes::DataType::Struct(fields.into());
    arrow::ffi::FFI_ArrowSchema::try_from(&data_type)
        .map_err(|err| FfiError::new(ErrorCode::SchemaExport, format!("schema export: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::lance_last_error_code;
    use std::cell::Cell;

    unsafe fn owned_bytes(list: &LanceStringList) -> Vec<Vec<u8>> {
        if list.count == 0 {
            assert!(list.items.is_null() && list.lengths.is_null());
            return Vec::new();
        }
        // SAFETY: a successful export publishes `count` live item pointers.
        let items = unsafe { std::slice::from_raw_parts(list.items, list.count) };
        // SAFETY: the same list publishes `count` lengths.
        let lengths = unsafe { std::slice::from_raw_parts(list.lengths, list.count) };
        items
            .iter()
            .zip(lengths)
            .map(|(&ptr, &len)| {
                // SAFETY: each published item covers `len` bytes until free.
                unsafe { std::slice::from_raw_parts(ptr as *const u8, len) }.to_vec()
            })
            .collect()
    }

    #[test]
    fn export_roundtrip_keeps_embedded_nul_and_frees_once() {
        clear_last_error();
        let mut out = empty_string_list();
        // SAFETY: `out` is writable stack storage for this call.
        let rc = unsafe {
            export_string_list_with(&mut out, || Ok(vec!["a\0b".into(), "plain".into()]))
        };
        assert_eq!((rc, lance_last_error_code()), (0, 0));
        // SAFETY: a successful export published live buffers into `out`.
        assert_eq!(
            unsafe { owned_bytes(&out) },
            [b"a\0b".to_vec(), b"plain".to_vec()]
        );
        // SAFETY: `out` owns the published list until this matching free.
        unsafe { lance_free_string_list(&mut out) };
        // SAFETY: free reset `out` to the empty null list.
        assert!(unsafe { owned_bytes(&out) }.is_empty());
    }

    #[test]
    fn empty_list_stays_null_and_clears_error() {
        set_last_error(ErrorCode::Runtime, "stale");
        let mut out = empty_string_list();
        // SAFETY: `out` is writable stack storage for this call.
        let rc = unsafe { export_string_list_with(&mut out, || Ok(Vec::new())) };
        assert_eq!((rc, lance_last_error_code()), (0, 0));
        // SAFETY: empty success leaves `out` as the null empty list.
        assert!(unsafe { owned_bytes(&out) }.is_empty());
        // SAFETY: freeing an empty list is defined and keeps it null.
        unsafe { lance_free_string_list(&mut out) };
    }

    #[test]
    fn produce_error_leaves_empty_out_and_records_code() {
        clear_last_error();
        let mut out = empty_string_list();
        // SAFETY: `out` is writable stack storage for this call.
        let rc = unsafe {
            export_string_list_with(&mut out, || {
                Err(FfiError::new(ErrorCode::Runtime, "list failed"))
            })
        };
        assert_eq!(rc, -1);
        // SAFETY: the error path leaves `out` as the initialized empty list.
        assert!(unsafe { owned_bytes(&out) }.is_empty());
        assert_eq!(lance_last_error_code(), ErrorCode::Runtime as i32);
        clear_last_error();
    }

    #[test]
    fn null_out_skips_produce_and_records_invalid_argument() {
        clear_last_error();
        let calls = Cell::new(0);
        // SAFETY: null `out` is an allowed invalid argument for this helper.
        let rc = unsafe {
            export_string_list_with(ptr::null_mut(), || {
                calls.set(calls.get() + 1);
                Ok(vec!["unused".into()])
            })
        };
        assert_eq!((rc, calls.get()), (-1, 0));
        assert_eq!(lance_last_error_code(), ErrorCode::InvalidArgument as i32);
        clear_last_error();
    }
}
