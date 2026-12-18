use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use anyhow::Context;
use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use datafusion_expr::Expr;
use datafusion_sql::sqlparser::dialect::{Dialect, GenericDialect};
use datafusion_sql::sqlparser::tokenizer::{Token, Tokenizer};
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

/// Export each value as a boxed byte slice with its own length, so embedded NULs
/// cross the boundary unchanged. No C string is involved in the transfer.
pub(crate) unsafe fn write_string_list(
    values: Vec<String>,
    out: *mut LanceStringList,
) -> FfiResult<()> {
    if out.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "string list output is null",
        ));
    }

    unsafe {
        ptr::write_unaligned(out, empty_string_list());
    }
    if values.is_empty() {
        return Ok(());
    }

    let count = values.len();
    let mut pointers = Vec::with_capacity(count);
    let mut lengths = Vec::with_capacity(count);
    for value in values {
        let mut bytes = value.into_bytes().into_boxed_slice();
        lengths.push(bytes.len());
        pointers.push(bytes.as_mut_ptr() as *const c_char);
        std::mem::forget(bytes);
    }
    let mut items = pointers.into_boxed_slice();
    let mut lens = lengths.into_boxed_slice();
    unsafe {
        ptr::write_unaligned(
            out,
            LanceStringList {
                items: items.as_mut_ptr(),
                count,
                lengths: lens.as_mut_ptr(),
            },
        );
    }
    std::mem::forget(items);
    std::mem::forget(lens);
    Ok(())
}

fn empty_string_list() -> LanceStringList {
    LanceStringList {
        items: ptr::null_mut(),
        count: 0,
        lengths: ptr::null_mut(),
    }
}

pub(crate) unsafe fn export_string_list(
    result: FfiResult<Vec<String>>,
    out: *mut LanceStringList,
) -> i32 {
    if out.is_null() {
        let err = FfiError::new(ErrorCode::InvalidArgument, "string list output is null");
        set_last_error(err.code, err.message);
        return -1;
    }

    // Every call starts with a valid empty output, including all error paths.
    unsafe {
        ptr::write_unaligned(out, empty_string_list());
    }

    match result.and_then(|values| unsafe { write_string_list(values, out) }) {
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

#[no_mangle]
pub unsafe extern "C" fn lance_free_string_list(list: *mut LanceStringList) {
    if list.is_null() {
        return;
    }

    let list = unsafe { &mut *list };
    if !list.items.is_null() && !list.lengths.is_null() {
        let items = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(list.items, list.count)) };
        let lengths =
            unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(list.lengths, list.count)) };
        for (item, len) in items.iter().copied().zip(lengths.iter().copied()) {
            if !item.is_null() {
                unsafe {
                    drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                        item as *mut u8,
                        len,
                    )));
                }
            }
        }
    }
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

// Match the tokenizer settings of lance-datafusion's private LanceDialect.
// GenericDialect alone allows nested comments and can hide a stray NUL.
#[derive(Debug)]
struct SearchFilterDialect;

impl Dialect for SearchFilterDialect {
    fn dialect(&self) -> std::any::TypeId {
        GenericDialect.dialect()
    }

    fn is_identifier_start(&self, ch: char) -> bool {
        GenericDialect.is_identifier_start(ch)
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        GenericDialect.is_identifier_part(ch)
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        ch == '`'
    }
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
        let sql = unsafe { self.as_str("filter")? };
        // Lance can finish parsing a predicate before a stray NUL token.
        // Leave quoted literals intact and avoid tokenizing ordinary filters twice.
        if sql.contains('\0') {
            let tokens = Tokenizer::new(&SearchFilterDialect, sql)
                .tokenize()
                .map_err(|err| {
                    FfiError::new(ErrorCode::InvalidArgument, format!("invalid filter: {err}"))
                })?;
            if tokens.contains(&Token::Char('\0')) {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "unexpected NUL byte in filter expression",
                ));
            }
        }
        Ok(Some(sql))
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
