use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{c_char, c_void};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;

use arrow_array::builder::{LargeBinaryBuilder, PrimitiveBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{Array, ArrayRef, RecordBatch, StructArray};
use arrow_buffer::NullBufferBuilder;
use arrow_schema::{ArrowError, DataType, Field as ArrowField, Schema as ArrowSchema};
use lance::dataset::rowids::get_row_id_index;
use lance::dataset::transaction::{Operation, Transaction, UpdateMode};
use lance_arrow::json::{has_json_fields, lance_json_to_arrow_json};
use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
use lance_core::datatypes::BLOB_V2_LOGICAL_TYPE;
use lance_core::utils::address::RowAddress;
use lance_table::format::Fragment;
use lance_table::rowids::RowIdIndex;
use lance_table::transaction::UpdatedFragmentOffsets;
use roaring::RoaringBitmap;
use roaring::RoaringTreemap;

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;

use super::blob::{
    apply_blob_output_fields, blob_input_column_to_binary, convert_blob_column, is_blob_input_type,
    is_blob_v2_field, plan_blob_conversions, BlobWriteContext, SourceOptionsMap,
};

use super::stored_type::cast_to_stored;
use super::util::{
    dataset_handle, optional_cstr_to_str, optional_session_handle, FfiError, FfiResult,
};
use super::write::UncommittedTransaction;

async fn load_row_id_index(dataset: &lance::Dataset) -> Result<Arc<RowIdIndex>, String> {
    get_row_id_index(dataset)
        .await
        .map_err(|err| err.to_string())?
        .ok_or_else(|| "stable row id dataset has no row id index".to_string())
}

pub(super) async fn delete_row_addresses(
    dataset: &lance::Dataset,
    row_ids: RoaringTreemap,
    index: Option<&RowIdIndex>,
) -> Result<RoaringTreemap, String> {
    if row_ids.is_empty() || !dataset.manifest.uses_stable_row_ids() {
        return Ok(row_ids);
    }
    let loaded;
    let index = match index {
        Some(index) => index,
        None => {
            loaded = load_row_id_index(dataset).await?;
            &loaded
        }
    };
    row_ids
        .iter()
        .map(|id| lookup_row_address(index, id))
        .collect()
}

fn lookup_row_address(row_id_index: &RowIdIndex, row_id: u64) -> Result<u64, String> {
    let addr = row_id_index
        .get(row_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("row id missing from row id index: {row_id}"))?;
    Ok(u64::from(addr))
}

pub(super) async fn apply_deletions(
    dataset: &lance::Dataset,
    row_addrs: &RoaringTreemap,
) -> Result<(Vec<lance_table::format::Fragment>, Vec<u64>), String> {
    let bitmaps: BTreeMap<u32, _> = row_addrs.bitmaps().collect();

    let mut updated_fragments = Vec::new();
    let mut removed_fragment_ids = Vec::new();

    for fragment in dataset.get_fragments() {
        let fragment_id = fragment.id() as u32;
        let Some(bitmap) = bitmaps.get(&fragment_id) else {
            continue;
        };

        match fragment
            .extend_deletions(bitmap.iter())
            .await
            .map_err(|e| e.to_string())?
        {
            Some(new_fragment) => updated_fragments.push(new_fragment.metadata().clone()),
            None => removed_fragment_ids.push(fragment_id as u64),
        }
    }

    Ok((updated_fragments, removed_fragment_ids))
}

// ---------------------------------------------------------------------------
// Value-execution UPDATE path
// ---------------------------------------------------------------------------
//
// DuckDB evaluates the SET expressions and streams (updated column values,
// "_rowid") here. Lance rewrites only the assigned top-level columns of the
// touched fragments, so unassigned columns (including Blob v2 values with
// their own ownership and external-reference semantics) are never read,
// re-encoded, or moved as part of the statement.

/// One batch of selected UPDATE values. `batch` has the assigned columns
/// followed by a trailing `_rowid` column; `columns` names the assigned
/// columns in batch order.
#[derive(Clone)]
pub(super) struct UpdateValueBatch {
    pub(super) columns: Vec<String>,
    pub(super) batch: RecordBatch,
    pub(super) source_options: SourceOptionsMap,
}

struct UpdateHandle {
    // The dataset version the statement's scans read. The transaction is built
    // on it, so Lance detects any commit made since.
    dataset: Arc<lance::Dataset>,
    writer: ColumnUpdateWriter,
}

pub(super) fn import_struct_batch(
    array: *mut c_void,
    schema: *const c_void,
    list_names_from: Option<&ArrowSchema>,
) -> FfiResult<RecordBatch> {
    if array.is_null() || schema.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "array/schema is null",
        ));
    }

    // SAFETY: the array is transferred, but the caller keeps the schema
    // alive through conversion. A const schema must retain its release hook.
    let ffi_array = unsafe { arrow::ffi::FFI_ArrowArray::from_raw(array.cast()) };
    let ffi_schema = unsafe { &*schema.cast::<arrow::ffi::FFI_ArrowSchema>() };
    #[cfg(lance_ffi_fault)]
    super::fault::hit(2);
    let mut arrow_schema = ArrowSchema::try_from(ffi_schema).map_err(|err| {
        FfiError::new(ErrorCode::InvalidArgument, format!("schema import: {err}"))
    })?;
    super::write::reject_variable_width_fixed_size_list(arrow_schema.fields())
        .map_err(|message| FfiError::new(ErrorCode::InvalidArgument, message))?;
    if let Some(fields) = list_names_from.and_then(|stored| {
        super::write::align_append_fields(arrow_schema.fields(), stored.fields())
    }) {
        arrow_schema.fields = fields;
    }
    let data_type = DataType::Struct(arrow_schema.fields().clone());
    let array_data = unsafe { arrow_array::ffi::from_ffi_and_data_type(ffi_array, data_type) }
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, format!("array import: {err}")))?;
    let array = arrow_array::make_array(array_data);
    let struct_array = array
        .as_any()
        .downcast_ref::<arrow_array::StructArray>()
        .ok_or_else(|| FfiError::new(ErrorCode::InvalidArgument, "array is not a struct"))?;

    RecordBatch::try_new(Arc::new(arrow_schema), struct_array.columns().to_vec())
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, format!("record batch: {err}")))
}

pub(super) fn take_update_batch_fields(batch: &RecordBatch) -> FfiResult<Vec<String>> {
    if batch.num_columns() < 2 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "UPDATE value batch must have at least one value column plus _rowid",
        ));
    }
    let value_count = batch.num_columns() - 1;
    let mut columns = Vec::with_capacity(value_count);
    for field in batch.schema().fields().iter().take(value_count) {
        columns.push(field.name().to_string());
    }
    let batch_schema = batch.schema();
    let rowid_field = batch_schema.fields()[value_count].name().to_string();
    if rowid_field != "_rowid" {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!(
                "UPDATE value batch last column must be _rowid, got '{}'",
                rowid_field
            ),
        ));
    }
    Ok(columns)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_update_begin(
    dataset: *mut c_void,
    ingest_batch_budget: u64,
    spill_directory: *const c_char,
    spill_limit: u64,
    out_update_handle: *mut *mut c_void,
) -> i32 {
    // SAFETY: the caller supplies an empty handle slot.
    unsafe {
        super::write::begin_dml(out_update_handle, "out_update_handle is null", || {
            update_begin_inner(dataset, ingest_batch_budget, spill_directory, spill_limit)
        })
    }
}

fn update_begin_inner(
    dataset: *mut c_void,
    ingest_batch_budget: u64,
    spill_directory: *const c_char,
    spill_limit: u64,
) -> FfiResult<Box<UpdateHandle>> {
    let dataset = unsafe { dataset_handle(dataset)? }.dataset.clone();
    let ingest_batch_budget = if ingest_batch_budget == 0 {
        super::blob::DEFAULT_INGEST_BATCH_BUDGET
    } else {
        usize::try_from(ingest_batch_budget).map_err(|err| {
            FfiError::new(
                ErrorCode::InvalidArgument,
                format!("invalid ingest memory budget: {err}"),
            )
        })?
    };

    let spill_root =
        unsafe { optional_cstr_to_str(spill_directory, "spill_directory")? }.map(PathBuf::from);

    let handle = Box::new(UpdateHandle {
        writer: ColumnUpdateWriter::new(
            dataset.clone(),
            ingest_batch_budget,
            spill_root,
            spill_limit,
        ),
        dataset,
    });
    Ok(handle)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_update_add_value_batch(
    update_handle: *mut c_void,
    schema: *mut c_void,
    array: *mut c_void,
    source_uris: *const *const c_char,
    source_uri_keys: *const *const *const c_char,
    source_uri_values: *const *const *const c_char,
    source_uri_counts: *const usize,
    source_uri_count: usize,
) -> i32 {
    match update_add_value_batch_inner(
        update_handle,
        schema,
        array,
        source_uris,
        source_uri_keys,
        source_uri_values,
        source_uri_counts,
        source_uri_count,
    ) {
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

#[allow(clippy::too_many_arguments)]
fn update_add_value_batch_inner(
    update_handle: *mut c_void,
    schema: *mut c_void,
    array: *mut c_void,
    source_uris: *const *const c_char,
    source_uri_keys: *const *const *const c_char,
    source_uri_values: *const *const *const c_char,
    source_uri_counts: *const usize,
    source_uri_count: usize,
) -> FfiResult<()> {
    if update_handle.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "update_handle is null",
        ));
    }
    let handle = unsafe { &mut *(update_handle as *mut UpdateHandle) };
    let batch = import_struct_batch(array, schema, None)?;
    let columns = take_update_batch_fields(&batch)?;
    let source_options = super::write::parse_batch_source_options(
        source_uris,
        source_uri_keys,
        source_uri_values,
        source_uri_counts,
        source_uri_count,
    )?;
    runtime::block_on(handle.writer.add(UpdateValueBatch {
        columns,
        batch,
        source_options,
    }))
    .map_err(|err| FfiError::new(ErrorCode::DatasetUpdateOverwrite, format!("runtime: {err}")))?
    .map_err(|message| FfiError::new(ErrorCode::DatasetUpdateOverwrite, message))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_update_abort(update_handle: *mut c_void) {
    if update_handle.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(update_handle as *mut UpdateHandle);
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_update_finish_uncommitted(
    update_handle: *mut c_void,
    out_transaction: *mut *mut c_void,
) -> i32 {
    // SAFETY: the caller transfers the matching begin handle.
    unsafe {
        super::write::finish_dml(
            update_handle.cast(),
            "update_handle is null",
            out_transaction,
            update_finish_uncommitted_inner,
        )
    }
}

fn update_finish_uncommitted_inner(
    handle: UpdateHandle,
) -> FfiResult<Option<UncommittedTransaction>> {
    let UpdateHandle { dataset, writer } = handle;
    let maybe_txn = match runtime::block_on(async move {
        let (updated_fragments, fields_modified, fragment_offsets) =
            writer.finish(&RoaringTreemap::new()).await?;
        if updated_fragments.is_empty() {
            return Ok::<_, String>(None);
        }

        let operation = Operation::Update {
            removed_fragment_ids: Vec::new(),
            updated_fragments,
            new_fragments: Vec::new(),
            fields_modified,
            compacted_sstables: Vec::new(),
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: Vec::new(),
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(fragment_offsets)),
        };
        let txn = Transaction::new(dataset.manifest.version, operation, None);
        Ok::<_, String>(Some(txn))
    }) {
        Ok(Ok(txn)) => txn,
        Ok(Err(message)) => return Err(FfiError::new(ErrorCode::DatasetUpdateOverwrite, message)),
        Err(err) => {
            return Err(FfiError::new(
                ErrorCode::DatasetUpdateOverwrite,
                format!("runtime: {err}"),
            ))
        }
    };

    // No affected rows: Lance would rebase them as deletions.
    Ok(maybe_txn.map(UncommittedTransaction::new))
}

/// Convert one DuckDB-exported write batch into the Lance logical value form
/// shared with INSERT: bytes stay bytes, references stay logical URIs, and
/// ingest values are materialized under the per-batch budget.
pub(super) fn convert_blob_batch(
    batch: &RecordBatch,
    existing_schema: &ArrowSchema,
    blob_context: &BlobWriteContext,
    source_options: &SourceOptionsMap,
) -> Result<RecordBatch, String> {
    // DML has no SQL type vector at this boundary. A column is a blob write
    // target exactly when its value uses LANCE_BLOB_INPUT or the destination
    // field is already Blob v2; ordinary Binary/LargeBinary targets such as
    // BIT remain untouched.
    let blob_flags = batch
        .schema()
        .fields()
        .iter()
        .map(|field| {
            let existing_field = existing_schema.field_with_name(field.name()).ok();
            u8::from(
                is_blob_input_type(field.data_type())
                    || existing_field.is_some_and(is_blob_v2_field),
            )
        })
        .collect::<Vec<_>>();
    let conversions = plan_blob_conversions(
        batch.schema().as_ref(),
        Some(existing_schema),
        false,
        &blob_flags,
    )?;
    if conversions.is_empty() {
        return Ok(batch.clone());
    }
    let output_schema = Arc::new(apply_blob_output_fields(
        batch.schema().as_ref(),
        &conversions,
    ));
    let mut columns = batch.columns().to_vec();
    let batch_schema = batch.schema();
    let mut remaining_budget = blob_context.ingest_batch_budget;
    for conversion in &conversions {
        let field = batch_schema.field(conversion.col_idx);
        columns[conversion.col_idx] = convert_blob_column(
            field.name(),
            columns[conversion.col_idx].as_ref(),
            conversion.target,
            field.is_nullable(),
            blob_context,
            source_options,
            &mut remaining_budget,
            conversion.output_field.as_ref(),
            None,
        )?;
    }
    RecordBatch::try_new(output_schema, columns).map_err(|err| err.to_string())
}

/// Convert every blob input column of one DuckDB batch to raw bytes.
///
/// This is the RETURNING representation: references and ingest values are
/// materialized here, before the transaction commits, so the emitted row image
/// never exposes `LANCE_BLOB_INPUT` descriptors.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_blob_inputs_to_binary(
    schema: *mut c_void,
    array: *mut c_void,
    source_uris: *const *const c_char,
    source_uri_keys: *const *const *const c_char,
    source_uri_values: *const *const *const c_char,
    source_uri_counts: *const usize,
    source_uri_count: usize,
    ingest_batch_budget: u64,
    session: *mut c_void,
    out_schema: *mut arrow::ffi::FFI_ArrowSchema,
    out_array: *mut arrow::ffi::FFI_ArrowArray,
) -> i32 {
    match blob_inputs_to_binary_inner(
        schema,
        array,
        source_uris,
        source_uri_keys,
        source_uri_values,
        source_uri_counts,
        source_uri_count,
        ingest_batch_budget,
        session,
        out_schema,
        out_array,
    ) {
        Ok((schema, array)) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            // SAFETY: both validated outputs are distinct and empty.
            unsafe {
                ptr::write_unaligned(out_array, array);
                ptr::write_unaligned(out_schema, schema);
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
fn blob_inputs_to_binary_inner(
    schema: *mut c_void,
    array: *mut c_void,
    source_uris: *const *const c_char,
    source_uri_keys: *const *const *const c_char,
    source_uri_values: *const *const *const c_char,
    source_uri_counts: *const usize,
    source_uri_count: usize,
    ingest_batch_budget: u64,
    session: *mut c_void,
    out_schema: *mut arrow::ffi::FFI_ArrowSchema,
    out_array: *mut arrow::ffi::FFI_ArrowArray,
) -> FfiResult<(arrow::ffi::FFI_ArrowSchema, arrow::ffi::FFI_ArrowArray)> {
    if out_schema.is_null() || out_array.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_schema/out_array is null",
        ));
    }
    let batch = import_struct_batch(array, schema, None)?;
    let source_options = super::write::parse_batch_source_options(
        source_uris,
        source_uri_keys,
        source_uri_values,
        source_uri_counts,
        source_uri_count,
    )?;
    let session = unsafe { optional_session_handle(session)? };
    let budget = if ingest_batch_budget == 0 {
        super::blob::DEFAULT_INGEST_BATCH_BUDGET
    } else {
        usize::try_from(ingest_batch_budget).map_err(|err| {
            FfiError::new(
                ErrorCode::InvalidArgument,
                format!("invalid ingest memory budget: {err}"),
            )
        })?
    };
    let context = BlobWriteContext {
        registry: session
            .as_ref()
            .map(|session| session.store_registry())
            .unwrap_or_default(),
        ingest_batch_budget: budget,
    };

    let mut columns = batch.columns().to_vec();
    let mut fields = batch.schema().fields().as_ref().to_vec();
    let mut remaining_budget = budget;
    for (idx, field) in batch.schema().fields().iter().enumerate() {
        if !is_blob_input_type(field.data_type()) {
            continue;
        }
        columns[idx] = blob_input_column_to_binary(
            field.name(),
            columns[idx].as_ref(),
            &context,
            &source_options,
            &mut remaining_budget,
        )
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, err))?;
        fields[idx] = Arc::new(ArrowField::new(
            field.name(),
            DataType::LargeBinary,
            field.is_nullable(),
        ));
    }
    let output = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns)
        .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, err.to_string()))?;
    let struct_array: Arc<dyn Array> = Arc::new(StructArray::from(output));
    let data = struct_array.to_data();
    let exported_array = arrow::ffi::FFI_ArrowArray::new(&data);
    let exported_schema = arrow_schema::ffi::FFI_ArrowSchema::try_from(data.data_type())
        .map_err(|err| FfiError::new(ErrorCode::BatchExport, format!("batch export: {err}")))?;
    Ok((exported_schema, exported_array))
}

/// Field describing one update value column as the fragment updater expects
/// it. Blob v2 targets use the complete logical shape, because the updater
/// materializes the left side that way regardless of the manifest's minimal
/// two-child form.
fn update_value_field(column_name: &str, target_field: &ArrowField) -> ArrowField {
    // A JSON column is assigned VARCHAR text. Hand the native column updater
    // the logical `arrow.json` shape, including JSON fields nested in structs
    // or lists; `update_join` adapts that reader to the JSONB representation
    // the fragment actually stores.
    if has_json_fields(target_field) {
        let logical = lance_json_to_arrow_json(target_field);
        return ArrowField::new(
            column_name,
            logical.data_type().clone(),
            target_field.is_nullable(),
        )
        .with_metadata(logical.metadata().clone());
    }
    if !is_blob_v2_field(target_field) {
        return target_field.clone();
    }
    let metadata = HashMap::from([(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string())]);
    ArrowField::new(
        column_name,
        BLOB_V2_LOGICAL_TYPE.clone(),
        target_field.is_nullable(),
    )
    .with_metadata(metadata)
}

fn read_row_ids(array: &ArrayRef) -> Result<Vec<u64>, String> {
    if let Some(values) = array.as_primitive_opt::<UInt64Type>() {
        return Ok(values.values().to_vec());
    }
    if let Some(values) = array.as_primitive_opt::<Int64Type>() {
        let mut out = Vec::with_capacity(values.len());
        for row in 0..values.len() {
            if values.is_null(row) {
                return Err("UPDATE _rowid is NULL".to_string());
            }
            let value = values.value(row);
            if value < 0 {
                return Err(format!("UPDATE _rowid must be non-negative, got {value}"));
            }
            out.push(value as u64);
        }
        return Ok(out);
    }
    Err(format!(
        "UPDATE _rowid must be UInt64 or Int64, got {}",
        array.data_type()
    ))
}

fn build_blob_bytes_array(column_name: &str, array: &ArrayRef) -> Result<ArrayRef, String> {
    // The fragment updater materializes the left side with the complete
    // logical shape, so the right stream must use the same four children even
    // when the manifest stores the minimal two-child logical field.
    let DataType::Struct(child_fields) = BLOB_V2_LOGICAL_TYPE.clone() else {
        return Err("canonical blob v2 logical type is not a struct".to_string());
    };

    let mut data = LargeBinaryBuilder::new();
    let mut uri = StringBuilder::new();
    let mut position = PrimitiveBuilder::<UInt64Type>::new();
    let mut size = PrimitiveBuilder::<UInt64Type>::new();
    let mut nulls = NullBufferBuilder::new(array.len());

    let read_bytes = |row: usize| -> Result<Option<Vec<u8>>, String> {
        if let Some(binary) = array.as_any().downcast_ref::<arrow_array::BinaryArray>() {
            return Ok((!binary.is_null(row)).then(|| binary.value(row).to_vec()));
        }
        if let Some(binary) = array
            .as_any()
            .downcast_ref::<arrow_array::LargeBinaryArray>()
        {
            return Ok((!binary.is_null(row)).then(|| binary.value(row).to_vec()));
        }
        Err(format!(
            "blob update column '{column_name}' is not a binary array, got {}",
            array.data_type()
        ))
    };

    for row in 0..array.len() {
        let bytes = read_bytes(row)?;
        match &bytes {
            Some(bytes) => data.append_value(bytes),
            None => data.append_null(),
        }
        uri.append_null();
        position.append_null();
        size.append_null();
        nulls.append(bytes.is_some());
    }

    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(child_fields.len());
    for child in child_fields.iter() {
        match child.name().as_str() {
            "data" => arrays.push(Arc::new(data.finish()) as ArrayRef),
            "uri" => arrays.push(Arc::new(uri.finish()) as ArrayRef),
            "position" => arrays.push(Arc::new(position.finish()) as ArrayRef),
            "size" => arrays.push(Arc::new(size.finish()) as ArrayRef),
            other => {
                return Err(format!(
                    "blob update column '{column_name}' target has unexpected child '{}'",
                    other
                ))
            }
        }
    }
    let struct_array =
        arrow_array::StructArray::try_new(child_fields.clone(), arrays, nulls.finish())
            .map_err(|err| format!("failed to build blob update column '{column_name}': {err}"))?;
    Ok(Arc::new(struct_array))
}

/// Normalize one update value column to the target field's logical Arrow form.
///
/// Blob v2 targets accept raw bytes (wrapped into the canonical logical
/// struct) or an already-logical blob array (e.g. produced by the writer's
/// input conversion for reference/ingest values). JSON targets keep their
/// text in the logical `arrow.json` shape, which `update_join` encodes as
/// JSONB. Other columns are cast to the stored field when the DuckDB-exported
/// type differs from it.
fn normalize_value_column(
    column_name: &str,
    array: &ArrayRef,
    target_field: &ArrowField,
) -> Result<ArrayRef, String> {
    if has_json_fields(target_field) {
        let logical = lance_json_to_arrow_json(target_field);
        return cast_to_stored(column_name, array, logical.data_type());
    }
    if is_blob_v2_field(target_field) {
        match array.data_type() {
            DataType::Struct(_) => Ok(array.clone()),
            DataType::Binary | DataType::LargeBinary => build_blob_bytes_array(column_name, array),
            other => Err(format!(
                "blob update column '{column_name}' has unsupported value type {other}"
            )),
        }
    } else {
        cast_to_stored(column_name, array, target_field.data_type())
    }
}

/// Fragment id -> (row ids, positions of their values in the batch).
type FragmentRows = BTreeMap<u32, (Vec<u64>, Vec<u32>)>;

/// Group one batch's rows per fragment, with duplicate row ids collapsed
/// (first occurrence wins).
fn group_rows_by_fragment(
    row_ids: &[u64],
    row_id_index: Option<&RowIdIndex>,
) -> Result<FragmentRows, String> {
    let mut groups = FragmentRows::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for (position, &row_id) in row_ids.iter().enumerate() {
        if !seen.insert(row_id) {
            continue;
        }
        let addr = match row_id_index {
            Some(index) => lookup_row_address(index, row_id)?,
            None => row_id,
        };
        let position =
            u32::try_from(position).map_err(|_| "update batch is too large".to_string())?;
        let entry = groups
            .entry(RowAddress::from(addr).fragment_id())
            .or_default();
        entry.0.push(row_id);
        entry.1.push(position);
    }
    Ok(groups)
}

/// The new values of one assigned column of one fragment as (`_rowid`, value)
/// batches, held in memory or spilled to Arrow IPC streams.
#[derive(Default)]
struct BufferedColumn {
    batches: Vec<RecordBatch>,
    bytes: usize,
    spills: Vec<PathBuf>,
}

impl BufferedColumn {
    /// The spilled batches in spill order, then the in-memory ones.
    fn into_rows(self) -> BufferedRows {
        BufferedRows {
            spills: self.spills.into_iter(),
            current: None,
            batches: self.batches.into_iter(),
        }
    }
}

struct BufferedRows {
    spills: std::vec::IntoIter<PathBuf>,
    current: Option<StreamReader<BufReader<File>>>,
    batches: std::vec::IntoIter<RecordBatch>,
}

impl Iterator for BufferedRows {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(batch) = self.current.as_mut().and_then(Iterator::next) {
                return Some(batch);
            }
            let Some(path) = self.spills.next() else {
                return self.batches.next().map(Ok);
            };
            match File::open(&path)
                .map_err(ArrowError::from)
                .and_then(|file| StreamReader::try_new(BufReader::new(file), None))
            {
                Ok(reader) => self.current = Some(reader),
                Err(err) => return Some(Err(err)),
            }
        }
    }
}

/// A private directory for one statement's spilled values under DuckDB's temp
/// directory, removed with its files when the statement ends. The temp
/// directory itself stays: DuckDB may have started using it meanwhile, and it
/// does not recreate a directory that disappears.
struct SpillDir {
    path: PathBuf,
}

impl SpillDir {
    fn create(root: &Path) -> Result<Self, String> {
        let path = root.join(format!(
            "lance_dml_{}_{:016x}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir_all(&path).map_err(|err| {
            format!(
                "failed to create spill directory '{}': {err}",
                path.display()
            )
        })?;
        Ok(Self { path })
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Collects the new values of an UPDATE or MERGE per (fragment, column) as
/// they arrive, then rewrites the assigned columns of each touched fragment
/// once with Lance's fragment updater.
///
/// Each imported batch is split per fragment on arrival and released. When the
/// buffered values exceed `budget`, the largest columns are spilled to
/// DuckDB's temp directory until half the budget is free, and are read back
/// when their fragment is rewritten. Memory stays near the budget plus the one
/// fragment column the updater joins at a time; without a temp directory
/// (DuckDB passes none when temp_file_encryption is on) the values stay in
/// memory.
///
/// The spill files are Arrow IPC streams written here rather than DuckDB
/// temporary buffers: the values are Arrow batches grouped by Lance fragment
/// on this side of the FFI boundary, and DuckDB's temporary file manager only
/// serves its own buffer pool. They count against `spill_limit`, the room
/// left under DuckDB's `max_temp_directory_size` when the statement starts.
pub(super) struct ColumnUpdateWriter {
    dataset: Arc<lance::Dataset>,
    existing_schema: ArrowSchema,
    blob_context: BlobWriteContext,
    row_id_index: Option<Arc<RowIdIndex>>,
    budget: usize,
    spill_root: Option<PathBuf>,
    spill_limit: u64,
    spill_dir: Option<SpillDir>,
    spill_count: usize,
    spilled: u64,
    columns: BTreeMap<u32, BTreeMap<String, BufferedColumn>>,
    buffered: usize,
}

impl ColumnUpdateWriter {
    /// `budget` bounds both the buffered values and the ingest values
    /// materialized per batch; `spill_limit` bounds the bytes spilled under
    /// `spill_root`.
    pub(super) fn new(
        dataset: Arc<lance::Dataset>,
        budget: usize,
        spill_root: Option<PathBuf>,
        spill_limit: u64,
    ) -> Self {
        let existing_schema = dataset.schema().into();
        let blob_context = BlobWriteContext {
            registry: dataset.session().store_registry(),
            ingest_batch_budget: budget,
        };
        Self {
            dataset,
            existing_schema,
            blob_context,
            row_id_index: None,
            budget,
            spill_root,
            spill_limit,
            spill_dir: None,
            spill_count: 0,
            spilled: 0,
            columns: BTreeMap::new(),
            buffered: 0,
        }
    }

    pub(super) async fn delete_row_addresses(
        &self,
        row_ids: RoaringTreemap,
    ) -> Result<RoaringTreemap, String> {
        delete_row_addresses(&self.dataset, row_ids, self.row_id_index.as_deref()).await
    }

    /// Buffers one batch of assigned values followed by `_rowid`.
    pub(super) async fn add(&mut self, item: UpdateValueBatch) -> Result<(), String> {
        let batch = convert_blob_batch(
            &item.batch,
            &self.existing_schema,
            &self.blob_context,
            &item.source_options,
        )?;
        if self.row_id_index.is_none() && self.dataset.manifest.uses_stable_row_ids() {
            self.row_id_index = Some(load_row_id_index(&self.dataset).await?);
        }
        let row_ids = read_row_ids(batch.column(batch.num_columns() - 1))?;
        for (fragment_id, (ids, positions)) in
            group_rows_by_fragment(&row_ids, self.row_id_index.as_deref())?
        {
            let ids: ArrayRef = Arc::new(arrow_array::UInt64Array::from(ids));
            let positions = arrow_array::UInt32Array::from(positions);
            for (column_idx, column_name) in item.columns.iter().enumerate() {
                let values = arrow::compute::take(batch.column(column_idx), &positions, None)
                    .map_err(|err| {
                        format!("failed to slice update column '{column_name}': {err}")
                    })?;
                // Typed by the DuckDB-exported value array; normalized to the
                // target field when the fragment is rewritten.
                let schema = ArrowSchema::new(vec![
                    ArrowField::new("_rowid", DataType::UInt64, false),
                    ArrowField::new(column_name.as_str(), values.data_type().clone(), true),
                ]);
                let rows = RecordBatch::try_new(Arc::new(schema), vec![ids.clone(), values])
                    .map_err(|err| {
                        format!("failed to build update batch for column '{column_name}': {err}")
                    })?;
                let bytes = rows.get_array_memory_size();
                let column = self
                    .columns
                    .entry(fragment_id)
                    .or_default()
                    .entry(column_name.clone())
                    .or_default();
                column.batches.push(rows);
                column.bytes += bytes;
                self.buffered += bytes;
            }
        }
        self.spill_over_budget()
    }

    fn spill_over_budget(&mut self) -> Result<(), String> {
        if self.buffered <= self.budget {
            return Ok(());
        }
        let Some(root) = self.spill_root.as_deref() else {
            return Ok(());
        };
        if self.spill_dir.is_none() {
            self.spill_dir = Some(SpillDir::create(root)?);
        }
        let mut sizes: Vec<(usize, u32, String)> = self
            .columns
            .iter()
            .flat_map(|(fragment_id, columns)| {
                columns
                    .iter()
                    .filter(|(_, column)| column.bytes > 0)
                    .map(move |(name, column)| (column.bytes, *fragment_id, name.clone()))
            })
            .collect();
        sizes.sort_unstable_by_key(|(bytes, _, _)| std::cmp::Reverse(*bytes));
        for (_, fragment_id, column_name) in sizes {
            if self.buffered <= self.budget / 2 {
                break;
            }
            self.spill(fragment_id, &column_name)?;
        }
        Ok(())
    }

    fn spill(&mut self, fragment_id: u32, column_name: &str) -> Result<(), String> {
        let Some(dir) = self.spill_dir.as_ref() else {
            return Err("spill directory is not open".to_string());
        };
        let path = dir.path.join(format!("{}.arrow", self.spill_count));
        self.spill_count += 1;
        let Some(column) = self
            .columns
            .get_mut(&fragment_id)
            .and_then(|columns| columns.get_mut(column_name))
        else {
            return Ok(());
        };
        let Some(first) = column.batches.first() else {
            return Ok(());
        };
        if self.spilled.saturating_add(column.bytes as u64) > self.spill_limit {
            return Err(format!(
                "update values need more temporary space than the {} bytes left under max_temp_directory_size; increase max_temp_directory_size or memory_limit",
                self.spill_limit.saturating_sub(self.spilled)
            ));
        }
        let spill_err = |err: &dyn std::fmt::Display| {
            format!(
                "failed to spill update values to '{}': {err}",
                path.display()
            )
        };
        let file = File::create(&path).map_err(|err| spill_err(&err))?;
        let mut writer = StreamWriter::try_new(BufWriter::new(file), first.schema().as_ref())
            .map_err(|err| spill_err(&err))?;
        for batch in &column.batches {
            writer.write(batch).map_err(|err| spill_err(&err))?;
        }
        let file = writer
            .into_inner()
            .map_err(|err| spill_err(&err))?
            .into_inner()
            .map_err(|err| spill_err(err.error()))?;
        self.spilled += file.metadata().map_err(|err| spill_err(&err))?.len();
        column.batches.clear();
        column.spills.push(path);
        self.buffered -= column.bytes;
        column.bytes = 0;
        Ok(())
    }

    /// Rewrites the assigned columns of the touched fragments using Lance's
    /// native fragment updater and returns the composed update metadata.
    /// `deleted_addrs` are the rows the same statement deletes; MERGE never
    /// assigns values to a row it deletes.
    #[allow(clippy::type_complexity)]
    pub(super) async fn finish(
        self,
        deleted_addrs: &RoaringTreemap,
    ) -> Result<(Vec<Fragment>, Vec<u32>, HashMap<u64, RoaringBitmap>), String> {
        let ColumnUpdateWriter {
            dataset,
            existing_schema: arrow_schema,
            row_id_index,
            budget: ingest_batch_budget,
            spill_dir,
            columns,
            ..
        } = self;
        // Spilled values are read back while their fragment is rewritten.
        let _spill_dir = spill_dir;
        if columns.is_empty() {
            return Ok((Vec::new(), Vec::new(), HashMap::new()));
        }
        let fragments = dataset.get_fragments();
        let mut fragment_map: HashMap<u32, lance::dataset::fragment::FileFragment> = fragments
            .into_iter()
            .map(|fragment| (fragment.id() as u32, fragment))
            .collect();
        let mut updated_fragments = Vec::new();
        let mut fields_modified = BTreeSet::<u32>::new();
        let mut fragment_offsets = HashMap::<u64, RoaringBitmap>::new();
        for (fragment_id, fragment_columns) in columns {
            let mut fragment = fragment_map.remove(&fragment_id).ok_or_else(|| {
                format!("fragment {fragment_id} disappeared while preparing update")
            })?;
            let base_metadata = fragment.metadata().clone();
            let mut changed_fields: BTreeSet<i32> = BTreeSet::new();
            let mut matched = RoaringBitmap::new();
            let mut new_files = Vec::new();
            for (column_name, column) in fragment_columns {
                let target_field = arrow_schema
                    .field_with_name(&column_name)
                    .map_err(|err| {
                        format!("column '{column_name}' missing from dataset schema: {err}")
                    })?
                    .clone();
                let original_paths: HashSet<&str> = base_metadata
                    .files
                    .iter()
                    .map(|file| file.path.as_str())
                    .collect();
                let value_schema = Arc::new(ArrowSchema::new(vec![
                    ArrowField::new("_rowid", DataType::UInt64, false),
                    update_value_field(&column_name, &target_field),
                ]));
                let result = if is_blob_v2_field(&target_field) {
                    // Blob v2 values are joined as one batch: an external
                    // reference among them takes the full-column path.
                    let batches =
                        column
                            .into_rows()
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|err| {
                                format!("failed to read update values for '{column_name}': {err}")
                            })?;
                    let Some(first) = batches.first() else {
                        continue;
                    };
                    let concat = arrow::compute::concat_batches(&first.schema(), &batches)
                        .map_err(|err| format!("failed to concat update batches: {err}"))?;
                    drop(batches);
                    let value_array =
                        normalize_value_column(&column_name, concat.column(1), &target_field)?;
                    let blob_rows = blob_struct_rows(&value_array)?;
                    if contains_blob_reference(&blob_rows) {
                        // Brand-new absolute external URIs cannot pass the native column
                        // updater's registered-base check. Rewrite the complete column
                        // through Lance's update writer instead, deriving the fallback
                        // rows from stored descriptors.
                        let rowids = read_row_ids(concat.column(0))?;
                        if rowids.len() != blob_rows.len() {
                            return Err(format!(
                                "UPDATE value/row-id length mismatch for column '{column_name}'"
                            ));
                        }
                        let mut assigned_rows = HashMap::with_capacity(rowids.len());
                        for (row, row_id) in rowids.iter().enumerate() {
                            let address = match row_id_index.as_deref() {
                                Some(index) => lookup_row_address(index, *row_id)?,
                                None => *row_id,
                            };
                            assigned_rows.insert(address, blob_rows[row].clone());
                        }
                        let field =
                            dataset
                                .schema()
                                .field(column_name.as_str())
                                .ok_or_else(|| {
                                    format!("column '{column_name}' missing from dataset schema")
                                })?;
                        let (combined, field_id, offsets) = write_full_blob_column(
                            &dataset,
                            &fragment,
                            &column_name,
                            field.id,
                            &assigned_rows,
                            deleted_addrs,
                            ingest_batch_budget,
                        )
                        .await?;
                        changed_fields.insert(field_id as i32);
                        matched |= offsets;
                        for file in combined.files.iter() {
                            if !original_paths.contains(file.path.as_str())
                                && !new_files.iter().any(
                                    |existing: &lance_table::format::DataFile| {
                                        existing.path == file.path
                                    },
                                )
                            {
                                new_files.push(file.clone());
                            }
                        }
                        continue;
                    }
                    let update_batch = RecordBatch::try_new(
                        value_schema.clone(),
                        vec![concat.column(0).clone(), value_array],
                    )
                    .map_err(|err| {
                        format!("failed to build update batch for column '{column_name}': {err}")
                    })?;
                    let reader = arrow_array::RecordBatchIterator::new(
                        vec![Ok(update_batch)].into_iter(),
                        value_schema.clone(),
                    );
                    fragment
                        .update_columns_with_offsets(reader, "_rowid", "_rowid")
                        .await
                } else {
                    let name = column_name.clone();
                    let schema = value_schema.clone();
                    let rows = column.into_rows().map(move |batch| {
                        let batch = batch?;
                        let values = normalize_value_column(&name, batch.column(1), &target_field)
                            .map_err(ArrowError::InvalidArgumentError)?;
                        RecordBatch::try_new(schema.clone(), vec![batch.column(0).clone(), values])
                    });
                    let reader = arrow_array::RecordBatchIterator::new(rows, value_schema.clone());
                    fragment
                        .update_columns_with_offsets(reader, "_rowid", "_rowid")
                        .await
                }
                .map_err(|err| format!("fragment {fragment_id} update '{column_name}': {err}"))?;
                changed_fields.extend(
                    result
                        .fields_modified
                        .iter()
                        .map(|field_id| *field_id as i32),
                );
                matched |= result.matched_offsets.clone();
                for file in result.fragment.files.iter() {
                    if !original_paths.contains(file.path.as_str())
                        && !new_files
                            .iter()
                            .any(|existing: &lance_table::format::DataFile| {
                                existing.path == file.path
                            })
                    {
                        new_files.push(file.clone());
                    }
                }
            }
            let mut combined = base_metadata.clone();
            for file in combined.files.iter_mut() {
                let new_fields: Vec<i32> = file
                    .fields
                    .iter()
                    .map(|field_id| {
                        if changed_fields.contains(field_id) {
                            -2 // Tombstone: superseded by the rewrite below
                        } else {
                            *field_id
                        }
                    })
                    .collect();
                file.fields = Arc::from(new_fields);
            }
            combined
                .files
                .retain(|file| file.fields.iter().any(|field_id| *field_id != -2));
            combined.files.extend(new_files);
            let mut active: Vec<i32> = combined
                .files
                .iter()
                .flat_map(|file| file.fields.iter().copied())
                .filter(|field_id| *field_id >= 0)
                .collect();
            let unique_active: std::collections::HashSet<i32> = active.iter().copied().collect();
            if active.len() != unique_active.len() {
                return Err(format!(
                    "internal error: conflicting column update files for fragment {fragment_id}"
                ));
            }
            active.sort_unstable();
            fields_modified.extend(
                changed_fields
                    .into_iter()
                    .filter_map(|field_id| u32::try_from(field_id).ok()),
            );
            fragment_offsets.insert(fragment_id as u64, matched);
            updated_fragments.push(combined);
        }
        Ok((
            updated_fragments,
            fields_modified.into_iter().collect(),
            fragment_offsets,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::types::DatasetHandle;
    use arrow_array::builder::LargeBinaryBuilder;
    use arrow_array::{Int64Array, RecordBatchIterator, UInt64Array};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use futures::StreamExt;
    use lance::blob::BlobArrayBuilder;
    use lance::dataset::{CommitBuilder, ExternalBlobMode, WriteMode, WriteParams};
    use lance_core::{ROW_ID, ROW_LAST_UPDATED_AT_VERSION};

    fn temp_uri(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lance-dml-{tag}-{}", rand::random::<u64>()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn value_batch(values: Vec<i64>, row_ids: Vec<u64>) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("v", DataType::Int64, true),
                ArrowField::new("_rowid", DataType::UInt64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(values)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .unwrap()
    }

    fn managed_descriptor(size: u64, kind: u8) -> Option<FragmentDescriptor> {
        Some(FragmentDescriptor {
            kind,
            base_id: 0,
            uri: String::new(),
            position: 0,
            size,
        })
    }

    #[test]
    fn plan_full_blob_windows_bounds_managed_bytes_per_window() {
        let order: Vec<u64> = (0..6).collect();
        let descriptors: HashMap<u64, Option<FragmentDescriptor>> = order
            .iter()
            .map(|address| (*address, managed_descriptor(40, 1)))
            .collect();
        let windows = plan_full_blob_windows(
            &order,
            &descriptors,
            &HashMap::new(),
            &RoaringTreemap::new(),
            "payload",
            100,
        )
        .unwrap();
        assert!(windows.len() >= 3, "{windows:?}");
        assert_eq!(windows.first().unwrap().start, 0);
        assert_eq!(windows.last().unwrap().end, order.len());
        for (index, window) in windows.iter().enumerate() {
            if index > 0 {
                assert_eq!(windows[index - 1].end, window.start);
            }
            let bytes: u64 = order[window.clone()]
                .iter()
                .map(|address| {
                    descriptors
                        .get(address)
                        .and_then(|descriptor| descriptor.as_ref())
                        .map_or(0, |descriptor| descriptor.size)
                })
                .sum();
            assert!(
                bytes as usize <= 100,
                "window {window:?} holds {bytes} bytes"
            );
        }
    }

    #[test]
    fn plan_full_blob_windows_rejects_a_single_oversized_managed_value() {
        let order = vec![0, 1];
        let descriptors = HashMap::from([
            (0, managed_descriptor(101, 1)),
            (1, managed_descriptor(40, 1)),
        ]);
        let err = plan_full_blob_windows(
            &order,
            &descriptors,
            &HashMap::new(),
            &RoaringTreemap::new(),
            "payload",
            100,
        )
        .unwrap_err();
        assert!(
            err.contains("exceeding the remaining materialization budget"),
            "{err}"
        );
    }

    #[test]
    fn plan_full_blob_windows_does_not_budget_external_assigned_or_deleted_rows() {
        let order: Vec<u64> = (0..4).collect();
        let descriptors = HashMap::from([
            (0, managed_descriptor(40, 3)),
            (1, managed_descriptor(40, 1)),
            (2, managed_descriptor(40, 1)),
            (3, managed_descriptor(40, 1)),
        ]);
        let assigned_rows = HashMap::from([(
            2,
            Some(LogicalBlobValue {
                data: Some(vec![0; 40]),
                ..Default::default()
            }),
        )]);
        let mut deleted_addrs = RoaringTreemap::new();
        deleted_addrs.insert(3);
        let windows = plan_full_blob_windows(
            &order,
            &descriptors,
            &assigned_rows,
            &deleted_addrs,
            "payload",
            100,
        )
        .unwrap();
        assert_eq!(windows, vec![0..4]);
    }

    #[test]
    fn group_rows_by_fragment_keeps_each_rows_position() {
        let addr =
            |fragment: u32, offset: u32| u64::from(RowAddress::new_from_parts(fragment, offset));
        // One batch interleaves two fragments and repeats a row (the first
        // value wins), so positions must follow their rows.
        let row_ids = vec![
            addr(0, 0),
            addr(1, 0),
            addr(0, 1),
            addr(0, 2),
            addr(1, 0),
            addr(1, 1),
        ];

        let groups = group_rows_by_fragment(&row_ids, None).unwrap();

        assert_eq!(groups.len(), 2);
        assert_eq!(
            groups[&0],
            (vec![addr(0, 0), addr(0, 1), addr(0, 2)], vec![0, 2, 3])
        );
        assert_eq!(groups[&1], (vec![addr(1, 0), addr(1, 1)], vec![1, 5]));
    }

    #[test]
    fn group_rows_by_fragment_keeps_each_rows_position_with_stable_row_ids() {
        let dir = temp_uri("group-stable");
        let uri = dir.to_string_lossy().to_string();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int64,
            false,
        )]));
        for (mode, ids) in [
            (WriteMode::Create, vec![1, 2, 3]),
            (WriteMode::Append, vec![4]),
        ] {
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ids))])
                .unwrap();
            let params = WriteParams {
                mode,
                enable_stable_row_ids: true,
                ..Default::default()
            };
            runtime::block_on(lance::Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone()),
                &uri,
                Some(params),
            ))
            .unwrap()
            .unwrap();
        }
        let dataset = runtime::block_on(lance::Dataset::open(&uri))
            .unwrap()
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let mut scanner = dataset.scan();
        scanner.with_row_id();
        let mut stream = runtime::block_on(scanner.try_into_stream())
            .unwrap()
            .unwrap();
        let mut row_id_of = HashMap::new();
        while let Some(batch) = runtime::block_on(stream.next()).unwrap() {
            let batch = batch.unwrap();
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int64Type>();
            let row_ids = batch
                .column_by_name(ROW_ID)
                .unwrap()
                .as_primitive::<UInt64Type>();
            for i in 0..batch.num_rows() {
                row_id_of.insert(ids.value(i), row_ids.value(i));
            }
        }
        assert_eq!(row_id_of.len(), 4);

        let index = runtime::block_on(load_row_id_index(&dataset))
            .unwrap()
            .unwrap();
        // Ids 1 and 3 live in the first fragment, id 4 in the second.
        let row_ids = vec![row_id_of[&1], row_id_of[&3], row_id_of[&4]];
        let groups = group_rows_by_fragment(&row_ids, Some(&index)).unwrap();

        let first = dataset.get_fragments()[0].id() as u32;
        let second = dataset.get_fragments()[1].id() as u32;
        assert_eq!(
            groups[&first],
            (vec![row_id_of[&1], row_id_of[&3]], vec![0, 1])
        );
        assert_eq!(groups[&second], (vec![row_id_of[&4]], vec![2]));
    }

    /// Runs `batches` through a `ColumnUpdateWriter` that spills every value
    /// it buffers, so the rewrite reads all of them back from Arrow IPC.
    #[allow(clippy::type_complexity)]
    fn write_column_updates(
        dataset: &Arc<lance::Dataset>,
        batches: Vec<UpdateValueBatch>,
        deleted_addrs: &RoaringTreemap,
    ) -> Result<(Vec<Fragment>, Vec<u32>, HashMap<u64, RoaringBitmap>), String> {
        let spill_root = temp_uri("column-update-spill");
        let mut writer = ColumnUpdateWriter::new(
            dataset.clone(),
            crate::ffi::blob::DEFAULT_INGEST_BATCH_BUDGET,
            Some(spill_root.clone()),
            u64::MAX,
        );
        let root = spill_root.clone();
        let result = runtime::block_on(async move {
            for batch in batches {
                writer.add(batch).await?;
                if writer.spill_dir.is_none() {
                    writer.spill_dir = Some(SpillDir::create(&root)?);
                }
                let buffered: Vec<(u32, String)> = writer
                    .columns
                    .iter()
                    .flat_map(|(fragment_id, columns)| {
                        columns.keys().map(move |name| (*fragment_id, name.clone()))
                    })
                    .collect();
                for (fragment_id, column_name) in buffered {
                    writer.spill(fragment_id, &column_name)?;
                }
                assert_eq!(writer.buffered, 0);
            }
            writer.finish(deleted_addrs).await
        })
        .unwrap();
        assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 0);
        result
    }

    #[test]
    fn column_update_writer_rewrites_blob_v2_payload() {
        let dir = temp_uri("blobv2");
        let uri = dir.to_string_lossy().to_string();
        let external = dir.join("external.bin");
        std::fs::write(&external, b"external-payload").unwrap();
        let other_external = dir.join("other-external.bin");
        std::fs::write(&other_external, b"other-external-payload").unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            lance::blob::blob_field("payload", true),
            lance::blob::blob_field("other", true),
        ]));

        let mut payload = BlobArrayBuilder::new(4);
        payload.push_bytes(b"one").unwrap();
        payload.push_bytes(vec![b'p'; 100_000]).unwrap();
        payload.push_null().unwrap();
        payload
            .push_uri(format!("file://{}", external.display()))
            .unwrap();
        let mut other = BlobArrayBuilder::new(4);
        other
            .push_uri(format!("file://{}", other_external.display()))
            .unwrap();
        other.push_bytes(b"keep-2").unwrap();
        other.push_bytes(b"keep-3").unwrap();
        other.push_bytes(b"keep-4").unwrap();

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                payload.finish().unwrap(),
                other.finish().unwrap(),
            ],
        )
        .unwrap();
        let params = WriteParams {
            mode: WriteMode::Create,
            enable_stable_row_ids: true,
            external_blob_mode: ExternalBlobMode::Reference,
            allow_external_blob_outside_bases: true,
            ..Default::default()
        };
        let dataset = Arc::new(
            runtime::block_on(lance::Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone()),
                &uri,
                Some(params),
            ))
            .unwrap()
            .unwrap(),
        );
        let version = dataset.version().version;

        // Make the unassigned column's external source unavailable before the
        // update: it must not be read, and the update must still commit.
        std::fs::remove_file(&other_external).unwrap();

        // Read stable row ids for rows 0 and 2.
        let mut scanner = dataset.scan();
        scanner.with_row_id();
        let mut stream = runtime::block_on(scanner.try_into_stream())
            .unwrap()
            .unwrap();
        let first = runtime::block_on(stream.next()).unwrap().unwrap().unwrap();
        let row_ids = first
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        assert_eq!(row_ids.len(), 4);

        let mut values = LargeBinaryBuilder::new();
        values.append_value(b"ONE");
        values.append_null();
        let update_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("payload", DataType::LargeBinary, true),
                ArrowField::new("_rowid", DataType::UInt64, false),
            ])),
            vec![
                Arc::new(values.finish()),
                Arc::new(UInt64Array::from(vec![row_ids[0], row_ids[2]])),
            ],
        )
        .unwrap();
        let batches = vec![UpdateValueBatch {
            columns: vec!["payload".to_string()],
            batch: update_batch,
            source_options: HashMap::new(),
        }];

        let (fragments, fields_modified, fragment_offsets) =
            write_column_updates(&dataset, batches, &RoaringTreemap::new()).unwrap();
        assert_eq!(fragments.len(), 1);
        // Lance reports the logical field tree for index invalidation.
        let mut payload_fields: Vec<u32> = dataset
            .schema()
            .project(&["payload"])
            .unwrap()
            .field_ids()
            .into_iter()
            .map(|id| u32::try_from(id).unwrap())
            .collect();
        payload_fields.sort_unstable();
        assert_eq!(fields_modified, payload_fields);
        assert_eq!(fragment_offsets.len(), 1);
        let offsets = fragment_offsets.values().next().unwrap();
        assert_eq!(offsets.len(), 2);

        let operation = Operation::Update {
            removed_fragment_ids: Vec::new(),
            updated_fragments: fragments,
            new_fragments: Vec::new(),
            fields_modified,
            compacted_sstables: Vec::new(),
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: Vec::new(),
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(fragment_offsets)),
        };
        let txn = Transaction::new(version, operation, None);
        runtime::block_on(CommitBuilder::new(&uri).execute(txn))
            .unwrap()
            .unwrap();

        let after = Arc::new(
            runtime::block_on(lance::Dataset::open(&uri))
                .unwrap()
                .unwrap(),
        );
        assert_eq!(after.version().version, version + 1);

        // The unassigned column's external reference is preserved as a
        // reference; materializing it while its source is missing fails instead
        // of exposing silently re-ingested bytes.
        let mut missing_scan = after.scan();
        missing_scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
        let _ = missing_scan.project(&["other"]);
        let missing_scan_failed = match runtime::block_on(missing_scan.try_into_stream()).unwrap() {
            Ok(mut stream) => matches!(runtime::block_on(stream.next()).unwrap(), Some(Err(_))),
            Err(_) => true,
        };
        assert!(missing_scan_failed);

        let mut scanner = after.scan();
        scanner.blob_handling(lance_core::datatypes::BlobHandling::BlobsDescriptions);
        let mut stream = runtime::block_on(scanner.try_into_stream())
            .unwrap()
            .unwrap();
        let batch = runtime::block_on(stream.next()).unwrap().unwrap().unwrap();
        let other = batch
            .column_by_name("other")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .unwrap();
        let other_uri = other
            .column_by_name("blob_uri")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .unwrap();
        let other_kind = other
            .column_by_name("kind")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::UInt8Array>()
            .unwrap();
        assert_eq!(other_kind.value(0), 3, "external kind");
        assert_eq!(
            other_uri.value(0),
            format!("file://{}", other_external.display())
        );

        // Restore the source, then the preserved reference and the rewritten
        // payload are both readable with real bytes.
        std::fs::write(&other_external, b"other-external-payload").unwrap();
        let after = Arc::new(
            runtime::block_on(lance::Dataset::open(&uri))
                .unwrap()
                .unwrap(),
        );
        runtime::block_on(after.validate()).unwrap().unwrap();

        let mut scanner = after.scan();
        scanner.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
        let mut stream = runtime::block_on(scanner.try_into_stream())
            .unwrap()
            .unwrap();
        let batch = runtime::block_on(stream.next()).unwrap().unwrap().unwrap();
        let read_payload = batch
            .column_by_name("payload")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::LargeBinaryArray>()
            .unwrap();
        assert_eq!(read_payload.value(0), b"ONE");
        assert_eq!(read_payload.value(1), vec![b'p'; 100_000].as_slice());
        assert!(read_payload.is_null(2));
        assert_eq!(read_payload.value(3), b"external-payload");
        let read_other = batch
            .column_by_name("other")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::LargeBinaryArray>()
            .unwrap();
        assert_eq!(read_other.value(0), b"other-external-payload");
    }

    #[test]
    fn blob_reference_update_versions_only_assigned_rows() {
        let dir = temp_uri("blobrefmeta");
        let uri = dir.to_string_lossy().to_string();
        let replacement = dir.join("replacement.bin");
        std::fs::write(&replacement, b"replacement-payload").unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            lance::blob::blob_field("payload", true),
        ]));
        let mut payload = BlobArrayBuilder::new(4);
        for value in [b"zero".as_slice(), b"one", b"two", b"three"] {
            payload.push_bytes(value).unwrap();
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                payload.finish().unwrap(),
            ],
        )
        .unwrap();
        let params = WriteParams {
            mode: WriteMode::Create,
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let dataset = Arc::new(
            runtime::block_on(lance::Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
                &uri,
                Some(params),
            ))
            .unwrap()
            .unwrap(),
        );
        let version = dataset.version().version;
        assert!(dataset.get_fragments()[0]
            .metadata()
            .last_updated_at_version_meta
            .is_some());

        let mut scanner = dataset.scan();
        scanner.with_row_id();
        let mut stream = runtime::block_on(scanner.try_into_stream())
            .unwrap()
            .unwrap();
        let rows = runtime::block_on(stream.next()).unwrap().unwrap().unwrap();
        let row_ids = rows
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();

        let replacement_uri = format!("file://{}", replacement.display());
        let mut payload = BlobArrayBuilder::new(2);
        payload.push_uri(replacement_uri.as_str()).unwrap();
        payload.push_uri(replacement_uri.as_str()).unwrap();
        let update_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                lance::blob::blob_field("payload", true),
                ArrowField::new("_rowid", DataType::UInt64, false),
            ])),
            vec![
                payload.finish().unwrap(),
                Arc::new(UInt64Array::from(vec![row_ids[0], row_ids[2]])),
            ],
        )
        .unwrap();
        let batches = vec![UpdateValueBatch {
            columns: vec!["payload".to_string()],
            batch: update_batch,
            source_options: HashMap::new(),
        }];

        let (fragments, fields_modified, fragment_offsets) =
            write_column_updates(&dataset, batches, &RoaringTreemap::new()).unwrap();
        let offsets = fragment_offsets.values().next().unwrap();
        assert_eq!(
            offsets.iter().collect::<Vec<_>>(),
            vec![0, 2],
            "only assigned physical offsets may advance row version metadata"
        );

        let operation = Operation::Update {
            removed_fragment_ids: Vec::new(),
            updated_fragments: fragments,
            new_fragments: Vec::new(),
            fields_modified,
            compacted_sstables: Vec::new(),
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: Vec::new(),
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(fragment_offsets)),
        };
        runtime::block_on(
            CommitBuilder::new(&uri).execute(Transaction::new(version, operation, None)),
        )
        .unwrap()
        .unwrap();

        let after = Arc::new(
            runtime::block_on(lance::Dataset::open(&uri))
                .unwrap()
                .unwrap(),
        );
        let mut meta_scan = after.scan();
        meta_scan
            .project(&["id", ROW_LAST_UPDATED_AT_VERSION])
            .unwrap();
        let mut stream = runtime::block_on(meta_scan.try_into_stream())
            .unwrap()
            .unwrap();
        let rows = runtime::block_on(stream.next()).unwrap().unwrap().unwrap();
        let versions = rows
            .column_by_name(ROW_LAST_UPDATED_AT_VERSION)
            .unwrap()
            .as_primitive::<UInt64Type>();
        assert_eq!(versions.value(0), version + 1);
        assert_eq!(versions.value(1), version);
        assert_eq!(versions.value(2), version + 1);
        assert_eq!(versions.value(3), version);
    }

    #[test]
    fn blob_reference_rewrite_skips_deleted_payloads() {
        let dir = temp_uri("blobrefdelete");
        let uri = dir.to_string_lossy().to_string();
        let replacement = dir.join("replacement.bin");
        std::fs::write(&replacement, b"replacement-payload").unwrap();
        let missing = dir.join("missing.bin");

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            lance::blob::blob_field("payload", true),
        ]));
        let mut payload = BlobArrayBuilder::new(2);
        payload.push_bytes(b"managed").unwrap();
        payload
            .push_uri(format!("file://{}", missing.display()))
            .unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                payload.finish().unwrap(),
            ],
        )
        .unwrap();
        let dataset = Arc::new(
            runtime::block_on(lance::Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
                &uri,
                Some(WriteParams {
                    mode: WriteMode::Create,
                    external_blob_mode: ExternalBlobMode::Reference,
                    allow_external_blob_outside_bases: true,
                    ..Default::default()
                }),
            ))
            .unwrap()
            .unwrap(),
        );

        let mut replacement_payload = BlobArrayBuilder::new(1);
        replacement_payload
            .push_uri(format!("file://{}", replacement.display()))
            .unwrap();
        let update_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                lance::blob::blob_field("payload", true),
                ArrowField::new("_rowid", DataType::UInt64, false),
            ])),
            vec![
                replacement_payload.finish().unwrap(),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();
        let batches = vec![UpdateValueBatch {
            columns: vec!["payload".to_string()],
            batch: update_batch,
            source_options: HashMap::new(),
        }];

        let mut deleted_addrs = RoaringTreemap::new();
        deleted_addrs.insert(1);
        let (fragments, _, fragment_offsets) =
            write_column_updates(&dataset, batches, &deleted_addrs).unwrap();
        assert_eq!(fragments.len(), 1);
        assert_eq!(
            fragment_offsets
                .values()
                .next()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0]
        );
    }

    /// Two fragments of four rows: `id` 0..8 and `v` equal to `id`. With
    /// stable row ids, `_rowid` equals `id`; without, it is the row address.
    fn write_two_fragments(tag: &str, stable_row_ids: bool) -> (String, Arc<lance::Dataset>) {
        let uri = temp_uri(tag).to_string_lossy().to_string();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..8)),
                Arc::new(Int64Array::from_iter_values(0..8)),
            ],
        )
        .unwrap();
        let params = WriteParams {
            mode: WriteMode::Create,
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        };
        let dataset = runtime::block_on(lance::Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
            &uri,
            Some(params),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        (uri, Arc::new(dataset))
    }

    fn open_handle(uri: &str) -> DatasetHandle {
        let dataset = runtime::block_on(lance::Dataset::open(uri))
            .unwrap()
            .unwrap();
        DatasetHandle::new(Arc::new(dataset))
    }

    fn handle_ptr(dataset: &DatasetHandle) -> *mut c_void {
        dataset as *const DatasetHandle as *mut c_void
    }

    /// `v` of every row, ordered by `id`.
    fn values_by_id(uri: &str) -> Vec<i64> {
        let dataset = runtime::block_on(lance::Dataset::open(uri))
            .unwrap()
            .unwrap();
        let batches: Vec<RecordBatch> = runtime::block_on(async move {
            futures::TryStreamExt::try_collect(dataset.scan().try_into_stream().await?).await
        })
        .unwrap()
        .unwrap();
        let mut rows: Vec<(i64, i64)> = batches
            .iter()
            .flat_map(|batch| {
                let ids = batch.column(0).as_primitive::<Int64Type>().values();
                let values = batch.column(1).as_primitive::<Int64Type>().values();
                ids.iter()
                    .copied()
                    .zip(values.iter().copied())
                    .collect::<Vec<_>>()
            })
            .collect();
        rows.sort_unstable();
        rows.into_iter().map(|(_, v)| v).collect()
    }

    /// Stages an UPDATE of `v` for the row at `address` on `dataset` through
    /// the FFI.
    fn stage_update(dataset: &DatasetHandle, value: i64, address: u64) -> *mut c_void {
        let mut update = std::ptr::null_mut();
        let mut txn = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                lance_update_begin(
                    handle_ptr(dataset),
                    0,
                    std::ptr::null(),
                    u64::MAX,
                    &mut update
                ),
                0
            );
            runtime::block_on(
                (*(update as *mut UpdateHandle))
                    .writer
                    .add(UpdateValueBatch {
                        columns: vec!["v".to_string()],
                        batch: value_batch(vec![value], vec![address]),
                        source_options: HashMap::new(),
                    }),
            )
            .unwrap()
            .unwrap();
            assert_eq!(lance_update_finish_uncommitted(update, &mut txn), 0);
        }
        txn
    }

    /// Stages a MERGE that deletes the row at `address` on `dataset`.
    fn stage_merge_delete(dataset: &DatasetHandle, address: u64) -> *mut c_void {
        use crate::ffi::merge::{
            lance_merge_add_delete_rowids, lance_merge_begin, lance_merge_finish_uncommitted,
        };
        let mut merge = std::ptr::null_mut();
        let mut txn = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                lance_merge_begin(
                    handle_ptr(dataset),
                    0,
                    0,
                    0,
                    0,
                    std::ptr::null(),
                    u64::MAX,
                    &mut merge
                ),
                0
            );
            assert_eq!(lance_merge_add_delete_rowids(merge, &address, 1), 0);
            assert_eq!(lance_merge_finish_uncommitted(merge, &mut txn), 0);
        }
        txn
    }

    fn read_version(txn: *mut c_void) -> u64 {
        unsafe { &*(txn as *const UncommittedTransaction) }
            .transaction
            .read_version
    }

    /// Commits a staged transaction to `dataset`, as DuckDB's COMMIT does.
    fn commit_to(dataset: &DatasetHandle, txn: *mut c_void) -> i32 {
        unsafe { crate::ffi::write::lance_commit_transaction_to_dataset(handle_ptr(dataset), txn) }
    }

    // `_rowid` of ids 1, 2 and 5: ids 1 and 2 are in fragment 0 and id 5 is at
    // offset 1 of fragment 1, whose address differs from its stable row id.
    fn row_id(id: u64, stable_row_ids: bool) -> u64 {
        if stable_row_ids || id < 4 {
            id
        } else {
            (1 << 32) | (id - 4)
        }
    }

    #[test]
    fn update_is_built_on_the_version_its_scan_read() {
        for stable in [false, true] {
            let (uri, dataset) = write_two_fragments("update-pinned", stable);
            let pinned_version = dataset.version().version;
            let pinned = DatasetHandle::new(dataset);

            // Another writer commits to the same fragment after the statement
            // pinned its version.
            let other = open_handle(&uri);
            assert_eq!(
                commit_to(&other, stage_update(&other, 100, row_id(1, stable))),
                0
            );

            let txn = stage_update(&pinned, 11, row_id(1, stable));
            assert_eq!(read_version(txn), pinned_version);
            // Lance rejects the stale write instead of overwriting row 1.
            assert_ne!(commit_to(&pinned, txn), 0);
            assert_eq!(values_by_id(&uri), vec![0, 100, 2, 3, 4, 5, 6, 7]);
        }
    }

    #[test]
    fn update_commits_over_a_concurrent_update_of_another_fragment() {
        for stable in [false, true] {
            let (uri, dataset) = write_two_fragments("update-other-fragment", stable);
            let pinned = DatasetHandle::new(dataset);

            let other = open_handle(&uri);
            assert_eq!(
                commit_to(&other, stage_update(&other, 500, row_id(5, stable))),
                0
            );

            let txn = stage_update(&pinned, 11, row_id(1, stable));
            assert_eq!(commit_to(&pinned, txn), 0);
            assert_eq!(values_by_id(&uri), vec![0, 11, 2, 3, 4, 500, 6, 7]);
        }
    }

    #[test]
    fn merge_is_built_on_the_version_its_scan_read() {
        for stable in [false, true] {
            let (uri, dataset) = write_two_fragments("merge-pinned", stable);
            let pinned_version = dataset.version().version;
            let pinned = DatasetHandle::new(dataset);

            let other = open_handle(&uri);
            assert_eq!(
                commit_to(&other, stage_update(&other, 100, row_id(1, stable))),
                0
            );

            let txn = stage_merge_delete(&pinned, row_id(2, stable));
            assert_eq!(read_version(txn), pinned_version);
            assert_ne!(commit_to(&pinned, txn), 0);
            assert_eq!(values_by_id(&uri), vec![0, 100, 2, 3, 4, 5, 6, 7]);
        }
    }

    #[test]
    fn merge_commits_over_a_concurrent_update_of_another_fragment() {
        for stable in [false, true] {
            let (uri, dataset) = write_two_fragments("merge-other-fragment", stable);
            let pinned = DatasetHandle::new(dataset);

            let other = open_handle(&uri);
            assert_eq!(
                commit_to(&other, stage_update(&other, 500, row_id(5, stable))),
                0
            );

            let txn = stage_merge_delete(&pinned, row_id(1, stable));
            assert_eq!(commit_to(&pinned, txn), 0);
            assert_eq!(values_by_id(&uri), vec![0, 2, 3, 4, 500, 6, 7]);
        }
    }

    #[test]
    fn stable_updates_reuse_the_pinned_row_id_index() {
        let (uri, _) = write_two_fragments("update-index", true);
        let assignment = |id| UpdateValueBatch {
            columns: vec!["v".to_string()],
            batch: value_batch(vec![99], vec![id]),
            source_options: HashMap::new(),
        };
        runtime::block_on(async {
            let mut dataset = lance::Dataset::open(&uri).await.unwrap();
            let pinned = Arc::new(dataset.clone());
            let index = lance::dataset::rowids::get_row_id_index(&pinned)
                .await
                .unwrap()
                .unwrap();
            dataset.delete("id = 5").await.unwrap();

            let mut writer = ColumnUpdateWriter::new(pinned, 1024, None, 0);
            for id in [5, 6] {
                writer.add(assignment(id)).await.unwrap();
                assert!(Arc::ptr_eq(writer.row_id_index.as_ref().unwrap(), &index));
            }

            let mut current = ColumnUpdateWriter::new(Arc::new(dataset), 1024, None, 0);
            for id in [5, 999] {
                let err = current.add(assignment(id)).await.unwrap_err();
                assert!(err.contains("row id missing from row id index"), "{err}");
            }
            assert!(current.columns.is_empty());
            current.add(assignment(6)).await.unwrap();

            let uncached = lance::dataset::builder::DatasetBuilder::from_uri(&uri)
                .with_index_cache_size_bytes(0)
                .with_metadata_cache_size_bytes(0)
                .load()
                .await
                .unwrap();
            let store = uncached.object_store(None).await.unwrap();
            let mut mixed = ColumnUpdateWriter::new(Arc::new(uncached), 1024, None, 0);
            store.io_stats_incremental();
            mixed.add(assignment(4)).await.unwrap();
            assert!(store.io_stats_incremental().read_iops > 0);
            mixed.add(assignment(6)).await.unwrap();
            let addresses = mixed
                .delete_row_addresses([7].into_iter().collect())
                .await
                .unwrap();
            assert!(addresses.contains((1 << 32) | 3));
            assert_eq!(store.io_stats_incremental().read_iops, 0);
        })
        .unwrap();
    }

    #[test]
    fn update_spills_values_over_budget_and_rewrites_each_fragment_once() {
        for stable in [false, true] {
            let (uri, dataset) = write_two_fragments("update-spill", stable);
            let pinned = DatasetHandle::new(dataset);
            // DuckDB creates its temp directory lazily; the statement creates
            // it when missing and leaves it, removing only its own files.
            let spill_root = temp_uri("update-spill-root").join("tmp");
            let spill_root_c =
                std::ffi::CString::new(spill_root.to_string_lossy().as_bytes()).unwrap();
            let mut update = std::ptr::null_mut();
            let mut txn = std::ptr::null_mut();
            unsafe {
                // A one-byte budget spills every batch.
                assert_eq!(
                    lance_update_begin(
                        handle_ptr(&pinned),
                        1,
                        spill_root_c.as_ptr(),
                        u64::MAX,
                        &mut update
                    ),
                    0
                );
                let writer = &mut (*(update as *mut UpdateHandle)).writer;
                // The batches interleave both fragments.
                for ids in [vec![0u64, 5], vec![4, 1], vec![7, 2]] {
                    let values = ids.iter().map(|id| 100 + *id as i64).collect();
                    let row_ids = ids.iter().map(|id| row_id(*id, stable)).collect();
                    runtime::block_on(writer.add(UpdateValueBatch {
                        columns: vec!["v".to_string()],
                        batch: value_batch(values, row_ids),
                        source_options: HashMap::new(),
                    }))
                    .unwrap()
                    .unwrap();
                }
                assert!(writer.spill_count >= 4);
                assert_eq!(writer.buffered, 0);
                assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 1);
                assert_eq!(lance_update_finish_uncommitted(update, &mut txn), 0);
            }
            assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 0);
            assert_eq!(commit_to(&pinned, txn), 0);
            assert_eq!(values_by_id(&uri), vec![100, 101, 102, 3, 104, 105, 6, 107]);
            // One new data file per fragment: each was rewritten once.
            let after = runtime::block_on(lance::Dataset::open(&uri))
                .unwrap()
                .unwrap();
            for fragment in after.get_fragments() {
                assert_eq!(fragment.metadata().files.len(), 2);
            }

            // An aborted statement removes its spilled values too.
            let mut update = std::ptr::null_mut();
            unsafe {
                assert_eq!(
                    lance_update_begin(
                        handle_ptr(&pinned),
                        1,
                        spill_root_c.as_ptr(),
                        u64::MAX,
                        &mut update
                    ),
                    0
                );
                let writer = &mut (*(update as *mut UpdateHandle)).writer;
                runtime::block_on(writer.add(UpdateValueBatch {
                    columns: vec!["v".to_string()],
                    batch: value_batch(vec![9], vec![row_id(3, stable)]),
                    source_options: HashMap::new(),
                }))
                .unwrap()
                .unwrap();
                assert_eq!(writer.spill_count, 1);
                lance_update_abort(update);
            }
            assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 0);
        }
    }

    #[test]
    fn update_spill_stops_at_the_temp_directory_limit() {
        let (_, dataset) = write_two_fragments("update-spill-limit", false);
        let spill_root = temp_uri("update-spill-limit-root");
        let mut writer = ColumnUpdateWriter::new(dataset, 1, Some(spill_root.clone()), 1);
        let err = runtime::block_on(writer.add(UpdateValueBatch {
            columns: vec!["v".to_string()],
            batch: value_batch(vec![9], vec![row_id(3, false)]),
            source_options: HashMap::new(),
        }))
        .unwrap()
        .unwrap_err();
        assert!(err.contains("max_temp_directory_size"), "{err}");
        drop(writer);
        assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 0);
    }
}

/// One logical Blob v2 value used by the full-column rewrite path.
#[derive(Clone, Debug, Default)]
pub(super) struct LogicalBlobValue {
    pub(super) data: Option<Vec<u8>>,
    pub(super) uri: Option<String>,
    pub(super) position: Option<u64>,
    pub(super) size: Option<u64>,
}

fn blob_struct_rows(array: &ArrayRef) -> Result<Vec<Option<LogicalBlobValue>>, String> {
    let values = array
        .as_any()
        .downcast_ref::<arrow_array::StructArray>()
        .ok_or_else(|| "blob value column is not a struct".to_string())?;
    let data = values.column_by_name("data").and_then(|column| {
        column
            .as_any()
            .downcast_ref::<arrow_array::LargeBinaryArray>()
    });
    let uri = values
        .column_by_name("uri")
        .and_then(|column| column.as_any().downcast_ref::<arrow_array::StringArray>());
    let position = values
        .column_by_name("position")
        .and_then(|column| column.as_any().downcast_ref::<arrow_array::UInt64Array>());
    let size = values
        .column_by_name("size")
        .and_then(|column| column.as_any().downcast_ref::<arrow_array::UInt64Array>());
    let mut rows = Vec::with_capacity(values.len());
    for row in 0..values.len() {
        if values.is_null(row) {
            rows.push(None);
            continue;
        }
        rows.push(Some(LogicalBlobValue {
            data: data.and_then(|a| (!a.is_null(row)).then(|| a.value(row).to_vec())),
            uri: uri.and_then(|a| (!a.is_null(row)).then(|| a.value(row).to_string())),
            position: position.and_then(|a| (!a.is_null(row)).then(|| a.value(row))),
            size: size.and_then(|a| (!a.is_null(row)).then(|| a.value(row))),
        }));
    }
    Ok(rows)
}

fn contains_blob_reference(rows: &[Option<LogicalBlobValue>]) -> bool {
    rows.iter().flatten().any(|value| value.uri.is_some())
}

/// Build the canonical four-child logical Blob v2 array for a complete
/// replacement column.
fn build_logical_blob_column(
    name: &str,
    rows: &[Option<LogicalBlobValue>],
    nullable: bool,
) -> Result<ArrayRef, String> {
    let mut data = LargeBinaryBuilder::new();
    let mut uri = StringBuilder::new();
    let mut position = PrimitiveBuilder::<UInt64Type>::new();
    let mut size = PrimitiveBuilder::<UInt64Type>::new();
    let mut nulls = NullBufferBuilder::new(rows.len());
    for value in rows {
        match value {
            None => {
                data.append_null();
                uri.append_null();
                position.append_null();
                size.append_null();
                nulls.append(false);
            }
            Some(value) => {
                match &value.data {
                    Some(bytes) => data.append_value(bytes),
                    None => data.append_null(),
                }
                match &value.uri {
                    Some(uri_value) => uri.append_value(uri_value),
                    None => uri.append_null(),
                }
                match value.position {
                    Some(position_value) => position.append_value(position_value),
                    None => position.append_null(),
                }
                match value.size {
                    Some(size_value) => size.append_value(size_value),
                    None => size.append_null(),
                }
                nulls.append(true);
            }
        }
    }
    let DataType::Struct(children) = BLOB_V2_LOGICAL_TYPE.clone() else {
        return Err("canonical blob v2 type is not a struct".to_string());
    };
    let _ = name;
    let _ = nullable;
    let array = arrow_array::StructArray::try_new(
        children,
        vec![
            Arc::new(data.finish()) as ArrayRef,
            Arc::new(uri.finish()) as ArrayRef,
            Arc::new(position.finish()) as ArrayRef,
            Arc::new(size.finish()) as ArrayRef,
        ],
        nulls.finish(),
    )
    .map_err(|err| format!("failed to build logical blob column: {err}"))?;
    Ok(Arc::new(array))
}

struct FragmentDescriptor {
    kind: u8,
    base_id: u32,
    uri: String,
    position: u64,
    size: u64,
}

fn resolve_descriptor_uri(dataset: &lance::Dataset, descriptor: &FragmentDescriptor) -> String {
    if descriptor.base_id == 0 {
        descriptor.uri.clone()
    } else {
        let base = &dataset.manifest.base_paths[&descriptor.base_id];
        format!("{}/{}", base.path, descriptor.uri)
    }
}

/// Plan contiguous positional windows that each fit the materialization budget.
/// The stored descriptor size is exact for managed kinds, so the check happens
/// before any payload read and every window can be dropped once Lance has
/// consumed its batch.
fn plan_full_blob_windows(
    order: &[u64],
    descriptors: &HashMap<u64, Option<FragmentDescriptor>>,
    assigned_rows: &HashMap<u64, Option<LogicalBlobValue>>,
    deleted_addrs: &RoaringTreemap,
    column_name: &str,
    ingest_budget: usize,
) -> Result<Vec<Range<usize>>, String> {
    const WINDOW_ROWS: usize = 256;
    if order.is_empty() {
        return Ok(Vec::new());
    }
    let mut windows = Vec::new();
    let mut start = 0;
    let mut used: usize = 0;
    for (index, address) in order.iter().enumerate() {
        let row_bytes = if assigned_rows.contains_key(address) || deleted_addrs.contains(*address) {
            assigned_rows
                .get(address)
                .and_then(|value| value.as_ref())
                .and_then(|value| value.data.as_ref())
                .map_or(0, Vec::len)
        } else {
            match descriptors.get(address) {
                Some(Some(descriptor)) if descriptor.kind != 3 => {
                    let size = usize::try_from(descriptor.size).unwrap_or(usize::MAX);
                    if size > ingest_budget {
                        return Err(format!(
                            "managed blob column '{column_name}' requires {} bytes, exceeding the remaining materialization budget of {ingest_budget} bytes",
                            descriptor.size
                        ));
                    }
                    size
                }
                _ => 0,
            }
        };
        if index > start
            && (used.saturating_add(row_bytes) > ingest_budget || index - start >= WINDOW_ROWS)
        {
            windows.push(start..index);
            start = index;
            used = 0;
        }
        used = used.saturating_add(row_bytes);
    }
    windows.push(start..order.len());
    Ok(windows)
}

/// Build one positional batch of the replacement column. Managed payloads are
/// read for this window only; external descriptors stay as URIs.
#[allow(clippy::too_many_arguments)]
async fn build_full_blob_batch(
    dataset: &Arc<lance::Dataset>,
    column_name: &str,
    schema: Arc<ArrowSchema>,
    window: &[u64],
    descriptors: &HashMap<u64, Option<FragmentDescriptor>>,
    prior_deleted: &HashSet<u64>,
    assigned_rows: &HashMap<u64, Option<LogicalBlobValue>>,
    deleted_addrs: &RoaringTreemap,
) -> Result<RecordBatch, String> {
    let mut managed_addresses = Vec::new();
    for address in window {
        if assigned_rows.contains_key(address) || deleted_addrs.contains(*address) {
            continue;
        }
        if let Some(Some(descriptor)) = descriptors.get(address) {
            if descriptor.kind != 3 {
                managed_addresses.push(*address);
            }
        }
    }
    let mut managed_bytes: HashMap<u64, Vec<u8>> = HashMap::new();
    for chunk in managed_addresses.chunks(256) {
        let blobs = dataset
            .take_blobs_by_addresses(chunk, column_name)
            .await
            .map_err(|err| format!("read managed blob values: {err}"))?;
        for (address, blob) in chunk.iter().zip(blobs) {
            let Some(blob) = blob else {
                continue;
            };
            let expected = descriptors
                .get(address)
                .and_then(|descriptor| descriptor.as_ref())
                .map(|descriptor| descriptor.size);
            if let Some(expected) = expected {
                if blob.size() != expected {
                    return Err(format!(
                        "managed blob at {address} returned {} bytes for a {expected}-byte descriptor",
                        blob.size()
                    ));
                }
            }
            let bytes = blob
                .read()
                .await
                .map_err(|err| format!("read managed blob at {address}: {err}"))?;
            managed_bytes.insert(*address, bytes.to_vec());
        }
    }

    let mut values = Vec::with_capacity(window.len());
    for address in window {
        if let Some(assigned) = assigned_rows.get(address) {
            values.push(assigned.clone());
            continue;
        }
        // Deleted physical rows keep their positional slot. The writer checks
        // nullability against the data, so a null slot is rejected even though
        // the row is invisible to readers. An empty inline blob is a valid
        // non-null placeholder that needs no payload read.
        if deleted_addrs.contains(*address) || prior_deleted.contains(address) {
            values.push(Some(LogicalBlobValue {
                data: Some(Vec::new()),
                ..Default::default()
            }));
            continue;
        }
        match descriptors.get(address) {
            None | Some(None) => values.push(None),
            Some(Some(descriptor)) => {
                if descriptor.kind == 3 {
                    values.push(Some(LogicalBlobValue {
                        data: None,
                        uri: Some(resolve_descriptor_uri(dataset, descriptor)),
                        position: (descriptor.position != 0 || descriptor.size != 0)
                            .then_some(descriptor.position),
                        size: (descriptor.position != 0 || descriptor.size != 0)
                            .then_some(descriptor.size),
                    }));
                } else if let Some(bytes) = managed_bytes.remove(address) {
                    values.push(Some(LogicalBlobValue {
                        data: Some(bytes),
                        uri: None,
                        position: None,
                        size: None,
                    }));
                } else {
                    values.push(None);
                }
            }
        }
    }

    let array = build_logical_blob_column(column_name, &values, true)?;
    RecordBatch::try_new(schema, vec![array])
        .map_err(|err| format!("failed to build '{column_name}' replacement batch: {err}"))
}

/// Rewrite one complete Blob v2 column through Lance's `write_columns`, which
/// accepts brand-new absolute external URIs. Unassigned rows are derived from
/// their stored descriptors: external references are preserved without reading
/// payload bytes, managed values are materialized through native blob reads.
#[allow(clippy::too_many_arguments)]
async fn write_full_blob_column(
    dataset: &Arc<lance::Dataset>,
    fragment: &lance::dataset::fragment::FileFragment,
    column_name: &str,
    field_id: i32,
    assigned_rows: &HashMap<u64, Option<LogicalBlobValue>>,
    deleted_addrs: &RoaringTreemap,
    ingest_budget: usize,
) -> Result<(Fragment, u32, RoaringBitmap), String> {
    use futures::StreamExt;

    let physical_rows = fragment.physical_rows().await.map_err(|e| e.to_string())?;
    let lance_projection = dataset
        .schema()
        .project(&[column_name.to_string()])
        .map_err(|err| format!("project '{column_name}': {err}"))?;

    // Descriptor scan includes deleted physical rows so the replacement column
    // is aligned positionally with the fragment.
    let mut scanner = dataset.scan();
    scanner.with_fragments(vec![fragment.metadata().clone()]);
    scanner
        .project(&[column_name])
        .map_err(|err| format!("project '{column_name}': {err}"))?;
    scanner.blob_handling(lance_core::datatypes::BlobHandling::BlobsDescriptions);
    scanner.include_deleted_rows();
    scanner.with_row_id();
    scanner.with_row_address();
    let mut stream = scanner
        .try_into_stream()
        .await
        .map_err(|err| format!("scan fragment for '{column_name}': {err}"))?;

    let mut descriptors: HashMap<u64, Option<FragmentDescriptor>> = HashMap::new();
    let mut prior_deleted: HashSet<u64> = HashSet::new();
    let mut order: Vec<u64> = Vec::with_capacity(physical_rows);
    while let Some(batch) = stream.next().await {
        let batch = batch.map_err(|err| format!("read fragment descriptors: {err}"))?;
        let column = batch
            .column_by_name(column_name)
            .ok_or_else(|| format!("column '{column_name}' missing from descriptor scan"))?;
        let addresses = batch
            .column_by_name(lance_core::ROW_ADDR)
            .ok_or_else(|| "descriptor scan is missing _rowaddr".to_string())?;
        let addresses = addresses
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| "descriptor scan row address is not UInt64".to_string())?;
        let values = column
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .ok_or_else(|| format!("column '{column_name}' descriptor is not a struct"))?;
        let kind = values
            .column_by_name("kind")
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt8Array>());
        let blob_id = values
            .column_by_name("blob_id")
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt32Array>());
        let blob_uri = values
            .column_by_name("blob_uri")
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::StringArray>());
        let position = values
            .column_by_name("position")
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>());
        let size = values
            .column_by_name("size")
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>());
        // include_deleted_rows keeps rows deleted by an earlier statement, with
        // a NULL _rowid. They still hold a positional slot but must not be read.
        let row_ids = batch
            .column_by_name(lance_core::ROW_ID)
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>());
        for row in 0..batch.num_rows() {
            let address = addresses.value(row);
            order.push(address);
            if row_ids.map_or(false, |ids| ids.is_null(row)) {
                prior_deleted.insert(address);
                descriptors.insert(address, None);
            } else if values.is_null(row) {
                descriptors.insert(address, None);
            } else {
                descriptors.insert(
                    address,
                    Some(FragmentDescriptor {
                        kind: kind.map(|a| a.value(row)).unwrap_or(0),
                        base_id: blob_id.map(|a| a.value(row)).unwrap_or(0),
                        uri: blob_uri
                            .map(|a| a.value(row).to_string())
                            .unwrap_or_default(),
                        position: position.map(|a| a.value(row)).unwrap_or(0),
                        size: size.map(|a| a.value(row)).unwrap_or(0),
                    }),
                );
            }
        }
    }
    if order.len() != physical_rows {
        return Err(format!(
            "descriptor scan for '{column_name}' returned {} rows, expected {physical_rows}",
            order.len()
        ));
    }

    let windows = plan_full_blob_windows(
        &order,
        &descriptors,
        assigned_rows,
        deleted_addrs,
        column_name,
        ingest_budget,
    )?;
    let field = ArrowField::new(column_name, BLOB_V2_LOGICAL_TYPE.clone(), true).with_metadata(
        HashMap::from([(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string())]),
    );
    let batch_schema = Arc::new(ArrowSchema::new(vec![field]));
    let order_ref = &order;
    let descriptors_ref = &descriptors;
    let prior_deleted_ref = &prior_deleted;
    let stream = futures::stream::iter(windows).then(move |range| {
        let schema = batch_schema.clone();
        async move {
            build_full_blob_batch(
                dataset,
                column_name,
                schema,
                &order_ref[range],
                descriptors_ref,
                prior_deleted_ref,
                assigned_rows,
                deleted_addrs,
            )
            .await
            .map_err(lance_core::Error::invalid_input)
        }
    });
    let replacement = fragment
        .write_columns(stream, &lance_projection)
        .await
        .map_err(|err| format!("write full Blob column '{column_name}': {err}"))?;

    let base = fragment.metadata().clone();
    let original_paths: HashSet<&str> = base.files.iter().map(|file| file.path.as_str()).collect();
    let mut combined = base.clone();
    for file in combined.files.iter_mut() {
        let new_fields: Vec<i32> = file
            .fields
            .iter()
            .map(|id| if *id == field_id { -2 } else { *id })
            .collect();
        file.fields = Arc::from(new_fields);
    }
    combined
        .files
        .retain(|file| file.fields.iter().any(|id| *id != -2));
    if !original_paths.contains(replacement.1.path.as_str()) {
        combined.files.push(replacement.1.clone());
    }

    let mut offsets = RoaringBitmap::new();
    for address in assigned_rows.keys() {
        let address = RowAddress::new_from_u64(*address);
        if address.fragment_id() != fragment.id() as u32 {
            return Err(format!(
                "assigned row address '{}' belongs to fragment {}, not fragment {}",
                address,
                address.fragment_id(),
                fragment.id()
            ));
        }
        offsets.insert(address.row_offset());
    }
    Ok((combined, field_id as u32, offsets))
}
