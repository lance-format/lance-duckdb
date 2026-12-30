use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::Arc;

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;
use arrow::compute;
use arrow_array::{make_array, Array, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use chrono::{DateTime, Duration, Utc};
use lance::dataset::cleanup::{CleanupFileKind, CleanupPolicyBuilder, RemovalStats};
use lance::dataset::index::DatasetIndexRemapperOptions;
use lance::dataset::optimize::{
    compact_files, CompactionMetrics, CompactionMode, CompactionOptions, CompactionScope,
    CompactionTaskKind, DefaultCompactionPlanner, IndexRemapMode, SourceBudgetMode, TaskData,
};
use lance::dataset::{BatchUDF, ColumnAlteration, NewColumnTransform};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_arrow::json::has_json_fields;
use lance_index::scalar::ScalarIndexParams;
use lance_index::IndexType;
use serde::{Deserialize, Serialize};

use super::blob::{
    apply_blob_output_fields, blob_v2_array_from_bytes, is_blob_v2_field, plan_blob_conversions,
    version_supports_blob_v2,
};
use super::util::{
    canonicalize_lance_field_path, cstr_to_str, export_metrics, mutation_status,
    optional_cstr_array, to_c_string, FfiError, FfiResult,
};

/// Reject casts that silently replace a valid value with NULL.
///
/// Arrow's cast kernel can report success while producing NULL for an
/// unsupported textual conversion. Check child arrays as well so nested
/// defaults cannot hide the same loss below a valid list or struct value.
fn reject_new_nulls(input: &dyn Array, output: &dyn Array, path: &str) -> Result<(), String> {
    if input.len() != output.len() {
        return Err(format!(
            "{path} cast changed the row count from {} to {}",
            input.len(),
            output.len()
        ));
    }
    if matches!(input.data_type(), DataType::Null) || input.null_count() == input.len() {
        return Ok(());
    }
    for row in 0..input.len() {
        if input.is_valid(row) && output.is_null(row) {
            return Err(format!(
                "{path} cast produced NULL for non-NULL value at row {row}"
            ));
        }
    }

    let input_data = input.to_data();
    let output_data = output.to_data();
    let input_children = input_data.child_data();
    let output_children = output_data.child_data();
    if input_children.len() != output_children.len() {
        return Err(format!(
            "{path} cast changed the number of nested arrays from {} to {}",
            input_children.len(),
            output_children.len()
        ));
    }
    for (idx, (input_child, output_child)) in
        input_children.into_iter().zip(output_children).enumerate()
    {
        reject_new_nulls(
            make_array(input_child.clone()).as_ref(),
            make_array(output_child.clone()).as_ref(),
            &format!("{path}.child[{idx}]"),
        )?;
    }
    Ok(())
}

fn parse_batch_size_from_config(dataset: &Dataset) -> Option<u32> {
    dataset
        .config()
        .get("lance.add_columns.batch_size")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|v| *v > 0)
}

/// Apply the SQL BLOB contract to columns introduced by ALTER ADD COLUMN.
///
/// DuckDB exports BLOB as a plain binary Arrow field. At file version >= 2.2
/// the flagged top-level fields must instead carry the logical Blob v2 shape,
/// matching what COPY/CTAS writes. The planner rejects nested
/// `LANCE_BLOB_INPUT` values in non-BLOB containers and a top-level
/// `LANCE_BLOB_INPUT` column, which ALTER has no stored-default contract for.
/// Older datasets keep the binary encoding and existing fields are never
/// rewritten by this path.
fn add_blob_v2_schema_fields(
    dataset: &Dataset,
    schema: Arc<ArrowSchema>,
    blob_flags: &[bool],
) -> FfiResult<Arc<ArrowSchema>> {
    if !blob_flags.iter().any(|flag| *flag) {
        return Ok(schema);
    }
    for (idx, flag) in blob_flags.iter().enumerate() {
        if *flag && matches!(schema.fields()[idx].data_type(), DataType::Union(_, _)) {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "top-level LANCE_BLOB_INPUT columns are not supported in ALTER TABLE ADD COLUMN",
            ));
        }
    }
    let version = dataset
        .manifest
        .data_storage_format
        .lance_file_format()
        .to_manifest_string();
    let flag_bytes: Vec<u8> = blob_flags.iter().map(|flag| u8::from(*flag)).collect();
    let conversions = plan_blob_conversions(
        schema.as_ref(),
        None,
        version_supports_blob_v2(version),
        &flag_bytes,
    )
    .map_err(|err| FfiError::new(ErrorCode::InvalidArgument, err))?;
    if conversions.is_empty() {
        return Ok(schema);
    }
    let output_schema = apply_blob_output_fields(schema.as_ref(), &conversions);
    Ok(Arc::new(ArrowSchema::new_with_metadata(
        output_schema.fields().to_vec(),
        schema.metadata().clone(),
    )))
}

/// Treat a zero size/count option as unset so Lance applies its own default.
///
/// `docs/sql.md` documents `OPTIMIZE ... WITH (max_bytes_per_file = 0,
/// num_threads = 0, batch_size = 0)`, i.e. zero reads as "use the default".
/// Forwarding `Some(0)` instead is not merely ignored: `num_threads` becomes
/// `buffer_unordered(0)`, which never polls a task, so compaction of a dataset
/// with two or more compactable fragments never completes.
fn zero_as_unset(value: Option<usize>) -> Option<usize> {
    value.filter(|v| *v > 0)
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct CompactFilesOptionsInput {
    dry_run: bool,
    target_rows_per_fragment: Option<usize>,
    max_rows_per_group: Option<usize>,
    max_bytes_per_file: Option<usize>,
    min_bytes_per_file: Option<usize>,
    materialize_deletions: Option<bool>,
    materialize_deletions_threshold: Option<f32>,
    num_threads: Option<usize>,
    batch_size: Option<usize>,
    io_buffer_size: Option<u64>,
    defer_index_remap: Option<bool>,
    index_remap_mode: Option<String>,
    compaction_mode: Option<String>,
    binary_copy_read_batch_bytes: Option<usize>,
    max_source_fragments: Option<usize>,
    max_source_rows: Option<usize>,
    max_source_bytes: Option<u64>,
    source_budget_mode: Option<String>,
    excluded_fragment_ids: Option<Vec<u32>>,
    // Omission keeps Lance's default threshold. Explicit null disables the trigger.
    #[serde(deserialize_with = "present")]
    max_overlays_per_fragment: Option<Option<usize>>,
    data_storage_version: Option<String>,
    max_data_files_per_fragment: Option<usize>,
    scope: Option<String>,
    data_cache_bytes: Option<u64>,
}

fn compaction_option_error(option: &str, error: impl std::fmt::Display) -> FfiError {
    FfiError::new(
        ErrorCode::InvalidArgument,
        format!("compact_files option {option}: {error}"),
    )
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct CleanupOldVersionsOptionsInput {
    #[serde(deserialize_with = "present")]
    older_than_seconds: Option<i64>,
    delete_unverified: bool,
    error_if_tagged_old_versions: bool,
    retain_n_versions: Option<u64>,
    #[serde(deserialize_with = "present")]
    versions: Option<Vec<u64>>,
    #[serde(deserialize_with = "present")]
    delete_rate_limit: Option<u64>,
    #[serde(deserialize_with = "present")]
    delete_concurrency: Option<usize>,
    dry_run: bool,
}

#[derive(Debug, Serialize)]
struct CleanupOldVersionsMetricsOutput {
    bytes_removed: u64,
    old_versions: u64,
    data_files_removed: u64,
    transaction_files_removed: u64,
    index_files_removed: u64,
    deletion_files_removed: u64,
    failed_deletes: u64,
}

impl From<RemovalStats> for CleanupOldVersionsMetricsOutput {
    fn from(stats: RemovalStats) -> Self {
        Self {
            bytes_removed: stats.bytes_removed,
            old_versions: stats.old_versions,
            data_files_removed: stats.data_files_removed,
            transaction_files_removed: stats.transaction_files_removed,
            index_files_removed: stats.index_files_removed,
            deletion_files_removed: stats.deletion_files_removed,
            failed_deletes: stats.failed_deletes,
        }
    }
}

impl Default for CleanupOldVersionsOptionsInput {
    fn default() -> Self {
        Self {
            older_than_seconds: None,
            delete_unverified: false,
            error_if_tagged_old_versions: true,
            retain_n_versions: None,
            versions: None,
            delete_rate_limit: None,
            delete_concurrency: None,
            dry_run: false,
        }
    }
}

impl CleanupOldVersionsOptionsInput {
    fn cutoff(&self, now: DateTime<Utc>) -> FfiResult<DateTime<Utc>> {
        // PyLance applies its two-week window only when both selectors are omitted.
        let seconds = match (self.older_than_seconds, self.retain_n_versions) {
            (Some(age), _) => age,
            (None, Some(_)) => 0,
            (None, None) => 14 * 24 * 60 * 60,
        };
        if seconds < 0 {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "older_than_seconds must be >= 0",
            ));
        }
        Duration::try_seconds(seconds)
            .and_then(|age| now.checked_sub_signed(age))
            .ok_or_else(|| {
                FfiError::new(
                    ErrorCode::InvalidArgument,
                    "older_than_seconds is too large",
                )
            })
    }
}

// Explicit null must not silently discard a selector or a throttle.
fn present<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

fn parse_compaction_options_json(
    options_json: *const c_char,
) -> FfiResult<(CompactionOptions, bool)> {
    if options_json.is_null() {
        return Ok((CompactionOptions::default(), false));
    }
    let text = unsafe { CStr::from_ptr(options_json) }
        .to_str()
        .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("options_json utf8: {err}")))?;
    if text.trim().is_empty() {
        return Ok((CompactionOptions::default(), false));
    }
    // serde also fills a struct from a JSON array by field position, so only
    // an object names its options.
    if !text.trim_start().starts_with('{') {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "compact_files options must be a JSON object",
        ));
    }

    let input: CompactFilesOptionsInput = serde_json::from_str(text).map_err(|err| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("compact_files options_json parse: {err}"),
        )
    })?;

    let mut options = CompactionOptions::default();
    if let Some(v) = zero_as_unset(input.target_rows_per_fragment) {
        options.target_rows_per_fragment = v;
    }
    if let Some(v) = zero_as_unset(input.max_rows_per_group) {
        options.max_rows_per_group = v;
    }
    if let Some(v) = zero_as_unset(input.max_bytes_per_file) {
        options.max_bytes_per_file = Some(v);
    }
    if let Some(v) = input.min_bytes_per_file {
        options.min_bytes_per_file = Some(v);
    }
    if let Some(v) = input.materialize_deletions {
        options.materialize_deletions = v;
    }
    if let Some(v) = input.materialize_deletions_threshold {
        options.materialize_deletions_threshold = v;
    }
    if let Some(v) = zero_as_unset(input.num_threads) {
        options.num_threads = Some(v);
    }
    if let Some(v) = zero_as_unset(input.batch_size) {
        options.batch_size = Some(v);
    }
    if let Some(v) = input.io_buffer_size {
        options.io_buffer_size = Some(v);
    }
    if let Some(v) = input.defer_index_remap {
        options.defer_index_remap = v;
    }
    if let Some(v) = input.index_remap_mode {
        options.index_remap_mode = IndexRemapMode::try_from(v.as_str())
            .map_err(|err| compaction_option_error("index_remap_mode", err))?;
    }
    if let Some(v) = input.compaction_mode {
        options.compaction_mode = Some(
            CompactionMode::try_from(v.as_str())
                .map_err(|err| compaction_option_error("compaction_mode", err))?,
        );
    }
    if let Some(v) = input.binary_copy_read_batch_bytes {
        options.binary_copy_read_batch_bytes = Some(v);
    }
    if let Some(v) = input.max_source_fragments {
        options.max_source_fragments = Some(v);
    }
    if let Some(v) = input.max_source_rows {
        options.max_source_rows = Some(v);
    }
    if let Some(v) = input.max_source_bytes {
        options.max_source_bytes = Some(v);
    }
    if let Some(v) = input.source_budget_mode {
        options.source_budget_mode = SourceBudgetMode::try_from(v.as_str())
            .map_err(|err| compaction_option_error("source_budget_mode", err))?;
    }
    if let Some(v) = input.excluded_fragment_ids {
        options.excluded_fragment_ids = v;
    }
    if let Some(v) = input.max_overlays_per_fragment {
        options.max_overlays_per_fragment = v;
    }
    if let Some(v) = input.data_storage_version {
        options.data_storage_version = Some(
            v.parse()
                .map_err(|err| compaction_option_error("data_storage_version", err))?,
        );
    }
    if let Some(v) = input.max_data_files_per_fragment {
        options.max_data_files_per_fragment = Some(v);
    }
    if let Some(v) = input.scope {
        options.scope = CompactionScope::try_from(v.as_str())
            .map_err(|err| compaction_option_error("scope", err))?;
    }
    if let Some(v) = input.data_cache_bytes {
        options.data_cache_bytes = Some(v);
    }
    options.validate().map_err(|err| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("compact_files options validate: {err}"),
        )
    })?;
    Ok((options, input.dry_run))
}

fn parse_cleanup_options_json(
    options_json: *const c_char,
) -> FfiResult<CleanupOldVersionsOptionsInput> {
    if options_json.is_null() {
        return Ok(CleanupOldVersionsOptionsInput::default());
    }
    let text = unsafe { CStr::from_ptr(options_json) }
        .to_str()
        .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("options_json utf8: {err}")))?;
    if text.trim().is_empty() {
        return Ok(CleanupOldVersionsOptionsInput::default());
    }
    if !text.trim_start().starts_with('{') {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "cleanup_old_versions options must be a JSON object",
        ));
    }
    serde_json::from_str(text).map_err(|err| {
        FfiError::new(
            ErrorCode::InvalidArgument,
            format!("cleanup_old_versions options_json parse: {err}"),
        )
    })
}

fn parse_arrow_schema(schema: *const c_void, what: &'static str) -> FfiResult<Arc<ArrowSchema>> {
    if schema.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} is null"),
        ));
    }

    let ffi_schema = unsafe { &*(schema as *const arrow_schema::ffi::FFI_ArrowSchema) };
    let data_type = DataType::try_from(ffi_schema).map_err(|err| {
        FfiError::new(ErrorCode::InvalidArgument, format!("{what} import: {err}"))
    })?;
    let DataType::Struct(fields) = data_type else {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{what} must be a struct"),
        ));
    };
    Ok(Arc::new(ArrowSchema::new(fields)))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_add_columns(
    dataset: *mut c_void,
    new_columns_schema: *const c_void,
    expressions: *const *const c_char,
    expressions_len: usize,
    batch_size: u32,
    blob_columns: *const u8,
    blob_columns_len: usize,
) -> i32 {
    mutation_status(dataset_add_columns_inner(
        dataset,
        new_columns_schema,
        expressions,
        expressions_len,
        batch_size,
        blob_columns,
        blob_columns_len,
    ))
}

fn dataset_add_columns_inner(
    dataset: *mut c_void,
    new_columns_schema: *const c_void,
    expressions: *const *const c_char,
    expressions_len: usize,
    batch_size: u32,
    blob_columns: *const u8,
    blob_columns_len: usize,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let mut ds = (*handle.dataset).clone();

    let output_schema = parse_arrow_schema(new_columns_schema, "new_columns_schema")?;
    super::write::reject_variable_width_fixed_size_list(output_schema.fields())
        .and_then(|()| super::write::reject_unstorable_types(output_schema.fields()))
        .map_err(|message| FfiError::new(ErrorCode::InvalidArgument, message))?;
    if output_schema.fields().is_empty() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "new_columns_schema must have at least one field",
        ));
    }
    if blob_columns_len != 0 && blob_columns_len != output_schema.fields().len() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "blob_columns_len must be zero or match new_columns_schema field count",
        ));
    }
    let blob_flags = if blob_columns_len == 0 {
        vec![false; output_schema.fields().len()]
    } else {
        if blob_columns.is_null() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "blob_columns must not be null when blob_columns_len is non-zero",
            ));
        }
        unsafe { std::slice::from_raw_parts(blob_columns, blob_columns_len) }
            .iter()
            .map(|flag| *flag != 0)
            .collect()
    };
    let output_schema = add_blob_v2_schema_fields(&ds, output_schema, &blob_flags)?;

    let batch_size = if batch_size == 0 {
        parse_batch_size_from_config(&ds)
    } else {
        Some(batch_size)
    };

    if expressions_len == 0 {
        let transforms = NewColumnTransform::AllNulls(output_schema);
        match runtime::block_on(ds.add_columns(transforms, None, batch_size)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(FfiError::new(
                ErrorCode::DatasetAddColumns,
                format!("dataset add_columns(all_nulls): {err}"),
            )),
            Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    } else {
        let exprs = unsafe { optional_cstr_array(expressions, expressions_len, "expressions")? };
        if exprs.len() != output_schema.fields().len() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "expressions_len must match new_columns_schema field count",
            ));
        }

        let full_read_schema = Arc::new(ArrowSchema::from(ds.schema()));
        let planner = lance::io::exec::Planner::new(full_read_schema);

        let parsed = exprs
            .iter()
            .enumerate()
            .map(|(idx, expr)| {
                let expr = planner.parse_expr(expr).map_err(|err| {
                    FfiError::new(
                        ErrorCode::DatasetAddColumns,
                        format!("expression[{idx}] parse: {err}"),
                    )
                })?;
                let expr = planner.optimize_expr(expr).map_err(|err| {
                    FfiError::new(
                        ErrorCode::DatasetAddColumns,
                        format!("expression[{idx}] optimize: {err}"),
                    )
                })?;
                Ok(expr)
            })
            .collect::<FfiResult<Vec<_>>>()?;

        let mut needed = HashSet::<String>::new();
        for expr in parsed.iter() {
            for col in lance::io::exec::Planner::column_names_in_expr(expr) {
                needed.insert(col);
            }
        }
        let needed_columns = needed.into_iter().collect::<Vec<_>>();
        let read_schema = ds.schema().project(&needed_columns).map_err(|err| {
            FfiError::new(
                ErrorCode::DatasetAddColumns,
                format!("read schema project: {err}"),
            )
        })?;
        let read_schema = Arc::new(ArrowSchema::from(&read_schema));
        let planner = lance::io::exec::Planner::new(read_schema.clone());

        let physical = parsed
            .into_iter()
            .enumerate()
            .map(|(idx, expr)| {
                planner.create_physical_expr(&expr).map_err(|err| {
                    FfiError::new(
                        ErrorCode::DatasetAddColumns,
                        format!("expression[{idx}] physical: {err}"),
                    )
                })
            })
            .collect::<FfiResult<Vec<_>>>()?;

        let output_fields = output_schema.fields().to_vec();
        let schema_ref = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            let num_rows = batch.num_rows();
            let mut arrays = Vec::with_capacity(physical.len());
            for (idx, (field, expr)) in output_fields.iter().zip(physical.iter()).enumerate() {
                let arr = expr
                    .evaluate(batch)
                    .map_err(|err| {
                        lance::Error::invalid_input(format!("expression[{idx}] evaluate: {err}"))
                    })?
                    .into_array(num_rows)
                    .map_err(|err| {
                        lance::Error::invalid_input(format!("expression[{idx}] into_array: {err}"))
                    })?;
                let arr = if is_blob_v2_field(field) {
                    let arr = if matches!(
                        arr.data_type(),
                        DataType::Binary | DataType::LargeBinary | DataType::Null
                    ) {
                        arr
                    } else {
                        let casted =
                            compute::cast(&arr, &DataType::LargeBinary).map_err(|err| {
                                lance::Error::invalid_input(format!(
                                    "expression[{idx}] blob cast: {err}"
                                ))
                            })?;
                        reject_new_nulls(
                            arr.as_ref(),
                            casted.as_ref(),
                            &format!("expression[{idx}] blob"),
                        )
                        .map_err(lance::Error::invalid_input)?;
                        casted
                    };
                    blob_v2_array_from_bytes(field.name(), arr.as_ref())
                        .map_err(lance::Error::invalid_input)?
                } else if arr.data_type() != field.data_type() {
                    let casted = compute::cast(&arr, field.data_type()).map_err(|err| {
                        lance::Error::invalid_input(format!("expression[{idx}] cast: {err}"))
                    })?;
                    reject_new_nulls(arr.as_ref(), casted.as_ref(), &format!("expression[{idx}]"))
                        .map_err(lance::Error::invalid_input)?;
                    casted
                } else {
                    arr
                };
                arrays.push(arr);
            }
            RecordBatch::try_new(schema_ref.clone(), arrays)
                .map_err(|err| lance::Error::invalid_input(format!("output batch: {err}")))
        };

        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: None,
        });

        let read_columns = Some(
            read_schema
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>(),
        );
        match runtime::block_on(ds.add_columns(transforms, read_columns, batch_size)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(FfiError::new(
                ErrorCode::DatasetAddColumns,
                format!("dataset add_columns(sql): {err}"),
            )),
            Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_drop_columns(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
) -> i32 {
    mutation_status(dataset_drop_columns_inner(dataset, columns, columns_len))
}

fn dataset_drop_columns_inner(
    dataset: *mut c_void,
    columns: *const *const c_char,
    columns_len: usize,
) -> FfiResult<()> {
    if columns_len == 0 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "columns_len must be > 0",
        ));
    }
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let cols = unsafe { optional_cstr_array(columns, columns_len, "columns")? };

    let mut ds = (*handle.dataset).clone();
    let col_refs = cols.iter().map(|c| c.as_str()).collect::<Vec<_>>();
    match runtime::block_on(ds.drop_columns(&col_refs)) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetDropColumns,
            format!("dataset drop_columns: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_alter_columns_rename(
    dataset: *mut c_void,
    path: *const c_char,
    new_name: *const c_char,
) -> i32 {
    mutation_status(dataset_alter_columns_rename_inner(dataset, path, new_name))
}

fn dataset_alter_columns_rename_inner(
    dataset: *mut c_void,
    path: *const c_char,
    new_name: *const c_char,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let path = unsafe { cstr_to_str(path, "path")? }.to_string();
    let new_name = unsafe { cstr_to_str(new_name, "new_name")? }.to_string();

    let mut ds = (*handle.dataset).clone();
    let alteration = ColumnAlteration::new(path).rename(new_name);
    match runtime::block_on(ds.alter_columns(&[alteration])) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetAlterColumns,
            format!("dataset alter_columns(rename): {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_alter_columns_set_nullable(
    dataset: *mut c_void,
    path: *const c_char,
    nullable: u8,
) -> i32 {
    mutation_status(dataset_alter_columns_set_nullable_inner(
        dataset,
        path,
        nullable != 0,
    ))
}

fn dataset_alter_columns_set_nullable_inner(
    dataset: *mut c_void,
    path: *const c_char,
    nullable: bool,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let path = unsafe { cstr_to_str(path, "path")? }.to_string();

    let mut ds = (*handle.dataset).clone();
    let alteration = ColumnAlteration::new(path).set_nullable(nullable);
    match runtime::block_on(ds.alter_columns(&[alteration])) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetAlterColumns,
            format!("dataset alter_columns(nullable): {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_alter_columns_cast(
    dataset: *mut c_void,
    path: *const c_char,
    new_type_schema: *const c_void,
) -> i32 {
    mutation_status(dataset_alter_columns_cast_inner(
        dataset,
        path,
        new_type_schema,
    ))
}

fn dataset_alter_columns_cast_inner(
    dataset: *mut c_void,
    path: *const c_char,
    new_type_schema: *const c_void,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let path = unsafe { cstr_to_str(path, "path")? }.to_string();

    let type_schema = parse_arrow_schema(new_type_schema, "new_type_schema")?;
    super::write::reject_variable_width_fixed_size_list(type_schema.fields())
        .and_then(|()| super::write::reject_unstorable_types(type_schema.fields()))
        .map_err(|message| FfiError::new(ErrorCode::InvalidArgument, message))?;
    if type_schema.fields().len() != 1 {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "new_type_schema must have exactly one field",
        ));
    }
    let new_type = type_schema.fields()[0].data_type().clone();

    let mut ds = (*handle.dataset).clone();
    // ColumnAlteration carries only the target DataType, not the source
    // field's JSON metadata, so reject the physical JSON source first.
    if let Some(source_field) = ds.schema().field(&path) {
        let source_field = ArrowField::from(source_field);
        if has_json_fields(&source_field) {
            return Err(FfiError::new(
                ErrorCode::DatasetAlterColumns,
                format!("ALTER COLUMN TYPE does not support Lance JSON source column '{path}'"),
            ));
        }
    }
    let alteration = ColumnAlteration::new(path).cast_to(new_type);
    match runtime::block_on(ds.alter_columns(&[alteration])) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetAlterColumns,
            format!("dataset alter_columns(cast): {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_update_table_metadata(
    dataset: *mut c_void,
    key: *const c_char,
    value: *const c_char,
) -> i32 {
    mutation_status(dataset_update_table_metadata_inner(dataset, key, value))
}

fn dataset_update_table_metadata_inner(
    dataset: *mut c_void,
    key: *const c_char,
    value: *const c_char,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let key = unsafe { cstr_to_str(key, "key")? }.to_string();
    let value = if value.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(value) }
                .to_str()
                .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("value utf8: {err}")))?,
        )
    };

    let mut ds = (*handle.dataset).clone();
    let updates = [(key.as_str(), value)];
    match runtime::block_on(async { ds.update_metadata(updates).await }) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetUpdateMetadata,
            format!("dataset update_metadata: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct AutoCleanupOptions {
    interval: u64,
    older_than: String,
    #[serde(deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    retain_versions: Option<usize>,
    #[serde(deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    delete_rate_limit: Option<u64>,
    #[serde(deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    delete_concurrency: Option<usize>,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_set_auto_cleanup(
    dataset: *mut c_void,
    options_json: *const c_char,
    out_metrics: *mut *const c_char,
) -> i32 {
    let update = || {
        let mut ds = (*unsafe { super::util::dataset_handle(dataset)? }.dataset).clone();
        // A native retention-rule scheduler shares the delete budgets with this
        // policy. Removing its budgets would leave scheduled cleanup unthrottled.
        if ds
            .config()
            .contains_key("lance.auto_cleanup.policy_interval")
        {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "AUTO_CLEANUP is managed by a native retention policy; change that policy in Lance",
            ));
        }
        let mut config = AutoCleanupOptions::default();
        let enabled = !options_json.is_null();
        if enabled {
            let json = unsafe { cstr_to_str(options_json, "AUTO_CLEANUP options")? };
            if json.trim().is_empty() {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "AUTO_CLEANUP requires interval and older_than",
                ));
            }
            if !json.trim_start().starts_with('{') {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "AUTO_CLEANUP options must be a JSON object",
                ));
            }
            config = serde_json::from_str(json).map_err(|e| {
                FfiError::new(
                    ErrorCode::InvalidArgument,
                    format!("AUTO_CLEANUP options: {e}"),
                )
            })?;
            if config.older_than.is_empty() {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "AUTO_CLEANUP requires interval and older_than",
                ));
            }
            if config.interval == 0 {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "AUTO_CLEANUP interval must be > 0",
                ));
            }
            if config.retain_versions == Some(0) {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "AUTO_CLEANUP retain_versions must be > 0",
                ));
            }
            let invalid = |e: lance::Error| {
                FfiError::new(ErrorCode::InvalidArgument, format!("AUTO_CLEANUP: {e}"))
            };
            if config
                .older_than
                .bytes()
                .any(|b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t'))
            {
                return Err(FfiError::new(
                    ErrorCode::InvalidArgument,
                    "invalid control character in AUTO_CLEANUP older_than",
                ));
            }
            let age = humantime::parse_duration(&config.older_than).map_err(|e| {
                FfiError::new(
                    ErrorCode::InvalidArgument,
                    format!("AUTO_CLEANUP older_than: {e}"),
                )
            })?;
            Duration::from_std(age)
                .ok()
                .and_then(|age| Utc::now().checked_sub_signed(age))
                .ok_or_else(|| {
                    FfiError::new(
                        ErrorCode::InvalidArgument,
                        "AUTO_CLEANUP older_than is too large",
                    )
                })?;
            let mut operation = ds.cleanup(CleanupPolicyBuilder::default().build());
            if let Some(rate) = config.delete_rate_limit {
                operation = operation.with_delete_rate_limit(rate).map_err(invalid)?;
            }
            if let Some(concurrency) = config.delete_concurrency {
                operation
                    .with_delete_concurrency(concurrency)
                    .map_err(invalid)?;
            }
        }
        let updates = [
            ("interval", enabled.then(|| config.interval.to_string())),
            // Include the observed absence in the update's conflict set.
            ("policy_interval", None),
            ("older_than", enabled.then(|| config.older_than.clone())),
            (
                "retain_versions",
                config.retain_versions.map(|v| v.to_string()),
            ),
            (
                "delete_rate_limit",
                config.delete_rate_limit.map(|v| v.to_string()),
            ),
            (
                "delete_concurrency",
                config.delete_concurrency.map(|v| v.to_string()),
            ),
        ]
        .map(|(key, value)| (format!("lance.auto_cleanup.{key}"), value));
        // Commit retention and delete limits together: the commit can trigger cleanup.
        runtime::block_on(async { ds.update_config(updates).await })
            .map_err(|e| FfiError::new(ErrorCode::Runtime, format!("runtime: {e}")))?
            .map_err(|e| {
                FfiError::new(
                    ErrorCode::DatasetUpdateConfig,
                    format!("dataset update_config: {e}"),
                )
            })?;
        #[derive(Serialize)]
        struct Metrics {
            enabled: bool,
            #[serde(flatten)]
            options: Option<AutoCleanupOptions>,
        }
        Ok(Metrics {
            enabled,
            options: enabled.then_some(config),
        })
    };
    // SAFETY: the optional report slot is writable for this call.
    unsafe {
        export_metrics(
            out_metrics,
            "AUTO_CLEANUP metrics",
            ErrorCode::DatasetUpdateConfig,
            update,
        )
    }
}

unsafe fn bytes_to_str<'a>(
    ptr: *const c_char,
    len: usize,
    name: &'static str,
) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            format!("{name} is null"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    std::str::from_utf8(bytes)
        .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("{name} utf8: {err}")))
}

fn alloc_utf8_bytes(s: &str) -> (*const c_char, usize) {
    if s.is_empty() {
        return (ptr::null(), 0);
    }
    let boxed: Box<[u8]> = s.as_bytes().to_vec().into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8 as *const c_char;
    (ptr, len)
}

unsafe fn free_utf8_bytes(ptr: *const c_char, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: `ptr` and `len` were produced by `alloc_utf8_bytes`.
    let slice_ptr = ptr::slice_from_raw_parts_mut(ptr as *mut u8, len);
    unsafe {
        drop(Box::from_raw(slice_ptr));
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_update_config_batch(
    dataset: *mut c_void,
    keys: *const *const c_char,
    key_lens: *const usize,
    values: *const *const c_char,
    value_lens: *const usize,
    len: usize,
) -> i32 {
    mutation_status(dataset_update_config_batch_inner(
        dataset, keys, key_lens, values, value_lens, len,
    ))
}

fn dataset_update_config_batch_inner(
    dataset: *mut c_void,
    keys: *const *const c_char,
    key_lens: *const usize,
    values: *const *const c_char,
    value_lens: *const usize,
    len: usize,
) -> FfiResult<()> {
    // SAFETY: Caller passes a valid dataset handle created by lance_open_dataset*.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    if len == 0 {
        return Ok(());
    }
    if keys.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "keys is null"));
    }
    if key_lens.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "key_lens is null",
        ));
    }
    if values.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "values is null"));
    }

    // SAFETY: Caller guarantees `keys`, `key_lens`, and `values` have `len` elements.
    let key_ptrs = unsafe { std::slice::from_raw_parts(keys, len) };
    let key_len_slice = unsafe { std::slice::from_raw_parts(key_lens, len) };
    let val_ptrs = unsafe { std::slice::from_raw_parts(values, len) };
    let val_len_slice = if value_lens.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `value_lens` has `len` elements.
        Some(unsafe { std::slice::from_raw_parts(value_lens, len) })
    };

    let mut owned: Vec<(String, Option<String>)> = Vec::with_capacity(len);
    for i in 0..len {
        let key_ptr = key_ptrs[i];
        let key_len = key_len_slice[i];
        // SAFETY: `key_ptr` is valid for `key_len` UTF-8 bytes.
        let key = unsafe { bytes_to_str(key_ptr, key_len, "config key")? };
        if key.is_empty() {
            return Err(FfiError::new(
                ErrorCode::InvalidArgument,
                "config key must be non-empty",
            ));
        }
        let val_ptr = val_ptrs[i];
        let value = if val_ptr.is_null() {
            None
        } else {
            let val_len = val_len_slice
                .ok_or_else(|| FfiError::new(ErrorCode::InvalidArgument, "value_lens is null"))?[i];
            // SAFETY: Non-null `val_ptr` is valid for `val_len` UTF-8 bytes.
            Some(unsafe { bytes_to_str(val_ptr, val_len, "config value")? }.to_string())
        };
        owned.push((key.to_string(), value));
    }

    let mut ds = (*handle.dataset).clone();
    let updates: Vec<(&str, Option<&str>)> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_deref()))
        .collect();
    match runtime::block_on(async { ds.update_config(updates).await }) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetUpdateConfig,
            format!("dataset update_config: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_update_schema_metadata(
    dataset: *mut c_void,
    key: *const c_char,
    value: *const c_char,
) -> i32 {
    mutation_status(dataset_update_schema_metadata_inner(dataset, key, value))
}

fn dataset_update_schema_metadata_inner(
    dataset: *mut c_void,
    key: *const c_char,
    value: *const c_char,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let key = unsafe { cstr_to_str(key, "key")? }.to_string();
    let value = if value.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(value) }
                .to_str()
                .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("value utf8: {err}")))?,
        )
    };

    let mut ds = (*handle.dataset).clone();
    let updates = [(key.as_str(), value)];
    match runtime::block_on(async { ds.update_schema_metadata(updates).await }) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetUpdateSchemaMetadata,
            format!("dataset update_schema_metadata: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_update_field_metadata(
    dataset: *mut c_void,
    field_path: *const c_char,
    key: *const c_char,
    value: *const c_char,
) -> i32 {
    mutation_status(dataset_update_field_metadata_inner(
        dataset, field_path, key, value,
    ))
}

fn dataset_update_field_metadata_inner(
    dataset: *mut c_void,
    field_path: *const c_char,
    key: *const c_char,
    value: *const c_char,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let field_path = unsafe { cstr_to_str(field_path, "field_path")? }.to_string();
    let key = unsafe { cstr_to_str(key, "key")? }.to_string();
    let value = if value.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(value) }
                .to_str()
                .map_err(|err| FfiError::new(ErrorCode::Utf8, format!("value utf8: {err}")))?,
        )
    };

    let mut ds = (*handle.dataset).clone();
    let mut builder = ds.update_field_metadata();
    builder = builder
        .update(field_path.as_str(), [(key.as_str(), value)])
        .map_err(|err| {
            FfiError::new(
                ErrorCode::DatasetUpdateFieldMetadata,
                format!("update_field_metadata: {err}"),
            )
        })?;

    match runtime::block_on(async { builder.await }) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetUpdateFieldMetadata,
            format!("dataset update_field_metadata: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_compact_files(dataset: *mut c_void) -> i32 {
    mutation_status(dataset_compact_files_with_options_inner(dataset, ptr::null(), false).map(drop))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_compact_files_with_options(
    dataset: *mut c_void,
    options_json: *const c_char,
    dry_run: u8,
    out_metrics_json: *mut *const c_char,
) -> i32 {
    // SAFETY: the optional report slot is writable for this call.
    unsafe {
        export_metrics(
            out_metrics_json,
            "compact_files metrics_json",
            ErrorCode::DatasetCompactFiles,
            || dataset_compact_files_with_options_inner(dataset, options_json, dry_run != 0),
        )
    }
}

// Bound the entire report even when one indivisible task spans many fragments.
fn preview_tasks(tasks: &[TaskData], limit: usize) -> (Vec<serde_json::Value>, bool) {
    let mut remaining = limit;
    let mut preview = Vec::new();
    for task in tasks.iter().take(limit) {
        if remaining == 0 {
            break;
        }
        let kind = match task.kind {
            CompactionTaskKind::RewriteFragments => "rewrite_fragments",
            CompactionTaskKind::RepackColumns { .. } => "repack_columns",
        };
        let ids = task
            .fragments
            .iter()
            .take(remaining)
            .map(|f| f.id)
            .collect::<Vec<_>>();
        remaining -= ids.len();
        preview.push(serde_json::json!({
            "kind": kind, "fragment_ids": ids, "fragment_count": task.fragments.len(),
        }));
        if ids.len() < task.fragments.len() {
            return (preview, true);
        }
    }
    let truncated = preview.len() < tasks.len();
    (preview, truncated)
}

fn dataset_compact_files_with_options_inner(
    dataset: *mut c_void,
    options_json: *const c_char,
    bound_dry_run: bool,
) -> FfiResult<impl Serialize> {
    #[derive(Serialize)]
    #[serde(untagged)]
    enum CompactResult {
        Executed(CompactionMetrics),
        Preview(serde_json::Value),
    }
    // SAFETY: the caller keeps the dataset alive for the duration of the call.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let (options, dry_run) = parse_compaction_options_json(options_json)?;
    // A preview has neither registered a write nor acquired a writer ticket.
    if dry_run != bound_dry_run {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "OPTIMIZE dry_run differs from the bound mode",
        ));
    }
    let result = runtime::block_on(async {
        if !dry_run {
            let mut ds = (*handle.dataset).clone();
            return compact_files(&mut ds, options, None)
                .await
                .map(CompactResult::Executed);
        }
        // Match compact_files' index boundary rules as well as its source budgets.
        let planned = DefaultCompactionPlanner::new(options)?
            .with_index_remapper(&DatasetIndexRemapperOptions::default())
            .plan_with_budget(&handle.dataset)
            .await?;
        let (tasks, truncated) = preview_tasks(&planned.plan.tasks, 1000);
        Ok(CompactResult::Preview(serde_json::json!({
            "dry_run": true, "read_version": planned.plan.read_version(),
            "source_budget": planned.source_budget, "tasks": tasks, "tasks_truncated": truncated,
        })))
    });
    match result {
        Ok(Ok(metrics)) => Ok(metrics),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetCompactFiles,
            format!("dataset compact_files: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_cleanup_old_versions(
    dataset: *mut c_void,
    older_than_seconds: i64,
    delete_unverified: u8,
) -> i32 {
    let options = CleanupOldVersionsOptionsInput {
        older_than_seconds: Some(older_than_seconds),
        delete_unverified: delete_unverified != 0,
        ..Default::default()
    };
    mutation_status(dataset_cleanup_old_versions_with_options_struct(dataset, options).map(drop))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_cleanup_old_versions_with_options(
    dataset: *mut c_void,
    options_json: *const c_char,
    out_metrics_json: *mut *const c_char,
) -> i32 {
    // SAFETY: the optional report slot is writable for this call.
    unsafe {
        export_metrics(
            out_metrics_json,
            "cleanup_old_versions metrics_json",
            ErrorCode::DatasetCleanupOldVersions,
            || {
                dataset_cleanup_old_versions_with_options_struct(
                    dataset,
                    parse_cleanup_options_json(options_json)?,
                )
            },
        )
    }
}

fn dataset_cleanup_old_versions_with_options_struct(
    dataset: *mut c_void,
    options: CleanupOldVersionsOptionsInput,
) -> FfiResult<impl Serialize> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ds = &handle.dataset;
    let mut builder = CleanupPolicyBuilder::default()
        .delete_unverified(options.delete_unverified)
        .error_if_tagged_old_versions(options.error_if_tagged_old_versions);
    if options.older_than_seconds.is_some() || options.versions.is_none() {
        builder = builder.before_timestamp(options.cutoff(Utc::now())?);
    }
    if options.retain_n_versions == Some(0) {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "retain_n_versions must be > 0",
        ));
    }
    #[derive(Serialize)]
    #[serde(untagged)]
    enum CleanupResult {
        Removed(CleanupOldVersionsMetricsOutput),
        Preview(serde_json::Value),
    }
    let result = runtime::block_on(async {
        if let Some(versions) = options.versions {
            builder = builder.versions(versions)?;
        }
        if let Some(n) = options.retain_n_versions {
            let n = usize::try_from(n)
                .map_err(|_| lance::Error::invalid_input("retain_n_versions is too large"))?;
            builder = builder.retain_n_versions(ds, n).await?;
        }
        let mut cleanup = ds.cleanup(builder.build());
        if let Some(rate) = options.delete_rate_limit {
            cleanup = cleanup.with_delete_rate_limit(rate)?;
        }
        if let Some(concurrency) = options.delete_concurrency {
            cleanup = cleanup.with_delete_concurrency(concurrency)?;
        }
        if !options.dry_run {
            return Ok::<_, lance::Error>(CleanupResult::Removed(cleanup.execute().await?.into()));
        }
        let preview = cleanup.explain().await?;
        let files = preview.candidate_files.into_iter().map(|file| {
            let kind = match file.kind {
                CleanupFileKind::Manifest => "manifest",
                CleanupFileKind::Data => "data",
                CleanupFileKind::Transaction => "transaction",
                CleanupFileKind::Index => "index",
                CleanupFileKind::Deletion => "deletion",
                CleanupFileKind::TemporaryManifest => "temporary_manifest",
            };
            serde_json::json!({"path": file.path, "kind": kind, "unverified": file.unverified, "size_bytes": file.size_bytes})
        }).collect::<Vec<_>>();
        let branches = preview.referenced_branches.into_iter().map(|branch| {
            serde_json::json!({"name": branch.name, "referenced_version": branch.referenced_version,
                                "cleanup_candidate": branch.cleanup_candidate})
        }).collect::<Vec<_>>();
        Ok(CleanupResult::Preview(serde_json::json!({
            "dry_run": true, "read_version": preview.read_version,
            "stats": CleanupOldVersionsMetricsOutput::from(preview.stats),
            "candidate_files": files, "candidate_files_truncated": preview.candidate_files_truncated,
            "candidate_file_limit": preview.candidate_file_limit,
            "referenced_branches": branches, "warnings": preview.warnings
        })))
    });
    match result {
        Ok(Ok(metrics)) => Ok(metrics),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetCleanupOldVersions,
            format!("dataset cleanup_old_versions: {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[repr(C)]
pub struct LanceConfigEntry {
    key: *const c_char,
    key_len: usize,
    value: *const c_char,
    value_len: usize,
}

// An entry owns both buffers while the list is being assembled and after
// publication. This also covers failure between the two allocations.
impl Drop for LanceConfigEntry {
    fn drop(&mut self) {
        // SAFETY: each field is empty or came from alloc_utf8_bytes.
        unsafe {
            free_utf8_bytes(self.key, self.key_len);
            free_utf8_bytes(self.value, self.value_len);
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_config_entries(
    dataset: *mut c_void,
    out_entries: *mut *mut LanceConfigEntry,
    out_len: *mut usize,
) -> i32 {
    if !out_entries.is_null() {
        // SAFETY: Caller provides a valid writable pointer for out_entries.
        unsafe {
            ptr::write_unaligned(out_entries, ptr::null_mut());
        }
    }
    if !out_len.is_null() {
        // SAFETY: Caller provides a valid writable pointer for out_len.
        unsafe {
            ptr::write_unaligned(out_len, 0);
        }
    }
    match dataset_list_config_entries_inner(dataset, out_entries, out_len) {
        Ok(entries) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            if !entries.is_empty() {
                let len = entries.len();
                // SAFETY: both outputs were checked and initialized empty.
                unsafe {
                    ptr::write_unaligned(out_entries, Box::into_raw(entries).cast());
                    ptr::write_unaligned(out_len, len);
                }
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

fn dataset_list_config_entries_inner(
    dataset: *mut c_void,
    out_entries: *mut *mut LanceConfigEntry,
    out_len: *mut usize,
) -> FfiResult<Box<[LanceConfigEntry]>> {
    if out_entries.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_entries is null",
        ));
    }
    if out_len.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "out_len is null"));
    }

    // SAFETY: Caller passes a valid dataset handle created by lance_open_dataset*.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let mut pairs: Vec<(&str, &str)> = handle
        .dataset
        .config()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let mut entries = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let (key, key_len) = alloc_utf8_bytes(k);
        let mut entry = LanceConfigEntry {
            key,
            key_len,
            value: ptr::null(),
            value_len: 0,
        };
        #[cfg(lance_ffi_fault)]
        if entries.is_empty() {
            super::fault::hit(2);
        }
        (entry.value, entry.value_len) = alloc_utf8_bytes(v);
        entries.push(entry);
    }
    Ok(entries.into_boxed_slice())
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_config_entries(ptr: *mut LanceConfigEntry, len: usize) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` and `len` were produced by `lance_dataset_list_config_entries`.
    unsafe { drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len))) };
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_get_table_metadata(
    dataset: *mut c_void,
    key: *const c_char,
    out_len: *mut usize,
) -> *const c_char {
    match dataset_get_table_metadata_inner(dataset, key, out_len) {
        Ok(value) => {
            clear_last_error();
            value
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            std::ptr::null()
        }
    }
}

fn dataset_get_table_metadata_inner(
    dataset: *mut c_void,
    key: *const c_char,
    out_len: *mut usize,
) -> FfiResult<*const c_char> {
    if out_len.is_null() {
        return Err(FfiError::new(ErrorCode::InvalidArgument, "out_len is null"));
    }
    // SAFETY: The caller provides a writable length slot.
    unsafe { ptr::write_unaligned(out_len, 0) };
    // SAFETY: The caller provides a live dataset handle.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    // SAFETY: The caller keeps the NUL-terminated key valid for this call.
    let key = unsafe { cstr_to_str(key, "key")? };
    let Some(value) = handle.dataset.metadata().get(key) else {
        return Ok(ptr::null());
    };
    // SAFETY: The caller provides a writable length slot.
    unsafe { ptr::write_unaligned(out_len, value.len()) };
    // The handle owns the value. A present but empty value is still non-null.
    Ok(value.as_ptr().cast())
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_schema_metadata(dataset: *mut c_void) -> *const c_char {
    match dataset_list_schema_metadata_inner(dataset) {
        Ok(s) => {
            clear_last_error();
            to_c_string(s).into_raw()
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            std::ptr::null()
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_field_metadata(
    dataset: *mut c_void,
    field_path: *const c_char,
) -> *const c_char {
    match dataset_list_field_metadata_inner(dataset, field_path) {
        Ok(s) => {
            clear_last_error();
            to_c_string(s).into_raw()
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            std::ptr::null()
        }
    }
}

fn dataset_list_field_metadata_inner(
    dataset: *mut c_void,
    field_path: *const c_char,
) -> FfiResult<String> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ds = (*handle.dataset).clone();
    let field_path = unsafe { cstr_to_str(field_path, "field_path")? };

    let field = ds.schema().field(field_path).ok_or_else(|| {
        FfiError::new(
            ErrorCode::DatasetListKeyValues,
            format!("field not found: '{field_path}'"),
        )
    })?;
    let mut out = String::new();
    for (k, v) in field.metadata.iter() {
        out.push_str(k);
        out.push('\t');
        out.push_str(v);
        out.push('\n');
    }
    Ok(out)
}

fn dataset_list_schema_metadata_inner(dataset: *mut c_void) -> FfiResult<String> {
    // SAFETY: the caller provides a live dataset handle.
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let mut out = String::new();
    for (k, v) in handle.dataset.schema().metadata.iter() {
        out.push_str(k);
        out.push('\t');
        out.push_str(v);
        out.push('\n');
    }
    Ok(out)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_list_indices(dataset: *mut c_void) -> *const c_char {
    match dataset_list_indices_inner(dataset) {
        Ok(s) => {
            clear_last_error();
            to_c_string(s).into_raw()
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            std::ptr::null()
        }
    }
}

fn dataset_list_indices_inner(dataset: *mut c_void) -> FfiResult<String> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let ds = (*handle.dataset).clone();

    let indices = match runtime::block_on(ds.load_indices()) {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            return Err(FfiError::new(
                ErrorCode::DatasetListIndices,
                format!("dataset load_indices: {err}"),
            ))
        }
        Err(err) => return Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    };

    let schema = ds.schema();
    let mut out = String::new();
    for idx in indices.iter() {
        out.push_str(&idx.name);
        out.push('\t');
        let cols = idx
            .fields
            .iter()
            .filter_map(|id| schema.field_path(*id).ok())
            .collect::<Vec<_>>()
            .join(",");
        out.push_str(&cols);
        out.push('\n');
    }
    Ok(out)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_dataset_create_scalar_index(
    dataset: *mut c_void,
    column: *const c_char,
    index_name: *const c_char,
    replace: u8,
) -> i32 {
    mutation_status(dataset_create_scalar_index_inner(
        dataset,
        column,
        index_name,
        replace != 0,
    ))
}

fn dataset_create_scalar_index_inner(
    dataset: *mut c_void,
    column: *const c_char,
    index_name: *const c_char,
    replace: bool,
) -> FfiResult<()> {
    let handle = unsafe { super::util::dataset_handle(dataset)? };
    let column = unsafe { cstr_to_str(column, "column")? };
    let index_name = unsafe { cstr_to_str(index_name, "index_name")? };

    let mut ds = (*handle.dataset).clone();
    let canonical_column = canonicalize_lance_field_path(ds.schema(), column, "index column")?;
    let cols = [canonical_column.as_str()];
    match runtime::block_on(ds.create_index(
        &cols,
        IndexType::Scalar,
        Some(index_name.to_string()),
        &ScalarIndexParams::default(),
        replace,
    )) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(err)) => Err(FfiError::new(
            ErrorCode::DatasetCreateScalarIndex,
            format!("dataset create_index(scalar): {err}"),
        )),
        Err(err) => Err(FfiError::new(ErrorCode::Runtime, format!("runtime: {err}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use std::ffi::CString;

    use crate::error::lance_last_error_code;

    #[test]
    fn sql_auto_cleanup_preserves_a_native_retention_schedule() {
        use crate::ffi::types::DatasetHandle;
        use arrow_array::{Int32Array, RecordBatchIterator};

        let dir = lance_core::utils::tempfile::TempDir::default();
        let uri = dir.path_str();
        let batch =
            RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![1])) as _)]).unwrap();
        let schema = batch.schema();
        let batches = RecordBatchIterator::new([Ok(batch)].into_iter(), schema);
        let mut ds = runtime::block_on(Dataset::write(batches, uri.as_str(), None))
            .unwrap()
            .unwrap();
        runtime::block_on(async {
            ds.update_config([
                ("lance.auto_cleanup.policy_interval", "50"),
                ("lance.auto_cleanup.keep_one.per_interval", "1day"),
                ("lance.auto_cleanup.delete_rate_limit", "17"),
                ("lance.auto_cleanup.delete_concurrency", "1"),
            ])
            .await
        })
        .unwrap()
        .unwrap();
        let version = ds.version_id();
        let config = ds.config().clone();
        let mut handle = DatasetHandle::new(Arc::new(ds));
        let ptr = (&mut handle as *mut DatasetHandle).cast();
        let settings = CString::new(r#"{"interval":1,"older_than":"1h"}"#).unwrap();
        for options in [settings.as_ptr(), ptr::null()] {
            let mut metrics = settings.as_ptr();
            // SAFETY: the dataset and options stay live, and the slot is writable.
            assert_eq!(
                unsafe { lance_dataset_set_auto_cleanup(ptr, options, &mut metrics) },
                -1
            );
            assert!(metrics.is_null());
        }
        let reopened = runtime::block_on(Dataset::open(&uri)).unwrap().unwrap();
        assert_eq!(reopened.version_id(), version);
        assert_eq!(reopened.config(), &config);
    }

    #[test]
    fn sql_auto_cleanup_rejects_non_object_json() {
        use crate::ffi::types::DatasetHandle;
        use arrow_array::{Int32Array, RecordBatchIterator};

        let dir = lance_core::utils::tempfile::TempDir::default();
        let uri = dir.path_str();
        let batch =
            RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![1])) as _)]).unwrap();
        let schema = batch.schema();
        let batches = RecordBatchIterator::new([Ok(batch)].into_iter(), schema);
        let ds = runtime::block_on(Dataset::write(batches, uri.as_str(), None))
            .unwrap()
            .unwrap();
        let version = ds.version_id();
        let config = ds.config().clone();
        let mut handle = DatasetHandle::new(Arc::new(ds));
        let ptr = (&mut handle as *mut DatasetHandle).cast();
        for (json, expected) in [
            ("", "AUTO_CLEANUP requires interval and older_than"),
            ("   ", "AUTO_CLEANUP requires interval and older_than"),
            (r#"[1, "0s"]"#, "AUTO_CLEANUP options must be a JSON object"),
            (
                r#"[1, "0s\u000c"]"#,
                "AUTO_CLEANUP options must be a JSON object",
            ),
            ("[]", "AUTO_CLEANUP options must be a JSON object"),
            ("123", "AUTO_CLEANUP options must be a JSON object"),
            ("null", "AUTO_CLEANUP options must be a JSON object"),
            (r#""text""#, "AUTO_CLEANUP options must be a JSON object"),
            (
                r#"{"interval":1,"older_than":"0s\u000c"}"#,
                "invalid control character in AUTO_CLEANUP older_than",
            ),
            (
                r#"{"interval":1,"older_than":"0s\u000b"}"#,
                "invalid control character in AUTO_CLEANUP older_than",
            ),
            (
                r#"{"interval":1,"older_than":"0s\u0000"}"#,
                "invalid control character in AUTO_CLEANUP older_than",
            ),
        ] {
            let settings = CString::new(json).unwrap();
            let mut metrics = settings.as_ptr();
            // SAFETY: the dataset and options stay live, and the slot is writable.
            assert_eq!(
                unsafe { lance_dataset_set_auto_cleanup(ptr, settings.as_ptr(), &mut metrics) },
                -1
            );
            assert!(metrics.is_null());
            assert_eq!(lance_last_error_code(), ErrorCode::InvalidArgument as i32);
            let msg_ptr = crate::error::lance_last_error_message();
            assert!(!msg_ptr.is_null());
            // SAFETY: lance_last_error_message transfers ownership of a CString.
            let msg = unsafe { CString::from_raw(msg_ptr as *mut c_char) }
                .into_string()
                .unwrap();
            assert!(msg.contains(expected), "{json}: {msg}");
        }
        let reopened = runtime::block_on(Dataset::open(&uri)).unwrap().unwrap();
        assert_eq!(reopened.version_id(), version);
        assert_eq!(reopened.config(), &config);
    }

    #[test]
    fn cleanup_cutoff_defaults_to_fourteen_days_only_without_selectors() {
        let now = Utc.with_ymd_and_hms(2026, 11, 24, 12, 0, 0).unwrap();
        let cutoff = |json| {
            serde_json::from_str::<CleanupOldVersionsOptionsInput>(json)
                .unwrap()
                .cutoff(now)
                .unwrap()
        };
        assert_eq!(
            cutoff("{}"),
            Utc.with_ymd_and_hms(2026, 11, 10, 12, 0, 0).unwrap()
        );
        assert_eq!(cutoff(r#"{"older_than_seconds":0}"#), now);
        assert_eq!(cutoff(r#"{"retain_n_versions":2}"#), now);
    }

    #[test]
    fn maintenance_option_parsers_reject_non_object_json() {
        for json in [
            "[]",
            "[true]",
            "[0, true]",
            r#"[1, "0s"]"#,
            "123",
            "null",
            r#""text""#,
        ] {
            let err = try_compaction_options_from_json(json).unwrap_err();
            assert!(
                err.message
                    .contains("compact_files options must be a JSON object"),
                "compact {json}: {}",
                err.message
            );
            let owned = CString::new(json).unwrap();
            let err = parse_cleanup_options_json(owned.as_ptr()).unwrap_err();
            assert!(
                err.message
                    .contains("cleanup_old_versions options must be a JSON object"),
                "cleanup {json}: {}",
                err.message
            );
        }
    }

    fn try_compaction_options_from_json(json: &str) -> FfiResult<CompactionOptions> {
        let owned = CString::new(json).expect("json holds no interior nul");
        parse_compaction_options_json(owned.as_ptr()).map(|(options, _)| options)
    }

    fn compaction_options_from_json(json: &str) -> CompactionOptions {
        try_compaction_options_from_json(json).expect("options parse")
    }

    #[test]
    fn preview_bounds_fragment_ids_across_tasks() {
        use lance_table::format::Fragment;
        let tasks = [
            TaskData::rewrite_fragments(vec![Fragment::new(1)]),
            TaskData::rewrite_fragments(vec![Fragment::new(2), Fragment::new(3)]),
        ];
        let (preview, truncated) = preview_tasks(&tasks, 2);
        assert!(truncated);
        assert_eq!(preview[1]["fragment_count"], 2);
        assert_eq!(preview[1]["fragment_ids"], serde_json::json!([2]));
        assert!(!preview_tasks(&tasks, 3).1);
        assert!(preview_tasks(&tasks, 1).1);
    }

    #[test]
    fn zero_sizes_and_counts_fall_back_to_lance_defaults() {
        // docs/sql.md spells all three of these as 0 in the OPTIMIZE example.
        let options = compaction_options_from_json(
            r#"{"max_bytes_per_file": 0, "num_threads": 0, "batch_size": 0}"#,
        );
        let defaults = CompactionOptions::default();

        // Some(0) here reaches buffer_unordered(0), which never polls a task.
        assert_eq!(options.num_threads, defaults.num_threads);
        assert_eq!(options.batch_size, defaults.batch_size);
        assert_eq!(options.max_bytes_per_file, defaults.max_bytes_per_file);
    }

    #[test]
    fn positive_sizes_and_counts_are_forwarded() {
        let options = compaction_options_from_json(
            r#"{"target_rows_per_fragment": 1024, "max_rows_per_group": 128,
                "max_bytes_per_file": 4096, "num_threads": 4, "batch_size": 512}"#,
        );

        assert_eq!(options.target_rows_per_fragment, 1024);
        assert_eq!(options.max_rows_per_group, 128);
        assert_eq!(options.max_bytes_per_file, Some(4096));
        assert_eq!(options.num_threads, Some(4));
        assert_eq!(options.batch_size, Some(512));
    }

    #[test]
    fn lance_15_behavior_options_are_forwarded() {
        let options = compaction_options_from_json(
            r#"{
                "max_bytes_per_file": 8192,
                "min_bytes_per_file": 4096,
                "io_buffer_size": 1048576,
                "index_remap_mode": "compact",
                "compaction_mode": "try_binary_copy",
                "binary_copy_read_batch_bytes": 32768,
                "max_source_fragments": 7,
                "max_source_rows": 10000,
                "max_source_bytes": 8000000,
                "source_budget_mode": "soft",
                "excluded_fragment_ids": [1, 3],
                "max_overlays_per_fragment": 0,
                "data_storage_version": "2.2",
                "max_data_files_per_fragment": 2,
                "scope": "all",
                "data_cache_bytes": 65536
            }"#,
        );

        assert_eq!(options.min_bytes_per_file, Some(4096));
        assert_eq!(options.io_buffer_size, Some(1048576));
        assert_eq!(options.index_remap_mode, IndexRemapMode::Compact);
        assert_eq!(options.compaction_mode, Some(CompactionMode::TryBinaryCopy));
        assert_eq!(options.binary_copy_read_batch_bytes, Some(32768));
        assert_eq!(options.max_source_fragments, Some(7));
        assert_eq!(options.max_source_rows, Some(10000));
        assert_eq!(options.max_source_bytes, Some(8000000));
        assert_eq!(options.source_budget_mode, SourceBudgetMode::Soft);
        assert_eq!(options.excluded_fragment_ids, vec![1, 3]);
        assert_eq!(options.max_overlays_per_fragment, Some(0));
        assert_eq!(
            options.data_storage_version,
            Some(lance_file::version::LanceFileVersion::V2_2)
        );
        assert_eq!(options.max_data_files_per_fragment, Some(2));
        assert_eq!(options.scope, CompactionScope::All);
        assert_eq!(options.data_cache_bytes, Some(65536));
    }

    #[test]
    fn overlay_threshold_distinguishes_omitted_null_and_zero() {
        let defaults = compaction_options_from_json("{}");
        assert_eq!(
            defaults.max_overlays_per_fragment,
            CompactionOptions::default().max_overlays_per_fragment
        );
        assert_eq!(
            compaction_options_from_json(r#"{"max_overlays_per_fragment": null}"#)
                .max_overlays_per_fragment,
            None
        );
        assert_eq!(
            compaction_options_from_json(r#"{"max_overlays_per_fragment": 0}"#)
                .max_overlays_per_fragment,
            Some(0)
        );
    }

    #[test]
    fn invalid_lance_15_options_are_rejected() {
        for json in [
            r#"{"index_remap_mode":"invalid"}"#,
            r#"{"compaction_mode":"invalid"}"#,
            r#"{"source_budget_mode":"invalid"}"#,
            r#"{"scope":"invalid"}"#,
            r#"{"data_storage_version":"invalid"}"#,
            r#"{"max_source_fragments":0}"#,
            r#"{"max_source_rows":0}"#,
            r#"{"max_source_bytes":0}"#,
            r#"{"min_bytes_per_file":0}"#,
            r#"{"max_data_files_per_fragment":0}"#,
            r#"{"scope":"repack_columns"}"#,
        ] {
            assert!(
                try_compaction_options_from_json(json).is_err(),
                "expected rejection for {json}"
            );
        }
    }

    fn create_test_dataset(uri: &str) -> *mut c_void {
        use arrow_array::{Int32Array, RecordBatchIterator};
        use lance::dataset::{WriteMode, WriteParams};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
        let params = WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        };
        runtime::block_on(Dataset::write(reader, uri, Some(params)))
            .unwrap()
            .unwrap();

        let c_uri = CString::new(uri).unwrap();
        // SAFETY: `c_uri` is a valid NUL-terminated UTF-8 C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(!handle.is_null());
        handle
    }

    fn list_config_entries(handle: *mut c_void) -> Vec<(String, String)> {
        let mut entries: *mut LanceConfigEntry = ptr::null_mut();
        let mut len: usize = 0;
        // SAFETY: `handle` is valid; `entries` and `len` are valid out pointers.
        let rc = unsafe { lance_dataset_list_config_entries(handle, &mut entries, &mut len) };
        assert_eq!(rc, 0);
        let mut result = Vec::with_capacity(len);
        if len > 0 {
            // SAFETY: `entries` points to `len` initialized `LanceConfigEntry` items.
            let slice = unsafe { std::slice::from_raw_parts(entries, len) };
            for item in slice {
                let k = if item.key_len == 0 {
                    String::new()
                } else {
                    // SAFETY: `item.key` is valid for `item.key_len` UTF-8 bytes.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(item.key.cast::<u8>(), item.key_len) };
                    std::str::from_utf8(bytes).unwrap().to_string()
                };
                let v = if item.value_len == 0 {
                    String::new()
                } else {
                    // SAFETY: `item.value` is valid for `item.value_len` UTF-8 bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(item.value.cast::<u8>(), item.value_len)
                    };
                    std::str::from_utf8(bytes).unwrap().to_string()
                };
                result.push((k, v));
            }
        }
        // SAFETY: `entries` and `len` were returned by `lance_dataset_list_config_entries`.
        unsafe { lance_free_config_entries(entries, len) };
        result
    }

    #[test]
    fn table_metadata_read_preserves_bytes_and_missing_empty_semantics() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        let uri = dir.path_str();
        let handle = create_test_dataset(uri.as_str());
        let key = CString::new("comment").unwrap();

        let mut len = usize::MAX;
        // SAFETY: The dataset and key are live, and len is writable.
        let missing = unsafe { lance_dataset_get_table_metadata(handle, key.as_ptr(), &mut len) };
        assert!(missing.is_null());
        assert_eq!(len, 0);
        assert_eq!(lance_last_error_code(), 0);

        let value = CString::new("orders\ncomment\tstatus").unwrap();
        // SAFETY: The dataset and strings are live for the duration of the call.
        assert_eq!(
            unsafe { lance_dataset_update_table_metadata(handle, key.as_ptr(), value.as_ptr()) },
            0
        );
        // SAFETY: The handle is valid and is no longer used after this call.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };

        let c_uri = CString::new(uri.as_str()).unwrap();
        // SAFETY: `c_uri` is a valid NUL-terminated UTF-8 C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(!handle.is_null());
        len = 0;
        // SAFETY: The dataset, key and output length are live and valid.
        let value_ptr = unsafe { lance_dataset_get_table_metadata(handle, key.as_ptr(), &mut len) };
        assert!(!value_ptr.is_null());
        // SAFETY: The returned bytes are borrowed from the live dataset handle.
        let bytes = unsafe { std::slice::from_raw_parts(value_ptr.cast::<u8>(), len) };
        assert_eq!(bytes, b"orders\ncomment\tstatus");

        let empty = CString::new("").unwrap();
        // SAFETY: The dataset and strings are live for the duration of the call.
        assert_eq!(
            unsafe { lance_dataset_update_table_metadata(handle, key.as_ptr(), empty.as_ptr()) },
            0
        );
        // SAFETY: The handle is valid and is no longer used after this call.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };

        // SAFETY: `c_uri` is a valid NUL-terminated UTF-8 C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(!handle.is_null());
        len = usize::MAX;
        // SAFETY: The dataset, key and output length are live and valid.
        let empty_ptr = unsafe { lance_dataset_get_table_metadata(handle, key.as_ptr(), &mut len) };
        assert!(!empty_ptr.is_null());
        assert_eq!(len, 0);

        // SAFETY: The dataset and key are live. A null value removes the key.
        assert_eq!(
            unsafe { lance_dataset_update_table_metadata(handle, key.as_ptr(), ptr::null()) },
            0
        );
        // SAFETY: The handle is valid and is no longer used after this call.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };

        // SAFETY: `c_uri` is a valid NUL-terminated UTF-8 C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(!handle.is_null());
        len = usize::MAX;
        // SAFETY: The dataset, key and output length are live and valid.
        let deleted = unsafe { lance_dataset_get_table_metadata(handle, key.as_ptr(), &mut len) };
        assert!(deleted.is_null());
        assert_eq!(len, 0);
        assert_eq!(lance_last_error_code(), 0);

        // SAFETY: The dataset and key are live, while the null output length is intentional.
        let invalid =
            unsafe { lance_dataset_get_table_metadata(handle, key.as_ptr(), ptr::null_mut()) };
        assert!(invalid.is_null());
        assert_ne!(lance_last_error_code(), 0);

        // SAFETY: The handle is valid and is no longer used after this call.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
    }

    fn update_config_batch_raw(handle: *mut c_void, updates: &[(&str, Option<&str>)]) -> i32 {
        let key_ptrs: Vec<*const c_char> = updates
            .iter()
            .map(|(k, _)| k.as_ptr().cast::<c_char>())
            .collect();
        let key_lens: Vec<usize> = updates.iter().map(|(k, _)| k.len()).collect();
        let val_ptrs: Vec<*const c_char> = updates
            .iter()
            .map(|(_, v)| match v {
                Some(s) => s.as_ptr().cast::<c_char>(),
                None => ptr::null(),
            })
            .collect();
        let val_lens: Vec<usize> = updates.iter().map(|(_, v)| v.map_or(0, str::len)).collect();
        // SAFETY: All pointers and lengths match `updates.len()`.
        unsafe {
            lance_dataset_update_config_batch(
                handle,
                if key_ptrs.is_empty() {
                    ptr::null()
                } else {
                    key_ptrs.as_ptr()
                },
                if key_lens.is_empty() {
                    ptr::null()
                } else {
                    key_lens.as_ptr()
                },
                if val_ptrs.is_empty() {
                    ptr::null()
                } else {
                    val_ptrs.as_ptr()
                },
                if val_lens.is_empty() {
                    ptr::null()
                } else {
                    val_lens.as_ptr()
                },
                updates.len(),
            )
        }
    }

    #[test]
    fn update_config_batch_merges_resets_and_preserves_special_chars() {
        let dir = std::env::temp_dir().join(format!(
            "lance_duckdb_config_batch_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let uri = dir.join("ds.lance");
        let uri_str = uri.to_str().unwrap();

        let handle = create_test_dataset(uri_str);
        assert!(list_config_entries(handle).is_empty());

        // Seed an unrelated key before the batch update.
        assert_eq!(
            update_config_batch_raw(handle, &[("lance.auto_cleanup.interval", Some("20"))]),
            0
        );

        // Reopen to observe latest version before batch update.
        // SAFETY: Valid handle.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
        let c_uri = CString::new(uri_str).unwrap();
        // SAFETY: Valid C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(!handle.is_null());

        let version_before = runtime::block_on(Dataset::open(uri_str))
            .unwrap()
            .unwrap()
            .version()
            .version;

        // Batch set multiple keys (including tabs, newlines, quotes, empty value,
        // and embedded NUL bytes in both keys and values) in one commit.
        assert_eq!(
            update_config_batch_raw(
                handle,
                &[
                    ("z.special", Some("line1\t\"quoted\"\nline2")),
                    ("lance.compaction.target_rows_per_fragment", Some("1048576")),
                    ("a.empty", Some("")),
                    ("a.prefix", Some("keep")),
                    ("a.prefix\0suffix", Some("before\0after")),
                ],
            ),
            0
        );

        let version_after_set = runtime::block_on(Dataset::open(uri_str))
            .unwrap()
            .unwrap()
            .version()
            .version;
        assert_eq!(version_after_set, version_before + 1);

        // Reopen and verify sorted entries + preserved unrelated key and embedded NULs.
        // SAFETY: Valid handle.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
        // SAFETY: Valid C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert_eq!(
            list_config_entries(handle),
            vec![
                ("a.empty".to_string(), "".to_string()),
                ("a.prefix".to_string(), "keep".to_string()),
                ("a.prefix\0suffix".to_string(), "before\0after".to_string()),
                ("lance.auto_cleanup.interval".to_string(), "20".to_string()),
                (
                    "lance.compaction.target_rows_per_fragment".to_string(),
                    "1048576".to_string()
                ),
                (
                    "z.special".to_string(),
                    "line1\t\"quoted\"\nline2".to_string()
                ),
            ]
        );

        // Reset the embedded-NUL key and compaction key; prefix key and unrelated keys stay intact.
        assert_eq!(
            update_config_batch_raw(
                handle,
                &[
                    ("lance.compaction.target_rows_per_fragment", None),
                    ("a.prefix\0suffix", None),
                ],
            ),
            0
        );

        // SAFETY: Valid handle.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
        // SAFETY: Valid C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert_eq!(
            list_config_entries(handle),
            vec![
                ("a.empty".to_string(), "".to_string()),
                ("a.prefix".to_string(), "keep".to_string()),
                ("lance.auto_cleanup.interval".to_string(), "20".to_string()),
                (
                    "z.special".to_string(),
                    "line1\t\"quoted\"\nline2".to_string()
                ),
            ]
        );

        // Verify entries with embedded NULs written directly by Lance Rust API read back intact.
        {
            let mut ds = runtime::block_on(Dataset::open(uri_str)).unwrap().unwrap();
            runtime::block_on(async {
                ds.update_config([("direct\0key", Some("direct\0val"))])
                    .await
            })
            .unwrap()
            .unwrap();
        }
        // SAFETY: Valid handle.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
        // SAFETY: Valid C string.
        let handle = unsafe { crate::ffi::dataset::lance_open_dataset(c_uri.as_ptr()) };
        assert!(list_config_entries(handle)
            .contains(&("direct\0key".to_string(), "direct\0val".to_string())));

        // Empty batch is a no-op and does not advance dataset version.
        let version_before_noop = runtime::block_on(Dataset::open(uri_str))
            .unwrap()
            .unwrap()
            .version()
            .version;
        assert_eq!(update_config_batch_raw(handle, &[]), 0);
        let version_after_noop = runtime::block_on(Dataset::open(uri_str))
            .unwrap()
            .unwrap()
            .version()
            .version;
        assert_eq!(version_after_noop, version_before_noop);

        // Empty key is rejected.
        assert_eq!(update_config_batch_raw(handle, &[("", Some("v"))]), -1);

        // SAFETY: Valid handle.
        unsafe { crate::ffi::dataset::lance_close_dataset(handle) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
