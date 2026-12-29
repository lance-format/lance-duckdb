use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::datatypes::{Field, Schema};
use datafusion::catalog::TableProvider;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::{cast, Column};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateInputMode, AggregateMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, SendableRecordBatchStream,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::{internal_err, DataFusionError, Result as DFResult};
use datafusion_expr::Expr;
use futures::StreamExt;
use lance::dataset::scanner::FragmentSlice;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_table::format::Fragment;

use crate::error::{clear_last_error, datafusion_error_code, set_last_error, ErrorCode};
use crate::exec_ir::{agg_ir_to_df_expr, output_type_to_arrow, parse_exec_ir_v1, ExecIr};
use crate::runtime;

use super::memory_pool::LanceMemoryPoolCallbacks;
use super::types::{DatasetHandle, SchemaHandle, StreamHandle};
use super::util::{dataset_handle, slice_from_ptr, FfiError, FfiResult};

/// Whole fragments, or one physical row range of a fragment, that a partition scans.
#[derive(Debug)]
struct WorkUnit {
    fragments: Vec<Fragment>,
    /// `None` scans the whole fragments.
    slice: Option<FragmentSlice>,
}

/// The work units of one pushed aggregate, shared by its partitions. Each
/// partition takes the next unit when it finishes one, so a partition that
/// drew a large or slow unit does not leave the others idle.
#[derive(Debug)]
struct WorkQueue {
    units: Vec<WorkUnit>,
    next: AtomicUsize,
}

impl WorkQueue {
    fn take(&self) -> Option<&WorkUnit> {
        self.units.get(self.next.fetch_add(1, Ordering::Relaxed))
    }
}

/// Streams one Lance scan into `tx`: of `unit` when given, else of the whole
/// dataset. Returns false once the consumer is gone or the scan failed.
async fn scan_into(
    dataset: &Arc<lance::Dataset>,
    projection: &Arc<[String]>,
    filter: &Option<Expr>,
    unit: Option<&WorkUnit>,
    batch_readahead: Option<usize>,
    tx: &tokio::sync::mpsc::Sender<DFResult<arrow::array::RecordBatch>>,
) -> DFResult<bool> {
    let mut scan = dataset.scan();
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    scan.project(projection.as_ref())
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    if let Some(filter) = filter {
        scan.filter_expr(filter.clone());
    }
    if let Some(unit) = unit {
        scan.fragment_readahead(super::scan::FRAGMENT_READAHEAD);
        scan.with_fragments(unit.fragments.clone());
        if let Some(slice) = &unit.slice {
            scan.with_fragment_slices(std::slice::from_ref(slice))
                .await
                .map_err(|e| DataFusionError::Execution(e.to_string()))?;
        }
    }
    scan.scan_in_order(false);
    if let Some(batch_readahead) = batch_readahead {
        scan.batch_readahead(batch_readahead);
    }
    let mut stream = scan
        .try_into_stream()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    while let Some(item) = stream.next().await {
        match item {
            Ok(batch) => {
                if tx.send(Ok(batch)).await.is_err() {
                    // Consumer dropped early.
                    return Ok(false);
                }
            }
            Err(err) => {
                let _ = tx
                    .send(Err(DataFusionError::Execution(err.to_string())))
                    .await;
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[derive(Debug)]
struct LanceExecPartition {
    dataset: Arc<lance::Dataset>,
    schema: Arc<Schema>,
    projection: Arc<[String]>,
    filter: Option<Expr>,
    /// The work units this partition shares with the others (see
    /// `split_fragments`); `None` scans the whole dataset with Lance's defaults.
    work: Option<Arc<WorkQueue>>,
    /// This partition's share of Lance's batch decode fan-out.
    batch_readahead: Option<usize>,
}

impl PartitionStream for LanceExecPartition {
    fn schema(&self) -> &arrow::datatypes::SchemaRef {
        &self.schema
    }

    fn execute(&self, ctx: Arc<datafusion::execution::TaskContext>) -> SendableRecordBatchStream {
        let schema = self.schema.clone();
        let handle = match crate::runtime::handle() {
            Ok(h) => h,
            Err(err) => {
                let stream = futures::stream::iter(vec![Err(DataFusionError::Execution(format!(
                    "runtime: {err}"
                )))]);
                let adapter = datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    schema, stream,
                );
                return Box::pin(adapter);
            }
        };

        let mut builder = datafusion::physical_plan::stream::RecordBatchReceiverStream::builder(
            schema.clone(),
            2,
        );
        let tx = builder.tx();
        let dataset = self.dataset.clone();
        let projection = self.projection.clone();
        let filter = self.filter.clone();
        let work = self.work.clone();
        let batch_readahead = self.batch_readahead;

        builder.spawn_on(
            async move {
                let Some(work) = work else {
                    scan_into(&dataset, &projection, &filter, None, batch_readahead, &tx).await?;
                    return Ok(());
                };
                while let Some(unit) = work.take() {
                    if !scan_into(
                        &dataset,
                        &projection,
                        &filter,
                        Some(unit),
                        batch_readahead,
                        &tx,
                    )
                    .await?
                    {
                        break;
                    }
                }
                Ok(())
            },
            &handle,
        );

        let _ = ctx;
        builder.build()
    }
}

#[derive(Debug)]
struct LanceExecTableProvider {
    schema: Arc<Schema>,
    partitions: Vec<Arc<LanceExecPartition>>,
}

#[async_trait::async_trait]
impl TableProvider for LanceExecTableProvider {
    fn schema(&self) -> arrow::datatypes::SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> datafusion::datasource::TableType {
        datafusion::datasource::TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
        let partitions: Vec<Arc<dyn PartitionStream>> = self
            .partitions
            .iter()
            .map(|p| p.clone() as Arc<dyn PartitionStream>)
            .collect();
        Ok(Arc::new(StreamingTableExec::try_new(
            self.schema(),
            partitions,
            projection,
            vec![],
            false,
            limit,
        )?))
    }
}

/// One partition per DuckDB thread, all taking work units from one queue.
///
/// A scan's defaults are sized for the whole machine: it reads several
/// fragments at once and decodes up to one batch per core. Each unit is its own
/// scan of one fragment, as in DuckDB's own scan of the dataset, and decodes
/// the partition's share of the batches, so the partitions together decode
/// about as many batches as one scan would.
fn split_fragments(
    dataset: Arc<lance::Dataset>,
    schema: Arc<Schema>,
    projection: Arc<[String]>,
    filter: Option<Expr>,
    target_partitions: usize,
) -> Vec<Arc<LanceExecPartition>> {
    let units = work_units(
        dataset.fragments(),
        target_partitions,
        super::dataset::supports_fragment_slices(&dataset),
    );
    let n = target_partitions.min(units.len());
    if n <= 1 {
        return vec![Arc::new(LanceExecPartition {
            dataset,
            schema,
            projection,
            filter,
            work: None,
            batch_readahead: None,
        })];
    }
    let batch_readahead = (get_num_compute_intensive_cpus() / n).max(1);
    let work = Arc::new(WorkQueue {
        units,
        next: AtomicUsize::new(0),
    });
    (0..n)
        .map(|_| {
            Arc::new(LanceExecPartition {
                dataset: dataset.clone(),
                schema: schema.clone(),
                projection: projection.clone(),
                filter: filter.clone(),
                work: Some(work.clone()),
                batch_readahead: Some(batch_readahead),
            })
        })
        .collect()
}

/// The work units for `target_partitions` partitions: whole fragments, small
/// ones joined (see `group_fragments`), except that a fragment larger than a
/// slice is split into physical row ranges (see `slice_fragments`) when the
/// storage supports them (`sliceable`). Without the split, fewer fragments than
/// partitions, or one fragment much larger than the rest, would leave
/// partitions idle.
fn work_units(fragments: &[Fragment], target_partitions: usize, sliceable: bool) -> Vec<WorkUnit> {
    let slices = if sliceable {
        slice_fragments(fragments, target_partitions)
    } else {
        None
    };
    let Some(slices) = slices else {
        return group_fragments(fragments, target_partitions);
    };
    // `slice_fragments` lists each fragment's slices in fragment order.
    let mut fragments = fragments.iter().peekable();
    slices
        .into_iter()
        .map(|slice| {
            while fragments
                .peek()
                .is_some_and(|f| f.id != u64::from(slice.fragment_id))
            {
                fragments.next();
            }
            let fragment = (*fragments.peek().expect("a slice of a listed fragment")).clone();
            let whole = slice.row_offset == 0
                && fragment.physical_rows.map(|rows| rows as u64) == Some(slice.row_count);
            WorkUnit {
                fragments: vec![fragment],
                slice: (!whole).then_some(slice),
            }
        })
        .collect()
}

/// Joins neighbouring small fragments into units of up to a slice's rows, as
/// DuckDB's own scan of the dataset does: one scan reads ahead across its
/// fragments, while a partition waits for each round trip of a scan of a
/// single one. Fragments of unknown size stay on their own.
fn group_fragments(fragments: &[Fragment], target_partitions: usize) -> Vec<WorkUnit> {
    let rows = |fragment: &Fragment| fragment.physical_rows.map(|rows| rows as u64);
    let total: u64 = fragments.iter().filter_map(rows).sum();
    let target_units = (target_partitions as u64 * SLICES_PER_PARTITION).max(1);
    let group_rows = MIN_SLICE_ROWS.min(total / target_units);
    let mut units: Vec<WorkUnit> = Vec::new();
    let mut unit_rows = None;
    for fragment in fragments {
        let joined = unit_rows
            .zip(rows(fragment))
            .map(|(unit, rows)| unit + rows)
            .filter(|joined| *joined <= group_rows);
        match units.last_mut() {
            Some(unit) if joined.is_some() => {
                unit.fragments.push(fragment.clone());
                unit_rows = joined;
            }
            _ => {
                units.push(WorkUnit {
                    fragments: vec![fragment.clone()],
                    slice: None,
                });
                unit_rows = rows(fragment);
            }
        }
    }
    units
}

/// Smallest slice, and slices per partition, as DuckDB's own scan of the
/// dataset uses (`LANCE_MIN_SLICE_ROWS`, `LANCE_SLICES_PER_THREAD`).
const MIN_SLICE_ROWS: u64 = 131_072;
const SLICES_PER_PARTITION: u64 = 2;

/// Splits fragments into physical row ranges for `target_partitions`
/// partitions, as DuckDB's own scan of the dataset splits them into tasks.
/// Lance intersects each range with the fragment's deletion vector. Returns
/// `None` when a fragment's physical row count is unknown (legacy metadata) or
/// when splitting yields no more units than whole fragments.
fn slice_fragments(fragments: &[Fragment], target_partitions: usize) -> Option<Vec<FragmentSlice>> {
    let mut sizes = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        let id = u32::try_from(fragment.id).ok()?;
        sizes.push((id, fragment.physical_rows? as u64));
    }
    let total: u64 = sizes.iter().map(|(_, rows)| rows).sum();
    let target_slices = target_partitions as u64 * SLICES_PER_PARTITION;
    let slice_rows = MIN_SLICE_ROWS.max(total.div_ceil(target_slices.max(1)));
    let mut slices = Vec::new();
    for (fragment_id, rows) in sizes {
        let mut row_offset = 0;
        loop {
            let row_count = slice_rows.min(rows - row_offset);
            slices.push(FragmentSlice {
                fragment_id,
                row_offset,
                row_count,
            });
            row_offset += row_count;
            if row_offset >= rows {
                break;
            }
        }
    }
    (slices.len() > fragments.len()).then_some(slices)
}

fn projected_schema(handle: &DatasetHandle, projection: &[String]) -> Result<Arc<Schema>, String> {
    let base_schema = handle.read_schema.as_ref();
    let mut fields = Vec::with_capacity(projection.len());
    for name in projection.iter() {
        let idx = base_schema
            .index_of(name)
            .map_err(|_| format!("projection column not found: {name}"))?;
        let field = base_schema.field(idx);
        fields.push(Field::new(
            field.name(),
            field.data_type().clone(),
            field.is_nullable(),
        ));
    }
    Ok(Arc::new(Schema::new(fields)))
}

/// Plans the first phase of the aggregation: per input partition, each group's
/// aggregates over the rows of that partition, cast to the types the IR asks
/// for. DuckDB combines these partial aggregates, so its own aggregate holds the
/// groups and spills them within DuckDB's memory limit and temp directory
/// settings.
///
/// DataFusion's partial aggregation does not spill. When its memory reservation
/// fails it emits the groups it holds, and when most rows form their own
/// group it stops grouping and passes rows through as partial aggregates
/// (`skip_partial_aggregation_probe_*`), so its memory use stays bounded.
async fn build_exec_plan(
    handle: &DatasetHandle,
    exec_ir: &[u8],
    ctx: &SessionContext,
    threads: usize,
) -> Result<Arc<dyn ExecutionPlan>, String> {
    let exec_ir = parse_exec_ir_v1(exec_ir).map_err(|e| format!("exec_ir parse: {e}"))?;

    let filter = if exec_ir.filter_ir.is_empty() {
        None
    } else {
        Some(
            crate::filter_ir::parse_filter_ir(&exec_ir.filter_ir)
                .map_err(|e| format!("filter_ir parse: {e}"))?,
        )
    };

    let projection: Arc<[String]> = exec_ir.scan_projection.clone().into();
    let schema = projected_schema(handle, projection.as_ref())?;

    let target_partitions = if threads > 0 {
        threads
    } else {
        ctx.copied_config().target_partitions()
    };
    let partitions = split_fragments(
        handle.dataset.clone(),
        schema.clone(),
        projection,
        filter,
        target_partitions,
    );

    let provider = LanceExecTableProvider {
        schema: schema.clone(),
        partitions,
    };

    ctx.register_table("t", Arc::new(provider))
        .map_err(|e| e.to_string())?;
    let df = ctx.table("t").await.map_err(|e| e.to_string())?;

    let group_exprs = exec_ir
        .groups
        .iter()
        .map(|g| crate::exec_ir::expr_ir_to_df_expr(&g.expr).map(|e| e.alias(&g.output_name)))
        .collect::<Result<Vec<_>, _>>()?;

    let agg_exprs = exec_ir
        .aggs
        .iter()
        .map(agg_ir_to_df_expr)
        .collect::<Result<Vec<_>, _>>()?;

    let plan = df
        .aggregate(group_exprs, agg_exprs)
        .map_err(|e| e.to_string())?
        .create_physical_plan()
        .await
        .map_err(|e| e.to_string())?;
    let partial = partial_aggregate(&plan).map_err(|e| e.to_string())?;
    cast_outputs(partial, &exec_ir)
}

/// The aggregation that reads the scan, run as DataFusion's partial
/// aggregation. The planner places it at the bottom of the aggregate stages, or
/// plans a single stage (`Single*`) when one partition suffices; the stages
/// above it would complete the groups inside DataFusion.
fn partial_aggregate(plan: &Arc<dyn ExecutionPlan>) -> DFResult<Arc<dyn ExecutionPlan>> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        if aggregate.mode().input_mode() == AggregateInputMode::Raw {
            if *aggregate.mode() == AggregateMode::Partial {
                return Ok(Arc::clone(plan));
            }
            return Ok(Arc::new(AggregateExec::try_new(
                AggregateMode::Partial,
                aggregate.group_expr().clone(),
                aggregate.aggr_expr().to_vec(),
                aggregate.filter_expr().to_vec(),
                Arc::clone(aggregate.input()),
                aggregate.input_schema(),
            )?));
        }
    }
    match plan.children().as_slice() {
        [child] => partial_aggregate(child),
        _ => internal_err!("exec plan has no aggregation over its scan"),
    }
}

/// Names the partial aggregation's columns as the IR does and casts them to the
/// IR's output types. Each supported aggregate (SUM, COUNT, MIN, MAX) has one
/// state column of its result type, so this matches the types of its result.
fn cast_outputs(
    plan: Arc<dyn ExecutionPlan>,
    exec_ir: &ExecIr,
) -> Result<Arc<dyn ExecutionPlan>, String> {
    let schema = plan.schema();
    let outputs = exec_ir
        .groups
        .iter()
        .map(|g| (&g.output_name, &g.output_type))
        .chain(
            exec_ir
                .aggs
                .iter()
                .map(|a| (&a.output_name, &a.output_type)),
        )
        .collect::<Vec<_>>();
    if schema.fields().len() != outputs.len() {
        return Err(format!(
            "partial aggregation returns {} columns for {} outputs",
            schema.fields().len(),
            outputs.len()
        ));
    }
    let exprs = outputs
        .into_iter()
        .enumerate()
        .map(|(i, (name, hint))| {
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(i).name(), i));
            let expr =
                cast(column, &schema, output_type_to_arrow(hint)?).map_err(|e| e.to_string())?;
            Ok((expr, name.clone()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Arc::new(
        ProjectionExec::try_new(exprs, plan).map_err(|e| e.to_string())?,
    ))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_get_exec_schema(
    dataset: *mut c_void,
    exec_ir: *const u8,
    exec_ir_len: usize,
) -> *mut c_void {
    match get_exec_schema_inner(dataset, exec_ir, exec_ir_len) {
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

fn get_exec_schema_inner(
    dataset: *mut c_void,
    exec_ir: *const u8,
    exec_ir_len: usize,
) -> FfiResult<SchemaHandle> {
    let handle = unsafe { dataset_handle(dataset)? };
    let bytes = unsafe { slice_from_ptr(exec_ir, exec_ir_len, "exec_ir")? };

    let schema_res = runtime::block_on(async {
        let plan = build_exec_plan(handle, bytes, &SessionContext::new(), 0).await?;
        Ok::<_, String>(plan.schema())
    })
    .map_err(|e| FfiError::new(ErrorCode::Exec, format!("runtime: {e}")))?;

    let schema =
        schema_res.map_err(|e| FfiError::new(ErrorCode::Exec, format!("exec validate: {e}")))?;
    Ok(Arc::new(Schema::new(schema.fields().clone())))
}

/// The session an exec plan runs in: DuckDB's memory pool and thread budget.
fn exec_session(pool: Arc<dyn MemoryPool>, threads: usize) -> DFResult<SessionContext> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        // DataFusion spill files cannot participate in DuckDB's shared temp
        // quota or encryption policy. The partial aggregation never spills, and
        // operators that would (repartitioning) are left out of the plan.
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()?;
    // One partial aggregation per scan partition, as many as DuckDB threads.
    // Round-robin repartitioning would run more, and its buffers spill under
    // memory pressure.
    let mut config = SessionConfig::new()
        .with_target_partitions(threads.max(1))
        .with_round_robin_repartition(false);
    // The partial aggregation's state is capped below memory_limit (see the
    // pool's try_grow). The migrated partial streams (DataFusion's default)
    // hand back even a single group when refused; the fallback grouped stream
    // needs two or more, so a single wide group would fail there.
    config.options_mut().execution.enable_migration_aggregate = true;
    Ok(SessionContext::new_with_config_rt(config, runtime))
}

#[repr(C)]
#[derive(Debug)]
pub struct LanceExecContext {
    pub threads: u32,
    pub memory_pool: LanceMemoryPoolCallbacks,
}

/// A planned exec IR. Each output partition is a partial aggregation over one
/// scan partition, so DuckDB threads read the partitions concurrently.
pub struct ExecPlanHandle {
    plan: Arc<dyn ExecutionPlan>,
    task_ctx: Arc<TaskContext>,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_create_exec_plan(
    dataset: *mut c_void,
    exec_ir: *const u8,
    exec_ir_len: usize,
    exec_ctx: *const LanceExecContext,
) -> *mut c_void {
    match create_exec_plan_inner(dataset, exec_ir, exec_ir_len, exec_ctx) {
        Ok(plan) => {
            clear_last_error();
            Box::into_raw(Box::new(plan)) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

fn create_exec_plan_inner(
    dataset: *mut c_void,
    exec_ir: *const u8,
    exec_ir_len: usize,
    exec_ctx: *const LanceExecContext,
) -> FfiResult<ExecPlanHandle> {
    if exec_ctx.is_null() {
        return Err(FfiError::new(ErrorCode::Exec, "missing exec context"));
    }
    // SAFETY: The caller transfers ownership of the callbacks on every return
    // path. Copy them before any fallible operation; do not retain the stack
    // context. The caller must not use or release the pool after this call.
    let exec_ctx = unsafe { ptr::read(exec_ctx) };
    let pool = Arc::new(exec_ctx.memory_pool);
    #[cfg(lance_ffi_fault)]
    super::fault::hit(2);
    let handle = unsafe { dataset_handle(dataset)? };
    let bytes = unsafe { slice_from_ptr(exec_ir, exec_ir_len, "exec_ir")? };

    let ctx = exec_session(pool, exec_ctx.threads as usize)
        .map_err(|e| FfiError::new(ErrorCode::Exec, e.to_string()))?;
    let plan = runtime::block_on(build_exec_plan(
        handle,
        bytes,
        &ctx,
        exec_ctx.threads as usize,
    ))
    .map_err(|e| FfiError::new(ErrorCode::Exec, format!("runtime: {e}")))?
    .map_err(|e| FfiError::new(ErrorCode::Exec, format!("exec plan: {e}")))?;
    Ok(ExecPlanHandle {
        plan,
        task_ctx: ctx.task_ctx(),
    })
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_exec_plan_partition_count(plan: *mut c_void) -> usize {
    let count = if plan.is_null() {
        0
    } else {
        // SAFETY: a non-null plan is live for the duration of this call.
        let plan = unsafe { &*(plan as *const ExecPlanHandle) };
        plan.plan.output_partitioning().partition_count()
    };
    clear_last_error();
    #[cfg(lance_ffi_fault)]
    super::fault::hit(3);
    count
}

/// A stream over one output partition. Streams keep what they read alive, so
/// they may outlive the plan handle.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_exec_plan_execute(
    plan: *mut c_void,
    partition: usize,
) -> *mut c_void {
    if plan.is_null() {
        set_last_error(ErrorCode::Exec, "missing exec plan");
        return ptr::null_mut();
    }
    let plan = unsafe { &*(plan as *const ExecPlanHandle) };
    let stream = runtime::handle()
        .map_err(|e| FfiError::new(ErrorCode::Exec, format!("runtime: {e}")))
        .and_then(|handle| {
            // Partition streams spawn their scan on the runtime.
            let _guard = handle.enter();
            plan.plan
                .execute(partition, Arc::clone(&plan.task_ctx))
                .map_err(|e| {
                    FfiError::new(
                        datafusion_error_code(&e, ErrorCode::Exec),
                        format!("exec stream: {e}"),
                    )
                })
        })
        .and_then(|stream| {
            crate::datafusion_stream::DataFusionStream::try_new(stream)
                .map_err(|e| FfiError::new(ErrorCode::Exec, format!("runtime: {e}")))
        });
    match stream {
        Ok(stream) => {
            clear_last_error();
            Box::into_raw(Box::new(StreamHandle::DataFusion(stream))) as *mut c_void
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_exec_plan(plan: *mut c_void) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan as *mut ExecPlanHandle) });
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow::array::{Array, Float64Array, Int64Array, RecordBatch, RecordBatchIterator};
    use arrow::datatypes::DataType;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use lance::dataset::{Dataset, WriteParams};

    use super::*;

    /// `rows` rows over `groups` groups: g = i % groups, v = 1.0.
    fn write_dataset(uri: &str, rows: i64, groups: i64) -> DatasetHandle {
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Int64, false),
            Field::new("v", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values((0..rows).map(|i| i % groups))),
                Arc::new(Float64Array::from(vec![1.0; rows as usize])),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let params = WriteParams {
            max_rows_per_file: (rows / 4) as usize,
            ..Default::default()
        };
        let dataset = runtime::block_on(Dataset::write(reader, uri, Some(params)))
            .unwrap()
            .unwrap();
        DatasetHandle::new(Arc::new(dataset))
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_column_ref(out: &mut Vec<u8>, name: &str) {
        out.push(1);
        write_str(out, name);
    }

    /// `SELECT g, sum(v) AS s, count(*) AS n GROUP BY g` as ExecIR version 5.
    fn sum_count_by_g() -> Vec<u8> {
        let mut out = b"LEX1".to_vec();
        for value in [5u32, 0, 0, 2] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        write_str(&mut out, "g");
        write_str(&mut out, "v");
        out.extend_from_slice(&1u32.to_le_bytes());
        write_str(&mut out, "g");
        write_column_ref(&mut out, "g");
        out.push(2); // BIGINT
        out.extend_from_slice(&2u32.to_le_bytes());
        out.push(1); // SUM
        write_str(&mut out, "s");
        out.extend_from_slice(&1u32.to_le_bytes());
        write_column_ref(&mut out, "v");
        out.push(3); // DOUBLE
        out.push(3); // COUNT(*)
        write_str(&mut out, "n");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(2); // BIGINT
        out
    }

    fn plan(handle: &DatasetHandle, pool_bytes: usize) -> (SessionContext, Arc<dyn ExecutionPlan>) {
        let ctx = exec_session(Arc::new(GreedyMemoryPool::new(pool_bytes)), 2).unwrap();
        let plan = runtime::block_on(build_exec_plan(handle, &sum_count_by_g(), &ctx, 2))
            .unwrap()
            .unwrap();
        (ctx, plan)
    }

    fn aggregate_modes(plan: &Arc<dyn ExecutionPlan>, modes: &mut Vec<AggregateMode>) {
        if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
            modes.push(*aggregate.mode());
        }
        for child in plan.children() {
            aggregate_modes(child, modes);
        }
    }

    #[test]
    fn exec_pool_lives_until_last_stream_and_releases_on_parse_error() {
        use std::ffi::c_char;
        use std::mem::ManuallyDrop;
        use std::sync::mpsc::{channel, Sender, TryRecvError};
        use std::time::Duration;

        use crate::error::lance_last_error_code;
        use crate::ffi::arrow_export::lance_free_batch;
        use crate::ffi::stream::{lance_close_stream, lance_stream_next};

        extern "C" fn resize(_: *mut c_void, _: usize) {}
        extern "C" fn try_grow(_: *mut c_void, _: usize, _: u8, _: *mut c_char, _: usize) -> i32 {
            0
        }
        extern "C" fn reserved(_: *mut c_void) -> usize {
            0
        }
        extern "C" fn limit(_: *mut c_void) -> usize {
            1 << 30
        }
        unsafe extern "C" fn release(pool: *mut c_void) {
            // SAFETY: every pool transfers one boxed sender to the callback table.
            let sender = unsafe { Box::from_raw(pool.cast::<Sender<()>>()) };
            let _ = sender.send(());
        }

        let dir = lance_core::utils::tempfile::TempDir::default();
        let mut handle = write_dataset(&dir.path_str(), 100, 10);
        let dataset = ptr::from_mut(&mut handle).cast();
        set_last_error(ErrorCode::Runtime, "stale");
        // SAFETY: a null plan is a valid zero-partition query.
        let partitions = unsafe { lance_exec_plan_partition_count(ptr::null_mut()) };
        assert_eq!((partitions, lance_last_error_code()), (0, 0));

        let valid = sum_count_by_g();
        for ir in [&[0][..], valid.as_slice()] {
            let (sender, released) = channel::<()>();
            let context = ManuallyDrop::new(LanceExecContext {
                threads: 1,
                memory_pool: LanceMemoryPoolCallbacks {
                    pool: Box::into_raw(Box::new(sender)).cast(),
                    grow: resize,
                    shrink: resize,
                    try_grow,
                    reserved,
                    memory_limit: limit,
                    release,
                },
            });
            // SAFETY: the dataset and bytes remain live. The call takes ownership
            // of the callbacks, and each successful handle is returned once.
            unsafe {
                let plan = lance_create_exec_plan(dataset, ir.as_ptr(), ir.len(), &*context);
                if ir == [0] {
                    assert!(plan.is_null());
                    assert_eq!(lance_last_error_code(), ErrorCode::Exec as i32);
                } else {
                    assert!(!plan.is_null());
                    assert!(lance_exec_plan_partition_count(plan) > 0);
                    assert_eq!(lance_last_error_code(), 0);
                    let stream = lance_exec_plan_execute(plan, 0);
                    assert!(!stream.is_null());
                    lance_free_exec_plan(plan);
                    assert_eq!(released.try_recv(), Err(TryRecvError::Empty));
                    let mut batch = ptr::null_mut();
                    assert_eq!(lance_stream_next(stream, &mut batch), 0);
                    assert!(!batch.is_null());
                    lance_free_batch(batch);
                    assert_eq!(lance_stream_next(stream, &mut batch), 1);
                    assert!(batch.is_null());
                    lance_close_stream(stream);
                }
            }
            // A runtime worker may release the last reference.
            released.recv_timeout(Duration::from_secs(10)).unwrap();
            assert!(released.try_recv().is_err());
        }
    }

    #[test]
    fn exec_plan_returns_partial_aggregates_in_the_requested_types() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        let handle = write_dataset(&dir.path_str(), 1_000, 10);
        let (_, plan) = plan(&handle, usize::MAX);

        let mut modes = Vec::new();
        aggregate_modes(&plan, &mut modes);
        assert_eq!(modes, vec![AggregateMode::Partial]);
        let schema = plan.schema();
        let fields = schema
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            fields,
            vec![
                ("g", DataType::Int64),
                ("s", DataType::Float64),
                ("n", DataType::Int64),
            ]
        );
    }

    fn fragment(id: u64, physical_rows: Option<usize>) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment.physical_rows = physical_rows;
        fragment
    }

    /// Slices cover each fragment's physical rows exactly once, in order.
    fn assert_covers(fragments: &[Fragment], slices: &[FragmentSlice]) {
        for f in fragments {
            let mut next = 0;
            for s in slices.iter().filter(|s| u64::from(s.fragment_id) == f.id) {
                assert_eq!(s.row_offset, next, "gap or overlap in fragment {}", f.id);
                next += s.row_count;
            }
            assert_eq!(
                next,
                f.physical_rows.unwrap() as u64,
                "fragment {} not covered",
                f.id
            );
        }
    }

    #[test]
    fn slices_cover_every_row_once() {
        let fragments = [
            fragment(3, Some(1_000_000)),
            fragment(7, Some(300_001)),
            fragment(9, Some(0)),
        ];
        let slices = slice_fragments(&fragments, 8).unwrap();
        assert_covers(&fragments, &slices);
        // 1,300,001 rows over 16 slices: slices of max(131072, 81251) rows.
        assert!(slices.iter().all(|s| s.row_count <= MIN_SLICE_ROWS));
        assert_eq!(slices.len(), 8 + 3 + 1);
    }

    #[test]
    fn one_large_fragment_gives_two_slices_per_partition() {
        let fragments = [fragment(0, Some(60_000_000))];
        let slices = slice_fragments(&fragments, 12).unwrap();
        assert_covers(&fragments, &slices);
        assert_eq!(slices.len(), 24);
    }

    #[test]
    fn keeps_whole_fragments_when_slicing_does_not_help_or_rows_are_unknown() {
        // Fragments already smaller than a slice.
        let small = [fragment(0, Some(100_000)), fragment(1, Some(100_000))];
        assert!(slice_fragments(&small, 8).is_none());
        // Legacy metadata without a physical row count.
        let legacy = [fragment(0, Some(1_000_000)), fragment(1, None)];
        assert!(slice_fragments(&legacy, 8).is_none());
    }

    #[test]
    fn work_units_split_only_large_fragments_and_keep_their_order() {
        // One large fragment among small ones, as after appends.
        let fragments = [
            fragment(4, Some(100_000)),
            fragment(5, Some(3_000_000)),
            fragment(8, Some(50_000)),
        ];
        let units = work_units(&fragments, 4, true);
        let ids: Vec<u64> = units.iter().map(|u| u.fragments[0].id).collect();
        // 3,150,000 rows over 8 slices: slices of 393,750 rows.
        assert_eq!(ids, [4, 5, 5, 5, 5, 5, 5, 5, 5, 8]);
        assert!(units[0].slice.is_none() && units[9].slice.is_none());
        let slices: Vec<FragmentSlice> = units.iter().filter_map(|u| u.slice).collect();
        assert_covers(&fragments[1..2], &slices);
        // Nothing to split: whole fragments.
        let even = [fragment(0, Some(100_000)), fragment(1, Some(100_000))];
        assert!(work_units(&even, 4, true).iter().all(|u| u.slice.is_none()));
        // Legacy (V1) storage: whole fragments.
        assert!(work_units(&fragments, 4, false)
            .iter()
            .all(|u| u.slice.is_none()));
    }

    #[test]
    fn work_units_join_small_neighbours() {
        let ids = |units: Vec<WorkUnit>| -> Vec<Vec<u64>> {
            units
                .iter()
                .map(|u| u.fragments.iter().map(|f| f.id).collect())
                .collect()
        };
        // 1,000,000 rows over 2 partitions: up to 131,072 rows a unit.
        let small: Vec<_> = (0..100).map(|id| fragment(id, Some(10_000))).collect();
        let units = ids(work_units(&small, 2, true));
        assert_eq!(units.len(), 8);
        assert_eq!(units[0], (0..13).collect::<Vec<u64>>());
        assert_eq!(units.concat(), (0..100).collect::<Vec<u64>>());
        // More partitions than that need smaller units, down to one fragment.
        assert_eq!(ids(work_units(&small, 25, true)).len(), 50);
        assert_eq!(ids(work_units(&small, 64, true)).len(), 100);
        // Large fragments and fragments of unknown size stay on their own.
        let mixed = [
            fragment(0, Some(60_000)),
            fragment(1, Some(60_000)),
            fragment(2, Some(130_000)),
            fragment(3, None),
            fragment(4, Some(1_000)),
        ];
        assert_eq!(
            ids(work_units(&mixed, 1, true)),
            [vec![0, 1], vec![2], vec![3], vec![4]]
        );
    }

    /// Lance rejects physical row ranges on legacy (V1) storage, so a large V1
    /// fragment stays one work unit and still aggregates on several threads.
    #[test]
    fn legacy_storage_aggregates_whole_fragments() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        let rows = 600_000_i64;
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Int64, false),
            Field::new("v", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values((0..rows).map(|i| i % 50))),
                Arc::new(Float64Array::from(vec![1.0; rows as usize])),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let params = WriteParams {
            max_rows_per_file: rows as usize,
            data_storage_version: Some(lance_file::version::LanceFileVersion::Legacy),
            ..Default::default()
        };
        let dataset = runtime::block_on(Dataset::write(reader, &dir.path_str(), Some(params)))
            .unwrap()
            .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        assert_eq!(dataset.fragments()[0].physical_rows, Some(rows as usize));
        let handle = DatasetHandle::new(Arc::new(dataset));
        for threads in [1, 4] {
            let ctx = exec_session(Arc::new(GreedyMemoryPool::new(usize::MAX)), threads).unwrap();
            let plan =
                runtime::block_on(build_exec_plan(&handle, &sum_count_by_g(), &ctx, threads))
                    .unwrap()
                    .unwrap();
            let batches =
                runtime::block_on(datafusion::physical_plan::collect(plan, ctx.task_ctx()))
                    .unwrap()
                    .unwrap();
            let total: i64 = batches
                .iter()
                .map(|b| {
                    b.column(2)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .sum::<i64>()
                })
                .sum();
            assert_eq!(total, rows, "threads={threads}");
        }
    }

    /// Four fragments and twelve threads: every thread gets a partition, and the
    /// partial aggregates still add up to the totals.
    #[test]
    fn few_fragments_are_split_across_all_partitions() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        let (rows, groups) = (1_200_000, 1_000);
        let handle = write_dataset(&dir.path_str(), rows, groups);
        assert_eq!(handle.dataset.fragments().len(), 4);
        let ctx = exec_session(Arc::new(GreedyMemoryPool::new(usize::MAX)), 12).unwrap();
        let plan = runtime::block_on(build_exec_plan(&handle, &sum_count_by_g(), &ctx, 12))
            .unwrap()
            .unwrap();
        assert_eq!(
            plan.properties().output_partitioning().partition_count(),
            12
        );

        let batches = runtime::block_on(datafusion::physical_plan::collect(plan, ctx.task_ctx()))
            .unwrap()
            .unwrap();
        let mut totals: HashMap<i64, (f64, i64)> = HashMap::new();
        for batch in &batches {
            let g = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let s = batch
                .column(1)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            let n = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let total = totals.entry(g.value(row)).or_default();
                total.0 += s.value(row);
                total.1 += n.value(row);
            }
        }
        assert_eq!(totals.len(), groups as usize);
        let per_group = rows / groups;
        assert!(totals
            .values()
            .all(|&(s, n)| s == per_group as f64 && n == per_group));
    }

    /// The groups need more memory than the pool holds, and spilling is
    /// disabled: the partial aggregation emits groups early instead of failing,
    /// and the parts add up to the totals.
    #[test]
    fn partial_aggregation_emits_early_under_memory_pressure() {
        let dir = lance_core::utils::tempfile::TempDir::default();
        let (rows, groups) = (400_000, 100_000);
        let handle = write_dataset(&dir.path_str(), rows, groups);
        let (ctx, plan) = plan(&handle, 2 * 1024 * 1024);

        let batches = runtime::block_on(datafusion::physical_plan::collect(plan, ctx.task_ctx()))
            .unwrap()
            .unwrap();
        let mut totals: HashMap<i64, (f64, i64)> = HashMap::new();
        let mut parts = 0;
        for batch in &batches {
            let g = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let s = batch
                .column(1)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            let n = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let total = totals.entry(g.value(row)).or_default();
                total.0 += s.value(row);
                total.1 += n.value(row);
            }
            parts += batch.num_rows();
        }
        // Without early emission, each of the two partitions returns a group
        // once.
        assert!(
            parts > 2 * groups as usize,
            "expected early emission, got {parts} rows"
        );
        assert_eq!(totals.len(), groups as usize);
        let per_group = rows / groups;
        assert!(totals
            .values()
            .all(|&(s, n)| s == per_group as f64 && n == per_group));
    }
}
