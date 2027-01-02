use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Arc;

use lance::dataset::scanner::RowAddrTreeMap;
use lance::dataset::transaction::{Operation, Transaction};
use lance::Dataset;
use roaring::RoaringTreemap;

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;

use super::update::{apply_deletions, delete_row_addresses};
use super::util::{dataset_handle, slice_from_ptr, FfiError, FfiResult};
use super::write::UncommittedTransaction;

// DuckDB evaluates the DELETE's WHERE clause (subqueries and joins included)
// and streams the `_rowid` of every selected row here. The transaction is
// built against the dataset handle pinned for the statement, the one native
// scans of the table read, so their row ids and Lance's conflict check refer
// to the same version.

struct DeleteHandle {
    dataset: Arc<Dataset>,
    row_ids: RoaringTreemap,
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_delete_begin(
    dataset: *mut c_void,
    out_delete_handle: *mut *mut c_void,
) -> i32 {
    // SAFETY: the caller supplies an empty handle slot.
    unsafe {
        super::write::begin_dml(out_delete_handle, "out_delete_handle is null", || {
            delete_begin_inner(dataset)
        })
    }
}

fn delete_begin_inner(dataset: *mut c_void) -> FfiResult<Box<DeleteHandle>> {
    let dataset = unsafe { dataset_handle(dataset)? }.dataset.clone();
    let handle = Box::new(DeleteHandle {
        dataset,
        row_ids: RoaringTreemap::new(),
    });
    Ok(handle)
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_delete_add_rowids(
    delete_handle: *mut c_void,
    row_ids: *const u64,
    row_ids_len: usize,
) -> i32 {
    match delete_add_rowids_inner(delete_handle, row_ids, row_ids_len) {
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

fn delete_add_rowids_inner(
    delete_handle: *mut c_void,
    row_ids: *const u64,
    row_ids_len: usize,
) -> FfiResult<()> {
    if delete_handle.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "delete_handle is null",
        ));
    }
    if row_ids_len > 0 && row_ids.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "row_ids is null with non-zero length",
        ));
    }
    let handle = unsafe { &mut *(delete_handle as *mut DeleteHandle) };
    if row_ids_len > 0 {
        let ids = unsafe { slice_from_ptr(row_ids, row_ids_len, "row_ids")? };
        // Row ids arrive in no particular order, and a join (`USING`) can
        // repeat one; the set counts every row once.
        handle.row_ids.extend(ids.iter().copied());
        #[cfg(lance_ffi_fault)]
        super::fault::hit(2);
    }
    Ok(())
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_delete_finish_uncommitted(
    delete_handle: *mut c_void,
    out_transaction: *mut *mut c_void,
    out_deleted_rows: *mut i64,
) -> i32 {
    let result = delete_finish_uncommitted_inner(delete_handle, out_transaction, out_deleted_rows);
    // SAFETY: the inner function validates both slots before returning success.
    unsafe { delete_result(out_transaction, out_deleted_rows, result) }
}

fn delete_finish_uncommitted_inner(
    delete_handle: *mut c_void,
    out_transaction: *mut *mut c_void,
    out_deleted_rows: *mut i64,
) -> FfiResult<(Option<UncommittedTransaction>, i64)> {
    // SAFETY: each non-null output is writable and unowned.
    unsafe { clear_delete_result(out_transaction, out_deleted_rows) };
    if delete_handle.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "delete_handle is null",
        ));
    }
    // SAFETY: finish consumes the handle even when its outputs are invalid.
    let handle = unsafe { Box::from_raw(delete_handle as *mut DeleteHandle) };
    #[cfg(lance_ffi_fault)]
    super::fault::hit(1);
    if out_transaction.is_null() || out_deleted_rows.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_transaction/out_deleted_rows is null",
        ));
    }

    runtime::block_on(row_id_delete_transaction(handle.dataset, handle.row_ids))
        .map_err(|err| FfiError::new(ErrorCode::DatasetDelete, format!("runtime: {err}")))?
        .map_err(|message| FfiError::new(ErrorCode::DatasetDelete, message))
}

async fn row_id_delete_transaction(
    dataset: Arc<Dataset>,
    row_ids: RoaringTreemap,
) -> Result<(Option<UncommittedTransaction>, i64), String> {
    if row_ids.is_empty() {
        return Ok((None, 0));
    }

    let row_addrs = delete_row_addresses(&dataset, row_ids, None).await?;

    // `apply_deletions` skips fragments it does not find, which would report
    // rows as deleted that are still there.
    let fragment_ids: HashSet<u64> = dataset.manifest.fragments.iter().map(|f| f.id).collect();
    if let Some((fragment_id, _)) = row_addrs
        .bitmaps()
        .find(|(id, _)| !fragment_ids.contains(&u64::from(*id)))
    {
        return Err(format!(
            "row id refers to fragment {fragment_id}, which is not in dataset version {}",
            dataset.manifest.version
        ));
    }

    let deleted_rows =
        i64::try_from(row_addrs.len()).map_err(|_| "deleted row count overflow".to_string())?;
    let (updated_fragments, deleted_fragment_ids) =
        apply_deletions(dataset.as_ref(), &row_addrs).await?;
    let operation = Operation::Delete {
        updated_fragments,
        deleted_fragment_ids,
        // DuckDB selected the rows; there is no Lance predicate to record.
        predicate: String::new(),
    };
    let txn = Transaction::new(dataset.manifest.version, operation, None);
    // Lance rebases the commit over concurrent deletes of other rows only
    // when it knows the rows this delete removes.
    let mut txn = UncommittedTransaction::new(txn);
    txn.affected_rows = Some(RowAddrTreeMap::from(row_addrs));
    Ok((Some(txn), deleted_rows))
}

/// A plain `DELETE FROM t`: remove every fragment of the dataset version
/// pinned for the statement, without streaming its row ids.
#[no_mangle]
#[ffi_guard_macros::ffi_guard]
pub unsafe extern "C" fn lance_delete_all_uncommitted(
    dataset: *mut c_void,
    out_transaction: *mut *mut c_void,
    out_deleted_rows: *mut i64,
) -> i32 {
    let result = delete_all_uncommitted_inner(dataset, out_transaction, out_deleted_rows);
    // SAFETY: the inner function validates both slots before returning success.
    unsafe { delete_result(out_transaction, out_deleted_rows, result) }
}

fn delete_all_uncommitted_inner(
    dataset: *mut c_void,
    out_transaction: *mut *mut c_void,
    out_deleted_rows: *mut i64,
) -> FfiResult<(Option<UncommittedTransaction>, i64)> {
    // SAFETY: each non-null output is writable and unowned.
    unsafe { clear_delete_result(out_transaction, out_deleted_rows) };
    if out_transaction.is_null() || out_deleted_rows.is_null() {
        return Err(FfiError::new(
            ErrorCode::InvalidArgument,
            "out_transaction/out_deleted_rows is null",
        ));
    }
    let dataset = unsafe { dataset_handle(dataset)? }.dataset.clone();
    let deleted_fragment_ids: Vec<u64> = dataset.manifest.fragments.iter().map(|f| f.id).collect();
    if deleted_fragment_ids.is_empty() {
        return Ok((None, 0));
    }

    let deleted_rows = match runtime::block_on(dataset.count_rows(None)) {
        Ok(Ok(rows)) => rows,
        Ok(Err(err)) => return Err(FfiError::new(ErrorCode::DatasetDelete, err.to_string())),
        Err(err) => {
            return Err(FfiError::new(
                ErrorCode::DatasetDelete,
                format!("runtime: {err}"),
            ))
        }
    };
    let deleted_rows = i64::try_from(deleted_rows)
        .map_err(|_| FfiError::new(ErrorCode::DatasetDelete, "deleted row count overflow"))?;
    let operation = Operation::Delete {
        updated_fragments: Vec::new(),
        deleted_fragment_ids,
        predicate: "true".to_string(),
    };
    // Removing whole fragments has no row addresses to rebase with, as for
    // Lance's own delete of everything.
    let txn = Transaction::new(dataset.manifest.version, operation, None);
    Ok((Some(UncommittedTransaction::new(txn)), deleted_rows))
}

unsafe fn clear_delete_result(out_transaction: *mut *mut c_void, out_deleted_rows: *mut i64) {
    // SAFETY: every supplied output is writable and unowned.
    if !out_transaction.is_null() {
        unsafe { out_transaction.write_unaligned(std::ptr::null_mut()) };
    }
    if !out_deleted_rows.is_null() {
        unsafe { out_deleted_rows.write_unaligned(0) };
    }
}

unsafe fn delete_result(
    out_transaction: *mut *mut c_void,
    out_deleted_rows: *mut i64,
    result: FfiResult<(Option<UncommittedTransaction>, i64)>,
) -> i32 {
    match result {
        Ok((txn, rows)) => {
            clear_last_error();
            #[cfg(lance_ffi_fault)]
            super::fault::hit(3);
            let txn = txn.map_or(std::ptr::null_mut(), UncommittedTransaction::into_raw);
            // SAFETY: both slots are validated and writable. Publish together.
            unsafe {
                out_deleted_rows.write_unaligned(rows);
                out_transaction.write_unaligned(txn);
            }
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_delete_abort(delete_handle: *mut c_void) {
    if delete_handle.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(delete_handle as *mut DeleteHandle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance::dataset::{WriteMode, WriteParams};

    use crate::ffi::types::DatasetHandle;

    /// The C++ guard's overlap predicate, on the same staged transactions.
    fn share(first: *const c_void, second: *const c_void) -> bool {
        let mut out = 0u8;
        let rc = unsafe {
            crate::ffi::write::lance_transactions_share_affected_rows(first, second, &mut out)
        };
        assert_eq!(rc, 0, "{}", last_error_message());
        out != 0
    }

    /// Rows `id` 0..8 in two fragments of four. With stable row ids, `_rowid`
    /// equals `id`, so in the second fragment it differs from the address.
    fn write_dataset(tag: &str, stable_row_ids: bool) -> (String, Arc<Dataset>) {
        let dir =
            std::env::temp_dir().join(format!("lance-delete-{tag}-{}", rand::random::<u64>()));
        let uri = dir.to_string_lossy().to_string();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(0..8))],
        )
        .unwrap();
        let params = WriteParams {
            mode: WriteMode::Create,
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        };
        let dataset = runtime::block_on(Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
            &uri,
            Some(params),
        ))
        .unwrap()
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        (uri, Arc::new(dataset))
    }

    fn remaining_ids(uri: &str) -> Vec<i64> {
        let dataset = runtime::block_on(Dataset::open(uri)).unwrap().unwrap();
        let batches: Vec<RecordBatch> = runtime::block_on(async move {
            dataset.scan().try_into_stream().await?.try_collect().await
        })
        .unwrap()
        .unwrap();
        let mut ids: Vec<i64> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Stages a DELETE of `row_ids` on `dataset` through the FFI.
    fn stage_delete(dataset: &DatasetHandle, row_ids: &[u64]) -> (*mut c_void, i64) {
        let mut delete = std::ptr::null_mut();
        let mut txn = std::ptr::null_mut();
        let mut deleted_rows = 0;
        unsafe {
            assert_eq!(
                lance_delete_begin(dataset as *const DatasetHandle as *mut c_void, &mut delete),
                0
            );
            assert_eq!(
                lance_delete_add_rowids(delete, row_ids.as_ptr(), row_ids.len()),
                0
            );
            assert_eq!(
                lance_delete_finish_uncommitted(delete, &mut txn, &mut deleted_rows),
                0
            );
        }
        (txn, deleted_rows)
    }

    /// Commits a staged transaction to `dataset`, as DuckDB's COMMIT does.
    fn commit_to(dataset: &DatasetHandle, txn: *mut c_void) -> i32 {
        unsafe {
            crate::ffi::write::lance_commit_transaction_to_dataset(
                dataset as *const DatasetHandle as *mut c_void,
                txn,
            )
        }
    }

    #[test]
    fn commit_consumes_staged_delete_on_invalid_destination() {
        use crate::ffi::write::{
            lance_commit_transaction_to_dataset, lance_commit_transaction_with_storage_options,
        };
        use std::ptr::{null, null_mut};

        let (uri, dataset) = write_dataset("invalid-commit", false);
        let dataset = DatasetHandle::new(dataset);
        let stage = || {
            let (pending, _) = stage_delete(&dataset, &[1]);
            assert!(!pending.is_null());
            let properties = Arc::new(std::collections::HashMap::new());
            // SAFETY: stage_delete returned an exclusive pending transaction.
            // Its property reference must disappear even on validation errors.
            let txn = unsafe { &mut *pending.cast::<UncommittedTransaction>() };
            txn.transaction.transaction_properties = Some(properties.clone());
            (pending, properties)
        };
        let invalid = c"\xff".as_ptr();
        let unused = c"unused".as_ptr();
        for (path, options, len, code) in [
            (null(), null(), 0, ErrorCode::InvalidArgument),
            (unused, null(), 1, ErrorCode::InvalidArgument),
            (unused, std::ptr::from_ref(&invalid), 1, ErrorCode::Utf8),
        ] {
            let (pending, properties) = stage();
            // SAFETY: null pointers exercise validation. All other inputs are live.
            let rc = unsafe {
                lance_commit_transaction_with_storage_options(
                    path,
                    options,
                    options,
                    len,
                    null_mut(),
                    pending,
                )
            };
            assert_eq!(rc, -1);
            assert_eq!(crate::error::lance_last_error_code(), code as i32);
            assert_eq!(Arc::strong_count(&properties), 1);
        }
        let (pending, properties) = stage();
        // SAFETY: commit consumes the live transaction even for a null target.
        let rc = unsafe { lance_commit_transaction_to_dataset(null_mut(), pending) };
        assert_eq!(rc, -1);
        assert_eq!(Arc::strong_count(&properties), 1);
        assert_eq!(remaining_ids(&uri), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn invalid_outputs_still_consume_dml_handles() {
        use crate::ffi::merge::{lance_merge_begin, lance_merge_finish_uncommitted};
        use crate::ffi::update::{lance_update_begin, lance_update_finish_uncommitted};
        use std::ptr::{null, null_mut};

        let (_, dataset) = write_dataset("null-output", false);
        let dataset = DatasetHandle::new(dataset);
        let source = std::ptr::from_ref(&dataset).cast_mut().cast();
        let refs = Arc::strong_count(&dataset.dataset);
        let mut handle = null_mut();
        // SAFETY: source stays live for all calls. Each begin returns one
        // owned handle and the matching finish consumes it on failure.
        unsafe {
            assert_eq!(lance_delete_begin(source, &mut handle), 0);
            let mut rows = -1;
            assert_eq!(
                lance_delete_finish_uncommitted(handle, null_mut(), &mut rows),
                -1
            );
            assert_eq!(rows, 0);
            assert_eq!(Arc::strong_count(&dataset.dataset), refs);
            assert_eq!(lance_update_begin(source, 0, null(), 0, &mut handle), 0);
            assert_eq!(lance_update_finish_uncommitted(handle, null_mut()), -1);
            assert_eq!(Arc::strong_count(&dataset.dataset), refs);
            assert_eq!(
                lance_merge_begin(source, 0, 0, 0, 0, null(), 0, &mut handle),
                0
            );
            assert_eq!(lance_merge_finish_uncommitted(handle, null_mut()), -1);
            assert_eq!(Arc::strong_count(&dataset.dataset), refs);
        }
    }

    #[test]
    fn delete_maps_stable_row_ids_to_addresses() {
        let (uri, dataset) = write_dataset("stable", true);
        let dataset = DatasetHandle::new(dataset);
        let mut delete = std::ptr::null_mut();
        let mut txn = std::ptr::null_mut();
        let mut deleted_rows = 0;
        unsafe {
            assert_eq!(
                lance_delete_begin(&dataset as *const DatasetHandle as *mut c_void, &mut delete),
                0
            );
            // Unsorted, with a duplicate, across two chunks.
            for chunk in [&[6_u64, 1, 6][..], &[5][..]] {
                assert_eq!(
                    lance_delete_add_rowids(delete, chunk.as_ptr(), chunk.len()),
                    0
                );
            }
            assert_eq!(
                lance_delete_finish_uncommitted(delete, &mut txn, &mut deleted_rows),
                0
            );
        }
        assert_eq!(deleted_rows, 3);

        assert_eq!(commit_to(&dataset, txn), 0);
        assert_eq!(remaining_ids(&uri), vec![0, 2, 3, 4, 7]);
    }

    #[test]
    fn delete_rejects_row_ids_outside_the_dataset_version() {
        let (_uri, dataset) = write_dataset("unknown-fragment", false);
        let dataset = DatasetHandle::new(dataset);
        let row_ids = [7_u64 << 32];
        let mut delete = std::ptr::null_mut();
        let mut txn = std::ptr::null_mut();
        let mut deleted_rows = 0;
        unsafe {
            assert_eq!(
                lance_delete_begin(&dataset as *const DatasetHandle as *mut c_void, &mut delete),
                0
            );
            assert_eq!(
                lance_delete_add_rowids(delete, row_ids.as_ptr(), row_ids.len()),
                0
            );
            assert_eq!(
                lance_delete_finish_uncommitted(delete, &mut txn, &mut deleted_rows),
                -1
            );
        }
        assert!(txn.is_null());
    }

    #[test]
    fn delete_reads_the_pinned_dataset_version() {
        let (uri, dataset) = write_dataset("pinned", false);
        let pinned_version = dataset.version().version;

        // Another writer commits after the statement pinned its version.
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![100, 101]))],
        )
        .unwrap();
        let params = WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        };
        runtime::block_on(Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
            &uri,
            Some(params),
        ))
        .unwrap()
        .unwrap();

        let dataset = DatasetHandle::new(dataset);
        let (txn, deleted_rows) = stage_delete(&dataset, &[1]);
        assert_eq!(deleted_rows, 1);
        let read_version = unsafe { &*(txn as *const UncommittedTransaction) }
            .transaction
            .read_version;
        assert_eq!(read_version, pinned_version);
        // Lance rebases the delete over the concurrent append.
        assert_eq!(commit_to(&dataset, txn), 0);
        assert_eq!(remaining_ids(&uri), vec![0, 2, 3, 4, 5, 6, 7, 100, 101]);
    }

    #[test]
    fn delete_rebases_over_a_concurrent_delete_of_other_rows() {
        for stable_row_ids in [false, true] {
            let (uri, dataset) = write_dataset("concurrent", stable_row_ids);
            let dataset = DatasetHandle::new(dataset);
            let row_ids = |ids: &[u64]| {
                ids.iter()
                    .map(|id| row_id_of(*id, stable_row_ids))
                    .collect::<Vec<_>>()
            };
            // All three stage on the same version, as DELETEs in one
            // transaction or in concurrent connections do, and all touch
            // fragment 0.
            let (first, _) = stage_delete(&dataset, &row_ids(&[1]));
            let (second, _) = stage_delete(&dataset, &row_ids(&[2, 5]));
            let (overlapping, _) = stage_delete(&dataset, &row_ids(&[2, 3]));
            // The guard rejects only the pair whose rows intersect; that is
            // also the pair Lance refuses to rebase at COMMIT.
            assert!(!share(first, second));
            assert!(!share(first, overlapping));
            assert!(share(second, overlapping));
            let mut out = 0u8;
            assert_eq!(
                unsafe {
                    crate::ffi::write::lance_transactions_share_affected_rows(
                        first,
                        std::ptr::null(),
                        &mut out,
                    )
                },
                -1
            );
            assert_eq!(commit_to(&dataset, first), 0);
            assert_eq!(commit_to(&dataset, second), 0);
            assert_eq!(remaining_ids(&uri), vec![0, 3, 4, 6, 7]);

            // Row 2 was deleted by a transaction committed meanwhile.
            assert_eq!(commit_to(&dataset, overlapping), -1);
            let message = last_error_message();
            assert!(message.contains("Retryable commit conflict"), "{message}");
            assert_eq!(remaining_ids(&uri), vec![0, 3, 4, 6, 7]);
        }
    }

    #[test]
    fn rebased_deletes_that_empty_a_fragment_remove_it() {
        let (uri, dataset) = write_dataset("empty-fragment", false);
        let dataset = DatasetHandle::new(dataset);
        let (first, _) = stage_delete(&dataset, &[0, 1]);
        let (second, _) = stage_delete(&dataset, &[2, 3]);
        assert_eq!(commit_to(&dataset, first), 0);
        assert_eq!(commit_to(&dataset, second), 0);
        assert_eq!(remaining_ids(&uri), vec![4, 5, 6, 7]);
        let latest = runtime::block_on(Dataset::open(&uri)).unwrap().unwrap();
        let fragment_ids: Vec<u64> = latest.manifest.fragments.iter().map(|f| f.id).collect();
        assert_eq!(fragment_ids, vec![1]);
    }

    /// The `_rowid` DuckDB's scan returns for `id` in `write_dataset`: the
    /// stable row id when the dataset has them, otherwise the row address.
    fn row_id_of(id: u64, stable_row_ids: bool) -> u64 {
        if stable_row_ids {
            id
        } else {
            ((id / 4) << 32) | (id % 4)
        }
    }

    fn last_error_message() -> String {
        unsafe {
            let ptr = crate::error::lance_last_error_message();
            let text = std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned();
            crate::error::lance_free_string(ptr);
            text
        }
    }
}
