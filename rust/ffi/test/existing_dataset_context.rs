use super::*;
use arrow_array::{Int64Array, RecordBatchIterator};
use std::ffi::{CStr, CString};

struct TestDirectory(std::path::PathBuf);

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_directory() -> TestDirectory {
    let directory =
        std::env::temp_dir().join(format!("ffi-existing-ctx-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&directory).unwrap();
    TestDirectory(directory)
}

fn create_dataset(directory: &std::path::Path) -> std::path::PathBuf {
    let dataset_path = directory.join("ds.lance");
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    runtime::block_on(Dataset::write(
        reader,
        dataset_path.to_str().unwrap(),
        Some(WriteParams::default()),
    ))
    .unwrap()
    .unwrap();
    dataset_path
}

fn open_writer(path: &CStr, mode: &CStr) -> FfiResult<WriterHandle> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
    let ffi_schema = super::super::util::schema_to_ffi_arrow_schema(schema.as_ref()).unwrap();
    open_writer_inner(
        WriterKind::Committed,
        None,
        ptr::null_mut(),
        path.as_ptr(),
        mode.as_ptr(),
        ptr::null(),
        ptr::null(),
        0,
        1024,
        1024,
        1024 * 1024,
        ptr::null(),
        -1,
        ptr::null_mut(),
        &ffi_schema as *const _ as *const c_void,
        ptr::null(),
        0,
        0,
    )
}

fn assert_load_error(err: &FfiError) {
    assert!(matches!(err.code, ErrorCode::DatasetWriteOpen), "{err:?}");
    assert!(
        err.message.starts_with("open existing dataset: "),
        "{err:?}"
    );
}

#[test]
fn append_propagates_unsupported_scheme_load_error() {
    let _counter_guard = super::super::session::debug_counter_test_lock();
    let uri = "bogus://bucket/table.lance";
    let path = CString::new(uri).unwrap();
    let err = open_writer(&path, c"append")
        .err()
        .expect("an append must propagate the load failure");
    assert_load_error(&err);
    assert!(err.message.contains("bogus"), "{err:?}");

    let err = existing_dataset_context(
        &WriterDestination::Uri(uri.to_owned()),
        &ObjectStoreParams::default(),
    )
    .unwrap_err();
    assert_load_error(&err);
}

#[test]
fn append_propagates_corrupt_manifest_load_error() {
    let _counter_guard = super::super::session::debug_counter_test_lock();
    let directory = test_directory();
    let dataset_path = create_dataset(&directory.0);
    let manifest = std::fs::read_dir(dataset_path.join("_versions"))
        .unwrap()
        .find_map(|entry| {
            let path = entry.unwrap().path();
            path.extension()
                .is_some_and(|ext| ext == "manifest")
                .then_some(path)
        })
        .expect("the dataset has a manifest");
    std::fs::write(manifest, b"not a lance manifest").unwrap();

    let path = CString::new(dataset_path.to_str().unwrap()).unwrap();
    let err = open_writer(&path, c"append")
        .err()
        .expect("an append must propagate the load failure");
    assert_load_error(&err);
}

#[test]
fn fresh_uri_and_overwrite_without_request_keep_their_behaviour() {
    let _counter_guard = super::super::session::debug_counter_test_lock();
    let directory = test_directory();
    let fresh = directory.0.join("fresh.lance");
    assert!(existing_dataset_context(
        &WriterDestination::Uri(fresh.to_str().unwrap().to_owned()),
        &ObjectStoreParams::default(),
    )
    .unwrap()
    .is_none());
    let path = CString::new(fresh.to_str().unwrap()).unwrap();
    assert!(open_writer(&path, c"append").is_ok());

    // An overwrite without a stable-row-id request never loads the destination.
    let bogus = CString::new("bogus://bucket/table.lance").unwrap();
    assert!(open_writer(&bogus, c"overwrite").is_ok());
}

#[test]
fn existing_dataset_still_resolves() {
    let _counter_guard = super::super::session::debug_counter_test_lock();
    let directory = test_directory();
    let dataset_path = create_dataset(&directory.0);
    let (_, version, _) = existing_dataset_context(
        &WriterDestination::Uri(dataset_path.to_str().unwrap().to_owned()),
        &ObjectStoreParams::default(),
    )
    .unwrap()
    .unwrap();
    assert!(!version.is_empty());

    let path = CString::new(dataset_path.to_str().unwrap()).unwrap();
    assert!(open_writer(&path, c"append").is_ok());
}
