//! Standalone test/ffi driver only. Tests arm one operation at a time, but
//! DuckDB can run the selected call on a worker thread.
use std::cell::Cell;
use std::ffi::{c_char, CStr};
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::sync::Mutex;
use std::thread::{self, ThreadId};

static SELECTED: Mutex<String> = Mutex::new(String::new());
static STAGE: AtomicU32 = AtomicU32::new(0);
static NTH: AtomicU32 = AtomicU32::new(0);
static CALLS: AtomicU32 = AtomicU32::new(0);
static HITS: AtomicU32 = AtomicU32::new(0);
thread_local! {
    static CURRENT: Cell<Option<(u32, ThreadId)>> = const { Cell::new(None) };
}

#[no_mangle]
pub unsafe extern "C" fn lance_test_arm(name: *const c_char, stage: u32, nth: u32) {
    // SAFETY: the test driver passes a live NUL-terminated symbol name.
    let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap();
    *SELECTED.lock().unwrap() = name.to_owned();
    HITS.store(0, SeqCst);
    CALLS.store(0, SeqCst);
    NTH.store(nth, SeqCst);
    STAGE.store(stage, SeqCst);
}

#[no_mangle]
pub extern "C" fn lance_test_hits() -> u32 {
    HITS.load(SeqCst)
}

#[no_mangle]
pub extern "C" fn lance_test_calls() -> u32 {
    CALLS.load(SeqCst)
}

#[no_mangle]
pub extern "C" fn lance_test_unwind() -> bool {
    cfg!(panic = "unwind")
}

pub(super) struct Scope(Option<(u32, ThreadId)>);

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

pub(super) fn enter(name: &str) -> Scope {
    if *SELECTED.lock().unwrap() != name {
        return Scope(CURRENT.replace(None));
    }
    let operation = match name {
        "lance_dir_namespace_list_tables" => 1,
        "lance_namespace_list_tables" => 2,
        "lance_namespace_list_namespaces" => 3,
        _ => 4,
    };
    Scope(CURRENT.replace(Some((operation, thread::current().id()))))
}

pub(super) fn before_call(name: &str) {
    // Namespace probes run after parsing. Creation takes ownership of
    // callbacks, so inject only after the owner has been established.
    if !matches!(
        name,
        "lance_dir_namespace_list_tables"
            | "lance_namespace_list_tables"
            | "lance_namespace_list_namespaces"
            | "lance_create_source_session"
            | "lance_create_exec_plan"
    ) {
        hit(1);
    }
}

pub(super) fn hit(stage: u32) {
    if triggered(stage) {
        panic!("injected FFI failure");
    }
}

fn triggered(stage: u32) -> bool {
    let Some((operation, entry)) = CURRENT.get() else {
        return false;
    };
    if STAGE.load(SeqCst) != stage {
        return false;
    }
    // Disarm only the fault. Keep counting through any implicit retries.
    let call = CALLS.fetch_add(1, SeqCst) + 1;
    if NTH.compare_exchange(call, 0, SeqCst, SeqCst).is_ok() {
        let here = thread::current().id();
        assert_eq!(entry, here);
        HITS.fetch_add(1, SeqCst);
        let _ = writeln!(
            std::io::stderr(),
            "lance-ffi-fault:{operation}:{stage} entry={entry:?} hit={here:?}"
        );
        return true;
    }
    false
}

// Real take streams produce exactly one batch. Replace the first EOF with
// another owned batch and use its unique schema to observe C++ releasing it.
static EXTRA_SCHEMA: Mutex<std::sync::Weak<arrow_schema::Schema>> =
    Mutex::new(std::sync::Weak::new());

pub(super) fn extra_batch() -> Option<arrow_array::RecordBatch> {
    if !triggered(4) {
        return None;
    }
    let schema = std::sync::Arc::new(arrow_schema::Schema::empty());
    *EXTRA_SCHEMA.lock().unwrap() = std::sync::Arc::downgrade(&schema);
    Some(arrow_array::RecordBatch::new_empty(schema))
}

#[no_mangle]
pub extern "C" fn lance_test_extra_batch_released() -> bool {
    EXTRA_SCHEMA.lock().unwrap().strong_count() == 0
}
