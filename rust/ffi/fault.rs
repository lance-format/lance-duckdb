//! Standalone test/ffi driver only. Tests arm one operation at a time, but
//! DuckDB can run the selected call on a worker thread.
use std::cell::Cell;
use std::ffi::{c_char, CStr};
use std::io::Write;
use std::sync::{LazyLock, Mutex};
use std::thread::{self, ThreadId};

// Update the selection and both counters under one lock. Never panic while
// holding it, since the next query uses the same probe.
#[derive(Default)]
struct Probe {
    name: String,
    stage: u32,
    nth: u32,
    calls: u32,
    hits: u32,
    on_hit: Option<extern "C" fn()>,
}

static PROBE: LazyLock<Mutex<Probe>> = LazyLock::new(Mutex::default);
type Entry = (&'static str, ThreadId);
thread_local! {
    static CURRENT: Cell<Option<Entry>> = const { Cell::new(None) };
}

#[no_mangle]
pub unsafe extern "C" fn lance_test_arm(
    name: *const c_char,
    stage: u32,
    nth: u32,
    on_hit: Option<extern "C" fn()>,
) {
    // SAFETY: the test driver passes a live NUL-terminated symbol name.
    let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap().to_owned();
    *PROBE.lock().unwrap() = Probe {
        name,
        stage,
        nth,
        on_hit,
        ..Probe::default()
    };
}

#[no_mangle]
pub extern "C" fn lance_test_hits() -> u32 {
    PROBE.lock().unwrap().hits
}

#[no_mangle]
pub extern "C" fn lance_test_calls() -> u32 {
    PROBE.lock().unwrap().calls
}

#[no_mangle]
pub extern "C" fn lance_test_unwind() -> bool {
    cfg!(panic = "unwind")
}

pub(super) struct Scope(Option<Entry>);

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

pub(super) fn enter(name: &'static str) -> Scope {
    Scope(CURRENT.replace(Some((name, thread::current().id()))))
}

pub(super) fn before_call(name: &str) {
    // These exports inject after parsing or taking ownership of inputs.
    // An earlier fault would skip the transfer promised by the ABI.
    if !matches!(
        name,
        "lance_dir_namespace_list_tables"
            | "lance_namespace_list_tables"
            | "lance_namespace_list_namespaces"
            | "lance_create_source_session"
            | "lance_create_exec_plan"
            | "lance_delete_finish_uncommitted"
            | "lance_update_finish_uncommitted"
            | "lance_merge_finish_uncommitted"
            | "lance_commit_transaction_to_dataset"
            | "lance_commit_transaction_with_storage_options"
    ) {
        hit(1);
    }
}

pub(super) fn hit(stage: u32) {
    if triggered(stage) {
        panic!("injected FFI failure");
    }
}

pub(super) fn triggered(stage: u32) -> bool {
    let Some((name, entry)) = CURRENT.get() else {
        return false;
    };
    let mut probe = PROBE.lock().unwrap();
    if probe.stage != stage || probe.name != name {
        return false;
    }
    // Only the nth call fires. Continue counting to detect implicit retries.
    probe.calls += 1;
    if probe.calls != probe.nth {
        return false;
    }
    probe.hits += 1;
    let on_hit = probe.on_hit.take();
    drop(probe);
    if let Some(call) = on_hit {
        call();
    }
    let here = thread::current().id();
    assert_eq!(entry, here);
    let _ = writeln!(
        std::io::stderr(),
        "lance-ffi-fault:{name}:{stage} entry={entry:?} hit={here:?}"
    );
    true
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
