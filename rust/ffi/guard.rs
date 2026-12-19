//! Only catch unwinds on the calling thread. The operation owns the ordinary
//! result, including any last-error changes, and must publish outputs last.

#[cfg(panic = "unwind")]
use std::any::Any;
use std::panic::UnwindSafe;

#[cfg(panic = "unwind")]
use crate::error::{set_last_error, ErrorCode};

#[derive(Clone, Copy)]
pub(crate) enum Policy {
    LastError,
    Cleanup,
}

pub(crate) fn call<R: Copy>(
    name: &'static str,
    fallback: R,
    policy: Policy,
    op: impl FnOnce() -> R + UnwindSafe,
) -> R {
    #[cfg(lance_ffi_fault)]
    let op = || {
        let _scope = super::fault::enter(name);
        // Cleanup faults run after release so the test itself leaks no owner.
        if matches!(policy, Policy::LastError) {
            super::fault::before_call(name);
        }
        let result = op();
        if matches!(policy, Policy::Cleanup) {
            super::fault::hit(1);
        }
        result
    };

    #[cfg(panic = "unwind")]
    match std::panic::catch_unwind(op) {
        Ok(value) => value,
        Err(payload) => {
            dispose_panic_payload(payload);
            match policy {
                Policy::LastError => record_last_error_panic(name),
                Policy::Cleanup => (),
            }
            report_panic(name, policy);
            fallback
        }
    }

    #[cfg(not(panic = "unwind"))]
    {
        let _ = (name, fallback, policy);
        op()
    }
}

/// Reading the error slot or updating control state cannot report failure
/// through the same slot. The enclosing extern "C" boundary aborts on unwind.
pub(crate) fn fail_stop<R: Copy>(_name: &'static str, op: impl FnOnce() -> R + UnwindSafe) -> R {
    #[cfg(lance_ffi_fault)]
    let _scope = super::fault::enter(_name);
    #[cfg(lance_ffi_fault)]
    super::fault::hit(1);
    op()
}

#[cfg(panic = "unwind")]
fn dispose_panic_payload(payload: Box<dyn Any + Send>) {
    // Drop only the standard panic payloads. Unknown payloads may panic in
    // `Drop`; leaking them on this exceptional path avoids a second unwind.
    if payload.is::<String>() || payload.is::<&'static str>() {
        drop(payload);
    } else {
        std::mem::forget(payload);
    }
}

#[cfg(panic = "unwind")]
fn record_last_error_panic(name: &'static str) {
    if let Err(payload) = std::panic::catch_unwind(|| {
        set_last_error(ErrorCode::FfiPanic, format!("{name} panicked"));
    }) {
        dispose_panic_payload(payload);
        std::process::abort();
    }
}

#[cfg(panic = "unwind")]
fn report_panic(name: &'static str, _policy: Policy) {
    if let Err(payload) = std::panic::catch_unwind(|| {
        #[cfg(test)]
        if FAIL_REPORTER.get() {
            panic!("test reporter failure");
        }
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "ffi panic in {name}");
    }) {
        dispose_panic_payload(payload);
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_REPORTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, panic = "unwind"))]
mod tests {
    use super::*;
    use crate::error::{
        clear_last_error, lance_free_string, lance_last_error_code, lance_last_error_message,
        set_last_error,
    };
    use std::ffi::CStr;

    fn take_message() -> String {
        let ptr = lance_last_error_message();
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: taking the message transfers this live CString to the caller.
        let text = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: release the transferred message exactly once after copying.
        unsafe { lance_free_string(ptr) };
        text
    }

    fn assert_error(code: ErrorCode, message: &str) {
        assert_eq!(lance_last_error_code(), code as i32);
        assert_eq!(lance_last_error_code(), code as i32);
        assert_eq!(take_message(), message);
        assert_eq!(lance_last_error_code(), 0);
        assert!(lance_last_error_message().is_null());
    }

    fn ordinary_error() -> i32 {
        call("ordinary_probe", -1, Policy::LastError, || {
            set_last_error(ErrorCode::InvalidArgument, "bad argument");
            -1
        })
    }

    fn panic_error() -> i32 {
        call("panic_probe", -1, Policy::LastError, || {
            panic!("secret payload");
        })
    }

    #[test]
    fn ordinary_error_replaces_panic() {
        assert_eq!(panic_error(), -1);
        assert_eq!(lance_last_error_code(), ErrorCode::FfiPanic as i32);
        assert_eq!(ordinary_error(), -1);
        assert_error(ErrorCode::InvalidArgument, "bad argument");
    }

    #[test]
    fn success_returns_original_value() {
        set_last_error(ErrorCode::Runtime, "preserved");
        assert_eq!(call("success_probe", -1, Policy::LastError, || 7), 7);
        assert_eq!(take_message(), "preserved");
    }

    #[test]
    fn panic_records_fixed_message_and_fallback() {
        assert_eq!(ordinary_error(), -1);
        assert_eq!(lance_last_error_code(), ErrorCode::InvalidArgument as i32);
        FAIL_REPORTER.set(true);
        let rc = panic_error();
        FAIL_REPORTER.set(false);
        assert_eq!(rc, -1);
        assert_error(ErrorCode::FfiPanic, "panic_probe panicked");
    }

    #[test]
    fn concurrent_errors_remain_thread_local() {
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let rc = ordinary_error();
                ready.wait();
                assert_eq!(rc, -1);
                assert_error(ErrorCode::InvalidArgument, "bad argument");
            });
            let rc = panic_error();
            ready.wait();
            assert_eq!(rc, -1);
            assert_error(ErrorCode::FfiPanic, "panic_probe panicked");
        });
    }

    #[test]
    fn freeing_previous_message_preserves_panic() {
        assert_eq!(ordinary_error(), -1);
        let previous = lance_last_error_message();
        assert!(!previous.is_null());
        assert_eq!(panic_error(), -1);
        // SAFETY: the prior take transferred this live CString to the caller.
        unsafe { lance_free_string(previous) };
        assert_error(ErrorCode::FfiPanic, "panic_probe panicked");
    }

    #[test]
    fn spawned_panic_remains_a_join_error() {
        clear_last_error();
        let joined = call("join_probe", false, Policy::LastError, || {
            let result = crate::runtime::block_on(async {
                tokio::spawn(async { panic!("worker panic") }).await
            });
            matches!(result, Ok(Err(err)) if err.is_panic())
        });
        assert!(joined);
        assert_eq!(lance_last_error_code(), 0);
    }

    #[test]
    fn cleanup_fault_preserves_the_callers_error() {
        assert_eq!(ordinary_error(), -1);
        call("cleanup_probe", (), Policy::Cleanup, || panic!("cleanup"));
        assert_error(ErrorCode::InvalidArgument, "bad argument");
    }

    #[test]
    fn drop_panic_payload_is_forgotten() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("drop panic");
            }
        }

        clear_last_error();
        let rc = call("drop_probe", -1, Policy::LastError, || -> i32 {
            std::panic::panic_any(PanicOnDrop);
        });
        assert_eq!(rc, -1);
        assert_eq!(lance_last_error_code(), ErrorCode::FfiPanic as i32);
        assert_eq!(take_message(), "drop_probe panicked");
    }
}
