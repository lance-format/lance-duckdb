use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::ptr;

use lance_core::Error as LanceError;

#[repr(i32)]
#[derive(Clone, Copy, Debug)]
pub enum ErrorCode {
    InvalidArgument = 1,
    Utf8 = 2,
    Runtime = 3,

    DatasetOpen = 4,
    DatasetCountRows = 5,
    FragmentScan = 6,

    StreamCreate = 7,
    StreamNext = 8,
    SchemaExport = 9,
    BatchExport = 10,

    KnnSchema = 11,
    KnnStreamCreate = 12,
    ExplainPlan = 13,
    FtsSchema = 14,
    FtsStreamCreate = 15,
    DatasetScan = 16,
    HybridStreamCreate = 17,

    DatasetWriteOpen = 18,
    DatasetWriteBatch = 19,
    DatasetWriteFinish = 20,

    NamespaceListTables = 21,
    NamespaceDescribeTable = 22,
    DirNamespaceListTables = 23,
    DatasetWriteFinishUncommitted = 24,
    DatasetCommitTransaction = 25,
    DirNamespaceDropTable = 26,

    DatasetDelete = 27,
    DatasetUpdateOverwrite = 28,

    DatasetCreateIndex = 29,
    DatasetDropIndex = 30,
    DatasetDescribeIndices = 31,
    DatasetOptimizeIndices = 32,
    IndexStreamCreate = 34,

    DatasetAddColumns = 35,
    DatasetDropColumns = 36,
    DatasetAlterColumns = 37,
    DatasetUpdateMetadata = 38,
    DatasetUpdateConfig = 39,
    DatasetUpdateSchemaMetadata = 40,
    DatasetUpdateFieldMetadata = 41,
    DatasetCompactFiles = 42,
    DatasetCleanupOldVersions = 43,
    DatasetListKeyValues = 44,
    DatasetListIndices = 45,
    DatasetCreateScalarIndex = 46,
    DatasetCalculateDataStats = 47,
    DatasetTake = 48,

    NamespaceDescribeTableInfo = 49,
    NamespaceCreateEmptyTable = 50,
    NamespaceDropTable = 51,
    Exec = 52,
    DatasetMerge = 53,
    NamespaceQueryTable = 54,
    DatasetCheckoutLatest = 55,

    BlobRangeRead = 56,
    NamespaceTableNotFound = 57,
    NamespaceListNamespaces = 58,
    NamespaceCreateNamespace = 59,
    NamespaceDropNamespace = 60,
    NamespaceNotFound = 61,
    NamespaceAlreadyExists = 62,
    NamespaceNotEmpty = 63,
    NamespaceUnsupported = 64,
    OutOfMemory = 65,
    DatasetVersions = 66,
    IndexNotFound = 67,
    DatasetPrewarmIndex = 68,
    IndexAlreadyExists = 69,
    #[cfg(panic = "unwind")]
    FfiPanic = 70,
    TagRejected = 71,
    // The namespace refused the request itself, not the pushed filter: callers
    // must surface this error instead of retrying the request in another shape.
    NamespaceQueryRejected = 72,
}

pub(crate) fn datafusion_error_code(
    err: &datafusion_common::DataFusionError,
    fallback: ErrorCode,
) -> ErrorCode {
    if matches!(
        err.find_root(),
        datafusion_common::DataFusionError::ResourcesExhausted(_)
    ) {
        ErrorCode::OutOfMemory
    } else {
        fallback
    }
}

pub(crate) fn downcast_namespace_error(
    mut err: &LanceError,
) -> Option<&lance_namespace::NamespaceError> {
    // DatasetBuilder::from_namespace wraps a namespace's Lance error once more.
    while let LanceError::Namespace { source, .. } = err {
        if let Some(error) = source.downcast_ref::<lance_namespace::NamespaceError>() {
            return Some(error);
        }
        err = source.downcast_ref::<LanceError>()?;
    }
    None
}

pub(crate) fn namespace_error_code(err: &LanceError, fallback: ErrorCode) -> ErrorCode {
    match downcast_namespace_error(err) {
        Some(lance_namespace::NamespaceError::Unsupported { .. }) => {
            ErrorCode::NamespaceUnsupported
        }
        Some(lance_namespace::NamespaceError::NamespaceNotFound { .. }) => {
            ErrorCode::NamespaceNotFound
        }
        Some(lance_namespace::NamespaceError::NamespaceAlreadyExists { .. }) => {
            ErrorCode::NamespaceAlreadyExists
        }
        Some(lance_namespace::NamespaceError::NamespaceNotEmpty { .. }) => {
            ErrorCode::NamespaceNotEmpty
        }
        Some(lance_namespace::NamespaceError::TableNotFound { .. }) => {
            ErrorCode::NamespaceTableNotFound
        }
        _ => fallback,
    }
}

struct LastError {
    code: i32,
    message: CString,
}

thread_local! {
    static LAST_ERROR: RefCell<Option<LastError>> = const { RefCell::new(None) };
}

fn sanitize_message(message: &str) -> CString {
    match CString::new(message) {
        Ok(v) => v,
        Err(_) => CString::new(message.replace('\0', "\\0"))
            .unwrap_or_else(|_| CString::new("invalid error message").unwrap()),
    }
}

// Never return a sentinel with a stale or inaccessible error slot. Only
// replace, peek or take here; format messages and drop old values outside.
fn with_last_error<R>(f: impl FnOnce(&mut Option<LastError>) -> R) -> R {
    LAST_ERROR
        .try_with(|slot| {
            let mut slot = slot
                .try_borrow_mut()
                .unwrap_or_else(|_| std::process::abort());
            f(&mut slot)
        })
        .unwrap_or_else(|_| std::process::abort())
}

pub fn clear_last_error() {
    drop(with_last_error(Option::take));
}

pub fn set_last_error(code: ErrorCode, message: impl AsRef<str>) {
    let code = code as i32;
    let message = sanitize_message(message.as_ref());
    drop(with_last_error(|slot| {
        slot.replace(LastError { code, message })
    }));
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(fail_stop)]
pub extern "C" fn lance_last_error_code() -> i32 {
    with_last_error(|slot| slot.as_ref().map_or(0, |v| v.code))
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(fail_stop)]
pub extern "C" fn lance_last_error_message() -> *const c_char {
    match with_last_error(Option::take) {
        Some(err) => err.message.into_raw() as *const c_char,
        None => ptr::null(),
    }
}

#[no_mangle]
#[ffi_guard_macros::ffi_guard(cleanup)]
pub unsafe extern "C" fn lance_free_string(s: *const c_char) {
    if !s.is_null() {
        unsafe {
            let _ = CString::from_raw(s as *mut c_char);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;

    fn expect_abort(test_name: &str, probe: impl FnOnce()) {
        const CHILD: &str = "LANCE_TEST_TLS_ABORT";
        if std::env::var(CHILD).as_deref() == Ok(test_name) {
            probe();
            std::process::exit(2);
        }
        let status = Command::new(std::env::current_exe().expect("test binary"))
            .env(CHILD, test_name)
            .args(["--exact", test_name, "--quiet"])
            .output()
            .expect("spawn abort child")
            .status;
        assert_eq!(status.signal(), Some(6), "expected SIGABRT, got {status:?}");
    }

    #[test]
    fn second_panic_during_unwind_aborts() {
        use crate::ffi::guard::{call, Policy};
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("second panic");
            }
        }
        expect_abort("error::tests::second_panic_during_unwind_aborts", || {
            call("double_panic", -1, Policy::LastError, || {
                let _owner = PanicOnDrop;
                panic!("first panic");
            });
        });
    }

    #[test]
    fn tls_borrow_conflict_aborts() {
        expect_abort("error::tests::tls_borrow_conflict_aborts", || {
            LAST_ERROR.with(|slot| {
                let _held = slot.borrow_mut();
                set_last_error(ErrorCode::Runtime, "reenter");
            });
        });
    }

    thread_local! {
        static DESTROY_PROBE: DestroyProbe = const { DestroyProbe };
    }

    struct DestroyProbe;

    impl Drop for DestroyProbe {
        fn drop(&mut self) {
            clear_last_error();
        }
    }

    #[test]
    fn tls_access_after_destroy_aborts() {
        expect_abort("error::tests::tls_access_after_destroy_aborts", || {
            std::thread::spawn(|| {
                // Initialize the probe first so LAST_ERROR is destroyed first.
                DESTROY_PROBE.with(|_| {});
                set_last_error(ErrorCode::Runtime, "tls");
            })
            .join()
            .expect("tls probe thread");
        });
    }
}
