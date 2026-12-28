"""Negative checks for the FFI inventory, performed entirely in memory."""

import unittest

from check_ffi_guard import HEADER, ROOT, check_sources, read_sources, symbols


class GuardChecks(unittest.TestCase):
    def test_source_mutations(self):
        files = read_sources(ROOT)
        stream = "rust/ffi/stream.rs"
        guard = "#[ffi_guard_macros::ffi_guard]"
        export = '#[no_mangle] pub extern "C" fn lance_added() -> i32 { 0 }'
        ignored = f'''
// {export}
const TEXT: &str = r#"{export}"#;
#[cfg(test)] mod probe {{ use super::guard; use std::panic::catch_unwind; {export} }}
fn local() {{ let guard = lock(); drop(guard); }}
'''
        files[stream] += ignored
        check_sources(files)
        for path, old, replacement in [
            (stream, guard, ""),
            (stream, guard, "#[allow(ffi_guard)]"),
            (stream, guard, f"/* {guard} */"),
            (stream, guard, guard + guard),
            (stream, guard, '#[export_name = "lance_other"]' + guard),
            (stream, "(cleanup)", "(fail_stop)"),
            (stream, "-> i32", "-> usize"),
            (stream, "-> i32 {", "-> i32 { let _ = std::panic::catch_unwind(|| ());"),
            (stream, "lance_close_stream(", "lance_stream_next("),
            (stream, "", export),
            (stream, "", export.replace("lance_added", "lance_test_added")),
            (stream, "", "use std::panic::catch_unwind as attempt;"),
            (stream, "", "use super::guard as nested;"),
            (stream, "", "use super::{guard as nested};"),
            (stream, "", "fn nested() { guard::call(); }"),
            ("rust/ffi/mod.rs", "pub(crate) mod guard;", ""),
            ("rust/ffi/mod.rs", "mod stream;", ""),
            ("rust/ffi/mod.rs", "#[cfg(lance_ffi_fault)]", ""),
            ("rust/ffi/merge.rs", "(cleanup)", "(fail_stop)"),
            ("rust/error.rs", "FfiPanic = 70", "FfiPanic = 71"),
            ("src/include/lance_common.hpp", "LANCE_FFI_PANIC = 70", "LANCE_FFI_PANIC = 71"),
            ("rust/error.rs", "NamespaceQueryRejected = 72", "NamespaceQueryRejected = 73"),
            ("src/include/lance_common.hpp", "LANCE_FFI_NAMESPACE_QUERY_REJECTED = 72", "LANCE_FFI_NAMESPACE_QUERY_REJECTED = 73"),
            (HEADER, 'extern "C" {', 'extern "C" {} {'),
            (HEADER, "lance_close_stream(", "lance_stream_next("),
        ]:
            with self.subTest(path=path, mutation=replacement):
                self.assertIn(old, files[path])
                changed = files[path].replace(old, replacement, 1)
                with self.assertRaises(ValueError):
                    check_sources({**files, path: changed})

    def test_archive_ownership(self):
        for line in ["lib.a:other.o:00 T lance_unknown", "lib.a:lance_duckdb_ffi-test.o:00 T lance_test_arm"]:
            with self.assertRaises(ValueError):
                list(symbols([line]))


if __name__ == "__main__":
    unittest.main()
