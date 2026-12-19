"""Mutation tests for the source and archive inventory checks."""

import shutil
import tempfile
import unittest
from pathlib import Path

from check_ffi_guard import ROOT, check, symbols


class GuardChecks(unittest.TestCase):
    def test_source_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("rust", "src"):
                shutil.copytree(ROOT / folder, root / folder)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/ffi_guard_deferred.txt", root / "scripts")
            stream = "rust/ffi/stream.rs"
            guard = "#[ffi_guard_macros::ffi_guard]"
            export = '#[no_mangle] pub extern "C" fn lance_added() -> i32 { 0 }'
            with (root / stream).open("a") as f:
                f.write(f'\n// {export}\nconst TEXT: &str = r#"{export}"#;\n#[cfg(test)] mod extra {{ {export} }}\n')
                f.write(
                    "fn local() { let guard = lock(); drop(guard); }\n#[cfg(test)] mod probe { use super::guard; }\n"
                )
            check(root, [])
            nested = 'nested::call("nested", (), nested::Policy::Cleanup, || ()); let result = stream_next_inner'
            for file, before, after in [
                (stream, guard, ""),
                (stream, guard, "#[allow(ffi_guard)]"),
                (stream, guard, "#[allow(missing_ffi_guard)]"),
                (stream, "let result = stream_next_inner", "use super::guard as nested; " + nested),
                (stream, "let result = stream_next_inner", "use super::{guard as nested}; " + nested),
                ("rust/ffi/mod.rs", "pub(crate) mod guard;", ""),
                (stream, "-> i32", "-> usize"),
                (stream, guard, '#[export_name = "lance_other"]' + guard),
                ("scripts/ffi_guard_deferred.txt", "lance_merge_abort", "lance_stream_next"),
                (stream, guard, f"/* {guard} */"),
                (stream, guard, guard + guard),
                (stream, "(cleanup)", "(fail_stop)"),
                (stream, guard, export + "\n" + guard),
                (stream, "let result = stream_next_inner", "guard::call(); let result = stream_next_inner"),
                (stream, "lance_close_stream(", "lance_stream_next("),
                ("rust/ffi/mod.rs", "mod stream;", ""),
                ("rust/ffi/mod.rs", "#[cfg(lance_ffi_fault)]", ""),
                ("rust/error.rs", "FfiPanic = 70", "FfiPanic = 71"),
                ("src/include/lance_common.hpp", "LANCE_FFI_PANIC = 70", "LANCE_FFI_PANIC = 71"),
                ("src/include/lance_ffi.hpp", 'extern "C" {', 'extern "C" {} {'),
                ("src/include/lance_ffi.hpp", "lance_close_stream(", "lance_stream_next("),
            ]:
                with self.subTest(file=file, mutation=after):
                    path = root / file
                    original = path.read_text()
                    self.assertIn(before, original)
                    path.write_text(original.replace(before, after, 1))
                    try:
                        with self.assertRaises(ValueError):
                            check(root, [])
                    finally:
                        path.write_text(original)

    def test_archive_ownership(self):
        for line in ["lib.a:other.o:00 T lance_unknown", "lib.a:lance_duckdb_ffi-test.o:00 T lance_test_arm"]:
            with self.assertRaises(ValueError):
                list(symbols([line]))


if __name__ == "__main__":
    unittest.main()
