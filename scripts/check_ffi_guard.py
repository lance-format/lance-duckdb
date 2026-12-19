#!/usr/bin/env python3
"""Check the internal Lance ABI inventory and panic policies.

Usage: python3 scripts/check_ffi_guard.py [normal-archive.a ...]
Only the repository's declaration forms are supported. Review signature
changes separately. Symbol names alone cannot establish ABI compatibility.
"""

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEANUP = {
    "lance_close_dataset",
    "lance_close_session",
    "lance_close_stream",
    "lance_free_batch",
    "lance_free_blob_range_results",
    "lance_free_exec_plan",
    "lance_free_field_stats_list",
    "lance_free_fragment_list",
    "lance_free_fragment_stats_list",
    "lance_free_named_field_stats_list",
    "lance_free_scalar_indexed_columns",
    "lance_free_schema",
    "lance_free_string",
    "lance_free_string_list",
}
FAIL_STOP = {
    "lance_debug_reset_counters",
    "lance_last_error_code",
    "lance_last_error_message",
    "lance_set_interrupt_check",
}
PARTITIONS = "lance_exec_plan_partition_count"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(label, actual, expected):
    for name, count in Counter(actual).items():
        require(count == 1, f"{label}: duplicate {name}")
    diff = set(actual) ^ set(expected)
    require(not diff, f"{label}: symbol mismatch {sorted(diff)}")


# Hide comments and literals before matching declarations or counting braces.
LITERAL = re.compile(
    r'//[^\n]*|/\*.*?\*/|\b(?:b|c)?r(#*)".*?"\1|R"(\w*)\(.*?\)\2"' r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""",
    re.S,
)


def clean(path):
    return LITERAL.sub(lambda m: '"C"' if m[0] == '"C"' else " ", path.read_text())


def block_end(text, start):
    depth = 1
    for brace in re.finditer(r"[{}]", text[start:]):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            return start + brace.end()
    raise ValueError("unbalanced braces")


def production(text):
    # Exclude individual test items as well as whole test modules.
    text = re.sub(r"#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+\w+\s*;", "", text)
    tests = re.compile(r"#\[(?:test|cfg\((?:all\()?test\b[^\]]*)\][^{;]*\{")
    for match in reversed(list(tests.finditer(text))):
        text = text[: match.start()] + text[block_end(text, match.end()) :]
    return text


EXPORT = re.compile(
    r'#\[no_mangle\]\s*(?:#\[allow\([^]]+\)\]\s*)?'
    r'(?:(#\[ffi_guard_macros::ffi_guard(?:\((cleanup|fail_stop)\))?\])\s*)?'
    r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(lance_\w+)\s*\([^{};]*?\)'
    r'\s*(?:->\s*([^{};]+))?\s*\{'
)
UNCLASSIFIED = re.compile(r"\b(?:no_mangle|export_name|ffi_guard)\b|\bfn\s+lance_\w+")
# Only the macro should reference the guard runtime. Reject qualified paths
# and imports (including grouped imports and aliases), not local lock guards.
RUNTIME_REFERENCE = re.compile(r"\bguard\s*::|\buse\s+[^;]*\bguard\b")


def rust_exports(root, deferred):
    names = []
    modules = {root: production(clean(root / "lib.rs")), root / "ffi": production(clean(root / "ffi/mod.rs"))}
    policies = dict.fromkeys(deferred, "deferred")
    policies.update(dict.fromkeys(CLEANUP, "cleanup"))
    policies.update(dict.fromkeys(FAIL_STOP, "fail_stop"))
    require(re.search(r"\bmod\s+ffi\s*;", modules[root]), "rust/lib.rs: missing ffi module")
    require(
        re.search(r"#\[cfg\(lance_ffi_fault\)\]\s*pub\(crate\) mod fault;", modules[root / "ffi"])
        and len(re.findall(r"\bmod\s+fault\s*;", modules[root / "ffi"])) == 1,
        "rust/ffi/mod.rs: fault module must be test-only",
    )
    require(re.search(r"\bmod\s+guard\s*;", modules[root / "ffi"]), "rust/ffi/mod.rs: missing guard module")
    for path in root.rglob("*.rs"):
        if path == root / "ffi/fault.rs":
            continue
        text = production(clean(path))
        if path != root / "ffi/guard.rs":
            require(not RUNTIME_REFERENCE.search(text), f"{path}: direct guard reference outside the macro")
        for match in EXPORT.finditer(text):
            attribute, policy, name, result = match.groups()
            body = text[match.end() : block_end(text, match.end())]
            require(not re.search(r"\bcatch_unwind\b", body), f"{path}: nested catch in {name}")
            require(
                re.search(rf"\bmod\s+{path.stem}\s*;", modules.get(path.parent, "")),
                f"{path}: export outside registered modules",
            )
            require(not name.startswith("lance_test_"), f"{path}: test export {name}")
            kind = policy or ("error" if attribute else "deferred")
            expected = policies.get(name, "error")
            require(kind == expected, f"{path}: {name} expected {expected}, found {kind}")
            result = (result or "").strip()
            require((result == "usize") == (name == PARTITIONS), f"{path}: unexpected usize policy on {name}")
            if kind == "error":
                require(
                    result in ("i32", "i64", "usize") or result.startswith("*"), f"{path}: {name} has no failure value"
                )
            if name in CLEANUP:
                require(not result, f"{path}: cleanup {name} must return void")
            names.append(name)
        unknown = UNCLASSIFIED.search(EXPORT.sub("", text))
        if unknown:
            raise ValueError(f"{path}: unclassified export or nested guard: {unknown[0]}")
    return names


def declarations(path):
    text = clean(path)
    linkage = re.search(r'extern\s+"C"\s*\{', text)
    require(linkage, f"{path}: missing C linkage")
    end = block_end(text, linkage.end())
    require(not re.search(r"\blance_\w+", text[: linkage.start()] + text[end:]), f"{path}: export outside C linkage")
    text = text[linkage.end() : end]
    decl = re.compile(r"\b(?:const\s+)?\w+\s*\**\s*\b(lance_\w+)\s*\([^;{}]*\)\s*;")
    unknown = re.search(r"\blance_\w+", decl.sub("", text))
    if unknown:
        raise ValueError(f"{path}: unclassified declaration {unknown[0]}")
    return decl.findall(text)


def check_errors(root):
    rust = production(clean(root / "rust/error.rs"))
    require(re.search(r"\bIndexAlreadyExists\s*=\s*69\s*,", rust), "rust/error.rs: expected IndexAlreadyExists = 69")
    for variant, number, file, constant in [
        ("NamespaceTableNotFound", 57, "lance_storage.cpp", "LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND"),
        ("NamespaceUnsupported", 64, "lance_storage.cpp", "NAMESPACE_UNSUPPORTED"),
        ("OutOfMemory", 65, "lance_scan.cpp", "LANCE_FFI_OUT_OF_MEMORY"),
        ("IndexNotFound", 67, "lance_index.cpp", "INDEX_NOT_FOUND"),
        ("FfiPanic", 70, "include/lance_common.hpp", "LANCE_FFI_PANIC"),
    ]:
        cpp = clean(root / "src" / file)
        require(
            re.findall(rf"\b{variant}\s*=\s*(\d+)\s*,", rust) == [str(number)],
            f"rust/error.rs: expected {variant} = {number}",
        )
        require(
            re.findall(rf"\b{constant}\s*=\s*(\d+)\s*;", cpp) == [str(number)],
            f"{file}: expected {constant} = {number}",
        )


def symbols(lines):
    for line in lines:
        if " lance_" not in line:
            continue
        match = re.search(r":([^:]+):[0-9a-fA-F]+\s+(\w)\s+(lance_\w+)\s*$", line)
        require(match, f"unexpected nm output: {line.strip()}")
        member, kind, name = match.groups()
        require(not name.startswith("lance_test_"), f"test symbol in production archive: {name}")
        # Lance linalg contributes native AMX kernels to the same staticlib.
        if member.endswith("-amx_fp16.o") and name.startswith("lance_amx_"):
            continue
        require(
            member.startswith("lance_duckdb_ffi-") and kind == "T", f"unclassified archive definition: {line.strip()}"
        )
        yield name


def check(root, archives):
    deferred = (root / "scripts/ffi_guard_deferred.txt").read_text().split()
    rust = rust_exports(root / "rust", set(deferred))
    header = declarations(root / "src/include/lance_ffi.hpp")
    compare("Rust", rust, header)
    compare("lance_ffi.hpp", header, rust)
    compare("deferred", deferred, set(rust) & set(deferred))
    require(CLEANUP | FAIL_STOP | {PARTITIONS} <= set(rust) - set(deferred), "missing special-case export")
    counts = (len(rust) - len(deferred) - len(CLEANUP) - len(FAIL_STOP), len(CLEANUP), len(FAIL_STOP), len(deferred))
    require(counts == (53, 14, 4, 80), f"review error, cleanup, fail-stop and deferred counts: {counts}")
    check_errors(root)
    for archive in archives:
        with subprocess.Popen(
            ["nm", "-g", "--defined-only", "-A", archive], stdout=subprocess.PIPE, universal_newlines=True
        ) as nm:
            compare(archive, list(symbols(nm.stdout)), rust)
        require(nm.returncode == 0, f"nm failed for {archive}")
    print(
        f"{len(rust)-len(deferred)} guarded (53 error, 14 cleanup, 4 fail-stop), {len(deferred)} deferred, {len(archives)} archives"
    )


if __name__ == "__main__":
    try:
        check(ROOT, sys.argv[1:])
    except (OSError, ValueError) as error:
        sys.exit(str(error))
