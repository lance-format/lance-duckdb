#!/usr/bin/env python3
"""Check the internal Lance ABI inventory and panic policies.

Usage: python3 scripts/check_ffi_guard.py [normal-archive.a ...]
Only the repository's declaration forms are supported. Review signature
changes separately. Symbol names alone cannot establish ABI compatibility.
"""

import re
import subprocess
import sys
from collections import Counter, defaultdict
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
HEADER = "src/include/lance_ffi.hpp"
DEFERRED = "scripts/ffi_guard_deferred.txt"
ERROR_CODES = [
    ("NamespaceTableNotFound", 57, "src/lance_storage.cpp", "LANCE_FFI_NAMESPACE_TABLE_NOT_FOUND"),
    ("NamespaceUnsupported", 64, "src/lance_storage.cpp", "NAMESPACE_UNSUPPORTED"),
    ("OutOfMemory", 65, "src/lance_scan.cpp", "LANCE_FFI_OUT_OF_MEMORY"),
    ("IndexNotFound", 67, "src/lance_index.cpp", "INDEX_NOT_FOUND"),
    ("FfiPanic", 70, "src/include/lance_common.hpp", "LANCE_FFI_PANIC"),
]


def read_sources(root):
    files = {HEADER, DEFERRED} | {path for _, _, path, _ in ERROR_CODES}
    files.update(path.relative_to(root).as_posix() for path in (root / "rust").rglob("*.rs"))
    return {path: (root / path).read_text() for path in files}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(label, actual, expected):
    counts = Counter(actual)
    for name, count in counts.items():
        require(count == 1, f"{label}: duplicate {name}")
    diff = counts.keys() ^ expected
    require(not diff, f"{label}: symbol mismatch {sorted(diff)}")


# Hide comments and literals before matching declarations or counting braces.
LITERAL = re.compile(
    r'//[^\n]*|/\*.*?\*/|\b(?:b|c)?r(#*)".*?"\1|R"(\w*)\(.*?\)\2"' r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""",
    re.S,
)


def clean(text):
    return LITERAL.sub(lambda m: '"C"' if m[0] == '"C"' else " ", text)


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


def rust_exports(files):
    modules = files["rust/ffi/mod.rs"]
    require(re.search(r"\bmod\s+ffi\s*;", files["rust/lib.rs"]), "rust/lib.rs: missing ffi module")
    require(re.search(r"\bmod\s+guard\s*;", modules), "rust/ffi/mod.rs: missing guard module")
    require(
        re.search(r"#\[cfg\(lance_ffi_fault\)\]\s*pub\(crate\) mod fault;", modules)
        and len(re.findall(r"\bmod\s+fault\s*;", modules)) == 1,
        "rust/ffi/mod.rs: fault module must be test-only",
    )
    registered = set()
    for directory, source in [("rust", files["rust/lib.rs"]), ("rust/ffi", modules)]:
        registered.update(f"{directory}/{mod}.rs" for mod in re.findall(r"\bmod\s+(\w+)\s*;", source))
    policies = defaultdict(set)
    names = set()
    for path, text in files.items():
        if path == "rust/ffi/fault.rs":
            continue
        if path != "rust/ffi/guard.rs":
            require(not RUNTIME_REFERENCE.search(text), f"{path}: direct guard reference outside the macro")
        unknown = UNCLASSIFIED.search(EXPORT.sub("", text))
        if unknown:
            raise ValueError(f"{path}: unclassified export: {unknown[0]}")
        for match in EXPORT.finditer(text):
            attribute, policy, name, result = match.groups()
            require(path in registered, f"{path}: unregistered export {name}")
            require(name not in names, f"{path}: duplicate {name}")
            require(not name.startswith("lance_test_"), f"{path}: test export {name}")
            body = text[match.end() : block_end(text, match.end())]
            require(not re.search(r"\bcatch_unwind\b", body), f"{path}: nested catch in {name}")
            # The macro checks general return types. Only one symbol may use zero for failure.
            require(((result or "").strip() == "usize") == (name == PARTITIONS), f"{path}: unexpected usize on {name}")
            names.add(name)
            policies[policy or ("error" if attribute else "deferred")].add(name)
    compare("cleanup", policies["cleanup"], CLEANUP)
    compare("fail-stop", policies["fail_stop"], FAIL_STOP)
    require(PARTITIONS in policies["error"], "missing guarded partition count")
    counts = tuple(len(policies[k]) for k in ("error", "cleanup", "fail_stop", "deferred"))
    require(counts == (53, 14, 4, 80), f"review error, cleanup, fail-stop and deferred counts: {counts}")
    return names, policies["deferred"]


def declarations(text):
    linkage = re.search(r'extern\s+"C"\s*\{', text)
    require(linkage, f"{HEADER}: missing C linkage")
    end = block_end(text, linkage.end())
    decl = re.compile(r"\b(?:const\s+)?\w+\s*\**\s*\b(lance_\w+)\s*\([^;{}]*\)\s*;")
    block = text[linkage.end() : end]
    unknown = re.search(r"\blance_\w+", text[: linkage.start()] + decl.sub("", block) + text[end:])
    if unknown:
        raise ValueError(f"{HEADER}: unclassified declaration {unknown[0]}")
    return decl.findall(block)


def check_sources(files):
    sources = {path: clean(text) for path, text in files.items()}
    rust = {path: production(text) for path, text in sources.items() if path.endswith(".rs")}
    names, deferred = rust_exports(rust)
    compare(HEADER, declarations(sources[HEADER]), names)
    compare(DEFERRED, files[DEFERRED].split(), deferred)

    def check_code(path, name, code):
        text, end = (rust[path], ",") if path in rust else (sources[path], ";")
        values = re.findall(rf"\b{name}\s*=\s*(\d+)\s*{end}", text)
        require(values == [str(code)], f"{path}: expected {name} = {code}")

    check_code("rust/error.rs", "IndexAlreadyExists", 69)
    for variant, number, file, constant in ERROR_CODES:
        check_code("rust/error.rs", variant, number)
        check_code(file, constant, number)
    return names, deferred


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
    names, deferred = check_sources(read_sources(root))
    for archive in archives:
        with subprocess.Popen(
            ["nm", "-g", "--defined-only", "-A", archive], stdout=subprocess.PIPE, universal_newlines=True
        ) as nm:
            compare(archive, symbols(nm.stdout), names)
        require(nm.returncode == 0, f"nm failed for {archive}")
    print(f"{len(names - deferred)} guarded, {len(deferred)} deferred, {len(archives)} archives")


if __name__ == "__main__":
    try:
        check(ROOT, sys.argv[1:])
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
