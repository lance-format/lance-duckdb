# Rust Implementation Guidelines

Unless Lance upstream conventions dictate otherwise, follow the defaults below. These are guidelines, not immutable constraints.

## Unsafe & FFI Conventions

- Every `unsafe` block must have a `// SAFETY:` comment. Minimize unsafe scope.
- All public FFI functions follow a two-layer pattern: an outer `#[no_mangle] pub unsafe extern "C"` wrapper that converts between C types and error codes, and an inner function returning `FfiResult<T>`. See existing functions in `rust/ffi/` for the canonical pattern.
- Return `0` for success, `-1` for error. On error, store details via `set_last_error(code, message)` into thread-local storage. C++ retrieves errors via `lance_last_error_code()` / `lance_last_error_message()`.
- Transfer ownership to C with `Box::into_raw()`; reclaim with `Box::from_raw()` in the corresponding `lance_free_*()` function.
- When adding new error variants, append to the `ErrorCode` enum in `rust/error.rs` rather than reusing existing codes.

## FFI panic handling

The default release profile uses `panic = "abort"`. In an unwind build,
`#[ffi_guard_macros::ffi_guard]` catches a panic on the calling thread and
sets last-error code 70 with the export name. The failure return is null or
-1, except for the execution partition count, which returns zero. The
`cleanup` policy preserves the caller's error. The `fail_stop` policy keeps
error access and control operations fatal on panic. A worker panic remains
subject to its task's join handling.

Keep owners alive until all conversions succeed. Initialize output slots
before fallible work and publish values together at the end. In C++, own all
returned handles and strings before copying a URI or allocating a cache entry.
A pending namespace registration can return a URI without a dataset.

Take the error on the calling thread before another operation can replace it.
Use `LanceTakeCheckedError` before retrying, falling back, or converting a
failure into an argument error. It throws an IO exception for code 70 and
returns the original snapshot for ordinary errors. Format that snapshot once
the caller has decided which error takes precedence.

Transfer a transaction or consuming DML handle exactly once, even on error.
Keep Arrow inputs in wrappers until the callee clears their release hooks.
A const schema is borrowed. A failed commit can leave a published manifest.
Invalidate the affected cache entry, stop subsequent writes and check the
dataset version before retrying. Local rollback cannot undo published writes.

Run `python3 scripts/check_ffi_guard.py` to check the Rust and C declarations and
policy assignments for every export. Pass normal static archives
as additional arguments on Linux to check their symbols. Review parameter
and return types separately whenever changing the ABI.

After `GEN=ninja make release` on Linux x86-64, run
`python3 test/ffi/check_boundary.py` for both panic strategies.
The script builds private drivers with `--cfg lance_ffi_fault` applied only
to the FFI crate. The tests use subprocesses and a loopback HTTP fixture.
Keep this cfg out of distribution builds.
