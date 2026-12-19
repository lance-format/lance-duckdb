"""After `GEN=ninja make release`, run this script with Python 3.9+ on Linux x86-64.
Append --local to run only the checks that do not need an HTTP listener.

Reuse the shell's static extension registration and link dependencies. Replace
the shell main and the Rust archive, so the driver and SQL use the same guard.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/release"
TARGET = "x86_64-unknown-linux-gnu"


def driver(mode):
    # Pass the test cfg only to this crate, not to its dependencies. Keep
    # test artifacts out of the extension's regular CMake/Cargo output tree.
    target_dir = ROOT / "build/ffi-fault" / mode
    env = os.environ.copy()
    env.pop("CARGO_PROFILE_RELEASE_PANIC", None)
    if mode == "unwind":
        env["CARGO_PROFILE_RELEASE_PANIC"] = "unwind"
    subprocess.run(
        [
            "cargo",
            "rustc",
            "--locked",
            "--release",
            "--lib",
            "--target",
            TARGET,
            "--target-dir",
            str(target_dir),
            "--",
            "--cfg",
            "lance_ffi_fault",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    archive = target_dir / TARGET / "release/liblance_duckdb_ffi.a"
    output = target_dir / "namespace_boundary"
    commands = subprocess.check_output(["ninja", "-t", "commands", "duckdb"], cwd=BUILD)
    link = shlex.split(commands.decode().splitlines()[-1])
    if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
        raise RuntimeError("expected a Ninja release shell link command")
    link = link[2:-2]
    (main,) = [arg for arg in link if arg.endswith("/shell_main.cpp.o")]
    (ffi,) = [arg for arg in link if arg.endswith("/liblance_duckdb_ffi.a")]
    link[link.index("-o") + 1] = str(output)
    link[link.index(ffi)] = str(archive)
    index = link.index(main)
    link[index : index + 1] = [str(HERE / name) for name in ("namespace_boundary.cpp", "read_abi.cpp", "read_sql.cpp")]
    link[1:1] = [
        "-std=c++17",
        "-I" + str(ROOT / "duckdb/src/include"),
        "-I" + str(ROOT / "src/include"),
    ]
    subprocess.run(link, cwd=BUILD, check=True)
    return str(output)


if __name__ == "__main__":
    subprocess.run(
        [
            sys.executable,
            str(HERE / "run_namespace_boundary.py"),
            driver("abort"),
            driver("unwind"),
            *sys.argv[1:],
        ],
        check=True,
    )
