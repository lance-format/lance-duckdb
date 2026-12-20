"""Linux x86-64 ABI and SQL tests after GEN=ninja make release.

Use --local to skip the REST fixture when loopback HTTP is unavailable.
"""

import argparse
import json
import os
import resource
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/release"
PRIVATE = ROOT / "build/ffi-fault"
TARGET = "x86_64-unknown-linux-gnu"
FIXTURE = ROOT / "test/data/test_data.lance"
TABLES = ("alpha", "beta")
CHILDREN = ("child1", "child2")
LIST = "/v1/namespace/default/table/list"
DISCOVER = "/v1/namespace/default/list"
UNSUPPORTED = "/v1/namespace/unsupported/list"


def build_drivers():
    # Reuse the shell's static extension registration. Replace main and the Rust
    # archive so SQL and the test probes operate on the same extension instance.
    commands = subprocess.check_output(["ninja", "-t", "commands", "duckdb"], cwd=BUILD, text=True)
    link = shlex.split(commands.splitlines()[-1])
    if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
        raise RuntimeError("expected a Ninja release shell link command")
    link = link[2:-2]
    (main,) = [i for i, arg in enumerate(link) if arg.endswith("/shell_main.cpp.o")]
    (ffi,) = [i for i, arg in enumerate(link) if arg.endswith("/liblance_duckdb_ffi.a")]
    PRIVATE.mkdir(exist_ok=True)
    link[main] = str(PRIVATE / "read_boundary.o")
    source = ROOT / "test/ffi/read_boundary.cpp"
    defines = [arg for arg in link if arg.startswith("-D")]
    subprocess.run(
        [link[0], *defines, "-std=c++17", "-Iduckdb/src/include", "-Isrc/include", "-c", source, "-o", link[main]],
        cwd=ROOT,
        check=True,
    )
    for mode in ("abort", "unwind"):
        target_dir = PRIVATE / mode
        env = os.environ.copy()
        env.pop("CARGO_PROFILE_RELEASE_PANIC", None)
        if mode == "unwind":
            env["CARGO_PROFILE_RELEASE_PANIC"] = "unwind"
        # Arguments after "--" apply only to the FFI crate.
        cargo = ["cargo", "rustc", "--locked", "--release", "--lib", "--target", TARGET, "--target-dir", target_dir]
        subprocess.run(cargo + ["--", "--cfg", "lance_ffi_fault"], cwd=ROOT, env=env, check=True)
        link[ffi] = str(target_dir / TARGET / "release/liblance_duckdb_ffi.a")
        link[link.index("-o") + 1] = str(target_dir / "read_boundary")
        subprocess.run(link, cwd=BUILD, check=True)


def run(mode, root, endpoint=""):
    exe = PRIVATE / ("abort" if mode == "abort" else "unwind") / "read_boundary"
    env = os.environ.copy()
    env.pop("LANCE_EXEC_PUSHDOWN_FAILFAST", None)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    p = subprocess.run(
        [exe, mode, root, endpoint],
        timeout=60,
        capture_output=True,
        text=True,
        env=env,
    )
    if mode == "callback":
        ok = p.returncode == -signal.SIGABRT and "lance-ffi-unexpected-callback-error" in p.stderr
    elif mode == "abort" or mode.startswith("lance_"):
        operation = "lance_dir_namespace_list_tables" if mode == "abort" else mode
        ok = p.returncode == -signal.SIGABRT and f"lance-ffi-fault:{operation}:1 " in p.stderr
    else:
        ok = p.returncode == 0
    if not ok:
        raise RuntimeError(f"{mode} exited with {p.returncode}\n{p.stdout}\n{p.stderr}")
    print(f"{mode} passed", flush=True)


def rest(root):
    routes = {
        ("GET", LIST): (200, {"tables": TABLES}),
        ("GET", DISCOVER): (200, {"namespaces": CHILDREN}),
        ("GET", UNSUPPORTED): (406, {"code": 0, "error": "unsupported"}),
    }
    for child in CHILDREN:
        routes["GET", f"/v1/namespace/default${child}/table/list"] = 200, {"tables": []}
    for table in TABLES:
        routes["POST", f"/v1/table/default${table}/describe"] = (
            200,
            {
                "location": str(root / f"{table}.lance"),
                "schema": {"fields": [{"name": "id", "nullable": True, "type": {"type": "int64"}}]},
            },
        )
    requests = Counter()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            key = self.command, unquote(urlsplit(self.path).path)
            requests[key] += 1
            status, payload = routes.get(key, (405, {"code": 15, "error": "unexpected request"}))
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_port}"
        try:
            # Per operation: inner makes no request, prepare and publish make
            # one each, and the three successful retries each make one.
            run("abi", root, endpoint)
            if requests != {("GET", LIST): 5, ("GET", DISCOVER): 5}:
                raise RuntimeError(f"unexpected ABI requests: {requests}")
            requests.clear()
            run("sql", root, endpoint)
            # Same five requests per list as the ABI, plus CTAS planning and
            # one final SHOW TABLES. Every other route must be read-only.
            # One direct unsupported call and one SQL discovery, cached on retry.
            if (
                requests["GET", UNSUPPORTED] != 2
                or requests["GET", DISCOVER] != 5
                or requests["GET", LIST] != 7
                or set(requests) - routes.keys()
            ):
                raise RuntimeError(f"unexpected SQL requests: {requests}")
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    build_drivers()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="lance-ffi-") as tmp:
        root = Path(tmp).resolve()
        for name in TABLES:
            shutil.copytree(FIXTURE, root / f"{name}.lance")
        run("abort", root)
        run("local", root)
        run("callback", root)
        for symbol in (
            "lance_last_error_code",
            "lance_last_error_message",
            "lance_set_interrupt_check",
            "lance_debug_reset_counters",
        ):
            run(symbol, root)
        if not args.local:
            rest(root)


if __name__ == "__main__":
    main()
