"""Check the read-side FFI drivers with Python 3.9+ on Linux.

Use --local for the subset that needs no HTTP listener. The default run
requires every check, including the REST fixture.
"""

import argparse
import json
import os
import resource
import shutil
import signal
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

FIXTURE = Path(__file__).resolve().parents[2] / "test/data/test_data.lance"
TABLES = ("alpha", "beta")
CHILDREN = ("child1", "child2")
LIST = "/v1/namespace/default/table/list"
DISCOVER = "/v1/namespace/default/list"
UNSUPPORTED = "/v1/namespace/unsupported/list"


def run(exe, mode, root, endpoint="http://127.0.0.1:1"):
    env = os.environ.copy()
    env.pop("LANCE_EXEC_PUSHDOWN_FAILFAST", None)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    p = subprocess.run(
        [exe.resolve(), mode, root, endpoint],
        timeout=60,
        capture_output=True,
        text=True,
        env=env,
    )
    if mode == "callback":
        ok = p.returncode == -signal.SIGABRT and "lance-ffi-unexpected-callback-error" in p.stderr
    elif mode == "abort" or mode.startswith("lance_"):
        operation = 1 if mode == "abort" else 4
        ok = p.returncode == -signal.SIGABRT and f"lance-ffi-fault:{operation}:1 " in p.stderr
    else:
        ok = p.returncode == 0
    if not ok:
        raise RuntimeError(f"{mode} exited with {p.returncode}\n{p.stdout}\n{p.stderr}")
    print(f"{mode} passed", flush=True)


def rest(exe, root):
    routes = {
        ("GET", LIST): (200, {"tables": TABLES}),
        ("GET", DISCOVER): (200, {"namespaces": CHILDREN}),
        ("GET", UNSUPPORTED): (406, {"code": 0, "error": "unsupported"}),
    }
    for child in CHILDREN:
        routes["GET", f"/v1/namespace/default${child}/table/list"] = (
            200,
            {"tables": []},
        )
    for table in TABLES:
        routes["POST", f"/v1/table/default${table}/describe"] = (
            200,
            {
                "location": str(root / f"{table}.lance"),
                "schema": {"fields": [{"name": "id", "nullable": True, "type": {"type": "int64"}}]},
            },
        )
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            key = self.command, unquote(urlsplit(self.path).path)
            requests.append(key)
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
            run(exe, "abi", root, endpoint)
            if requests != [("GET", LIST)] * 5 + [("GET", DISCOVER)] * 5:
                raise RuntimeError(f"unexpected ABI requests: {requests}")
            requests.clear()
            run(exe, "sql", root, endpoint)
            # Same five requests per list as the ABI, plus CTAS planning and
            # one final SHOW TABLES. Every other route must be read-only.
            # One direct unsupported call and one SQL discovery, cached on retry.
            if (
                requests.count(("GET", UNSUPPORTED)) != 2
                or requests.count(("GET", DISCOVER)) != 5
                or requests.count(("GET", LIST)) != 7
                or set(requests) - routes.keys()
            ):
                raise RuntimeError(f"unexpected SQL requests: {requests}")
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abort", type=Path)
    parser.add_argument("unwind", type=Path)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="lance-namespace-boundary-") as tmp:
        root = Path(tmp).resolve()
        for name in TABLES:
            shutil.copytree(FIXTURE, root / f"{name}.lance")
        run(args.abort, "abort", root)
        run(args.unwind, "local", root)
        run(args.unwind, "callback", root)
        for symbol in (
            "lance_last_error_code",
            "lance_last_error_message",
            "lance_set_interrupt_check",
            "lance_debug_reset_counters",
        ):
            run(args.unwind, symbol, root)
        if not args.local:
            rest(args.unwind, root)


if __name__ == "__main__":
    main()
