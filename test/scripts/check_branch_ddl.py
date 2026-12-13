"""Exercise catalog-only branch changes without access to the table's storage."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from check_directory_time_travel import binding_connections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    changes = []
    catalog = {}
    lists = []
    allow_list = True
    repeat = False
    managed = True
    denied = False
    tables = ["Sales"]

    def respond(path, query, body):
        if path.endswith("/namespace/default/list"):
            return 200, {"namespaces": []}
        if path.endswith("/namespace/default/table/list"):
            return 200, {"tables": tables}
        if path.endswith("/namespace/second/list"):
            return 200, {"namespaces": []}
        if path.endswith("/namespace/second/table/list"):
            return 200, {"tables": ["sales"]}
        if path.endswith("/table/default$sales/describe"):
            return 404, {"code": 4, "error": "table not found"}
        if "/table/second$sales/" in path:
            if path.endswith("/describe"):
                return 200, {"managed_versioning": True}
            if path.endswith("/tags/list"):
                return 200, {"tags": {"v1": {"version": 1, "manifestSize": 0}}}
            if path.endswith("/branches/delete"):
                changes.append(("second", body["name"]))
                return 200, {}
        if "/table/default$Sales/" in path:
            op = path.split("/table/default$Sales/")[1]
            if op != "branches/list" and body.get("id") != ["default", "Sales"]:
                return 400, {"code": 13, "error": "wrong table identifier"}
            if op == "describe" and not body.get("load_detailed_metadata"):
                return 200, {"managed_versioning": managed}
            if op == "branches/list":
                lists.append(query.get("page_token"))
                if not allow_list:
                    return 403, {"code": 15, "error": "branch listing denied"}
                if repeat or "page_token" not in query:
                    return 200, {"branches": {}, "page_token": "more"}
                if query["page_token"] != ["more"]:
                    return 400, {"code": 13, "error": "wrong page token"}
                return 200, {"branches": catalog}
            if op in ("branches/create", "branches/delete"):
                changes.append((op, body["name"], body.get("from_branch"), body.get("from_version")))
                if denied:
                    return 403, {"code": 15, "error": "branch permission denied"}
                if op == "branches/create":
                    parent = body.get("from_branch")
                    if parent and parent not in catalog:
                        return 400, {"code": 13, "error": f"unknown parent {parent}"}
                    catalog[body["name"]] = {
                        "parentBranch": parent,
                        "parentVersion": body.get("from_version", 1),
                        "createAt": 123,
                        "manifestSize": 42,
                        "metadata": {"owner": "sql"},
                    }
                else:
                    catalog.pop(body["name"])
                return 200, {}
        return 400, {"code": 13, "error": f"unexpected request {path} {body}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def request(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            url = urlsplit(self.path)
            code, response = respond(unquote(url.path), parse_qs(url.query), body)
            data = json.dumps(response).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = request

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with binding_connections(args.library) as (sql, _, _):

                def expect_error(statement, message):
                    try:
                        sql(statement)
                    except RuntimeError as err:
                        if message not in str(err):
                            raise
                    else:
                        raise AssertionError(f"{statement} succeeded, expected {message!r}")

                sql(f"ATTACH 'default' AS ns (TYPE LANCE, ENDPOINT 'http://127.0.0.1:{server.server_port}')")
                sql(f"ATTACH 'second' AS other (TYPE LANCE, ENDPOINT 'http://127.0.0.1:{server.server_port}')")
                sql("SET search_path = 'ns.main,other.main'")
                # A cold lookup must skip the first catalog's differently cased Sales.
                assert sql("SELECT count(*) FROM lance_tags('sales')", 1) == [1]
                sql("ALTER TABLE sales DROP BRANCH 'target'")
                assert changes == [("second", "target")], changes
                changes.clear()
                alter = "ALTER TABLE ns.main.Sales "
                create = alter + "CREATE BRANCH 'dev'"
                drop = alter + "DROP BRANCH 'dev'"
                sql("BEGIN")
                expect_error(create, "autocommit")
                sql("ROLLBACK")
                tables.append("sales")
                expect_error(create, "Ambiguous")
                tables.pop()
                managed = False
                expect_error(create, "managed REST")
                managed = True
                listing = "SELECT count(*) FROM lance_branches('ns.main.Sales')"
                assert sql(listing, 1) == [0]
                assert lists == [None, ["more"]], lists
                allow_list = False
                lists.clear()
                assert not changes, changes
                sql(create)
                expect_error(alter + "CREATE BRANCH 'child' FROM BRANCH 'DEV'", "unknown parent DEV")
                sql(alter + "CREATE BRANCH 'child' FROM BRANCH 'dev' AT VERSION 2")
                assert not lists, lists
                expect_error(listing, "branch listing denied")
                allow_list = True
                repeat = True
                expect_error(listing, "repeated branch page token")
                repeat = False
                assert sql(listing, 1) == [2]
                assert sql(
                    listing + " WHERE branch='child' AND parent_branch='dev' AND parent_version=2 "
                    "AND epoch(created_at)=123 AND manifest_size=42 AND metadata['owner']='sql'",
                    1,
                ) == [1]
                sql(alter + "DROP BRANCH 'child'")
                denied = True
                expect_error(drop, "branch permission denied")
                denied = False
                assert sql(listing + " WHERE branch='dev' AND parent_branch IS NULL", 1) == [1]
                sql(drop)
                assert sql(listing, 1) == [0]
                assert changes == [
                    ("branches/create", "dev", None, None),
                    ("branches/create", "child", "DEV", None),
                    ("branches/create", "child", "dev", 2),
                    ("branches/delete", "child", None, None),
                    ("branches/delete", "dev", None, None),
                    ("branches/delete", "dev", None, None),
                ], changes
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
