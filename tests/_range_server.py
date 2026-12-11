"""Localhost HTTP server with byte-Range support, laid out like the Hugging Face resolve API:
GET /<org>/<repo>/resolve/<rev>/<path>  ->  <root>/<org>/<repo>/<path>. Used by tests only (no external network)."""

from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional


class RangeServer:
    def __init__(self, root: Path, require_token: Optional[str] = None, ignore_range: bool = False):
        self.root = Path(root)
        self.require_token = require_token
        self.ignore_range = ignore_range
        self.log: List[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def do_GET(self):
                m = re.match(r"^/([^/]+)/([^/]+)/resolve/([^/]+)/(.+)$", self.path)
                auth = self.headers.get("Authorization")
                entry = {"path": self.path, "range": self.headers.get("Range"), "auth": auth, "bytes": 0}
                server.log.append(entry)
                if server.require_token and auth != f"Bearer {server.require_token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                if not m:
                    self.send_response(404)
                    self.end_headers()
                    return
                f = server.root / m.group(1) / m.group(2) / m.group(4)
                if not f.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                size = f.stat().st_size
                rng = self.headers.get("Range")
                if rng and not server.ignore_range:
                    a, b = re.match(r"bytes=(\d+)-(\d*)", rng).groups()
                    a = int(a)
                    b = min(int(b) if b else size - 1, size - 1)
                    with open(f, "rb") as fh:
                        fh.seek(a)
                        data = fh.read(max(0, b - a + 1))
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                else:
                    data = f.read_bytes()
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    self.wfile.write(data)
                    entry["bytes"] = len(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "RangeServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def bytes_served(self) -> int:
        return sum(e["bytes"] for e in self.log)
