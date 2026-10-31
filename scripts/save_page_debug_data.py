"""Receive one debug message from the game page and save it. Use for fault finding only.

Use:  uv run python scripts/save_page_debug_data.py   (port 8792, saves output/page_debug.json, then stops)
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def _headers(self) -> None:
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin") or "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._headers()

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Path("output").mkdir(exist_ok=True)
        Path("output/page_debug.json").write_bytes(body)
        self._headers()
        self.server.received = True

    def log_message(self, *arguments) -> None:
        return


server = HTTPServer(("127.0.0.1", 8792), Handler)
server.received = False
server.timeout = 60
while not server.received:
    server.handle_request()
print("saved", Path("output/page_debug.json").stat().st_size, "bytes")
