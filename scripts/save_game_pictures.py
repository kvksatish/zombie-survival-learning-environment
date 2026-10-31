"""Receive game pictures from the page and save them. Port 8792, folder output/showcase/pictures.

Use:  uv run python scripts/save_game_pictures.py   (stops after 20 minutes)
Each message is JSON: {"name": "fight-001", "picture": "data:image/jpeg;base64,...", "facts": {...}}
"""

from __future__ import annotations

import base64
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

FOLDER = Path("output/showcase/pictures")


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
        message = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        name = re.sub(r"[^a-z0-9-]", "", str(message["name"]))[:40]
        FOLDER.mkdir(parents=True, exist_ok=True)
        (FOLDER / f"{name}.jpg").write_bytes(base64.b64decode(message["picture"].split(",", 1)[1]))
        (FOLDER / f"{name}.json").write_text(json.dumps(message.get("facts", {})))
        self._headers()

    def log_message(self, *arguments) -> None:
        return


server = HTTPServer(("127.0.0.1", 8792), Handler)
server.timeout = 5
end = time.monotonic() + 1200
while time.monotonic() < end:
    server.handle_request()
