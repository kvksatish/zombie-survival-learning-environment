"""Link between game pages in Chrome and a local Python trainer.

The page sends each observation to this server and waits for the action.
One server serves many agents. Each agent has its own name and its own queues.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

IDLE_ACTION: dict[str, Any] = {"turn": 0.0, "tilt": 0.0, "weaponSlot": 0}
_FOLDER = Path(__file__).parent
PAGE_SCRIPTS = {"/bridge.js": _FOLDER / "page_bridge.js", "/link.js": _FOLDER / "page_trainer_link.js"}


@dataclass
class AgentChannel:
    observations: "queue.Queue[dict[str, Any]]" = field(default_factory=lambda: queue.Queue(maxsize=1))
    actions: "queue.Queue[dict[str, Any]]" = field(default_factory=lambda: queue.Queue(maxsize=1))
    last_seen: float = 0.0
    exchanges: int = 0
    map_data: dict[str, Any] | None = None


class LocalTrainerRelay:
    """HTTP server on this computer only. The page calls POST /exchange."""

    def __init__(self, port: int = 8791, action_wait_seconds: float = 2.0) -> None:
        self.port = port
        self.action_wait_seconds = action_wait_seconds
        self._channels: dict[str, AgentChannel] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def channel(self, agent_name: str) -> AgentChannel:
        with self._lock:
            return self._channels.setdefault(agent_name, AgentChannel())

    def agent_names(self) -> list[str]:
        with self._lock:
            return sorted(self._channels)

    def exchange(self, agent_name: str, observation: dict[str, Any],
                 map_data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Called for each page request: store the observation, wait for the trainer's action."""
        channel = self.channel(agent_name)
        channel.last_seen = time.monotonic()
        channel.exchanges += 1
        if map_data:
            channel.map_data = map_data
        _replace(channel.observations, observation)
        # Ask for the map when this trainer does not have the map of the run in the page.
        have = channel.map_data.get("seed") if channel.map_data else None
        need_map = observation.get("seed") is not None and have != observation.get("seed")
        try:
            action = channel.actions.get(timeout=self.action_wait_seconds)
            return {"action": action, "waiting": False, "needMap": need_map}
        except queue.Empty:
            return {"action": dict(IDLE_ACTION), "waiting": True, "needMap": need_map}

    def start(self) -> None:
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def _headers(self, status: int) -> None:
                self.send_response(status)
                self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin") or "*")
                self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
                self.send_header("Content-Type", "application/json")
                self.end_headers()

            def do_OPTIONS(self) -> None:  # noqa: N802
                self._headers(204)

            def do_GET(self) -> None:  # noqa: N802
                # The page loads its two scripts from here, so one short line starts an agent.
                script = PAGE_SCRIPTS.get(self.path.split("?")[0])
                if script is not None:
                    self.send_response(200)
                    self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin") or "*")
                    self.send_header("Access-Control-Allow-Private-Network", "true")
                    self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
                    self.send_header("Content-Type", "text/javascript")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(script.read_bytes())
                    return
                self._headers(200)
                self.wfile.write(json.dumps({"agents": relay.agent_names()}).encode())

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    message = json.loads(self.rfile.read(length) or b"{}")
                    agent_name = str(message["agent"])
                    observation = message["observation"]
                except (ValueError, KeyError, TypeError):
                    self._headers(400)
                    self.wfile.write(b'{"error": "need agent and observation"}')
                    return
                reply = relay.exchange(agent_name, observation, message.get("map"))
                self._headers(200)
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *arguments: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        self._server = self._thread = None


def _replace(target: "queue.Queue[dict[str, Any]]", item: dict[str, Any]) -> None:
    """Keep only the newest item."""
    while True:
        try:
            target.put_nowait(item)
            return
        except queue.Full:
            try:
                target.get_nowait()
            except queue.Empty:
                pass


class RelayGameSession:
    """A GameSession for one agent. The game page drives the timing."""

    def __init__(self, relay: LocalTrainerRelay, agent_name: str, observation_wait_seconds: float = 120.0) -> None:
        self.relay = relay
        self.agent_name = agent_name
        self.observation_wait_seconds = observation_wait_seconds

    def _next_observation(self, wait_seconds: float) -> dict[str, Any]:
        channel = self.relay.channel(self.agent_name)
        try:
            return channel.observations.get(timeout=wait_seconds)
        except queue.Empty as error:
            raise TimeoutError(f"No observation from agent '{self.agent_name}'. Is the game page linked?") from error

    @staticmethod
    def _playable(observation: dict[str, Any]) -> bool:
        return bool(
            observation.get("ready")
            and observation.get("inputEnabled")
            and observation.get("self", {}).get("alive")
        )

    def start_episode(self) -> dict[str, Any]:
        """Wait for a run where the player is alive and has control.

        After a death the solo game starts the next run by itself, with a new map.
        """
        deadline = time.monotonic() + self.observation_wait_seconds
        while time.monotonic() < deadline:
            observation = self._next_observation(max(0.1, deadline - time.monotonic()))
            if self._playable(observation):
                # The map of this run (for the path planner). None when the page sent no map.
                map_data = self.relay.channel(self.agent_name).map_data
                if map_data and map_data.get("seed") == observation.get("seed"):
                    observation["map"] = map_data
                return observation
            _replace(self.relay.channel(self.agent_name).actions, dict(IDLE_ACTION))
        raise TimeoutError("The game did not give a playable run in time.")

    def step(self, action: dict[str, Any], milliseconds: int) -> dict[str, Any]:
        message = dict(action)
        message["milliseconds"] = milliseconds
        _replace(self.relay.channel(self.agent_name).actions, message)
        return self._next_observation(self.observation_wait_seconds)

    def picture(self, height: int, width: int) -> np.ndarray:
        raise NotImplementedError("The page link does not send pictures yet. Set include_picture to False.")

    def close(self) -> None:
        _replace(self.relay.channel(self.agent_name).actions, dict(IDLE_ACTION))
