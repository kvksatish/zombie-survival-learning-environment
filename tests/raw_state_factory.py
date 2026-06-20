"""Build raw game states for tests. The shape matches page_bridge.js `observe()`."""

from __future__ import annotations

import copy
from typing import Any


def make_raw_state(**changes: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "ready": True,
        "gameState": "playing",
        "inputEnabled": True,
        "paused": False,
        "tick": 1000,
        "self": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "eyeHeight": 1.62,
            "yaw": 0.0,
            "pitch": 0.0,
            "alive": 1,
            "downed": 0,
            "health": 110,
            "healthLimit": 110,
            "stamina": 100,
            "armor": 0,
            "bleed": 0,
            "onGround": 1,
            "weaponSlot": 1,
            "weapons": [0, 55, 50, 0, 54],
            "magazines": [0, 12, 0, 0],
            "reserveAmmunition": [9, 0, 0, 0],
            "reloadTime": 0,
            "shotsFired": 0,
            "holdProgress": 0,
            "kills": 0,
            "lookTarget": 0,
        },
        "match": {
            "phase": 1,
            "day": 1,
            "timeLeft": 300.0,
            "wave": 0,
            "waves": 3,
            "suppliesFound": 0,
            "humansAlive": 1,
            "escapeReady": False,
        },
        "tutorial": {"step": 3, "goals": 0, "count": 0, "need": 1, "markX": 0.0, "markZ": -20.0, "markKind": 1},
        "inventory": [],
        "entities": [],
        "obstacles": [],
    }
    for path, value in changes.items():
        target = state
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return copy.deepcopy(state)


def make_zombie(x: float, z: float, health: int = 255, state: int = 1, identifier: int = 80) -> dict[str, Any]:
    return {
        "id": identifier,
        "kind": 2,
        "x": x,
        "y": 0.0,
        "z": z,
        "state": state,
        "health": health,
        "item": 0,
        "container": 0,
        "distance": (x * x + z * z) ** 0.5,
    }
