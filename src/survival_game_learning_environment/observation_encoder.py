"""Turn the raw game state from the page bridge into fixed-size number arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .crafting_table import load_crafting_table

ZOMBIE_KIND = 2
LOOSE_ITEM_KIND = 3
CONTAINER_KIND = 8
ZOMBIE_DEAD_STATE = 7

SELF_FEATURE_COUNT = 16
MATCH_FEATURE_COUNT = 10
ENTITY_FEATURE_COUNT = 10


@dataclass(frozen=True)
class EncoderSettings:
    entity_limit: int = 16
    view_distance: float = 60.0
    obstacle_grid_cells: int = 21
    obstacle_cell_size: float = 1.0
    step_height: float = 0.4
    body_height: float = 1.9


def forward_right(yaw: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the forward and right unit vectors (x, z) for a look angle."""
    forward = (-math.sin(yaw), -math.cos(yaw))
    right = (math.cos(yaw), -math.sin(yaw))
    return forward, right


def to_player_frame(dx: float, dz: float, yaw: float) -> tuple[float, float]:
    """Convert a world offset into (ahead, to the right) of the player."""
    forward, right = forward_right(yaw)
    return dx * forward[0] + dz * forward[1], dx * right[0] + dz * right[1]


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def encode_self(raw: dict[str, Any]) -> np.ndarray:
    me = raw["self"]
    health_limit = max(1.0, float(me.get("healthLimit") or 100.0))
    slot = int(me.get("weaponSlot") or 0)
    magazines = me.get("magazines") or []
    reserve = me.get("reserveAmmunition") or []
    magazine = magazines[slot] if slot < len(magazines) else 0
    values = [
        _clip(me["health"] / health_limit, 0, 1.5),
        _clip((me.get("stamina") or 0) / 100.0, 0, 1),
        _clip((me.get("armor") or 0) / 100.0, 0, 1),
        float(bool(me.get("alive"))),
        float(bool(me.get("downed"))),
        float(bool(me.get("bleed"))),
        float(bool(me.get("onGround"))),
        math.sin(me["yaw"]),
        math.cos(me["yaw"]),
        _clip(me["pitch"] / 1.5),
        _clip(slot / 6.0, 0, 1),
        _clip(magazine / 30.0, 0, 1),
        _clip(sum(reserve) / 100.0, 0, 1),
        float((me.get("reloadTime") or 0) > 0),
        _clip(me.get("holdProgress") or 0, 0, 1),
        float(bool(me.get("lookTarget"))),
    ]
    return np.asarray(values, dtype=np.float32)


def encode_match(raw: dict[str, Any]) -> np.ndarray:
    match = raw["match"]
    me = raw["self"]
    tutorial = raw.get("tutorial")
    mark_ahead = mark_right = mark_distance = 0.0
    has_mark = 0.0
    goal = raw.get("goal")
    mark = None
    if tutorial and (tutorial["markX"] or tutorial["markZ"]):
        mark = (tutorial["markX"], tutorial["markZ"])
    elif goal:
        mark = (goal["x"], goal["z"])
    if mark:
        dx, dz = mark[0] - me["x"], mark[1] - me["z"]
        goal_distance = math.hypot(dx, dz)
        waypoint = raw.get("waypoint")
        if waypoint and not (tutorial and (tutorial["markX"] or tutorial["markZ"])):
            dx, dz = waypoint["x"] - me["x"], waypoint["z"] - me["z"]  # direction of the path, not of the goal
        distance = math.hypot(dx, dz)
        ahead, right = to_player_frame(dx, dz, me["yaw"])
        if distance > 1e-6:
            mark_ahead, mark_right = ahead / distance, right / distance
        mark_distance = _clip(goal_distance / 200.0, 0, 1)
        has_mark = 1.0
    values = [
        _clip((match.get("phase") or 0) / 4.0, 0, 1),
        _clip((match.get("day") or 0) / 5.0, 0, 1),
        _clip((match.get("timeLeft") or 0) / 360.0, 0, 1),
        _clip((match.get("wave") or 0) / max(1, match.get("waves") or 1), 0, 1),
        _clip((match.get("suppliesFound") or 0) / 5.0, 0, 1),
        float(bool(match.get("escapeReady"))),
        has_mark,
        mark_ahead,
        mark_right,
        mark_distance,
    ]
    return np.asarray(values, dtype=np.float32)


def encode_entities(raw: dict[str, Any], settings: EncoderSettings) -> np.ndarray:
    me = raw["self"]
    rows = np.zeros((settings.entity_limit, ENTITY_FEATURE_COUNT), dtype=np.float32)
    entities = sorted(raw.get("entities") or [], key=lambda e: e["distance"])
    kept = [e for e in entities if e["distance"] <= settings.view_distance]
    for row, entity in zip(rows, kept):
        ahead, right = to_player_frame(entity["x"] - me["x"], entity["z"] - me["z"], me["yaw"])
        is_zombie = entity["kind"] == ZOMBIE_KIND
        row[:] = [
            1.0,
            float(is_zombie),
            float(entity["kind"] == LOOSE_ITEM_KIND),
            float(entity["kind"] == CONTAINER_KIND),
            _clip(ahead / settings.view_distance),
            _clip(right / settings.view_distance),
            _clip((entity["y"] - me["y"]) / 10.0),
            _clip(entity["health"] / 255.0, 0, 1) if is_zombie else 0.0,
            float(is_zombie and entity["state"] == ZOMBIE_DEAD_STATE),
            _clip((entity.get("container") or 0) / 20.0, 0, 1),  # box type: lets the learner tell boxes apart
        ]
    return rows


def encode_obstacles(raw: dict[str, Any], settings: EncoderSettings) -> np.ndarray:
    """Grid in the player frame. Row 0 is farthest ahead; the player is at the centre."""
    cells = settings.obstacle_grid_cells
    grid = np.zeros((cells, cells), dtype=np.float32)
    me = raw["self"]
    half = cells // 2
    forward, right = forward_right(me["yaw"])
    feet = me["y"]
    for box in raw.get("obstacles") or []:
        if box["top"] < feet + settings.step_height or box["bottom"] > feet + settings.body_height:
            continue
        for row in range(cells):
            for column in range(cells):
                ahead = (half - row) * settings.obstacle_cell_size
                side = (column - half) * settings.obstacle_cell_size
                world_x = me["x"] + ahead * forward[0] + side * right[0]
                world_z = me["z"] + ahead * forward[1] + side * right[1]
                dx, dz = world_x - box["x"], world_z - box["z"]
                local_x = dx * box["cosine"] - dz * box["sine"]
                local_z = dx * box["sine"] + dz * box["cosine"]
                margin = settings.obstacle_cell_size / 2
                if abs(local_x) <= box["halfX"] + margin and abs(local_z) <= box["halfZ"] + margin:
                    grid[row, column] = 1.0
    return grid


def encode_observation(raw: dict[str, Any], settings: EncoderSettings) -> dict[str, np.ndarray]:
    return {
        "self": encode_self(raw),
        "match": encode_match(raw),
        "entities": encode_entities(raw, settings),
        "obstacles": encode_obstacles(raw, settings),
        "crafting": load_crafting_table().encode(raw),
    }
