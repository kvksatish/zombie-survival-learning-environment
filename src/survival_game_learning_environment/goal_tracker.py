"""Choose where the player must go next: a supply spot, or the car when it carries a supply."""

from __future__ import annotations

import math
from typing import Any

LOOSE_ITEM_KIND = 3
SUPPLY_ITEM_RANGE = range(80, 90)  # items 81 to 84 were seen as car supplies in live play
GOAL_SUPPLY_SPOT = 1
GOAL_CAR = 2


def carries_supply(raw: dict[str, Any]) -> bool:
    return any(slot.get("item") in SUPPLY_ITEM_RANGE for slot in raw.get("inventory") or [])


class GoalTracker:
    """Remembers which supply spots the player already searched in this run."""

    def __init__(self, reach: float = 3.0) -> None:
        self.reach = reach
        self.searched: set[int] = set()

    def update(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Add raw["goal"] = {x, y, z, kind} or None. Returns the same dictionary."""
        raw["goal"] = self._choose(raw) if raw.get("self") else None
        return raw

    def _choose(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        me = raw["self"]
        car = raw.get("car")
        if carries_supply(raw) and car:
            return {"x": car["x"], "y": car["y"], "z": car["z"], "kind": GOAL_CAR}
        spots = [s for s in raw.get("supplySpots") or [] if s.get("x") is not None]
        items = [e for e in raw.get("entities") or [] if e["kind"] == LOOSE_ITEM_KIND]
        for spot in spots:
            if math.hypot(spot["x"] - me["x"], spot["z"] - me["z"]) > self.reach:
                continue
            if not any(math.hypot(e["x"] - spot["x"], e["z"] - spot["z"]) < 4.0 for e in items):
                self.searched.add(spot["index"])  # nothing here
        open_spots = [s for s in spots if s["index"] not in self.searched]
        if not open_spots:
            return None
        nearest = min(open_spots, key=lambda s: math.hypot(s["x"] - me["x"], s["z"] - me["z"]))
        return {"x": nearest["x"], "y": nearest.get("y") or 0.0, "z": nearest["z"], "kind": GOAL_SUPPLY_SPOT}
