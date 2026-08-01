"""Learn obstacles from results, for every obstacle type.

The game data does not list every obstacle (a fence is one example). So the rule is
general: when the player pushes forward and does not move, the place in front of it is
blocked. That place is kept for the rest of the run and is given to the player as an
obstacle, the same as a wall from the game data.
"""

from __future__ import annotations

import math
from typing import Any


class ObstacleMemory:
    def __init__(self, cell_size: float = 1.0, steps_to_confirm: int = 4, slow_metres_per_step: float = 0.08,
                 reach: float = 0.9, view_radius: float = 12.0,
                 keep_steps: int = 600) -> None:
        self.cell_size = cell_size
        self.steps_to_confirm = steps_to_confirm
        self.slow_metres_per_step = slow_metres_per_step
        self.reach = reach
        self.view_radius = view_radius
        self.blocked: dict[tuple[int, int], int] = {}  # cell -> step when it was learned
        self.keep_steps = keep_steps
        self.steps = 0
        self._slow_steps = 0

    def _cell(self, x: float, z: float) -> tuple[int, int]:
        return math.floor(x / self.cell_size), math.floor(z / self.cell_size)

    def update(self, before: dict[str, Any], after: dict[str, Any], pushed_forward: bool) -> None:
        self.steps += 1
        for cell in [c for c, step in self.blocked.items() if self.steps - step > self.keep_steps]:
            del self.blocked[cell]  # it can be a door that opened or a thing that moved
        me_before, me_after = before["self"], after["self"]
        moved = math.hypot(me_after["x"] - me_before["x"], me_after["z"] - me_before["z"])
        if pushed_forward and moved < self.slow_metres_per_step:
            self._slow_steps += 1
        else:
            self._slow_steps = 0
        if self._slow_steps >= self.steps_to_confirm:
            yaw = me_after["yaw"]
            self.blocked[self._cell(me_after["x"] - math.sin(yaw) * self.reach,
                                    me_after["z"] - math.cos(yaw) * self.reach)] = self.steps
            self._slow_steps = 0

    def add_to(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Append the learned blocks near the player to raw["obstacles"]."""
        me = raw.get("self")
        if not me or not self.blocked:
            return raw
        half = self.cell_size / 2
        obstacles = raw.setdefault("obstacles", [])
        for cell_x, cell_z in self.blocked:
            x, z = (cell_x + 0.5) * self.cell_size, (cell_z + 0.5) * self.cell_size
            if math.hypot(x - me["x"], z - me["z"]) <= self.view_radius:
                obstacles.append({"x": x, "z": z, "bottom": me["y"] - 50.0, "top": me["y"] + 50.0,
                                  "halfX": half, "halfZ": half, "cosine": 1.0, "sine": 0.0, "learned": True})
        return raw
