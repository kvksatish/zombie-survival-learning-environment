"""Find a walkable path on the map of one run.

The map comes from the game one time per run: wall boxes, trees and door openings.
Obstacles that the player learns by contact are added during the run, and the path is
planned again. So the player can go round a building and in through its door.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

Cell = tuple[int, int]
NEIGHBOURS = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
              (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414))


class PathPlanner:
    def __init__(self, map_data: dict[str, Any], cell_size: float = 0.5, margin: float = 0.3,
                 low_height: float = 0.5, search_limit: int = 400_000) -> None:
        self.cell_size = cell_size
        self.search_limit = search_limit
        self.seed = map_data.get("seed")
        half = float(map_data.get("size") or 640) / 2 + 20
        self.origin = -half
        self.count = int(2 * half / cell_size)
        self.blocked = np.zeros((self.count, self.count), dtype=bool)
        for x, z, half_x, half_z, cosine, sine, bottom, top in map_data.get("boxes") or []:
            if top - bottom < low_height:
                continue  # low kerb: the player steps over it
            self._fill_box(x, z, half_x + margin, half_z + margin, cosine, sine)
        for x, z in map_data.get("trees") or []:
            self._fill_box(x, z, 0.4, 0.4, 1.0, 0.0)
        self.door_cells: set[Cell] = set()
        for x, z, width in map_data.get("openings") or []:
            self._clear_disc(x, z, max(width / 2, 0.8) + 0.4)
        self.learned: set[Cell] = set()
        self.near_wall = self._grow(self.blocked)
        self.version = 0

    # ---- grid
    def cell(self, x: float, z: float) -> Cell:
        clamp = lambda value: max(0, min(self.count - 1, int((value - self.origin) / self.cell_size)))
        return clamp(x), clamp(z)

    def centre(self, cell: Cell) -> tuple[float, float]:
        return (self.origin + (cell[0] + 0.5) * self.cell_size, self.origin + (cell[1] + 0.5) * self.cell_size)

    def _fill_box(self, x: float, z: float, half_x: float, half_z: float, cosine: float, sine: float) -> None:
        reach = math.hypot(half_x, half_z) + self.cell_size
        (x0, z0), (x1, z1) = self.cell(x - reach, z - reach), self.cell(x + reach, z + reach)
        for cell_x in range(x0, x1 + 1):
            for cell_z in range(z0, z1 + 1):
                centre_x, centre_z = self.centre((cell_x, cell_z))
                dx, dz = centre_x - x, centre_z - z
                # A cell is blocked when the box touches any part of it. A test of the cell
                # centre only leaves holes in a thin wall (found on a real map), and the
                # path then goes through the wall.
                reach_cell = self.cell_size / 2
                if (abs(dx * cosine - dz * sine) <= half_x + reach_cell
                        and abs(dx * sine + dz * cosine) <= half_z + reach_cell):
                    self.blocked[cell_x, cell_z] = True

    def _clear_disc(self, x: float, z: float, radius: float) -> None:
        (x0, z0), (x1, z1) = self.cell(x - radius, z - radius), self.cell(x + radius, z + radius)
        for cell_x in range(x0, x1 + 1):
            for cell_z in range(z0, z1 + 1):
                centre_x, centre_z = self.centre((cell_x, cell_z))
                if math.hypot(centre_x - x, centre_z - z) <= radius:
                    self.blocked[cell_x, cell_z] = False
                    self.door_cells.add((cell_x, cell_z))

    @staticmethod
    def _grow(blocked: np.ndarray) -> np.ndarray:
        grown = blocked.copy()
        grown[1:, :] |= blocked[:-1, :]
        grown[:-1, :] |= blocked[1:, :]
        grown[:, 1:] |= blocked[:, :-1]
        grown[:, :-1] |= blocked[:, 1:]
        return grown

    def _cells_round(self, x: float, z: float, half: float) -> list[Cell]:
        (x0, z0), (x1, z1) = self.cell(x - half + 1e-6, z - half + 1e-6), self.cell(x + half - 1e-6, z + half - 1e-6)
        return [(cx, cz) for cx in range(x0, x1 + 1) for cz in range(z0, z1 + 1)]

    def block(self, x: float, z: float, half: float = 0.5) -> None:
        """Add an obstacle that the player found by contact (a square, 1 m as default).
        A door stays open: a bump on the door frame must not close the only way out of a room."""
        changed = False
        for cell in self._cells_round(x, z, half):
            if cell in self.door_cells or self.blocked[cell]:
                continue
            self.blocked[cell] = True
            self.learned.add(cell)
            changed = True
        if changed:
            self.near_wall = self._grow(self.blocked)
            self.version += 1

    def unblock(self, x: float, z: float, half: float = 0.5) -> None:
        """Forget a learned obstacle (it can be a door that opened or a thing that moved)."""
        changed = False
        for cell in self._cells_round(x, z, half):
            if cell in self.learned:
                self.learned.discard(cell)
                self.blocked[cell] = False
                changed = True
        if changed:
            self.near_wall = self._grow(self.blocked)
            self.version += 1

    def is_near_wall(self, x: float, z: float) -> bool:
        return bool(self.near_wall[self.cell(x, z)])

    def _nearest_free(self, start: Cell, limit: int = 8) -> Cell:
        if not self.blocked[start]:
            return start
        for radius in range(1, limit + 1):
            best, best_distance = None, 1e9
            for dx in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    cell = (start[0] + dx, start[1] + dz)
                    if 0 <= cell[0] < self.count and 0 <= cell[1] < self.count and not self.blocked[cell]:
                        distance = math.hypot(dx, dz)
                        if distance < best_distance:
                            best, best_distance = cell, distance
            if best is not None:
                return best
        return start

    # ---- search
    def plan(self, start_x: float, start_z: float, goal_x: float, goal_z: float) -> list[tuple[float, float]]:
        """Return path points from start to goal. Empty when no path was found."""
        start = self._nearest_free(self.cell(start_x, start_z))
        goal = self._nearest_free(self.cell(goal_x, goal_z))
        distance = lambda cell: math.hypot(cell[0] - goal[0], cell[1] - goal[1])
        cost = {start: 0.0}
        parent: dict[Cell, Cell] = {}
        queue = [(distance(start), start)]
        done: set[Cell] = set()
        blocked, near_wall, count = self.blocked, self.near_wall, self.count
        while queue and len(done) < self.search_limit:
            _, cell = heapq.heappop(queue)
            if cell in done:
                continue
            if cell == goal:
                path = [cell]
                while path[-1] in parent:
                    path.append(parent[path[-1]])
                return [self.centre(point) for point in reversed(path)]
            done.add(cell)
            for dx, dz, step in NEIGHBOURS:
                x, z = cell[0] + dx, cell[1] + dz
                if not (0 <= x < count and 0 <= z < count) or blocked[x, z]:
                    continue
                if dx and dz and (blocked[cell[0] + dx, cell[1]] or blocked[cell[0], cell[1] + dz]):
                    continue  # do not cut a corner
                new_cost = cost[cell] + step + (1.5 if near_wall[x, z] else 0.0)
                if new_cost < cost.get((x, z), 1e18):
                    cost[(x, z)] = new_cost
                    parent[(x, z)] = cell
                    heapq.heappush(queue, (new_cost + distance((x, z)), (x, z)))
        return []


class Navigator:
    """Keeps one path to the current target and gives the next point to walk to."""

    def __init__(self, planner: PathPlanner | None, look_ahead: float = 2.0, replan_steps: int = 300) -> None:
        self.planner = planner
        self.look_ahead = look_ahead
        self.replan_steps = replan_steps
        self._target: tuple[int, int] | None = None
        self._path: list[tuple[float, float]] = []
        self._age = 0
        self._version = -1

    def block(self, x: float, z: float) -> None:
        if self.planner:
            self.planner.block(x, z)

    def unblock(self, x: float, z: float) -> None:
        if self.planner:
            self.planner.unblock(x, z)

    @property
    def has_map(self) -> bool:
        return self.planner is not None

    def has_path(self) -> bool:
        return bool(self._path)

    def near_wall(self, x: float, z: float) -> bool:
        return bool(self.planner and self.planner.is_near_wall(x, z))

    def waypoint(self, x: float, z: float, target_x: float, target_z: float) -> tuple[float, float]:
        """The next point on the path to the target. The target itself when no map or no path."""
        if self.planner is None:
            return target_x, target_z
        target = (round(target_x), round(target_z))
        self._age += 1
        off_path = bool(self._path) and min(math.hypot(px - x, pz - z) for px, pz in self._path) > 3.0
        if (target != self._target or self._age >= self.replan_steps or off_path
                or self._version != self.planner.version):
            self._path = self.planner.plan(x, z, target_x, target_z)
            self._target, self._age, self._version = target, 0, self.planner.version
        if not self._path:
            return target_x, target_z
        nearest = min(range(len(self._path)), key=lambda i: math.hypot(self._path[i][0] - x, self._path[i][1] - z))
        index = min(len(self._path) - 1, nearest + max(1, int(self.look_ahead / self.planner.cell_size)))
        if index == len(self._path) - 1:
            return target_x, target_z
        return self._path[index]
