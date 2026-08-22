"""The recipes of the game, and which of them the player can make now.

The repository holds only a small sample table (config/sample_recipes.json). The full table
belongs to the game: scripts/save_game_recipes.py reads it from the live game and saves it to
output/game_recipes.json, and that file is used when it is present. The learner sees its item
counts and the list of recipes it can make, and it can choose one as an action.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_FOLDER = Path(__file__).resolve().parents[2]
SAMPLE_RECIPE_FILE = PROJECT_FOLDER / "config" / "sample_recipes.json"
LIVE_RECIPE_FILE = PROJECT_FOLDER / "output" / "game_recipes.json"
ITEM_LIMIT = 150  # item numbers of the game go up to 142
STATION_NAMES = ("bench", "fire")


@dataclass(frozen=True)
class Recipe:
    identifier: int
    makes: int
    count: int
    cost: tuple[tuple[int, int], ...]
    station: str | None
    tab: str


@dataclass(frozen=True)
class CraftingTable:
    recipes: tuple[Recipe, ...]
    item_names: dict[int, str]

    @property
    def choices(self) -> int:
        """Number of craft actions: 0 = make nothing, 1..N = recipe N-1 in the table."""
        return len(self.recipes) + 1

    def can_make(self, raw: dict[str, Any]) -> np.ndarray:
        """1 for each recipe the player can make now (items and station are present)."""
        counts = {int(key): value for key, value in (raw.get("itemCounts") or {}).items()}
        stations = raw.get("stations") or {}
        result = np.zeros(len(self.recipes), dtype=np.float32)
        for index, recipe in enumerate(self.recipes):
            if recipe.station and not stations.get(recipe.station):
                continue
            if all(counts.get(item, 0) >= need for item, need in recipe.cost):
                result[index] = 1.0
        return result

    def encode(self, raw: dict[str, Any]) -> np.ndarray:
        """Item counts, stations near the player, and the recipes it can make now."""
        counts = np.zeros(ITEM_LIMIT, dtype=np.float32)
        for key, value in (raw.get("itemCounts") or {}).items():
            if 0 <= int(key) < ITEM_LIMIT:
                counts[int(key)] = min(1.0, value / 20.0)
        stations = raw.get("stations") or {}
        near = np.asarray([float(bool(stations.get(name))) for name in STATION_NAMES], dtype=np.float32)
        return np.concatenate([counts, near, self.can_make(raw)])

    @property
    def feature_count(self) -> int:
        return ITEM_LIMIT + len(STATION_NAMES) + len(self.recipes)

    def index_of(self, makes: int) -> int | None:
        for index, recipe in enumerate(self.recipes):
            if recipe.makes == makes:
                return index
        return None


def recipe_file() -> Path:
    """SURVIVAL_GAME_RECIPE_FILE if it is set, then the table saved from the live game, then the sample."""
    chosen = os.environ.get("SURVIVAL_GAME_RECIPE_FILE")
    if chosen:
        return Path(chosen)
    return LIVE_RECIPE_FILE if LIVE_RECIPE_FILE.exists() else SAMPLE_RECIPE_FILE


@lru_cache(maxsize=4)
def load_crafting_table(path: Path | None = None) -> CraftingTable:
    data = json.loads(Path(path or recipe_file()).read_text())
    recipes = tuple(
        Recipe(r["id"], r["makes"], r["count"], tuple((int(k), v) for k, v in r["cost"].items()),
               r.get("station"), r.get("tab") or "")
        for r in data["recipes"]
    )
    names = {int(key): value["name"] for key, value in data["items"].items()}
    return CraftingTable(recipes, names)
