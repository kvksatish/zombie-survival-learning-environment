"""The tests use the small sample table, also when a table from the live game is saved."""

import os
from pathlib import Path

os.environ["SURVIVAL_GAME_RECIPE_FILE"] = str(Path(__file__).resolve().parents[1] / "config" / "sample_recipes.json")
