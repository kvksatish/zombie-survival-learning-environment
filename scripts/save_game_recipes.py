"""Read the recipe table from the live game and save it to output/game_recipes.json.

The table belongs to the game, so the repository does not hold it. Run this one time.
Use:  uv run python scripts/save_game_recipes.py
"""

from __future__ import annotations

import json

from survival_game_learning_environment import BrowserGameSession
from survival_game_learning_environment.crafting_table import LIVE_RECIPE_FILE


def main() -> None:
    session = BrowserGameSession()
    try:
        table = session.read_recipe_table()
    finally:
        session.close()
    LIVE_RECIPE_FILE.parent.mkdir(exist_ok=True)
    LIVE_RECIPE_FILE.write_text(json.dumps(table, indent=1))
    print("saved", len(table["recipes"]), "recipes and", len(table["items"]), "items to", LIVE_RECIPE_FILE)


if __name__ == "__main__":
    main()
