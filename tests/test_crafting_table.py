import numpy as np
from raw_state_factory import make_raw_state

from survival_game_learning_environment.crafting_table import ITEM_LIMIT, load_crafting_table
from survival_game_learning_environment.goal_tracker import GoalTracker
from survival_game_learning_environment.scripted_player import ScriptedPlayer

SCRAP_METAL, GUNPOWDER, CLOTH = 4, 8, 3


def state(counts, bench=False, **changes):
    raw = make_raw_state(tutorial=None, **changes)
    raw["itemCounts"] = {str(key): value for key, value in counts.items()}
    raw["stations"] = {"bench": bench, "fire": False}
    return GoalTracker().update(raw)


def test_the_sample_table_has_three_recipes():
    table = load_crafting_table()
    assert len(table.recipes) == 3 and table.item_names[70] == "9mm Ammo"


def test_pistol_ammunition_needs_the_items_and_a_bench():
    table = load_crafting_table()
    ammunition = table.index_of(70)
    items = {SCRAP_METAL: 1, GUNPOWDER: 2}
    assert table.can_make(state(items, bench=True))[ammunition] == 1
    assert table.can_make(state(items, bench=False))[ammunition] == 0
    assert table.can_make(state({SCRAP_METAL: 1, GUNPOWDER: 1}, bench=True))[ammunition] == 0


def test_a_bandage_needs_no_station():
    table = load_crafting_table()
    assert table.can_make(state({CLOTH: 2}))[table.index_of(20)] == 1


def test_the_observation_part_has_counts_stations_and_possible_recipes():
    table = load_crafting_table()
    part = table.encode(state({CLOTH: 10}, bench=True))
    assert part.shape == (table.feature_count,)
    assert part[CLOTH] == 0.5 and part[ITEM_LIMIT] == 1.0  # 10 of 20, and the bench is near


def test_scripted_player_makes_pistol_ammunition_at_a_bench_when_it_is_low():
    table = load_crafting_table()
    raw = state({SCRAP_METAL: 2, GUNPOWDER: 4}, bench=True)
    player = ScriptedPlayer(seed=0)
    crafts = [player.act(raw)["craft"] for _ in range(20)]
    assert table.index_of(70) + 1 in crafts


def test_environment_sends_the_recipe_number_of_the_game():
    from unittest.mock import Mock

    from survival_game_learning_environment import SurvivalGameEnvironment

    session = Mock()
    session.start_episode.return_value = make_raw_state()
    session.step.return_value = make_raw_state()
    environment = SurvivalGameEnvironment(session=session)
    environment.reset()
    table = load_crafting_table()
    action = {"buttons": np.zeros(12, dtype=np.int8), "weapon_slot": 0, "look": np.zeros(2, dtype=np.float32),
              "craft": table.index_of(70) + 1}
    environment.step(action)
    assert session.step.call_args.args[0]["craft"] == 70
