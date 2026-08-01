from raw_state_factory import make_raw_state

from survival_game_learning_environment import EncoderSettings, encode_observation
from survival_game_learning_environment.goal_tracker import GoalTracker
from survival_game_learning_environment.obstacle_memory import ObstacleMemory
from survival_game_learning_environment.reward_calculator import RewardSettings, calculate_reward
from survival_game_learning_environment.scripted_player import ScriptedPlayer


def test_a_place_where_the_player_pushes_and_does_not_move_becomes_an_obstacle():
    memory = ObstacleMemory()
    still = make_raw_state()
    for _ in range(4):
        memory.update(still, make_raw_state(), pushed_forward=True)
    raw = memory.add_to(make_raw_state())
    assert len(raw["obstacles"]) == 1 and raw["obstacles"][0]["z"] == -0.5  # one cell straight ahead
    grid = encode_observation(raw, EncoderSettings())["obstacles"]
    assert grid[9, 10] == 1.0  # the cell ahead of the centre


def test_no_obstacle_when_the_player_moves_or_does_not_push():
    memory = ObstacleMemory()
    for _ in range(6):
        memory.update(make_raw_state(), make_raw_state(self__z=-0.5), pushed_forward=True)
        memory.update(make_raw_state(), make_raw_state(), pushed_forward=False)
    assert not memory.blocked


def test_scripted_player_turns_away_from_a_learned_obstacle_and_keeps_one_side():
    memory = ObstacleMemory()
    for _ in range(4):
        memory.update(make_raw_state(), make_raw_state(), pushed_forward=True)
    player = ScriptedPlayer(seed=0)
    turns = []
    for _ in range(5):
        raw = make_raw_state(tutorial=None)
        raw["supplySpots"] = [{"index": 1, "x": 0.0, "y": 0.0, "z": -40.0}]
        raw["car"] = None
        turns.append(float(player.act(memory.add_to(GoalTracker().update(raw)))["look"][0]))
    assert all(turn != 0 for turn in turns)
    assert len({turn > 0 for turn in turns}) == 1  # always the same side


def test_progress_to_the_goal_gives_reward():
    def state(z):
        raw = make_raw_state(tutorial=None, self__z=z)
        raw["goal"] = {"x": 0.0, "y": 0.0, "z": -40.0, "kind": 1}
        return raw

    _, parts = calculate_reward(state(0.0), state(-2.0), RewardSettings())
    assert parts["goal_progress"] > 0


def test_a_learned_obstacle_is_forgotten_after_some_time():
    memory = ObstacleMemory(keep_steps=10)
    for _ in range(4):
        memory.update(make_raw_state(), make_raw_state(), pushed_forward=True)
    assert memory.blocked
    for _ in range(12):
        memory.update(make_raw_state(), make_raw_state(self__z=-0.5), pushed_forward=False)
    assert not memory.blocked
