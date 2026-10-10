import math

import numpy as np
from raw_state_factory import make_raw_state, make_zombie

from survival_game_learning_environment import BUTTON_NAMES, EncoderSettings, encode_observation
from survival_game_learning_environment.goal_tracker import GOAL_CAR, GOAL_SUPPLY_SPOT, GoalTracker
from survival_game_learning_environment.imitation_learner import (
    LearnedPlayer,
    flatten_observation,
    future_rewards,
    train,
)
from survival_game_learning_environment.scripted_player import ScriptedPlayer


def nightfall_state(**changes):
    raw = make_raw_state(tutorial=None, **changes)
    raw["car"] = {"x": 50.0, "y": 0.0, "z": 0.0}
    raw["supplySpots"] = [{"index": 4, "x": 0.0, "y": 0.0, "z": -40.0}, {"index": 9, "x": 0.0, "y": 0.0, "z": 90.0}]
    return raw


def pressed(action, name):
    return bool(action["buttons"][BUTTON_NAMES.index(name)])


def test_goal_is_the_nearest_supply_spot():
    raw = GoalTracker().update(nightfall_state())
    assert (raw["goal"]["z"], raw["goal"]["kind"]) == (-40.0, GOAL_SUPPLY_SPOT)


def test_goal_is_the_car_when_the_player_carries_a_supply():
    raw = GoalTracker().update(nightfall_state(inventory=[{"item": 82, "count": 1}]))
    assert raw["goal"]["kind"] == GOAL_CAR


def test_an_empty_spot_is_not_a_goal_again():
    tracker = GoalTracker()
    tracker.update(nightfall_state(self__z=-39.0))
    raw = tracker.update(nightfall_state())
    assert raw["goal"]["z"] == 90.0


def test_goal_direction_is_in_the_observation():
    raw = GoalTracker().update(nightfall_state())
    match = encode_observation(raw, EncoderSettings())["match"]
    assert match[6] == 1.0 and match[7] > 0.99  # the goal is straight ahead


def test_player_walks_to_the_goal_when_no_zombie_is_near():
    action = ScriptedPlayer(seed=0).act(GoalTracker().update(nightfall_state()))
    assert pressed(action, "forward") and not pressed(action, "fire")


def test_player_turns_to_a_zombie_and_does_not_fire_before_it_aims():
    raw = GoalTracker().update(nightfall_state(entities=[make_zombie(10.0, 0.0)]))
    action = ScriptedPlayer(seed=0).act(raw)
    assert action["look"][0] < 0 and not pressed(action, "fire")  # the zombie is to the right


def test_player_fires_one_shot_when_aimed_at_the_head_then_waits():
    pitch = math.atan2(1.55 - 1.62, 10.0)
    raw = GoalTracker().update(nightfall_state(entities=[make_zombie(0.0, -10.0)], self__pitch=pitch))
    player = ScriptedPlayer(seed=0)
    assert pressed(player.act(raw), "fire")
    assert not pressed(player.act(raw), "fire")


def test_player_does_not_shoot_a_dead_zombie():
    raw = GoalTracker().update(nightfall_state(entities=[make_zombie(0.0, -10.0, state=7, health=0)]))
    assert not pressed(ScriptedPlayer(seed=0).act(raw), "fire")


def test_player_selects_the_pistol_when_it_holds_the_knife():
    raw = GoalTracker().update(nightfall_state(self__weaponSlot=2))
    player = ScriptedPlayer(seed=0)
    assert 2 in [player.act(raw)["weapon_slot"] for _ in range(4)]


def test_player_reloads_when_safe_and_the_magazine_is_not_full():
    raw = GoalTracker().update(nightfall_state(self__magazines=[0, 5, 0, 0]))
    assert pressed(ScriptedPlayer(seed=0).act(raw), "reload")


def test_network_learns_to_copy_recorded_steps():
    player = ScriptedPlayer(seed=0)
    rows = {"inputs": [], "buttons": [], "weapon_slot": [], "look": []}
    for index in range(200):
        zombie = [make_zombie(0.0, -10.0)] if index % 2 else []
        raw = GoalTracker().update(nightfall_state(entities=zombie, self__yaw=0.0))
        player.reset()
        action = player.act(raw)
        rows["inputs"].append(flatten_observation(encode_observation(raw, EncoderSettings())))
        for name in ("buttons", "weapon_slot", "look"):
            rows[name].append(action[name])
    data = {name: np.asarray(values) for name, values in rows.items()}
    network, history = train(data, epochs=40, batch_size=32)
    assert history[-1] < history[0] * 0.2
    walk = encode_observation(GoalTracker().update(nightfall_state()), EncoderSettings())
    assert LearnedPlayer(network, seed=0).act(walk)["buttons"][BUTTON_NAMES.index("forward")] == 1


def test_player_does_not_shoot_through_a_wall():
    pitch = math.atan2(1.55 - 1.62, 10.0)
    wall = {"x": 0.0, "z": -5.0, "bottom": 0.0, "top": 3.0, "halfX": 4.0, "halfZ": 0.2, "cosine": 1.0, "sine": 0.0}
    raw = GoalTracker().update(nightfall_state(entities=[make_zombie(0.0, -10.0)], self__pitch=pitch, obstacles=[wall]))
    assert not pressed(ScriptedPlayer(seed=0).act(raw), "fire")


def test_future_reward_counts_later_rewards_with_less_weight():
    assert np.allclose(future_rewards(np.array([0.0, 0.0, 1.0]), 0.5), [0.25, 0.5, 1.0])


def test_reward_weighting_prefers_the_action_with_the_better_result():
    observation = flatten_observation(encode_observation(GoalTracker().update(nightfall_state()), EncoderSettings()))
    forward = np.zeros(len(BUTTON_NAMES), dtype=np.int8)
    forward[BUTTON_NAMES.index("forward")] = 1
    back = np.zeros(len(BUTTON_NAMES), dtype=np.int8)
    back[BUTTON_NAMES.index("back")] = 1
    data = {
        "inputs": np.stack([observation] * 200),
        "buttons": np.stack([forward, back] * 100),
        "weapon_slot": np.zeros(200, dtype=np.int64),
        "look": np.zeros((200, 2), dtype=np.float32),
        "returns": np.array([5.0, -5.0] * 100, dtype=np.float32),  # forward ends well, back ends in a death
    }
    network, _ = train(data, epochs=60, batch_size=32, reward_weighting=2.0)
    walk = encode_observation(GoalTracker().update(nightfall_state()), EncoderSettings())
    action = LearnedPlayer(network).act(walk)
    assert pressed(action, "forward") and not pressed(action, "back")


def box(identifier=500, distance=3.0):
    return {"id": identifier, "kind": 8, "x": 0.0, "y": 0.0, "z": -distance, "state": 0, "health": 0,
            "item": 0, "container": 4, "distance": distance}


def test_player_leaves_a_box_that_it_cannot_open_after_a_fixed_time():
    player = ScriptedPlayer(seed=0)
    raw = GoalTracker().update(nightfall_state(entities=[box()]))
    for _ in range(101):
        player.act(raw)
    assert 500 in player.ignored


def test_player_with_a_supply_goes_to_the_car_and_not_to_a_box():
    raw = GoalTracker().update(nightfall_state(entities=[box()], inventory=[{"item": 83, "count": 1}]))
    player = ScriptedPlayer(seed=0)
    player.act(raw)
    assert player.interact_target == 0
