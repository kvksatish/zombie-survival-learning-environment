import math

import numpy as np
import pytest
from raw_state_factory import make_raw_state, make_zombie

from survival_game_learning_environment.observation_encoder import (
    ENTITY_FEATURE_COUNT,
    MATCH_FEATURE_COUNT,
    SELF_FEATURE_COUNT,
    EncoderSettings,
    encode_entities,
    encode_match,
    encode_observation,
    encode_obstacles,
    encode_self,
    to_player_frame,
)

SETTINGS = EncoderSettings()


def test_forward_at_zero_yaw_is_negative_z():
    # Measured in the game: with yaw 0, the forward key moved the player toward -z.
    ahead, right = to_player_frame(0.0, -10.0, 0.0)
    assert ahead == pytest.approx(10.0)
    assert right == pytest.approx(0.0)


def test_target_yaw_formula_points_ahead():
    # The live script used yaw = atan2(-dx, -dz) to face a target. Check both agree.
    dx, dz = 7.0, 3.0
    yaw = math.atan2(-dx, -dz)
    ahead, right = to_player_frame(dx, dz, yaw)
    assert ahead == pytest.approx(math.hypot(dx, dz))
    assert right == pytest.approx(0.0, abs=1e-9)


def test_positive_x_is_to_the_right_at_zero_yaw():
    ahead, right = to_player_frame(5.0, 0.0, 0.0)
    assert ahead == pytest.approx(0.0)
    assert right == pytest.approx(5.0)


def test_self_features_have_fixed_size_and_health_ratio():
    features = encode_self(make_raw_state(self__health=55))
    assert features.shape == (SELF_FEATURE_COUNT,)
    assert features[0] == pytest.approx(0.5)
    assert features.dtype == np.float32


def test_match_features_point_to_the_tutorial_mark():
    features = encode_match(make_raw_state())
    assert features.shape == (MATCH_FEATURE_COUNT,)
    assert features[6] == 1.0  # a mark exists
    assert features[7] == pytest.approx(1.0)  # it is straight ahead
    assert features[8] == pytest.approx(0.0)
    assert features[9] == pytest.approx(20.0 / 200.0)


def test_match_features_without_a_tutorial():
    features = encode_match(make_raw_state(tutorial=None))
    assert features[6] == 0.0


def test_entities_are_sorted_by_distance_and_padded():
    raw = make_raw_state(entities=[make_zombie(0.0, -30.0, identifier=2), make_zombie(6.0, 0.0, identifier=1)])
    rows = encode_entities(raw, SETTINGS)
    assert rows.shape == (SETTINGS.entity_limit, ENTITY_FEATURE_COUNT)
    assert rows[0][1] == 1.0  # zombie flag
    assert rows[0][5] == pytest.approx(6.0 / SETTINGS.view_distance)  # nearest is to the right
    assert rows[1][4] == pytest.approx(30.0 / SETTINGS.view_distance)  # second is ahead
    assert rows[2].sum() == 0.0  # padding


def test_dead_zombie_is_flagged():
    raw = make_raw_state(entities=[make_zombie(0.0, -5.0, health=0, state=7)])
    assert encode_entities(raw, SETTINGS)[0][8] == 1.0


def test_entities_beyond_view_distance_are_dropped():
    raw = make_raw_state(entities=[make_zombie(0.0, -500.0)])
    assert encode_entities(raw, SETTINGS).sum() == 0.0


def test_obstacle_ahead_fills_cells_ahead_of_the_centre():
    box = {"x": 0.0, "z": -5.0, "bottom": 0.0, "top": 3.0, "halfX": 1.0, "halfZ": 0.5, "cosine": 1.0, "sine": 0.0}
    grid = encode_obstacles(make_raw_state(obstacles=[box]), SETTINGS)
    centre = SETTINGS.obstacle_grid_cells // 2
    assert grid[centre - 5, centre] == 1.0
    assert grid[centre + 5, centre] == 0.0
    assert grid[centre, centre] == 0.0


def test_obstacle_grid_turns_with_the_player():
    box = {"x": 5.0, "z": 0.0, "bottom": 0.0, "top": 3.0, "halfX": 0.5, "halfZ": 0.5, "cosine": 1.0, "sine": 0.0}
    yaw = math.atan2(-5.0, 0.0)  # face the box
    grid = encode_obstacles(make_raw_state(obstacles=[box], self__yaw=yaw), SETTINGS)
    centre = SETTINGS.obstacle_grid_cells // 2
    assert grid[centre - 5, centre] == 1.0


def test_obstacles_above_the_head_or_below_a_step_are_ignored():
    high = {"x": 0.0, "z": -3.0, "bottom": 5.0, "top": 8.0, "halfX": 1.0, "halfZ": 1.0, "cosine": 1.0, "sine": 0.0}
    low = {"x": 0.0, "z": -3.0, "bottom": -1.0, "top": 0.1, "halfX": 1.0, "halfZ": 1.0, "cosine": 1.0, "sine": 0.0}
    assert encode_obstacles(make_raw_state(obstacles=[high, low]), SETTINGS).sum() == 0.0


def test_full_observation_has_all_parts():
    observation = encode_observation(make_raw_state(), SETTINGS)
    assert set(observation) == {"self", "match", "entities", "obstacles", "crafting"}
