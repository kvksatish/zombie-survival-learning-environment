import pytest
from raw_state_factory import make_raw_state

from survival_game_learning_environment.reward_calculator import RewardSettings, calculate_reward

SETTINGS = RewardSettings()


def test_no_change_gives_only_the_step_cost():
    reward, parts = calculate_reward(make_raw_state(), make_raw_state(), SETTINGS)
    assert reward == pytest.approx(SETTINGS.per_step)
    assert parts["kills"] == 0


def test_one_shot_kill_scores_more_than_two_shot_kill():
    before = make_raw_state()
    one_shot, _ = calculate_reward(before, make_raw_state(self__kills=1, self__shotsFired=1), SETTINGS)
    two_shot, _ = calculate_reward(before, make_raw_state(self__kills=1, self__shotsFired=2), SETTINGS)
    five_shot, _ = calculate_reward(before, make_raw_state(self__kills=1, self__shotsFired=5), SETTINGS)
    assert one_shot > two_shot > five_shot > 0


def test_missed_bullets_cost_reward():
    reward, parts = calculate_reward(make_raw_state(), make_raw_state(self__shotsFired=3), SETTINGS)
    assert parts["bullets"] == pytest.approx(3 * SETTINGS.per_bullet)
    assert reward < 0


def test_damage_is_punished_and_healing_is_rewarded_less():
    _, hurt = calculate_reward(make_raw_state(), make_raw_state(self__health=85), SETTINGS)
    _, healed = calculate_reward(make_raw_state(self__health=85), make_raw_state(), SETTINGS)
    assert hurt["health"] == pytest.approx(-25 * 0.02)
    assert healed["health"] == pytest.approx(25 * 0.01)
    assert hurt["health"] + healed["health"] < 0  # no profit from damage then heal


def test_death_is_the_largest_penalty():
    reward, parts = calculate_reward(make_raw_state(), make_raw_state(self__alive=0, self__health=0), SETTINGS)
    assert parts["death"] == SETTINGS.death
    assert reward < SETTINGS.death


def test_downed_is_punished_once():
    _, first = calculate_reward(make_raw_state(), make_raw_state(self__downed=1), SETTINGS)
    _, later = calculate_reward(make_raw_state(self__downed=1), make_raw_state(self__downed=1), SETTINGS)
    assert first["downed"] == SETTINGS.downed
    assert "downed" not in later


def test_tutorial_step_and_count_progress():
    before = make_raw_state()
    _, stepped = calculate_reward(before, make_raw_state(tutorial__step=4, tutorial__markX=50.0), SETTINGS)
    _, counted = calculate_reward(before, make_raw_state(tutorial__count=1), SETTINGS)
    assert stepped["tutorial_step"] == SETTINGS.per_tutorial_step
    assert "mark_progress" not in stepped  # a new mark must not look like lost progress
    assert counted["tutorial_count"] == SETTINGS.per_tutorial_count


def test_moving_toward_the_mark_is_rewarded():
    _, closer = calculate_reward(make_raw_state(), make_raw_state(self__z=-5.0), SETTINGS)
    _, farther = calculate_reward(make_raw_state(), make_raw_state(self__z=5.0), SETTINGS)
    assert closer["mark_progress"] == pytest.approx(5 * SETTINGS.per_metre_to_mark)
    assert farther["mark_progress"] == pytest.approx(-5 * SETTINGS.per_metre_to_mark)


def test_supplies_and_waves_are_rewarded_without_a_tutorial():
    before = make_raw_state(tutorial=None)
    after = make_raw_state(tutorial=None, match__suppliesFound=1, match__wave=1)
    _, parts = calculate_reward(before, after, SETTINGS)
    assert parts["supplies"] == SETTINGS.per_supply_found
    assert parts["waves"] == SETTINGS.per_wave_survived
