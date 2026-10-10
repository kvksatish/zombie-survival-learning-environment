import json

import pytest
from raw_state_factory import make_raw_state, make_zombie

from survival_game_learning_environment.reward_calculator import RewardSettings
from survival_game_learning_environment.run_reviewer import RunRecorder, apply_lessons, load_lessons


def test_recorder_keeps_damage_with_the_zombies_near_the_player():
    recorder = RunRecorder()
    recorder.step(make_raw_state(), make_raw_state(self__health=90, entities=[make_zombie(1.0, 1.0)]), False)
    event = recorder.events[0]
    assert (event["event"], event["lost"], event["zombies_within_5_m"]) == ("damage", 20, 1)


def test_recorder_keeps_each_new_help_line_from_the_game_one_time():
    recorder = RunRecorder()
    help_line = "The fence is giving way"
    recorder.step(make_raw_state(), make_raw_state(prompt=help_line), False)
    recorder.step(make_raw_state(prompt=help_line), make_raw_state(prompt=help_line), False)
    assert [e["text"] for e in recorder.events if e["event"] == "game_help"] == [help_line]


def test_recorder_notes_empty_ammunition_and_death():
    recorder = RunRecorder()
    empty = dict(self__magazines=[0, 0, 0, 0], self__reserveAmmunition=[0, 0, 0, 0])
    recorder.step(make_raw_state(), make_raw_state(**empty), False)
    recorder.step(make_raw_state(**empty), make_raw_state(self__alive=0, self__health=0, **empty), False)
    kinds = [event["event"] for event in recorder.events]
    assert "ammunition_empty" in kinds and kinds[-1] == "death"


def test_report_counts_steps_where_the_player_pushed_and_did_not_move(tmp_path):
    recorder = RunRecorder()
    recorder.step(make_raw_state(), make_raw_state(), True)
    path = recorder.save(tmp_path, "run", {"kills": 0})
    assert json.loads(path.read_text())["steps_pushed_with_no_movement"] == 1


def test_a_lesson_changes_the_reward(tmp_path):
    file = tmp_path / "lessons.json"
    file.write_text(json.dumps([
        {"name": "a", "reward": {"per_bullet": -0.1}},
        {"name": "off", "reward": {"per_kill": 9.0}, "active": False},
    ]))
    settings = apply_lessons(RewardSettings(), load_lessons(file), "reward")
    assert settings.per_bullet == -0.1 and settings.per_kill == 1.0


def test_a_lesson_with_a_wrong_name_is_refused():
    with pytest.raises(KeyError):
        apply_lessons(RewardSettings(), [{"name": "bad", "reward": {"per_dance": 1}}], "reward")


def test_the_lessons_file_in_the_repository_is_valid():
    apply_lessons(RewardSettings(), load_lessons(), "reward")
