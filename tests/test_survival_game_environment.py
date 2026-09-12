from unittest.mock import Mock

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from raw_state_factory import make_raw_state

from survival_game_learning_environment import (
    BUTTON_NAMES,
    EnvironmentSettings,
    SurvivalGameEnvironment,
)


def make_session(*step_states):
    session = Mock()
    session.start_episode.return_value = make_raw_state()
    session.step.side_effect = list(step_states) if step_states else None
    if not step_states:
        session.step.return_value = make_raw_state()
    session.picture.return_value = np.zeros((84, 112, 3), dtype=np.uint8)
    return session


def idle_action(**changes):
    action = {
        "buttons": np.zeros(len(BUTTON_NAMES), dtype=np.int8),
        "weapon_slot": 0,
        "look": np.zeros(2, dtype=np.float32),
    }
    for name, value in changes.items():
        if name in BUTTON_NAMES:
            action["buttons"][BUTTON_NAMES.index(name)] = value
        else:
            action[name] = value
    return action


def test_environment_follows_the_gymnasium_rules():
    check_env(SurvivalGameEnvironment(session=make_session()), skip_render_check=True)


def test_reset_starts_one_episode_and_returns_an_observation_in_the_space():
    session = make_session()
    environment = SurvivalGameEnvironment(session=session)
    observation, info = environment.reset(seed=1)
    session.start_episode.assert_called_once_with()
    assert environment.observation_space.contains(observation)
    assert info["health"] == 110


def test_step_before_reset_is_an_error():
    with pytest.raises(RuntimeError):
        SurvivalGameEnvironment(session=make_session()).step(idle_action())


def test_step_sends_named_buttons_and_scaled_look_to_the_session():
    session = make_session()
    settings = EnvironmentSettings(step_milliseconds=100, turn_per_step=0.4)
    environment = SurvivalGameEnvironment(session=session, settings=settings)
    environment.reset()
    environment.step(idle_action(forward=1, fire=1, weapon_slot=2, look=np.array([0.5, -1.0], dtype=np.float32)))
    message, milliseconds = session.step.call_args.args
    assert milliseconds == 100
    assert message["forward"] == 1 and message["fire"] == 1 and message["back"] == 0
    assert message["weaponSlot"] == 2
    assert message["turn"] == pytest.approx(0.2)
    assert message["tilt"] == pytest.approx(-0.4)


def test_kill_gives_positive_reward_with_parts_in_info():
    session = make_session(make_raw_state(self__kills=1, self__shotsFired=2))
    environment = SurvivalGameEnvironment(session=session)
    environment.reset()
    _, reward, terminated, truncated, info = environment.step(idle_action(fire=1))
    assert reward > 0
    assert info["reward_parts"]["kills"] == 1.0
    assert not terminated and not truncated


def test_death_ends_the_episode():
    session = make_session(make_raw_state(self__alive=0, self__health=0))
    environment = SurvivalGameEnvironment(session=session)
    environment.reset()
    _, reward, terminated, _, _ = environment.step(idle_action())
    assert terminated
    assert reward < 0


def test_step_limit_truncates_the_episode():
    environment = SurvivalGameEnvironment(session=make_session(), settings=EnvironmentSettings(step_limit=2))
    environment.reset()
    assert environment.step(idle_action())[3] is False
    assert environment.step(idle_action())[3] is True


def test_picture_is_part_of_the_observation_when_asked():
    session = make_session()
    environment = SurvivalGameEnvironment(session=session, settings=EnvironmentSettings(include_picture=True))
    observation, _ = environment.reset()
    assert observation["picture"].shape == (84, 112, 3)
    session.picture.assert_called_with(84, 112)


def test_close_closes_the_session():
    session = make_session()
    SurvivalGameEnvironment(session=session).close()
    session.close.assert_called_once_with()
