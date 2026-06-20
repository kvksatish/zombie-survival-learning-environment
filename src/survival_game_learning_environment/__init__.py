"""Real-time reinforcement learning environment for the browser survival game."""

from .browser_session import BrowserGameSession, BrowserSettings, GameSession
from .observation_encoder import EncoderSettings, encode_observation
from .reward_calculator import RewardSettings, calculate_reward
from .survival_game_environment import BUTTON_NAMES, EnvironmentSettings, SurvivalGameEnvironment

__all__ = [
    "BUTTON_NAMES",
    "BrowserGameSession",
    "BrowserSettings",
    "EncoderSettings",
    "EnvironmentSettings",
    "GameSession",
    "RewardSettings",
    "SurvivalGameEnvironment",
    "calculate_reward",
    "encode_observation",
]
