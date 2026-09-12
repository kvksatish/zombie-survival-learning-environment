"""Gymnasium environment for the browser survival game. It runs in real time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from .browser_session import BrowserGameSession, GameSession
from .crafting_table import load_crafting_table
from .goal_tracker import GoalTracker
from .obstacle_memory import ObstacleMemory
from .path_planner import Navigator, PathPlanner
from .observation_encoder import (
    ENTITY_FEATURE_COUNT,
    MATCH_FEATURE_COUNT,
    SELF_FEATURE_COUNT,
    EncoderSettings,
    encode_observation,
)
from .reward_calculator import RewardSettings, calculate_reward

BUTTON_NAMES = (
    "forward",
    "back",
    "left",
    "right",
    "jump",
    "sprint",
    "crouch",
    "fire",
    "aim",
    "reload",
    "interact",
    "heal",
)
WEAPON_SLOT_CHOICES = 7  # 0 keeps the current weapon, 1 to 6 select a slot


@dataclass(frozen=True)
class EnvironmentSettings:
    step_milliseconds: int = 100  # the server runs 20 ticks per second, so this is 2 ticks
    step_limit: int = 6000  # 10 minutes at 100 ms per step
    turn_per_step: float = 0.35  # radians at full look input
    include_picture: bool = False
    picture_height: int = 84
    picture_width: int = 112
    encoder: EncoderSettings = field(default_factory=EncoderSettings)
    reward: RewardSettings = field(default_factory=RewardSettings)


class SurvivalGameEnvironment(gymnasium.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        session: GameSession | None = None,
        settings: EnvironmentSettings | None = None,
        render_mode: str | None = None,
    ) -> None:
        self.settings = settings or EnvironmentSettings()
        self.session = session or BrowserGameSession()
        self.render_mode = render_mode
        self._raw: dict[str, Any] | None = None
        self._steps = 0
        self._goals = GoalTracker()
        self._memory = ObstacleMemory()
        self.navigator = Navigator(None)

        encoder = self.settings.encoder
        observation_parts: dict[str, spaces.Space] = {
            "self": spaces.Box(-1.5, 1.5, (SELF_FEATURE_COUNT,), np.float32),
            "match": spaces.Box(-1.0, 1.0, (MATCH_FEATURE_COUNT,), np.float32),
            "entities": spaces.Box(-1.0, 1.0, (encoder.entity_limit, ENTITY_FEATURE_COUNT), np.float32),
            "obstacles": spaces.Box(
                0.0, 1.0, (encoder.obstacle_grid_cells, encoder.obstacle_grid_cells), np.float32
            ),
        }
        self.crafting = load_crafting_table()
        observation_parts["crafting"] = spaces.Box(0.0, 1.0, (self.crafting.feature_count,), np.float32)
        if self.settings.include_picture:
            shape = (self.settings.picture_height, self.settings.picture_width, 3)
            observation_parts["picture"] = spaces.Box(0, 255, shape, np.uint8)
        self.observation_space = spaces.Dict(observation_parts)
        self.action_space = spaces.Dict(
            {
                "buttons": spaces.MultiBinary(len(BUTTON_NAMES)),
                "weapon_slot": spaces.Discrete(WEAPON_SLOT_CHOICES),
                "look": spaces.Box(-1.0, 1.0, (2,), np.float32),
                "craft": spaces.Discrete(self.crafting.choices),  # 0 = make nothing
            }
        )

    def _observation(self, raw: dict[str, Any]) -> dict[str, np.ndarray]:
        observation = encode_observation(raw, self.settings.encoder)
        if self.settings.include_picture:
            observation["picture"] = self.session.picture(
                self.settings.picture_height, self.settings.picture_width
            )
        return observation

    def _bridge_action(self, action: dict[str, Any]) -> dict[str, Any]:
        buttons = np.asarray(action["buttons"]).astype(int).tolist()
        look = np.clip(np.asarray(action["look"], dtype=np.float32), -1.0, 1.0)
        message: dict[str, Any] = {name: int(value) for name, value in zip(BUTTON_NAMES, buttons)}
        message["weaponSlot"] = int(action["weapon_slot"])
        choice = int(action.get("craft", 0))
        message["craft"] = self.crafting.recipes[choice - 1].identifier if choice > 0 else 0
        message["turn"] = float(look[0]) * self.settings.turn_per_step
        message["tilt"] = float(look[1]) * self.settings.turn_per_step
        return message

    def _info(self, raw: dict[str, Any]) -> dict[str, Any]:
        tutorial = raw.get("tutorial") or {}
        return {
            "health": raw["self"]["health"],
            "kills": raw["self"]["kills"],
            "shots_fired": raw["self"].get("shotsFired"),
            "tutorial_step": tutorial.get("step"),
            "tick": raw.get("tick"),
            "input_enabled": raw.get("inputEnabled"),
            "supplies_found": raw["match"].get("suppliesFound"),
            "time_left": raw["match"].get("timeLeft"),
            "phase": raw["match"].get("phase"),
        }

    def _add_waypoint(self, raw: dict[str, Any]) -> dict[str, Any]:
        """raw["waypoint"] = the next point on the path to the goal. The player sees its direction."""
        goal = raw.get("goal")
        raw["waypoint"] = None
        if goal:
            x, z = self.navigator.waypoint(raw["self"]["x"], raw["self"]["z"], goal["x"], goal["z"])
            raw["waypoint"] = {"x": x, "z": z}
        return raw

    @property
    def raw_state(self) -> dict[str, Any] | None:
        """The newest raw game state, with the current goal. A scripted player reads this."""
        return self._raw

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._goals = GoalTracker()
        self._memory = ObstacleMemory()
        raw = self.session.start_episode()
        map_data = raw.pop("map", None)
        self.navigator = Navigator(PathPlanner(map_data) if map_data else None)
        self._raw = self._add_waypoint(self._goals.update(raw))
        self._steps = 0
        return self._observation(self._raw), self._info(self._raw)

    def step(self, action: dict[str, Any]):
        if self._raw is None:
            raise RuntimeError("Call reset() before step().")
        before = self._raw
        message = self._bridge_action(action)
        after = self._goals.update(self.session.step(message, self.settings.step_milliseconds))
        known = set(self._memory.blocked)
        self._memory.update(before, after, pushed_forward=bool(message["forward"]))
        for cell_x, cell_z in set(self._memory.blocked) - known:
            self.navigator.block(cell_x + 0.5, cell_z + 0.5)  # plan the path again round it
        for cell_x, cell_z in known - set(self._memory.blocked):
            self.navigator.unblock(cell_x + 0.5, cell_z + 0.5)
        self._memory.add_to(after)
        self._add_waypoint(after)
        self._steps += 1
        reward, parts = calculate_reward(before, after, self.settings.reward)
        terminated = not after["self"]["alive"] or after.get("gameState") != "playing"
        truncated = self._steps >= self.settings.step_limit
        self._raw = after
        info = self._info(after)
        info["reward_parts"] = parts
        return self._observation(after), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self.session.picture(self.settings.picture_height, self.settings.picture_width)
        return None

    def close(self) -> None:
        self.session.close()
