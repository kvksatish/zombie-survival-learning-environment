"""Compute the reward for one step from two raw game states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RewardSettings:
    per_kill: float = 1.0
    per_bullet: float = -0.05  # one-shot head kills score more than two-shot kills
    per_health_lost: float = -0.02
    per_health_gained: float = 0.01
    per_tutorial_step: float = 2.0
    per_tutorial_count: float = 0.5
    per_supply_found: float = 3.0
    per_wave_survived: float = 3.0
    per_metre_to_mark: float = 0.01
    downed: float = -3.0
    death: float = -5.0
    per_step: float = -0.001


def _mark_distance(raw: dict[str, Any]) -> float | None:
    tutorial = raw.get("tutorial")
    if not tutorial or not (tutorial["markX"] or tutorial["markZ"]):
        return None
    me = raw["self"]
    return ((tutorial["markX"] - me["x"]) ** 2 + (tutorial["markZ"] - me["z"]) ** 2) ** 0.5


def calculate_reward(
    before: dict[str, Any], after: dict[str, Any], settings: RewardSettings
) -> tuple[float, dict[str, float]]:
    """Return the total reward and its parts. The parts go into `info` for inspection."""
    me_before, me_after = before["self"], after["self"]
    parts: dict[str, float] = {"step": settings.per_step}

    kills = max(0, me_after["kills"] - me_before["kills"])
    parts["kills"] = kills * settings.per_kill

    bullets = max(0, (me_after.get("shotsFired") or 0) - (me_before.get("shotsFired") or 0))
    parts["bullets"] = bullets * settings.per_bullet

    health_change = me_after["health"] - me_before["health"]
    rate = settings.per_health_gained if health_change > 0 else -settings.per_health_lost
    parts["health"] = health_change * rate

    if me_after.get("downed") and not me_before.get("downed"):
        parts["downed"] = settings.downed
    if me_before.get("alive") and not me_after.get("alive"):
        parts["death"] = settings.death

    match_before, match_after = before["match"], after["match"]
    supplies = max(0, match_after["suppliesFound"] - match_before["suppliesFound"])
    parts["supplies"] = supplies * settings.per_supply_found
    waves = max(0, (match_after.get("wave") or 0) - (match_before.get("wave") or 0))
    parts["waves"] = waves * settings.per_wave_survived

    tutorial_before, tutorial_after = before.get("tutorial"), after.get("tutorial")
    if tutorial_before and tutorial_after:
        steps = max(0, tutorial_after["step"] - tutorial_before["step"])
        parts["tutorial_step"] = steps * settings.per_tutorial_step
        if steps == 0:
            count = max(0, tutorial_after["count"] - tutorial_before["count"])
            parts["tutorial_count"] = count * settings.per_tutorial_count
            distance_before, distance_after = _mark_distance(before), _mark_distance(after)
            same_mark = (tutorial_before["markX"], tutorial_before["markZ"]) == (
                tutorial_after["markX"],
                tutorial_after["markZ"],
            )
            if same_mark and distance_before is not None and distance_after is not None:
                parts["mark_progress"] = (distance_before - distance_after) * settings.per_metre_to_mark

    goal_before, goal_after = before.get("goal"), after.get("goal")
    if goal_before and goal_after and (goal_before["x"], goal_before["z"]) == (goal_after["x"], goal_after["z"]):
        distance_before = ((goal_before["x"] - me_before["x"]) ** 2 + (goal_before["z"] - me_before["z"]) ** 2) ** 0.5
        distance_after = ((goal_after["x"] - me_after["x"]) ** 2 + (goal_after["z"] - me_after["z"]) ** 2) ** 0.5
        parts["goal_progress"] = (distance_before - distance_after) * settings.per_metre_to_mark

    return float(sum(parts.values())), parts
