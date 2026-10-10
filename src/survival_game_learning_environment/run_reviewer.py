"""Cognitive feedback: a record of each run for a reviewer, and lessons that change the training.

Two kinds of learning work together:
  1. The network learns slowly from reward, step by step.
  2. A reviewer (a person or a language model) reads the run report, finds the cause of a death or a
     lost chance, and writes a lesson in config/learned_lessons.json.
The scripts here do no thinking. They only write the facts and apply the lessons.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

ZOMBIE_KIND, ZOMBIE_DEAD_STATE = 2, 7
LESSONS_FILE = Path("config/learned_lessons.json")


def _zombies(raw: dict[str, Any], within: float) -> int:
    return sum(1 for e in raw.get("entities") or []
               if e["kind"] == ZOMBIE_KIND and e["state"] != ZOMBIE_DEAD_STATE and e["health"] > 0
               and e["distance"] < within)


class RunRecorder:
    """Collects the important events of one run, with the time and place of each."""

    def __init__(self, event_limit: int = 400) -> None:
        self.events: list[dict[str, Any]] = []
        self.event_limit = event_limit
        self.steps = 0
        self.distance = 0.0
        self.blocked_steps = 0
        self.prompts: dict[str, int] = {}
        self._last_prompt = ""

    def _add(self, raw: dict[str, Any], kind: str, **facts: Any) -> None:
        if len(self.events) >= self.event_limit:
            return
        me = raw["self"]
        self.events.append({"step": self.steps, "time_left": round(raw["match"].get("timeLeft") or 0),
                            "phase": raw["match"].get("phase"), "x": round(me["x"]), "z": round(me["z"]),
                            "event": kind, **facts})

    def step(self, before: dict[str, Any], after: dict[str, Any], pushed_forward: bool) -> None:
        self.steps += 1
        me_before, me_after = before["self"], after["self"]
        moved = math.hypot(me_after["x"] - me_before["x"], me_after["z"] - me_before["z"])
        self.distance += moved
        if pushed_forward and moved < 0.08:
            self.blocked_steps += 1
        prompt = after.get("prompt") or ""
        if prompt and prompt != self._last_prompt:
            self.prompts[prompt] = self.prompts.get(prompt, 0) + 1
            self._add(after, "game_help", text=prompt)
        self._last_prompt = prompt
        if me_after["kills"] > me_before["kills"]:
            self._add(after, "kill", total=me_after["kills"], shots=me_after.get("shotsFired"))
        lost = me_before["health"] - me_after["health"]
        if lost > 0:
            self._add(after, "damage", lost=round(lost), health=round(me_after["health"]),
                      zombies_within_5_m=_zombies(after, 5), zombies_within_15_m=_zombies(after, 15))
        ammunition = lambda me: sum(me.get("magazines") or []) + sum(me.get("reserveAmmunition") or [])
        if ammunition(me_before) > 0 and ammunition(me_after) == 0:
            self._add(after, "ammunition_empty", kills=me_after["kills"], shots=me_after.get("shotsFired"))
        if after["match"]["suppliesFound"] > before["match"]["suppliesFound"]:
            self._add(after, "supply_delivered", total=after["match"]["suppliesFound"])
        if after["match"].get("phase") != before["match"].get("phase"):
            self._add(after, "phase_change", to=after["match"].get("phase"))
        goal_before, goal_after = before.get("goal"), after.get("goal")
        if (goal_before or {}).get("kind") != (goal_after or {}).get("kind"):
            self._add(after, "goal_change", to=(goal_after or {}).get("kind"))
        if me_before.get("alive") and not me_after.get("alive"):
            self._add(after, "death", zombies_within_5_m=_zombies(after, 5),
                      magazines=me_after.get("magazines"), reserve=(me_after.get("reserveAmmunition") or [0])[0])

    def report(self, record: dict[str, Any]) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event["event"]] = counts.get(event["event"], 0) + 1
        return {"result": record, "metres_walked": round(self.distance),
                "steps_pushed_with_no_movement": self.blocked_steps, "event_counts": counts,
                "game_help_seen": self.prompts, "events": self.events}

    def save(self, folder: Path, name: str, record: dict[str, Any]) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.json"
        path.write_text(json.dumps(self.report(record), indent=1))
        return path


def load_lessons(path: Path = LESSONS_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [lesson for lesson in json.loads(path.read_text()) if lesson.get("active", True)]


def apply_lessons(settings: Any, lessons: list[dict[str, Any]], part: str) -> Any:
    """Return settings with the changes of each lesson. part = "reward" or "player".

    A lesson can only change a field that exists. A wrong name stops the run with a clear error.
    """
    names = {field.name for field in dataclasses.fields(settings)}
    changes: dict[str, Any] = {}
    for lesson in lessons:
        for name, value in (lesson.get(part) or {}).items():
            if name not in names:
                raise KeyError(f"Lesson '{lesson.get('name')}' changes '{name}', which is not a {part} setting.")
            changes[name] = value
    return dataclasses.replace(settings, **changes)
