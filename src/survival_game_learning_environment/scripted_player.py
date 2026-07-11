"""A hand-written player. The learner copies it first, then must beat it.

Rules come from live play: 1 aimed head shot then check again, do not shoot bodies,
reload when no zombie is near, take items and search boxes on the way, carry each
supply to the car.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from .crafting_table import load_crafting_table
from .goal_tracker import GOAL_CAR, carries_supply
from .survival_game_environment import BUTTON_NAMES

ZOMBIE_KIND, LOOSE_ITEM_KIND, CONTAINER_KIND = 2, 3, 8
ZOMBIE_DEAD_STATE = 7
PISTOL_ITEM = 55
PISTOL_AMMUNITION_ITEM = 70
BANDAGE_ITEM = 20
MEDICAL_ITEMS = (20, 21)


@dataclass(frozen=True)
class ScriptedPlayerSettings:
    turn_per_step: float = 0.35
    engage_distance: float = 12.0  # wall data reaches 12 m, and near shots hit the head
    retreat_distance: float = 5.0
    aim_tolerance: float = 0.035
    head_height: float = 1.55
    heal_below: float = 60.0
    item_detour: float = 6.0  # leave the path only for near things
    container_detour: float = 6.0
    interact_distance: float = 2.2
    interact_step_limit: int = 60
    target_step_budget: int = 100  # 10 seconds for one thing, walk included
    full_magazine: int = 12


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def yaw_to(dx: float, dz: float) -> float:
    return math.atan2(-dx, -dz)


class ScriptedPlayer:
    def __init__(self, settings: ScriptedPlayerSettings | None = None, seed: int | None = None) -> None:
        self.settings = settings or ScriptedPlayerSettings()
        self.random = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.fired_last_step = False
        self.ignored: set[int] = set()
        self.interact_target = 0
        self.interact_steps = 0
        self.hold_seen = False
        self.positions: list[tuple[float, float]] = []
        self.escape_steps = 0
        self.escape_turn = 0.0
        self.side = 1.0
        self.side_steps = 0
        self.navigator = None
        self.aim_height = 0.2
        self.target_steps: dict[int, int] = {}

    # ---- helpers
    def _blocked(self, raw: dict[str, Any], heading: float, reach: float = 3.0) -> bool:
        me = raw["self"]
        feet = me["y"]
        for distance in (0.8, 1.6, 2.4, reach):
            x = me["x"] - math.sin(heading) * distance
            z = me["z"] - math.cos(heading) * distance
            for box in raw.get("obstacles") or []:
                if box["top"] < feet + 0.4 or box["bottom"] > feet + 1.9:
                    continue
                dx, dz = x - box["x"], z - box["z"]
                local_x = dx * box["cosine"] - dz * box["sine"]
                local_z = dx * box["sine"] + dz * box["cosine"]
                if abs(local_x) <= box["halfX"] + 0.45 and abs(local_z) <= box["halfZ"] + 0.45:
                    return True
        return False

    def _sight_blocked(self, raw: dict[str, Any], x: float, z: float) -> bool:
        """True when a wall box is between the eye and the point. Do not shoot through walls."""
        me = raw["self"]
        eye = me["eyeHeight"]
        dx, dz = x - me["x"], z - me["z"]
        distance = math.hypot(dx, dz)
        steps = max(2, int(distance / 0.15))  # thin walls: small steps
        for box in raw.get("obstacles") or []:
            if box["top"] < eye or box["bottom"] > eye:
                continue
            for index in range(1, steps):
                part = index / steps
                px, pz = me["x"] + dx * part - box["x"], me["z"] + dz * part - box["z"]
                local_x = px * box["cosine"] - pz * box["sine"]
                local_z = px * box["sine"] + pz * box["cosine"]
                if abs(local_x) <= box["halfX"] + 0.05 and abs(local_z) <= box["halfZ"] + 0.05:
                    return True
        return False

    def _free_heading(self, raw: dict[str, Any], wanted: float) -> float:
        """Go round an obstacle. Keep the same side for some time, or the player moves
        left, right, left in front of a long obstacle and makes no progress."""
        if not self._blocked(raw, wanted):
            if self.side_steps > 0:
                self.side_steps -= 1
            return wanted
        if self.side_steps <= 0:
            self.side = self.random.choice((-1.0, 1.0))
        self.side_steps = 50
        for size in (0.4, 0.8, 1.2, 1.6, 2.0, 2.4):
            if not self._blocked(raw, wanted + self.side * size):
                return wanted + self.side * size
        self.side = -self.side  # this side is closed: try the other side
        for size in (0.4, 0.8, 1.2, 1.6, 2.0, 2.4):
            if not self._blocked(raw, wanted + self.side * size):
                return wanted + self.side * size
        return wanted

    def _look(self, me: dict[str, Any], yaw: float, pitch: float) -> tuple[np.ndarray, float, float]:
        yaw_error = wrap(yaw - me["yaw"])
        pitch_error = pitch - me["pitch"]
        scale = self.settings.turn_per_step
        look = np.clip(np.array([yaw_error / scale, pitch_error / scale], dtype=np.float32), -1, 1)
        return look, abs(yaw_error), abs(pitch_error)

    def _aim_at(self, me: dict[str, Any], x: float, y: float, z: float):
        dx, dz = x - me["x"], z - me["z"]
        pitch = math.atan2(y - me["eyeHeight"], max(0.3, math.hypot(dx, dz)))
        return self._look(me, yaw_to(dx, dz), pitch)

    def _stuck(self, me: dict[str, Any]) -> bool:
        self.positions.append((me["x"], me["z"]))
        self.positions = self.positions[-15:]
        if len(self.positions) < 15:
            return False
        (x0, z0), (x1, z1) = self.positions[0], self.positions[-1]
        return math.hypot(x1 - x0, z1 - z0) < 0.6

    # ---- one decision
    def act(self, raw: dict[str, Any], navigator: Any = None) -> dict[str, Any]:
        self.navigator = navigator
        s = self.settings
        self.step += 1
        me = raw["self"]
        pressed: set[str] = set()
        weapon_slot = 0
        look = np.zeros(2, dtype=np.float32)

        weapons = list(me.get("weapons") or [])
        pistol = weapons.index(PISTOL_ITEM) if PISTOL_ITEM in weapons else -1
        magazines = me.get("magazines") or []
        magazine = magazines[pistol] if 0 <= pistol < len(magazines) else 0
        reserve = (me.get("reserveAmmunition") or [0])[0]
        reloading = (me.get("reloadTime") or 0) > 0
        has_gun = pistol >= 0 and magazine + reserve > 0
        if has_gun and me.get("weaponSlot") != pistol and self.step % 4 == 0:
            weapon_slot = pistol + 1

        entities = raw.get("entities") or []
        zombies = [e for e in entities if e["kind"] == ZOMBIE_KIND and e["state"] != ZOMBIE_DEAD_STATE
                   and e["health"] > 0]
        zombies = [e for e in zombies if e["distance"] < s.engage_distance
                   and not self._sight_blocked(raw, e["x"], e["z"])]
        threat = min(zombies, key=lambda e: e["distance"]) if zombies else None

        medical = any(slot.get("item") in MEDICAL_ITEMS for slot in raw.get("inventory") or [])
        if me["health"] < s.heal_below and medical and self.step % 10 == 0:
            pressed.add("heal")

        moving = False
        if threat and threat["distance"] < s.engage_distance:
            look, yaw_error, pitch_error = self._aim_at(me, threat["x"], threat["y"] + s.head_height, threat["z"])
            if threat["distance"] < s.retreat_distance:
                pressed.add("back")
            if has_gun and magazine > 0 and not reloading:
                aimed = yaw_error < s.aim_tolerance and pitch_error < s.aim_tolerance
                if aimed and not self.fired_last_step and me.get("weaponSlot") == pistol:
                    pressed.add("fire")
            elif has_gun and magazine == 0:
                pressed.update(("reload", "back", "sprint"))
            else:  # no ammunition: use the hand weapon
                pressed.discard("back")
                pressed.add("forward")
                if threat["distance"] < 2.2 and not self.fired_last_step:
                    pressed.add("fire")
        else:
            if has_gun and magazine < s.full_magazine and reserve > 0 and not reloading:
                pressed.add("reload")
            target = self._interaction_target(raw, entities)
            if target is not None:
                look, moving = self._interact(raw, target, pressed)
            elif raw.get("goal"):
                look, moving = self._go_to_goal(raw, pressed)

        if moving:
            if self.escape_steps > 0:
                self.escape_steps -= 1
                look, _, _ = self._look(me, me["yaw"] + self.escape_turn, 0.0)
                pressed.update(("forward", "jump"))
            elif self._stuck(me):
                self.escape_steps = 12
                self.escape_turn = self.random.choice((-1.0, 1.0)) * 0.3
        else:
            self.positions.clear()

        # Crafting: only two starting habits. The learner must find the other recipes.
        craft = 0
        if self.step % 20 == 0:
            table = load_crafting_table()
            possible = table.can_make(raw)
            ammunition, bandage = table.index_of(PISTOL_AMMUNITION_ITEM), table.index_of(BANDAGE_ITEM)
            if ammunition is not None and possible[ammunition] and reserve < 36:
                craft = ammunition + 1
            elif bandage is not None and possible[bandage] and not medical:
                craft = bandage + 1

        self.fired_last_step = "fire" in pressed
        buttons = np.array([name in pressed for name in BUTTON_NAMES], dtype=np.int8)
        return {"buttons": buttons, "weapon_slot": weapon_slot, "look": look, "craft": craft}

    def _interaction_target(self, raw: dict[str, Any], entities: list[dict[str, Any]]):
        s = self.settings
        if carries_supply(raw):
            return None  # deliver the supply first; no side trips
        best = None
        for entity in entities:
            if entity["id"] in self.ignored:
                continue
            limit = s.item_detour if entity["kind"] == LOOSE_ITEM_KIND else (
                s.container_detour if entity["kind"] == CONTAINER_KIND else 0)
            if entity["distance"] < 12.0 and self._sight_blocked(raw, entity["x"], entity["z"]):
                continue  # behind a wall: do not stand and aim at it
            if entity["distance"] <= limit and (best is None or entity["distance"] < best["distance"]):
                best = entity
        if best is not None:
            # Each thing gets a fixed number of steps in total (walk and reach). After that
            # the player leaves it, or it goes back to the same box again and again.
            used = self.target_steps.get(best["id"], 0) + 1
            self.target_steps[best["id"]] = used
            if used > s.target_step_budget:
                self.ignored.add(best["id"])
                return None
        return best

    def _walk(self, raw: dict[str, Any], x: float, z: float, pressed: set[str]) -> np.ndarray:
        me = raw["self"]
        navigator = self.navigator
        if navigator is not None and navigator.has_map:
            x, z = navigator.waypoint(me["x"], me["z"], x, z)  # next point on the planned path
            if navigator.has_path():
                # Follow the path exactly. A dodge to the side here makes the player miss a door.
                look, yaw_error, _ = self._look(me, yaw_to(x - me["x"], z - me["z"]), 0.0)
                if yaw_error < 0.5:
                    pressed.add("forward")
                    if not navigator.near_wall(me["x"], me["z"]):
                        pressed.add("sprint")  # walk, do not run, near walls and in rooms
                return look
        heading = self._free_heading(raw, yaw_to(x - me["x"], z - me["z"]))
        look, yaw_error, _ = self._look(me, heading, 0.0)
        if yaw_error < 0.9:
            pressed.update(("forward", "sprint"))
        return look

    def _interact(self, raw: dict[str, Any], target: dict[str, Any], pressed: set[str]):
        s = self.settings
        me = raw["self"]
        if target["id"] != self.interact_target:
            self.interact_target, self.interact_steps, self.hold_seen = target["id"], 0, False
        if target["distance"] > s.interact_distance:
            return self._walk(raw, target["x"], target["z"], pressed), True
        self.interact_steps += 1
        # The game takes a thing only when the eyes are on it. The height of a thing is not
        # sure (floor, table, shelf), so try some heights until the game shows it as the target.
        on_target = me.get("lookTarget") == target["id"]
        if not on_target and self.interact_steps % 6 == 0:
            self.aim_height = self.random.choice((0.0, 0.2, 0.4, 0.7, 1.0, -0.2))
        look, yaw_error, pitch_error = self._aim_at(me, target["x"], target["y"] + self.aim_height, target["z"])
        if on_target or (yaw_error < 0.2 and pitch_error < 0.2):
            pressed.add("interact")
        if on_target:
            look = np.zeros(2, dtype=np.float32)  # hold the eyes still
        progress = me.get("holdProgress") or 0
        if progress > 0:
            self.hold_seen = True
        if self.interact_steps > s.interact_step_limit or (self.hold_seen and progress == 0):
            self.ignored.add(target["id"])
        return look, False

    def _go_to_goal(self, raw: dict[str, Any], pressed: set[str]):
        me = raw["self"]
        goal = raw["goal"]
        distance = math.hypot(goal["x"] - me["x"], goal["z"] - me["z"])
        if goal["kind"] == GOAL_CAR and distance < 3.5:
            look, yaw_error, _ = self._aim_at(me, goal["x"], goal["y"] + 0.8, goal["z"])
            if yaw_error < 0.3:
                pressed.add("interact")
            return look, False
        return self._walk(raw, goal["x"], goal["z"], pressed), True
