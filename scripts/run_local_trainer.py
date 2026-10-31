"""Run the local trainer link and play episodes in the game page in Chrome.

Use:  uv run python scripts/run_local_trainer.py --mode teacher --episodes 3
Modes:
  teacher  the scripted player plays; every step is recorded for the learner
  learner  the network plays and tries new things; its own steps and rewards are recorded
  random   random actions (link test only)
  loop     learn without help: the scripted player plays the first runs, then the network
           plays. After every run the network trains again on all runs, and gives more
           weight to the steps that ended well. Each run record says how the run ended.
The game pages must run page_bridge.js and page_trainer_link.js.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from survival_game_learning_environment import BUTTON_NAMES, EnvironmentSettings, SurvivalGameEnvironment
from survival_game_learning_environment.imitation_learner import (
    LearnedPlayer,
    flatten_observation,
    load,
    load_demonstrations,
    save,
    train,
)
from survival_game_learning_environment.local_trainer_relay import LocalTrainerRelay, RelayGameSession
from survival_game_learning_environment.reward_calculator import RewardSettings
from survival_game_learning_environment.run_reviewer import RunRecorder, apply_lessons, load_lessons
from survival_game_learning_environment.scripted_player import ScriptedPlayer, ScriptedPlayerSettings

OUTPUT = Path("output")
EPISODE_LOG = OUTPUT / "episodes.jsonl"
DEMONSTRATIONS = OUTPUT / "demonstrations"
MODEL_FILE = OUTPUT / "policy_network.pt"
RUN_REPORTS = OUTPUT / "run_reports"
LOG_LOCK = threading.Lock()


def random_action(random: np.random.Generator) -> dict:
    buttons = (random.random(len(BUTTON_NAMES)) < 0.1).astype(np.int8)
    return {"buttons": buttons, "weapon_slot": 0, "craft": 0,
            "look": random.normal(0, 0.2, 2).astype(np.float32).clip(-1, 1)}


def end_of_run_facts(raw: dict) -> dict:
    """What was true when the run ended. This shows why the player died."""
    me = raw["self"]
    zombies = [e for e in raw.get("entities") or [] if e["kind"] == 2 and e["state"] != 7 and e["health"] > 0]
    return {
        "zombies_within_5_m": sum(e["distance"] < 5 for e in zombies),
        "zombies_within_15_m": sum(e["distance"] < 15 for e in zombies),
        "magazines": me.get("magazines"), "reserve": (me.get("reserveAmmunition") or [0])[0],
        "time_left": round(raw["match"].get("timeLeft") or 0), "day": raw["match"].get("day"),
    }


def play(relay: LocalTrainerRelay, agent_name: str, mode: str, episodes: int, done: threading.Event,
         teacher_episodes: int = 2, reward_weighting: float = 1.0) -> None:
    session = RelayGameSession(relay, agent_name, observation_wait_seconds=600)
    environment = SurvivalGameEnvironment(session=session, settings=EnvironmentSettings())
    random = np.random.default_rng()
    teacher = ScriptedPlayer()
    learner = LearnedPlayer(load(MODEL_FILE), sample=True) if mode == "learner" else None
    loop = mode == "loop"
    for episode in range(1, episodes + 1):
        if loop:
            mode = "teacher" if episode <= teacher_episodes or learner is None else "learner"
        # Cognitive feedback: read the lessons again before each run, so a new lesson
        # works from the next run with no restart.
        lessons = load_lessons()
        environment.settings = EnvironmentSettings(reward=apply_lessons(RewardSettings(), lessons, "reward"))
        teacher = ScriptedPlayer(apply_lessons(ScriptedPlayerSettings(), lessons, "player"))
        recorder = RunRecorder()
        observation, info = environment.reset()
        started = time.monotonic()
        rows = {"inputs": [], "buttons": [], "weapon_slot": [], "look": [], "craft": [], "rewards": []}
        total, steps, agreement, parts_total = 0.0, 0, 0.0, {}
        terminated = truncated = False
        while not (terminated or truncated):
            label = teacher.act(environment.raw_state, environment.navigator)
            if mode == "teacher":
                action = label
            elif mode == "learner":
                # The learner's own action is recorded, so it can learn from its own results.
                action = learner.act(observation)
                agreement += float((action["buttons"] == label["buttons"]).mean())
            else:
                action = random_action(random)
            rows["inputs"].append(flatten_observation(observation))
            taken = action if mode == "learner" else label
            rows["buttons"].append(taken["buttons"])
            rows["weapon_slot"].append(taken["weapon_slot"])
            rows["look"].append(taken["look"])
            rows["craft"].append(taken.get("craft", 0))
            before = environment.raw_state
            observation, reward, terminated, truncated, info = environment.step(action)
            recorder.step(before, environment.raw_state, bool(action["buttons"][0]))
            rows["rewards"].append(reward)
            total += reward
            steps += 1
            for name, value in info["reward_parts"].items():
                parts_total[name] = parts_total.get(name, 0.0) + value
            if steps % 300 == 0:
                print(f"[{agent_name}] step {steps} health {info['health']} kills {info['kills']} "
                      f"supplies {info['supplies_found']} shots {info['shots_fired']} "
                      f"time left {info['time_left']:.0f} phase {info['phase']}", flush=True)
        seconds = time.monotonic() - started
        record = {
            "agent": agent_name, "mode": mode, "episode": episode, "steps": steps, "seconds": round(seconds, 1),
            "steps_per_second": round(steps / max(seconds, 1e-6), 1), "reward": round(total, 3),
            "kills": info.get("kills"), "shots": info.get("shots_fired"), "supplies": info.get("supplies_found"),
            "phase": info.get("phase"), "ended": "death" if terminated else "limit",
            "button_agreement": round(agreement / max(steps, 1), 3) if mode == "learner" else None,
            "end_facts": end_of_run_facts(environment.raw_state),
            "lessons": [lesson["name"] for lesson in lessons],
            "reward_parts": {name: round(value, 3) for name, value in parts_total.items()},
        }
        recorder.save(RUN_REPORTS, f"{time.strftime('%Y%m%d-%H%M%S')}-{agent_name}-{mode}", record)
        with LOG_LOCK:
            DEMONSTRATIONS.mkdir(parents=True, exist_ok=True)
            if mode != "random" and steps:
                name = f"{time.strftime('%Y%m%d-%H%M%S')}-{agent_name}-{mode}.npz"
                np.savez_compressed(
                    DEMONSTRATIONS / name,
                    inputs=np.asarray(rows["inputs"], dtype=np.float32),
                    buttons=np.asarray(rows["buttons"], dtype=np.int8),
                    weapon_slot=np.asarray(rows["weapon_slot"], dtype=np.int64),
                    look=np.asarray(rows["look"], dtype=np.float32),
                    craft=np.asarray(rows["craft"], dtype=np.int64),
                    rewards=np.asarray(rows["rewards"], dtype=np.float32),
                )
            with EPISODE_LOG.open("a") as file:
                file.write(json.dumps(record) + "\n")
        print(f"[{agent_name}] {json.dumps(record)}", flush=True)
        if loop:
            data = load_demonstrations(DEMONSTRATIONS)
            network, history = train(data, reward_weighting=reward_weighting)
            save(network, MODEL_FILE)
            learner = LearnedPlayer(network, sample=True)
            print(f"[{agent_name}] trained on {len(data['inputs'])} steps, loss {history[-1]:.3f}", flush=True)
    environment.close()
    done.set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("teacher", "learner", "random", "loop"), default="teacher")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--agents", nargs="+", default=["agent-1"])
    parser.add_argument("--teacher-episodes", type=int, default=2)
    arguments = parser.parse_args()
    relay = LocalTrainerRelay()
    relay.start()
    print(f"trainer link on http://127.0.0.1:{relay.port}/exchange for {arguments.agents}", flush=True)
    events = []
    for name in arguments.agents:
        event = threading.Event()
        events.append(event)
        threading.Thread(target=play, args=(relay, name, arguments.mode, arguments.episodes, event, arguments.teacher_episodes),
                         daemon=True).start()
    try:
        while not all(event.is_set() for event in events):
            time.sleep(0.5)
        time.sleep(3)  # let the page get one idle reply
    finally:
        relay.stop()


if __name__ == "__main__":
    main()
