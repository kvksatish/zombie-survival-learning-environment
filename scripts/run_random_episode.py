"""Start one real episode in Chrome, take random actions, and print what happens.

Use:  uv run python scripts/run_random_episode.py [steps]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image

from survival_game_learning_environment import (
    BrowserGameSession,
    BrowserSettings,
    EnvironmentSettings,
    SurvivalGameEnvironment,
)


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    session = BrowserGameSession(BrowserSettings())
    environment = SurvivalGameEnvironment(session=session, settings=EnvironmentSettings(include_picture=True))
    try:
        started = time.monotonic()
        observation, info = environment.reset(seed=0)
        print(f"reset took {time.monotonic() - started:.1f} s, info {info}")
        print({name: value.shape for name, value in observation.items()})
        total = 0.0
        started = time.monotonic()
        for index in range(steps):
            action = environment.action_space.sample()
            observation, reward, terminated, truncated, info = environment.step(action)
            total += reward
            if index % 20 == 0 or terminated:
                print(f"step {index} reward {reward:+.3f} total {total:+.2f} health {info['health']} "
                      f"kills {info['kills']} tick {info['tick']}")
            if terminated or truncated:
                print("episode ended", "terminated" if terminated else "truncated")
                break
        elapsed = time.monotonic() - started
        print(f"{index + 1} steps in {elapsed:.1f} s = {(index + 1) / elapsed:.1f} steps per second")
        folder = Path("output")
        folder.mkdir(exist_ok=True)
        Image.fromarray(observation["picture"]).save(folder / "last_picture.png")
        print("obstacle cells filled:", int(observation["obstacles"].sum()),
              "entities seen:", int(observation["entities"][:, 0].sum()))
    finally:
        environment.close()


if __name__ == "__main__":
    main()
