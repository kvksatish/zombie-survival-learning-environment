# Zombie survival: a learning environment for a real browser game

by kvk Satish

Most learning environments are simulators made for research. This one connects a learner to a real 3D survival game that runs in Chrome, in real time. The player must fight zombies, find supplies, craft items, and carry the supplies to a car before the night ends.

This repository is the environment and a scripted baseline player. It is not a trained player yet.

**The scripted player shoots well:** in its best recorded run it killed 46 zombies with 90 shots and stayed alive for 495 seconds. A random player gets 0 kills and dies in about one minute.

```mermaid
flowchart LR
    G["Game page in Chrome"] <--> B["Game bridge<br/>page_bridge.js"]
    B <--> E["Gymnasium environment<br/>observation + reward"]
    E <--> P["Player<br/>scripted or learner"]
    E --> R["Run review"]
    R --> L["Lessons<br/>learned_lessons.json"]
    L --> E
```

## What is new here

1. **A real game, not a simulator.** The game runs at its own speed, about 9 decisions each second. The learner cannot stop the time or try a step again.
2. **A standard interface.** The game is a Gymnasium environment. Any learner that uses Gymnasium can connect to it.
3. **A lesson loop.** After a run, a reviewer reads the facts of the run and writes a lesson. The lesson changes the reward of the next runs. See "The lesson loop" below.
4. **Obstacles learned by contact.** The game data does not list each obstacle. When the player pushes and does not move, it stores that place and plans a new path.

## Baselines

These are the recorded runs in `docs/showcase/recorded_runs.jsonl`. Each run is one life in the live game.

| Player | Run | Time alive | Kills | Shots | Supplies to the car | Reward |
|---|---|---|---|---|---|---|
| Random actions | 1 | 31 s | 0 | | 0 | -9.4 |
| Random actions | 2 | 65 s | 0 | | 0 | -11.4 |
| Scripted player | 1 | 30 s | 23 | 90 | 0 | 7.2 |
| Scripted player | 2 | 197 s | 14 | 60 | 1 | 5.0 |
| Scripted player | 3 | 192 s | 39 | 66 | 0 | 28.3 |
| Scripted player, with 2 lessons | 4 | 495 s | 46 | 90 | 4 | 110.3 |
| Scripted player, with 2 lessons | 5 | 236 s | 32 | 70 | 2 | 60.9 |

How to read this:

- The random player does nothing useful and dies in about one minute.
- The scripted player is the baseline that a learner must beat.
- Each run ends in a death. No player survives the night yet. The game is not solved.
- There are 7 runs. That is a small number, and the code changed between some runs. Use them as a first baseline, not as a final benchmark.

## The lesson loop

The network learns slowly from the reward. The lesson loop is a second, faster way to learn.

1. A run ends. The code writes the facts of the end: zombies near the player, bullets left, time left.
2. A reviewer reads the facts and finds the cause. The reviewer can be a person or a language model.
3. The reviewer writes a lesson in `config/learned_lessons.json`. A lesson can change only reward settings or player settings that exist.
4. The next runs use the lesson.

The two lessons so far:

| Lesson | Evidence | Change |
|---|---|---|
| Ammunition ran out at night | Run 3: 39 kills, 66 bullets, death at night with 0 bullets and 2 zombies within 5 m | Each bullet costs 0.1 |
| No supply delivered in any run | The player used its time on fights and small items | Each supply gives 10. Each metre toward the goal gives 0.02 |

In the runs with the two lessons, the player delivered 4 and 2 supplies. In the runs before, it delivered 0, 1 and 0.

## The parts

| Part | File | What it does |
|---|---|---|
| Game bridge | `page_bridge.js`, `browser_session.py` | Reads the game state from the page and sends the actions |
| Trainer relay | `local_trainer_relay.py` | Links many game pages to one Python trainer |
| Environment | `survival_game_environment.py` | The Gymnasium interface |
| Observation | `observation_encoder.py` | Changes the game state into arrays of numbers: the player, 16 near things, a grid of obstacles |
| Reward | `reward_calculator.py` | Kills, bullets, health, supplies, waves, death |
| Scripted player | `scripted_player.py` | The hand-written baseline, and the teacher for the learner |
| Path planner | `path_planner.py`, `obstacle_memory.py` | Finds a path round walls, through doors, and round learned obstacles |
| Crafting | `crafting_table.py` | The recipes, and which of them the player can make now. The repository holds a sample of 3 recipes; `scripts/save_game_recipes.py` reads the full table from the live game |
| Learner | `imitation_learner.py` | A small network. First it copies the scripted player. Then it gives more weight to the steps that led to more reward (advantage-weighted regression) |
| Run review | `run_reviewer.py` | Writes the run facts and applies the lessons |

All files are in `src/survival_game_learning_environment/`.

## Run it

Install the packages and the Chromium of Playwright, then:

```bash
uv sync
uv run pytest
uv run python scripts/save_game_recipes.py
uv run python scripts/run_local_trainer.py --mode teacher --episodes 3
uv run python scripts/train_imitation_learner.py
uv run python scripts/run_local_trainer.py --mode learner --episodes 3
```

The 78 tests do not need the game. `save_game_recipes.py` opens the game menu one time and saves the recipe table to `output/`, which is not in the repository. In `teacher` mode the scripted player plays and each step is recorded. Then the network learns from the records. In `learner` mode the network plays.

## What is not done yet

- No recorded result of the learner against the scripted player. The learner code and its tests are here; the measurement is the next step.
- More runs for each player, from one fixed setup.
- A player that survives the night.

## Related work

Crafter (Hafner, 2021) and Craftax (Matthews et al., 2024) are the known benchmarks for survival and crafting. They are fast simulators: Craftax runs 1 billion steps in less than one hour on one GPU. This environment is the opposite case: a real game, real time, and very few steps. So the learner must use each step well.

## Notes

- The game is [Survive The Night](https://survivethenightgame.com/). It is not ours. Its data, names and pictures belong to its makers. This repository holds no pictures of the game and no copy of its recipe table.
- Use this for research and learning, in a solo game only. Follow the terms of the game.

## License

MIT for the code. See the file `LICENSE`.
