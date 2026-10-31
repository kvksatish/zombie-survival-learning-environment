"""Train the network on every recorded step.

Use:  uv run python scripts/train_imitation_learner.py [reward_weighting]
0 (default) copies every step the same. 1.0 prefers the steps that led to more reward.
"""

from __future__ import annotations

import sys
from pathlib import Path

from survival_game_learning_environment.imitation_learner import load_demonstrations, save, train

weighting = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
data = load_demonstrations(Path("output/demonstrations"))
network, history = train(data, reward_weighting=weighting)
save(network, Path("output/policy_network.pt"))
print(f"steps {len(data['inputs'])} reward weighting {weighting} loss first {history[0]:.4f} last {history[-1]:.4f}")
