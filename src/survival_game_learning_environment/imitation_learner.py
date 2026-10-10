"""A small neural network that learns from recorded steps.

Step 1: it copies the scripted player.
Step 2: it learns by itself. Each recorded step has the reward that followed it. Steps
that led to more reward than expected get more weight (advantage-weighted regression).
So a habit that ends in a death loses weight, also when the scripted player has it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .crafting_table import load_crafting_table

OBSERVATION_PARTS = ("self", "match", "entities", "obstacles", "crafting")
BUTTON_COUNT = 12
WEAPON_SLOT_CHOICES = 7


def flatten_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(observation[name], dtype=np.float32).ravel() for name in OBSERVATION_PARTS])


class PolicyNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 256, craft_choices: int | None = None) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size), nn.ReLU()
        )
        self.buttons = nn.Linear(hidden_size, BUTTON_COUNT)
        self.weapon_slot = nn.Linear(hidden_size, WEAPON_SLOT_CHOICES)
        self.look = nn.Linear(hidden_size, 2)
        self.value = nn.Linear(hidden_size, 1)  # expected future reward
        self.craft = nn.Linear(hidden_size, craft_choices or load_crafting_table().choices)

    def forward(self, inputs: torch.Tensor):
        hidden = self.body(inputs)
        return self.buttons(hidden), self.weapon_slot(hidden), torch.tanh(self.look(hidden))

    def expected_return(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.value(self.body(inputs)).squeeze(-1)

    def craft_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.craft(self.body(inputs))


def future_rewards(rewards: np.ndarray, discount: float) -> np.ndarray:
    """Sum of later rewards in one episode, with less weight for far steps."""
    result = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + discount * running
        result[index] = running
    return result


def load_demonstrations(folder: Path, discount: float = 0.99) -> dict[str, np.ndarray]:
    """Read every recorded episode: inputs, buttons, weapon_slot, look, and future reward."""
    names = ("inputs", "buttons", "weapon_slot", "look", "craft")
    parts: dict[str, list[np.ndarray]] = {name: [] for name in (*names, "returns")}
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as data:
            for name in names:
                parts[name].append(data[name])
            parts["returns"].append(future_rewards(data["rewards"], discount))
    if not parts["inputs"]:
        raise FileNotFoundError(f"No recorded episodes in {folder}")
    return {name: np.concatenate(values) for name, values in parts.items()}


def train(data: dict[str, np.ndarray], epochs: int = 30, batch_size: int = 256, learning_rate: float = 1e-3,
          network: PolicyNetwork | None = None, seed: int = 0, reward_weighting: float = 0.0,
          ) -> tuple[PolicyNetwork, list[float]]:
    """reward_weighting 0 = copy every step the same. Above 0 = prefer steps with good results."""
    torch.manual_seed(seed)
    inputs = torch.from_numpy(data["inputs"]).float()
    buttons = torch.from_numpy(data["buttons"]).float()
    slots = torch.from_numpy(data["weapon_slot"]).long()
    look = torch.from_numpy(data["look"]).float()
    craft = torch.from_numpy(data["craft"]).long() if "craft" in data else torch.zeros(len(inputs), dtype=torch.long)
    returns = torch.from_numpy(data["returns"]).float() if "returns" in data else torch.zeros(len(inputs))
    spread = returns.std().clamp(min=1e-3)
    network = network or PolicyNetwork(inputs.shape[1])
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    # A pressed button is rare (fire is under 2 % of steps). Give it more weight.
    rate = buttons.mean(0).clamp(0.01, 0.99)
    positive_weight = ((1 - rate) / rate).clamp(1.0, 20.0)
    history: list[float] = []
    for _ in range(epochs):
        order = torch.randperm(len(inputs))
        total = 0.0
        for start in range(0, len(inputs), batch_size):
            batch = order[start:start + batch_size]
            button_logits, slot_logits, look_output = network(inputs[batch])
            expected = network.expected_return(inputs[batch])
            target = returns[batch] / spread
            weight = torch.ones(len(batch))
            if reward_weighting > 0:
                advantage = (target - expected).detach()
                weight = torch.exp(advantage * reward_weighting).clamp(0.1, 10.0)
            per_step = (
                nn.functional.binary_cross_entropy_with_logits(
                    button_logits, buttons[batch], pos_weight=positive_weight, reduction="none").mean(1)
                + 0.2 * nn.functional.cross_entropy(slot_logits, slots[batch], reduction="none")
                + 4.0 * nn.functional.mse_loss(look_output, look[batch], reduction="none").mean(1)
                + 0.5 * nn.functional.cross_entropy(network.craft_logits(inputs[batch]), craft[batch], reduction="none")
            )
            loss = (weight * per_step).mean() + 0.5 * nn.functional.mse_loss(expected, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(total / len(inputs))
    return network, history


def save(network: PolicyNetwork, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"input_size": network.body[0].in_features, "state": network.state_dict()}, path)


def load(path: Path) -> PolicyNetwork:
    stored = torch.load(path, weights_only=True)
    network = PolicyNetwork(stored["input_size"])
    network.load_state_dict(stored["state"])
    network.eval()
    return network


class LearnedPlayer:
    """Plays with the network. It has the same act() result shape as the scripted player."""

    def __init__(self, network: PolicyNetwork, seed: int | None = None, sample: bool = False,
                 craft_trial_chance: float = 0.002) -> None:
        self.network = network
        self.sample = sample  # True = explore; False = take the most likely buttons
        self.craft_trial_chance = craft_trial_chance  # per step: try a recipe that is possible now
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)
        self.table = load_crafting_table()

    def act(self, observation: dict[str, np.ndarray]) -> dict[str, Any]:
        with torch.no_grad():
            inputs = torch.from_numpy(flatten_observation(observation)).unsqueeze(0)
            button_logits, slot_logits, look = self.network(inputs)
            chance = torch.sigmoid(button_logits[0])
            buttons = torch.bernoulli(chance, generator=self.generator) if self.sample else (chance > 0.5).float()
            slot = int(torch.argmax(slot_logits[0]))
            # Only a recipe that is possible now can be chosen.
            possible = torch.from_numpy(observation["crafting"][-len(self.table.recipes):]) > 0
            craft_logits = self.network.craft_logits(inputs)[0]
            craft_logits[1:][~possible] = -1e9
            craft = int(torch.argmax(craft_logits))
            if self.sample and possible.any() and torch.rand(1, generator=self.generator).item() < self.craft_trial_chance:
                options = torch.nonzero(possible).flatten()
                craft = int(options[torch.randint(len(options), (1,), generator=self.generator)]) + 1
        return {"buttons": buttons.numpy().astype(np.int8), "weapon_slot": slot, "look": look[0].numpy(), "craft": craft}
