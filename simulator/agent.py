"""Tabular Q-learning agent and local training helpers for the toy simulator."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from simulator.catalog import load_rods
from simulator.environment import FishingEnvironment, Rod


class QLearningAgent:
    """Small discrete Q learner. Observations are binned for a compact policy."""

    ACTIONS = (-1.0, -0.5, 0.0, 0.5, 1.0)

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.q: dict[str, list[float]] = defaultdict(lambda: [0.0] * len(self.ACTIONS))

    @staticmethod
    def state(obs: dict[str, float | bool | str]) -> str:
        error = float(obs["fish_position"]) - float(obs["bar_position"])
        relative_velocity = float(obs["fish_velocity"]) - float(obs["bar_velocity"])
        parts = [
            str(max(-10, min(10, round(error / 0.05)))),
            str(max(-5, min(5, round(relative_velocity / 0.01)))),
            str(round(float(obs["bar_width"]), 1)),
            str(min(9, int(float(obs["catch_progress"]) * 10))),
        ]
        if "passive_charge" in obs:
            parts.append(str(min(10, int(float(obs["passive_charge"]) * 10))))
        return ",".join(parts)

    def act(self, obs: dict[str, float | bool | str], epsilon: float = 0.0) -> int:
        state = self.state(obs)
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(self.ACTIONS))
        values = self.q[state]
        best = max(values)
        choices = [i for i, value in enumerate(values) if value == best]
        return self.rng.choice(choices)

    def train_episode(self, env: FishingEnvironment, epsilon: float, alpha: float, gamma: float) -> float:
        obs = env.reset()
        total_reward = 0.0
        while not obs["done"]:
            state = self.state(obs)
            action_index = self.act(obs, epsilon)
            next_obs, reward, done = env.step(self.ACTIONS[action_index])
            next_state = self.state(next_obs)
            future = 0.0 if done else max(self.q[next_state])
            old = self.q[state][action_index]
            self.q[state][action_index] = old + alpha * (reward + gamma * future - old)
            obs = next_obs
            total_reward += reward
        return total_reward

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        """Atomically save a policy so an interrupted training run keeps its last checkpoint."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": 1, "metadata": metadata, "actions": list(self.ACTIONS), "q": dict(self.q)}
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, seed: int | None = None) -> tuple["QLearningAgent", dict[str, Any]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("actions") != list(cls.ACTIONS):
            raise ValueError("Model action set does not match this agent version")
        agent = cls(seed)
        agent.q.update({key: list(values) for key, values in payload["q"].items()})
        return agent, payload.get("metadata", {})


def choose_rod(target: str = "any", *, min_luck: float | None = None,
               min_control: float | None = None, min_resilience: float | None = None) -> Rod:
    """Pick a catalog rod with the best simple fit for a target profile.

    Targets can be 'any', 'rare'/'high-luck', 'difficult'/'control', or a rod name.
    Species-specific bait, location, and weather are not modeled by this simulator.
    """
    rods = load_rods()
    query = target.casefold().strip()
    exact = next((r for r in rods if r.name.casefold() == query), None)
    if exact:
        return exact
    candidates = [r for r in rods if not r.passive_status == "partial"] or rods
    if min_luck is not None:
        candidates = [r for r in candidates if r.luck >= min_luck]
    if min_control is not None:
        candidates = [r for r in candidates if r.control >= min_control]
    if min_resilience is not None:
        candidates = [r for r in candidates if r.resilience >= min_resilience]
    if not candidates:
        candidates = rods
    if query in {"rare", "high-luck", "luck"}:
        score = lambda r: r.luck + max(0.0, r.control) * 100 + max(0.0, r.resilience)
    elif query in {"difficult", "control", "hard"}:
        score = lambda r: r.control * 100 + r.resilience + r.luck * 0.05
    else:
        score = lambda r: r.control * 100 + r.resilience + r.luck * 0.1 + r.lure_speed * 0.01
    return max(candidates, key=score)


def evaluate(agent: QLearningAgent, rod: Rod, episodes: int = 100, seed: int = 10000) -> dict[str, float]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    successes = 0
    steps = []
    for index in range(episodes):
        env = FishingEnvironment(rod=rod, seed=seed + index)
        obs = env.observe()
        while not obs["done"]:
            action = agent.act(obs)
            obs, _, _ = env.step(agent.ACTIONS[action])
        successes += int(env.catch_completed)
        steps.append(env.total_steps)
    return {"success_rate": successes / episodes, "mean_steps": sum(steps) / len(steps)}
