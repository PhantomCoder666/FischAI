"""Small, headless fishing minigame for experimenting with agent policies.

This is a configurable toy model, not a claim to reproduce Fisch's private
game implementation. Rod stats and passive descriptions live in rods.json.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Rod:
    name: str
    lure_speed: float = 0.0
    luck: float = 0.0
    control: float = 0.0
    resilience: float = 0.0
    max_weight_kg: float | None = None
    passive: str = ""
    passive_status: str = "unverified"
    wiki_description: str = ""
    source_url: str = ""
    passive_source_url: str = ""
    source_note: str = ""


class FishingEnvironment:
    """One episode of a simple catch-bar task; ``step`` is headless and deterministic per seed."""

    def __init__(self, rod: Rod | None = None, seed: int | None = None, max_steps: int = 600):
        self.rod = rod or Rod("Training Rod", control=0.2, resilience=20)
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> dict[str, float | bool]:
        self.fish_position = self.rng.uniform(0.25, 0.75)
        self.fish_velocity = self.rng.uniform(-0.012, 0.012)
        self.bar_position = 0.5
        self.bar_velocity = 0.0
        self.bar_width = max(0.08, min(0.42, 0.24 + self.rod.control * 0.45))
        self.catch_progress = 0.0
        self.catch_completed = False
        self.catch_failed = False
        self.total_steps = 0
        return self.observe()

    def observe(self) -> dict[str, float | bool]:
        return {
            "fish_position": self.fish_position,
            "fish_velocity": self.fish_velocity,
            "bar_position": self.bar_position,
            "bar_velocity": self.bar_velocity,
            "bar_width": self.bar_width,
            "catch_progress": self.catch_progress,
            "done": self.catch_completed or self.catch_failed,
        }

    def step(self, action: float) -> tuple[dict[str, float | bool], float, bool]:
        """Move the bar with an action in [-1, 1], return observation/reward/done."""
        if self.catch_completed or self.catch_failed:
            return self.observe(), 0.0, True
        action = max(-1.0, min(1.0, float(action)))
        self.total_steps += 1

        # Control broadens the bar. Resilience damps its movement and fish speed.
        damping = max(0.45, min(0.98, 0.8 + self.rod.resilience / 500))
        self.bar_velocity = damping * self.bar_velocity + action * 0.018
        self.bar_position = max(0.0, min(1.0, self.bar_position + self.bar_velocity))
        self.fish_velocity += self.rng.uniform(-0.006, 0.006)
        self.fish_velocity = max(-0.035, min(0.035, self.fish_velocity))
        self.fish_position += self.fish_velocity
        if self.fish_position < 0 or self.fish_position > 1:
            self.fish_position = max(0.0, min(1.0, self.fish_position))
            self.fish_velocity *= -1

        inside = abs(self.fish_position - self.bar_position) <= self.bar_width / 2
        self.catch_progress = max(0.0, min(1.0, self.catch_progress + (0.012 if inside else -0.008)))
        reward = (0.012 if inside else -0.008) + (0.05 if self.catch_progress >= 1 else 0)
        self.catch_completed = self.catch_progress >= 1
        self.catch_failed = not self.catch_completed and self.total_steps >= self.max_steps
        return self.observe(), reward, self.catch_completed or self.catch_failed
