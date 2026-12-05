"""Small, headless fishing minigame for experimenting with agent policies.

This is a configurable toy model, not a claim to reproduce Fisch's private
game implementation. Rod stats and passive descriptions live in rods.json.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from simulator.passives import effects_for_rod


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
    passive_effects: dict[str, Any] | None = None


class FishingEnvironment:
    """One episode of a simple catch-bar task; ``step`` is headless and deterministic per seed."""

    STEP_SECONDS = 0.1

    def __init__(self, rod: Rod | None = None, seed: int | None = None, max_steps: int = 600,
                 passive_session: dict[str, Any] | None = None):
        self.rod = rod or Rod("Training Rod", control=0.2, resilience=20)
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.passive_session = passive_session if passive_session is not None else {}
        self.effects = self.rod.passive_effects or effects_for_rod(self.rod.name, self.rod.passive, self.rod.passive_status)
        self.reset()

    def reset(self) -> dict[str, float | bool | str]:
        self.fish_position = self.rng.uniform(0.25, 0.75)
        self.fish_velocity = self.rng.uniform(-0.012, 0.012)
        self.is_day = self.rng.random() < 0.5
        self.weather = self.rng.choice(("clear", "rain", "windy", "rainbow", "aurora"))
        self.bar_position = 0.5
        self.bar_velocity = 0.0
        control_bonus = float(self.effects.get("control_bonus", 0.0))
        self.bar_width = max(0.08, min(0.42, 0.24 + (self.rod.control + control_bonus) * 0.45))
        self.catch_progress = 0.0
        self.catch_completed = False
        self.catch_failed = False
        self.total_steps = 0
        self.elapsed_seconds = 0.0
        self.next_passive_ticks = {
            index: self.rng.uniform(item["interval_min"], item["interval_max"])
            for index, item in enumerate(self.effects.get("periodic_progress", []))
        }
        self.passive_events: list[str] = []
        self.catch_value = 0.0
        self.catch_mutations: list[str] = []
        self.catch_weight = 0.0
        self.catch_rarity = ""
        self.catch_perfect = False
        self.inside_steps = 0
        self.forced_progress_level = 0.0
        self.stun_steps = 0
        self.last_catch_value = 0.0
        return self.observe()

    def observe(self) -> dict[str, float | bool | str]:
        return {
            "fish_position": self.fish_position,
            "fish_velocity": self.fish_velocity,
            "bar_position": self.bar_position,
            "bar_velocity": self.bar_velocity,
            "bar_width": self.bar_width,
            "catch_progress": self.catch_progress,
            "catch_value": self.catch_value,
            "catch_mutation": ", ".join(self.catch_mutations),
            "catch_weight": self.catch_weight,
            "catch_rarity": self.catch_rarity,
            "passive_event": self.passive_events[-1] if self.passive_events else "",
            "passive_progress_speed": float(self.effects.get("progress_speed", 0.0)),
            "passive_progress_in": max(0.0, min(self.next_passive_ticks.values(), default=0.0) - self.elapsed_seconds),
            "done": self.catch_completed or self.catch_failed,
        }

    def step(self, action: float) -> tuple[dict[str, float | bool | str], float, bool]:
        """Move the bar with an action in [-1, 1], return observation/reward/done."""
        if self.catch_completed or self.catch_failed:
            return self.observe(), 0.0, True
        action = max(-1.0, min(1.0, float(action)))
        self.total_steps += 1
        self.elapsed_seconds += self.STEP_SECONDS

        # Control broadens the bar. Resilience damps its movement and fish speed.
        damping = max(0.45, min(0.98, 0.8 + self.rod.resilience / 500))
        self.bar_velocity = damping * self.bar_velocity + action * 0.018
        self.bar_position = max(0.0, min(1.0, self.bar_position + self.bar_velocity))
        if self.stun_steps > 0:
            self.stun_steps -= 1
        else:
            self.fish_velocity += self.rng.uniform(-0.006, 0.006)
            attraction = float(self.effects.get("fish_attraction", 0.0))
            if attraction:
                self.fish_velocity += attraction if self.bar_position > self.fish_position else -attraction
            self.fish_velocity = max(-0.035, min(0.035, self.fish_velocity))
            self.fish_position += self.fish_velocity
        if self.fish_position < 0 or self.fish_position > 1:
            self.fish_position = max(0.0, min(1.0, self.fish_position))
            self.fish_velocity *= -1

        inside = abs(self.fish_position - self.bar_position) <= self.bar_width / 2
        self.inside_steps += int(inside)
        speed = 1.0 + float(self.effects.get("progress_speed", 0.0))
        for conditional in self.effects.get("conditional_progress_speed", []):
            condition = conditional["condition"]
            if (condition == "night" and not self.is_day) or (condition == "daytime" and self.is_day) or (
                    "rainbow" in condition and self.weather == "rainbow"):
                speed += float(conditional["amount"])
        forced = self.effects.get("forced_progress")
        if forced:
            ramp = float(forced["ramp_per_second"]) * self.STEP_SECONDS
            self.forced_progress_level = min(float(forced["cap"]), self.forced_progress_level + ramp) if inside else max(0.0, self.forced_progress_level - ramp)
        delta = (0.012 if inside else -0.008) * speed
        passive_gain = self._passive_progress()
        forced_gain = self.forced_progress_level * self.STEP_SECONDS
        self.catch_progress = max(0.0, min(1.0, self.catch_progress + delta + passive_gain + forced_gain))
        reward = delta + passive_gain + forced_gain
        self.catch_completed = self.catch_progress >= 1
        if self.catch_completed:
            cash = self._resolve_catch()
            self.catch_value = cash
            # Small economic signal, bounded so steering remains the main task.
            reward += min(0.25, cash / 10000.0)
        else:
            self.catch_value = 0.0
        self.catch_failed = not self.catch_completed and self.total_steps >= self.max_steps
        return self.observe(), reward, self.catch_completed or self.catch_failed

    def _passive_progress(self) -> float:
        gain = 0.0
        for index, item in enumerate(self.effects.get("periodic_progress", [])):
            if self.elapsed_seconds >= self.next_passive_ticks[index]:
                gain += float(item["amount"])
                self.next_passive_ticks[index] += self.rng.uniform(item["interval_min"], item["interval_max"])
                self.passive_events.append(f"{item.get('label', 'Passive')}: +{item['amount']:.0%} progress")
        stab = self.effects.get("movement_stab")
        if stab and self.rng.random() < stab["chance"]:
            gain += float(stab["amount"])
            self.passive_events.append(f"Movement stab: +{stab['amount']:.0%} progress")
        stun = self.effects.get("stun")
        if stun and self.rng.random() < stun["chance"]:
            self.stun_steps = max(self.stun_steps, max(1, round(stun["duration"] / self.STEP_SECONDS)))
            self.passive_events.append("Passive stun")
        instant = float(self.effects.get("instant_fill_chance", 0.0))
        if instant and self.rng.random() < instant:
            gain += 1.0
            self.passive_events.append("Instant progress proc")
        return gain

    def _resolve_catch(self) -> float:
        self.catch_perfect = self.inside_steps >= max(1, int(self.total_steps * 0.9))
        self.catch_weight = self.rng.uniform(1.0, 100.0) * float(self.effects.get("weight_multiplier", 1.0))
        # Synthetic rarity/value tiers let luck passives affect simulator income;
        # this is not a Fisch species or bestiary table.
        stacks = int(self.passive_session.get("perfect_luck_stacks", 0))
        stack_multiplier = 1.0 + stacks * float((self.effects.get("perfect_luck_stack") or {}).get("perfect_bonus", 0.0))
        luck = self.rod.luck * float(self.effects.get("luck_multiplier", 1.0)) * stack_multiplier
        active_buff = self.effects.get("active_after_catches")
        buff_active = False
        if active_buff:
            catches = int(self.passive_session.get("celestial_catches", 0))
            remaining = max(0.0, float(self.passive_session.get("celestial_seconds", 0.0)))
            buff_active = remaining > 0
            if buff_active:
                luck += float(active_buff["luck_bonus"])
                if remaining > 0:
                    self.passive_session["celestial_seconds"] = max(0.0, remaining - self.elapsed_seconds)
            self.passive_session["celestial_catches"] = catches + 1
            if catches + 1 == active_buff["count"]:
                self.passive_session["celestial_seconds"] = float(active_buff["duration_seconds"])
                self.passive_events.append("Celestial buff activated")
        luck_factor = max(0.05, 1.0 + luck / 100.0)
        rarity_names = ("Common", "Uncommon", "Rare", "Legendary")
        rarity_values = (8.0, 25.0, 90.0, 300.0)
        rarity_weights = [base * (luck_factor ** index) for index, base in enumerate((70.0, 20.0, 8.0, 2.0))]
        rarity_index = self.rng.choices(range(4), weights=rarity_weights, k=1)[0]
        self.catch_rarity = rarity_names[rarity_index]
        value = rarity_values[rarity_index] * self.catch_weight / 50.0
        pool = self.effects.get("astral_pool")
        if pool:
            catches = int(self.passive_session.get("catches", 0))
            remaining = max(0.0, float(self.passive_session.get("astral_pool_seconds", 0.0)))
            if remaining > 0:
                chance = self.rng.uniform(pool["chance_min"], pool["chance_max"])
                if self.rng.random() <= chance:
                    self.catch_mutations.append(pool["mutation"])
                    value *= pool["multiplier"]
                    self.passive_events.append("Enchanted Pool applied Astral")
            if remaining > 0:
                self.passive_session["astral_pool_seconds"] = max(0.0, remaining - self.elapsed_seconds)
            self.passive_session["catches"] = catches + 1
            if catches + 1 == pool["after_catches"]:
                self.passive_session["astral_pool_seconds"] = float(pool["duration_seconds"])
                self.passive_events.append("Enchanted Pool activated")

        luck_stack = self.effects.get("perfect_luck_stack")
        if luck_stack:
            stacks = int(self.passive_session.get("perfect_luck_stacks", 0))
            remaining = float(self.passive_session.get("perfect_luck_seconds", 0.0))
            if remaining <= 0:
                stacks = 0
            if self.catch_perfect:
                stacks = min(int(luck_stack["max_stacks"]), stacks + 1)
                remaining = float(luck_stack["duration_seconds"])
                self.passive_events.append(f"Perfect-catch luck stack {stacks}")
            else:
                stacks = max(0, stacks - 1)
            self.passive_session["perfect_luck_stacks"] = stacks
            self.passive_session["perfect_luck_seconds"] = max(0.0, remaining - self.elapsed_seconds)

        mutation_options = self.effects.get("mutations", [])
        total_chance = 0.0
        choices = []
        for mutation in mutation_options:
            chance = float(mutation["chance"])
            if self.rod.name.casefold() == "daybreaker rod" and mutation["name"].casefold() == "solar" and self.is_day:
                chance = 0.50
            if self.rod.name.casefold() == "aurora rod" and mutation["name"].casefold() == "aurora" and self.weather == "aurora":
                chance = 0.30
            conditional = self.effects.get("conditional_mutation_chances", {}).get(mutation["name"])
            if conditional and conditional["condition"] == "windy" and self.weather == "windy":
                chance = float(conditional["chance"])
            if luck_stack:
                chance = min(1.0, chance * (1.0 + int(self.passive_session.get("perfect_luck_stacks", 0)) * float(luck_stack["perfect_bonus"])))
            choices.append((mutation, chance))
            total_chance += chance
        roll = self.rng.random()
        cumulative = 0.0
        for mutation, chance in choices:
            cumulative += chance
            if roll < cumulative:
                self.catch_mutations.append(mutation["name"])
                value *= mutation["multiplier"]
                break
        if active_buff and buff_active:
            self.catch_mutations.append("Celestial")
        if self.catch_perfect:
            for mutation in self.effects.get("after_perfect", []):
                if self.rng.random() < mutation["chance"]:
                    self.catch_mutations.append(mutation["name"])
                    value *= mutation["multiplier"]
        tree = self.effects.get("tree_bonus")
        if tree and self.rng.random() < tree["chance"]:
            value *= tree["multiplier"]
            self.passive_events.append("Tree value bonus")
        forced = self.effects.get("forced_progress")
        if forced and self.forced_progress_level > 0:
            scalded_chance = min(1.0, self.forced_progress_level * 100 * float(forced["mutation_per_percent"]))
            if self.rng.random() < scalded_chance:
                self.catch_mutations.append("Scalded")
                value *= 1.7
        if self.effects.get("bonus_cash_chance") and self.rng.random() < self.effects["bonus_cash_chance"]:
            value *= 1.0 + self.effects["bonus_cash_fraction"]
            self.passive_events.append("Bonus catch value")
        self.last_catch_value = value
        return value
