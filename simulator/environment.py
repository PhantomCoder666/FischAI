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

    def reset(self) -> dict[str, float | int | bool | str]:
        self.fish_position = self.rng.uniform(0.25, 0.75)
        self.fish_velocity = self.rng.uniform(-0.012, 0.012)
        self.is_day = self.rng.random() < 0.5
        self.weather = self.rng.choice(("clear", "rain", "windy", "rainbow", "aurora"))
        self.bar_position = 0.5
        self.bar_velocity = 0.0
        control_bonus = float(self.effects.get("control_bonus", 0.0))
        self.bar_width = max(0.08, min(0.42, 0.24 + (self.rod.control + control_bonus) * 0.45))
        self.catch_progress = float(self.effects.get("initial_progress", 0.0))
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
        self.catch_soul_orbs = 0
        self.catch_weight = 0.0
        self.catch_rarity = ""
        self.catch_perfect = False
        self.inside_steps = 0
        self.forced_progress_level = 0.0
        self.stun_steps = 0
        self.toxic_spire_active = False
        toxic_spire = self.effects.get("toxic_spire")
        if toxic_spire and self.rng.random() < float(toxic_spire["toxic_chance"]):
            self.toxic_spire_active = True
            self.stun_steps = self.max_steps
            self.passive_events.append("Toxic Spire: Toxic fish paralyzed")
        self.harpoon_hits = 0
        self.next_harpoon_volley = 0.0
        self.passive_charge = 0.0
        self.toxin_stacks = int(self.passive_session.get("toxin_stacks", 0))
        toxin = self.effects.get("toxin_stacks")
        self.next_fungus = self.rng.uniform(toxin["fungus_min"], toxin["fungus_max"]) if toxin else 0.0
        self.fungus_extras = 0
        thunder = self.effects.get("thunder_charge")
        self.next_thunderbolt = float(thunder["lightning_interval"]) if thunder else 0.0
        self.royal_timer = float(self.passive_session.get("royal_timer", 0.0))
        self.royal_buff_seconds = float(self.passive_session.get("royal_buff_seconds", 0.0))
        self.last_catch_value = 0.0
        return self.observe()

    def observe(self) -> dict[str, float | int | bool | str]:
        observation = {
            "fish_position": self.fish_position,
            "fish_velocity": self.fish_velocity,
            "bar_position": self.bar_position,
            "bar_velocity": self.bar_velocity,
            "bar_width": self.bar_width,
            "catch_progress": self.catch_progress,
            "catch_value": self.catch_value,
            "catch_mutation": ", ".join(self.catch_mutations),
            "catch_soul_orbs": self.catch_soul_orbs,
            "catch_weight": self.catch_weight,
            "catch_rarity": self.catch_rarity,
            "passive_event": self.passive_events[-1] if self.passive_events else "",
            "passive_progress_speed": float(self.effects.get("progress_speed", 0.0)),
            "passive_progress_in": max(0.0, min(self.next_passive_ticks.values(), default=0.0) - self.elapsed_seconds),
            "done": self.catch_completed or self.catch_failed,
        }
        if self.effects.get("input_charge"):
            observation["passive_charge"] = self.passive_charge
        return observation

    def step(self, action: float) -> tuple[dict[str, float | int | bool | str], float, bool]:
        """Move the bar with an action in [-1, 1], return observation/reward/done."""
        if self.catch_completed or self.catch_failed:
            return self.observe(), 0.0, True
        action = max(-1.0, min(1.0, float(action)))
        self.total_steps += 1
        self.elapsed_seconds += self.STEP_SECONDS
        charge = self.effects.get("input_charge")
        if charge:
            if abs(action) > 0.01:
                self.passive_charge = min(1.0, self.passive_charge + float(charge["hold_rate"]) * self.STEP_SECONDS +
                                          (float(charge["day_rate"]) * self.STEP_SECONDS if self.is_day else 0.0))
            elif self.passive_charge >= float(charge["release_threshold"]):
                self.catch_progress = min(1.0, self.catch_progress + float(charge["release_progress"]))
                self.passive_events.append("Sunshot charge released: +9% progress")
                self.passive_charge = 0.0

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
        self.fish_inside_bar = inside
        self.inside_steps += int(inside)
        speed = 1.0 + float(self.effects.get("progress_speed", 0.0))
        day_night_speed = self.effects.get("day_night_progress", {})
        speed += float(day_night_speed.get("day" if self.is_day else "night", 0.0))
        for conditional in self.effects.get("conditional_progress_speed", []):
            condition = conditional["condition"]
            if (condition == "night" and not self.is_day) or (condition == "daytime" and self.is_day) or (
                    "rainbow" in condition and self.weather == "rainbow"):
                speed += float(conditional["amount"])
        if self.toxic_spire_active:
            speed += float(self.effects["toxic_spire"]["progress_speed_bonus"])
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
        escort = self.effects.get("royal_escort")
        if self.catch_failed and escort and self.rng.random() < float(escort["miss_chance"]):
            self.catch_failed = False
            self.catch_completed = True
            self.catch_progress = 1.0
            self.passive_events.append("Royal Escort rescued a missed catch")
            self.catch_value = self._resolve_catch()
            reward += min(0.25, self.catch_value / 10000.0)
        return self.observe(), reward, self.catch_completed or self.catch_failed

    def _passive_progress(self) -> float:
        gain = 0.0
        toxin = self.effects.get("toxin_stacks")
        if toxin and self.elapsed_seconds >= self.next_fungus:
            if self.rng.random() < float(toxin["fungus_chance"]):
                self.fungus_extras += self.rng.randint(int(toxin["extra_fish_min"]), int(toxin["extra_fish_max"]))
                self.passive_events.append("Toxinburst fungus exploded")
            self.next_fungus = self.elapsed_seconds + self.rng.uniform(toxin["fungus_min"], toxin["fungus_max"])
        thunder = self.effects.get("thunder_charge")
        if thunder and self.elapsed_seconds >= self.next_thunderbolt:
            amount = float(thunder["lightning_progress"]) * (2 if self.weather == "rain" else 1)
            gain += amount
            self.passive_events.append(f"Thundermaul lightning: +{amount:.0%} progress")
            self.next_thunderbolt += float(thunder["lightning_interval"])
        volley = self.effects.get("harpoon_volley")
        if volley and self.elapsed_seconds >= self.next_harpoon_volley:
            amount = self.rng.randint(int(volley["count_min"]), int(volley["count_max"]))
            landed = 0
            if getattr(self, "fish_inside_bar", False):
                for _ in range(amount):
                    marker = self.rng.random()
                    if abs(marker - self.bar_position) <= self.bar_width / 2:
                        landed += 1
            self.harpoon_hits += landed
            gain += landed * float(volley["hit_progress"])
            self.passive_events.append(f"Harpoon volley: {landed}/{amount} hits")
            self.next_harpoon_volley = self.elapsed_seconds + float(volley["interval"])
        for index, item in enumerate(self.effects.get("periodic_progress", [])):
            condition = item.get("condition")
            if condition == "night" and self.is_day:
                continue
            if self.elapsed_seconds >= self.next_passive_ticks[index]:
                if self.rng.random() <= float(item.get("chance", 1.0)):
                    amount = float(item["amount"])
                    if item.get("toxin_scaled"):
                        amount *= 1.0 + self.toxin_stacks * float((self.effects.get("toxin_stacks") or {}).get("rate_per_stack", 0.0))
                    gain += amount
                    self.passive_events.append(f"{item.get('label', 'Passive')}: +{item['amount']:.0%} progress")
                self.next_passive_ticks[index] += self.rng.uniform(item["interval_min"], item["interval_max"])
        stab = self.effects.get("movement_stab")
        if stab and self.rng.random() < stab["chance"]:
            gain += float(stab["amount"])
            self.passive_events.append(f"Movement stab: +{stab['amount']:.0%} progress")
            if stab.get("stun_duration"):
                self.stun_steps = max(self.stun_steps, max(1, round(float(stab["stun_duration"]) / self.STEP_SECONDS)))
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
        meg = self.effects.get("meg_cycle")
        if meg and int(self.passive_session.get("meg_perfects", 0)) >= int(meg["perfects"]):
            bonus_weight = self.rng.uniform(float(meg["extra_weight_min"]), float(meg["extra_weight_max"]))
            self.catch_weight *= bonus_weight
            self.passive_events.append(f"Forgotten Fang Meg bonus: {bonus_weight:.2f}x weight")
            self.passive_session["meg_perfects"] = 0
        day_night_weight = self.effects.get("day_night_weight", {})
        self.catch_weight *= float(day_night_weight.get("day" if self.is_day else "night", 1.0))
        volley = self.effects.get("harpoon_volley")
        if volley and self.harpoon_hits >= int(volley["weight_threshold"]):
            self.catch_weight *= float(volley["weight_multiplier"])
        # Synthetic rarity/value tiers let luck passives affect simulator income;
        # this is not a Fisch species or bestiary table.
        fish_nocturnal = self.rng.random() < 0.5
        time_mismatch = fish_nocturnal == self.is_day
        stacks = int(self.passive_session.get("perfect_luck_stacks", 0))
        stack_multiplier = 1.0 + stacks * float((self.effects.get("perfect_luck_stack") or {}).get("perfect_bonus", 0.0))
        luck = self.rod.luck * float(self.effects.get("luck_multiplier", 1.0)) * stack_multiplier
        escort = self.effects.get("royal_escort")
        if escort:
            self.royal_timer += self.elapsed_seconds
            self.royal_buff_seconds = max(0.0, self.royal_buff_seconds - self.elapsed_seconds)
            while self.royal_timer >= float(escort["interval"]):
                self.royal_timer -= float(escort["interval"])
                if self.rng.random() < float(escort["chance"]):
                    self.royal_buff_seconds = float(escort["duration"])
                    self.passive_events.append("Royal Escort: +150 luck")
            if self.royal_buff_seconds > 0:
                luck += float(escort["luck_bonus"])
            self.passive_session["royal_timer"] = self.royal_timer
            self.passive_session["royal_buff_seconds"] = self.royal_buff_seconds
        if time_mismatch and not self.effects.get("ignores_time_preference", False):
            luck -= 50.0
        dynamic_mutations = list(self.effects.get("mutations", []))
        toxic_spire = self.effects.get("toxic_spire")
        if toxic_spire:
            # Toxic is pre-rolled at the start of this catch so its paralysis
            # can affect the minigame, rather than being assigned after it ends.
            dynamic_mutations = [m for m in dynamic_mutations
                                 if m["name"].casefold() != str(toxic_spire["mutation"]).casefold()]
        blaze = self.effects.get("blaze_stages")
        blaze_stage = int(self.passive_session.get("blaze_stage", 0)) if blaze else 0
        blaze_remaining = float(self.passive_session.get("blaze_seconds", 0.0)) if blaze else 0.0
        if blaze and blaze_remaining > 0 and blaze_stage in (1, 2):
            active_blaze = blaze[f"stage{blaze_stage}"]
            luck += float(active_blaze["luck"])
            dynamic_mutations.extend(active_blaze["mutations"])
        riptide = self.effects.get("riptide_tide")
        if riptide:
            tide_remaining = int(self.passive_session.get("riptide_buff_catches", 0))
            if tide_remaining > 0:
                luck += float(riptide["luck_bonus"])
                self.passive_session["riptide_buff_catches"] = tide_remaining - 1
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

        mutation_base_value = value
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

        mutation_options = dynamic_mutations
        total_chance = 0.0
        choices = []
        for mutation in mutation_options:
            chance = float(mutation["chance"])
            if self.rod.name.casefold() == "daybreaker rod" and mutation["name"].casefold() == "solar" and self.is_day:
                chance = 0.50
            if self.rod.name.casefold() == "aurora rod" and mutation["name"].casefold() == "aurora" and self.weather == "aurora":
                chance = 0.30
            if self.rod.name.casefold() == "dreambreaker" and mutation["name"] == "Distraught" and not self.is_day:
                chance = 0.35
            conditional = self.effects.get("conditional_mutation_chances", {}).get(mutation["name"])
            if conditional:
                condition = conditional["condition"]
                if (condition == "windy" and self.weather == "windy") or (condition == "clear" and self.weather == "clear"):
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
        if toxic_spire and self.toxic_spire_active:
            self.catch_mutations.append(str(toxic_spire["mutation"]))
            value *= float(toxic_spire["mutation_multiplier"])
            self.passive_events.append("Toxic Spire: Toxic mutation secured")
        if active_buff and buff_active:
            self.catch_mutations.append("Celestial")
            value *= float(active_buff.get("mutation_multiplier", 1.0))

        if blaze:
            if blaze_remaining > 0:
                blaze_remaining = max(0.0, blaze_remaining - self.elapsed_seconds)
            if blaze_remaining <= 0 and blaze_stage:
                blaze_stage = 0
                self.passive_session["blaze_perfects"] = 0
            if self.catch_perfect:
                if blaze_stage == 0:
                    count = int(self.passive_session.get("blaze_perfects", 0)) + 1
                    self.passive_session["blaze_perfects"] = count
                    if count >= blaze["stage1"]["perfects"]:
                        blaze_stage, blaze_remaining = 1, float(blaze["stage1"]["duration"])
                        self.passive_session["blaze_stage2_perfects"] = 0
                        self.passive_events.append("Blaze stage 1 activated")
                elif blaze_stage == 1 and blaze_remaining > 0:
                    count = int(self.passive_session.get("blaze_stage2_perfects", 0)) + 1
                    self.passive_session["blaze_stage2_perfects"] = count
                    if count >= blaze["stage2"]["perfects"]:
                        blaze_stage, blaze_remaining = 2, float(blaze["stage2"]["duration"])
                        self.passive_events.append("Blaze stage 2 activated")
            self.passive_session["blaze_stage"] = blaze_stage
            self.passive_session["blaze_seconds"] = blaze_remaining
        if self.catch_perfect:
            if meg:
                self.passive_session["meg_perfects"] = int(self.passive_session.get("meg_perfects", 0)) + 1
            for mutation in self.effects.get("after_perfect", []):
                if self.rng.random() < mutation["chance"]:
                    if mutation.get("replace"):
                        self.catch_mutations.clear()
                        value = mutation_base_value * mutation["multiplier"]
                    else:
                        value *= mutation["multiplier"]
                    self.catch_mutations.append(mutation["name"])
        lost_window = self.effects.get("lost_mutation_window")
        if lost_window:
            remaining = int(self.passive_session.get("lost_catches_remaining", 0))
            if self.catch_perfect:
                remaining = max(remaining, int(lost_window["catches"]))
            if remaining > 0:
                if self.rng.random() < float(lost_window["chance"]):
                    self.catch_mutations.append(str(lost_window["mutation"]))
                    value *= float(lost_window.get("multiplier", 1.0))
                    self.passive_events.append("The Lost Rod: Lost mutation roll")
                remaining -= 1
            self.passive_session["lost_catches_remaining"] = remaining
        if riptide and self.catch_perfect:
            charge = int(self.passive_session.get("riptide_perfect_catches", 0)) + 1
            if charge >= int(riptide["perfect_catches"]):
                self.passive_session["riptide_buff_catches"] = int(riptide["buffed_catches"])
                charge = 0
                self.passive_events.append("Riptide High Tide activated")
            self.passive_session["riptide_perfect_catches"] = charge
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
        swing = self.effects.get("cash_swing")
        if swing:
            roll = self.rng.random()
            if roll < float(swing["gain_chance"]):
                value += mutation_base_value * float(swing["base_multiplier"])
                self.passive_events.append("Evil Pitchfork value surge")
            elif roll < float(swing["gain_chance"]) + float(swing["loss_chance"]):
                value -= mutation_base_value * float(swing["base_multiplier"])
                self.passive_events.append("Evil Pitchfork value loss")
        if self.effects.get("multi_catch"):
            value *= int(self.effects["multi_catch"])
            self.passive_events.append(f"Multi-catch: {self.effects['multi_catch']} fish")
        toxin = self.effects.get("toxin_stacks")
        if toxin:
            self.toxin_stacks = min(int(toxin["max"]), self.toxin_stacks + 1)
            self.passive_session["toxin_stacks"] = self.toxin_stacks
            if self.fungus_extras:
                value += self.fungus_extras * 8.0 * 0.3
                self.catch_mutations.append(f"{self.fungus_extras} Noxious fungus fish")
                self.fungus_extras = 0
        extra_cycle = self.effects.get("bonus_catch_cycle")
        if extra_cycle:
            count = int(self.passive_session.get("extra_fish_count", 0)) + 1
            threshold = int(self.passive_session.get("extra_fish_threshold", 0))
            if threshold == 0:
                threshold = self.rng.randint(int(extra_cycle["minimum"]), int(extra_cycle["maximum"]))
            if count >= threshold:
                extra_value = self.rng.uniform(1.0, 100.0) * float(self.effects.get("weight_multiplier", 1.0))
                if self.rng.random() < float(extra_cycle["chance"]):
                    extra_value *= float(extra_cycle["multiplier"])
                    self.passive_events.append(f"Extra fish: {extra_cycle['mutation']}")
                    self.catch_mutations.append(f"extra {extra_cycle['mutation']}")
                else:
                    self.passive_events.append("Extra fish proc")
                value += extra_value
                count = 0
                threshold = 0
            self.passive_session["extra_fish_count"] = count
            self.passive_session["extra_fish_threshold"] = threshold
        if self.effects.get("lucid_clone") and "Lucid" in self.catch_mutations:
            copies = 3 if self.weather == "clear" else 2
            value *= copies
            self.passive_events.append(f"Lucid catch duplicated {copies}x")
        soul_orbs = self.effects.get("soul_orbs")
        if soul_orbs:
            if "Purgatorial" in self.catch_mutations:
                self.catch_soul_orbs = int(soul_orbs["purgatorial_count"])
            elif self.rng.random() < float(soul_orbs["chance"]):
                self.catch_soul_orbs = self.rng.randint(
                    int(soul_orbs["count_min"]), int(soul_orbs["count_max"]))
            if self.catch_soul_orbs:
                value += value * float(soul_orbs["value_fraction"]) * self.catch_soul_orbs
                self.passive_events.append(f"Black Fairy: {self.catch_soul_orbs} soul orbs")
        self.last_catch_value = value
        return value





