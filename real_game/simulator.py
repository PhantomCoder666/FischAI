"""OpenCV-rendered Fisch-style fishing simulator and vision-only Q learner.

This is an original training environment inspired by the visible fishing-bar
interaction. It is not an exact copy of Fisch's proprietary implementation.
The agent receives only positions detected from rendered pixels.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from simulator.catalog import find_rod, load_rods
from simulator.passives import effects_for_rod
from simulator.passive_engine import PassiveEngine

WIDTH, HEIGHT = 960, 600
TRACK = (390, 105, 570, 495)  # left, top, right, bottom
ACTIONS = ("RELEASE", "HOLD")


class FishingSim:
    def __init__(self, seed: int | None = None, difficulty: float = 1.0,
                 rod_name: str = "Heaven's Rod", lure_speed_override: float | None = None):
        self.rng = random.Random(seed)
        self.difficulty = max(0.5, min(3.0, difficulty))
        self.rod = find_rod(rod_name)
        self.effects = self.rod.passive_effects or effects_for_rod(
            self.rod.name, self.rod.passive, self.rod.passive_status)
        self.control = float(np.clip(0.22 + self.rod.control * 0.5, 0.08, 0.48))
        self.current_control = self.control
        self.resilience = float(np.clip(0.5 + self.rod.resilience / 200.0, 0.0, 1.0))
        # Catalog lure speed is a percentage; lower values lengthen the bite wait.
        self.lure_speed = (max(0.05, min(1.5, self.rod.lure_speed / 100.0))
                           if lure_speed_override is None else
                           max(0.05, min(1.5, lure_speed_override)))
        self.next_passive_ticks: dict[int, float] = {}
        self.catch_mutation = ""
        self.passive_engine = PassiveEngine(self.rod.name, self.rng)
        self.passive_event = None
        self.passive_status = ""
        self.reset()

    def reset(self):
        self.fish_y = self.rng.uniform(0.25, 0.75)
        self.fish_v = self.rng.uniform(-0.012, 0.012) * self.difficulty
        self.is_day = self.rng.random() < 0.5
        self.weather = self.rng.choice(("clear", "rain", "windy", "rainbow", "aurora"))
        self.fish_stun_steps = 0
        self.bar_y = 0.5
        self.bar_v = 0.0
        self.progress = float(np.clip(self.effects.get("initial_progress", 0.18), 0.0, 1.0))
        self.steps = 0
        self.done = False
        self.caught = False
        self.last_inside = False
        self.phase = "WAITING"
        self.bite_timer = int(75 + max(0.0, 1.0 - self.lure_speed) * 255)
        self.next_passive_ticks = {
            i: self.rng.uniform(item["interval_min"], item["interval_max"])
            for i, item in enumerate(self.effects.get("periodic_progress", []))
        }
        self.catch_mutation = ""
        self.catch_weight = 0.0
        self.passive_engine.start_round()
        self.passive_event = None
        self.passive_status = ""
        # Visible passive projectiles/collectibles in this local minigame.
        self.falling_objects = []
        self.passive_hits = 0
        self.passive_weight_multiplier = 1.0
        self.passive_bonus_catch = False
        self.passive_sparkling_bonus = 0.0
        self.stellar_status_steps = 0
        self.next_falling_event = 0.0
        falling = self.effects.get("falling_collectibles")
        if falling:
            self.next_falling_event = (0.0 if falling.get("start_immediately") else self.rng.uniform(
                float(falling.get("interval_min", falling.get("interval", 1.0))),
                float(falling.get("interval_max", falling.get("interval", 1.0)))))
        self.shakes_required = self.rng.randint(3, 5)
        self.shakes_done = 0
        return self.observe_pixels()

    def step(self, action: int, enter: bool = False, special: bool = False):
        if self.done:
            return self.observe_pixels(), 0.0, True
        if self.phase == "WAITING":
            self.bite_timer -= 1
            if self.bite_timer <= 0:
                self.phase = "SHAKE"
            return self.observe_pixels(), 0.0, False
        if self.phase == "SHAKE":
            if enter:
                self.shakes_done += 1
                if self.shakes_done >= self.shakes_required:
                    self.phase = "FISHING"
            return self.observe_pixels(), 0.0, False
        if self.stellar_status_steps > 0:
            self.stellar_status_steps -= 1

        # Holding moves the control zone upward; releasing lets it drift down.
        target_accel = -0.0032 if action == 1 else 0.0022
        damping = 0.78 + self.resilience * 0.16
        self.bar_v = damping * self.bar_v + target_accel
        self.current_control = float(np.clip(self.control * getattr(self, "passive_control_multiplier", 1.0), 0.04, 0.6))
        self.bar_y = float(np.clip(self.bar_y + self.bar_v, self.current_control / 2, 1 - self.current_control / 2))

        # Spawn and animate visible rod-passive projectiles/collectibles.
        elapsed = self.steps / 60.0
        falling = self.effects.get("falling_collectibles")
        if falling and elapsed >= self.next_falling_event:
            count = self.rng.randint(int(falling.get("count_min", 1)), int(falling.get("count_max", 1)))
            for _ in range(count):
                self.falling_objects.append({
                    "y": self.rng.uniform(-0.12, -0.02),
                    "x": self.rng.uniform(0.12, 0.88),
                    "speed": self.rng.uniform(0.006, 0.014),
                    "hit": False,
                })
            self.next_falling_event = elapsed + self.rng.uniform(
                float(falling.get("interval_min", falling.get("interval", 1.0))),
                float(falling.get("interval_max", falling.get("interval", 1.0))))
        for obj in self.falling_objects:
            obj["y"] += obj["speed"]
            if not obj["hit"] and abs(obj["y"] - self.bar_y) <= self.current_control / 2:
                obj["hit"] = True
                self.passive_hits += 1
                self.progress = min(1.0, self.progress + float(falling.get("hit_progress", 0.0)))
            elif obj["y"] > 1.08:
                obj["hit"] = True
        self.falling_objects = [obj for obj in self.falling_objects if not obj["hit"]]
        if falling and int(falling.get("weight_threshold", 0)) > 0:
            if self.passive_hits >= int(falling["weight_threshold"]):
                self.passive_weight_multiplier = float(falling.get("weight_multiplier", 1.0))

        passive = self.passive_engine.tick(
            elapsed, self.bar_y, special=special,
            conditions={"night": not self.is_day, "day": self.is_day,
                        "rainbow": self.weather == "rainbow"},
        )
        self.passive_event = passive.get("event")
        self.passive_status = passive.get("status", "")
        self.progress = float(np.clip(self.progress + float(passive.get("progress", 0.0)), 0, 1))
        if passive.get("extra_catch"):
            self.passive_bonus_catch = True
        if passive.get("sparkling_bonus"):
            self.passive_sparkling_bonus = max(self.passive_sparkling_bonus, float(passive["sparkling_bonus"]))
        if passive.get("stellar_status_seconds"):
            self.stellar_status_steps = max(
                self.stellar_status_steps, round(float(passive["stellar_status_seconds"]) * 60))
        if passive.get("mutation"):
            self.catch_mutation = passive["mutation"]
        if passive.get("stun_seconds", 0) > 0:
            stun_steps = max(1, round(float(passive["stun_seconds"]) * 60))
            self.fish_stun_steps = max(self.fish_stun_steps, stun_steps)
        self.passive_progress_multiplier = float(passive.get("progress_multiplier", 1.0))
        self.passive_control_multiplier = float(passive.get("control_multiplier", 1.0))

        # Stuns last for their configured duration instead of a single frame.
        if self.fish_stun_steps > 0:
            self.fish_stun_steps -= 1
            self.fish_v = 0.0
        else:
            # Fish has momentum, occasional direction changes, and difficulty-scaled bursts.
            if self.rng.random() < 0.035 * self.difficulty:
                self.fish_v += self.rng.uniform(-0.025, 0.025) * self.difficulty
            self.fish_v += self.rng.uniform(-0.0018, 0.0018) * self.difficulty
            self.fish_v = float(np.clip(self.fish_v, -0.045 * self.difficulty, 0.045 * self.difficulty))
            self.fish_y += self.fish_v
        if self.fish_y < 0.035 or self.fish_y > 0.965:
            self.fish_y = float(np.clip(self.fish_y, 0.035, 0.965))
            self.fish_v *= -0.85

        inside = abs(self.fish_y - self.bar_y) <= self.current_control / 2 + 0.018
        self.last_inside = inside
        speed = 1.0 + float(self.effects.get("progress_speed", 0.0))
        speed += float(self.effects.get("day_night_progress", {}).get("day" if self.is_day else "night", 0.0))
        for conditional in self.effects.get("conditional_progress_speed", []):
            condition = str(conditional["condition"])
            if (condition == "night" and not self.is_day) or (condition == "daytime" and self.is_day) or (
                    "rainbow" in condition and self.weather == "rainbow"):
                speed += float(conditional["amount"])
        speed *= getattr(self, "passive_progress_multiplier", 1.0)
        gain = (0.0065 if inside else -0.0045) * self.difficulty**0.15 * speed
        # The event engine owns timed auto procs for rods in its registry.
        # Do not also run catalogue periodic/instant rules for those same rods.
        engine_managed_auto = bool((self.passive_engine.config or {}).get("auto"))
        if not engine_managed_auto:
            for i, item in enumerate(self.effects.get("periodic_progress", [])):
                condition = item.get("condition")
                if condition == "night" and self.is_day:
                    continue
                if condition == "daytime" and not self.is_day:
                    continue
                if condition and "rainbow" in str(condition) and self.weather != "rainbow":
                    continue
                if elapsed >= self.next_passive_ticks[i]:
                    if self.rng.random() <= float(item.get("chance", 1.0)):
                        gain += float(item["amount"])
                    self.next_passive_ticks[i] += self.rng.uniform(item["interval_min"], item["interval_max"])
            instant_chance = float(self.effects.get("instant_fill_chance", 0.0))
            if instant_chance and self.rng.random() < instant_chance:
                gain += 1.0
        self.progress = float(np.clip(self.progress + gain, 0, 1))
        self.steps += 1
        self.caught = self.progress >= 1.0
        if self.caught:
            # A named mutation awarded by an event (e.g. Purgatorial) takes
            # priority over the rod's ordinary end-of-catch mutation roll.
            if not self.catch_mutation:
                for mutation in self.effects.get("mutations", []):
                    chance = float(mutation["chance"])
                    mutation_name = str(mutation["name"])
                    conditional = self.effects.get("conditional_mutation_chances", {}).get(mutation_name)
                    if conditional:
                        condition = conditional["condition"]
                        if (condition == "windy" and self.weather == "windy") or (
                                condition == "clear" and self.weather == "clear"):
                            chance = float(conditional["chance"])
                    if mutation_name.casefold() == "solar" and self.rod.name.casefold() == "daybreaker rod" and self.is_day:
                        chance = 0.50
                    if mutation_name.casefold() == "aurora" and self.rod.name.casefold() == "aurora rod" and self.weather == "aurora":
                        chance = 0.30
                    if mutation_name.casefold() == "distraught" and not self.is_day:
                        chance = float(self.effects.get("mutations_night_chance", {}).get("Distraught", chance))
                    if self.rng.random() < chance:
                        self.catch_mutation = mutation_name
                        break
            self.catch_weight = (
                self.rng.uniform(1.0, 100.0)
                * float(self.effects.get("weight_multiplier", 1.0))
                * self.passive_weight_multiplier
            )
        self.done = self.caught or self.progress <= 0.0 or self.steps >= 1800
        reward = ((0.008 if inside else -0.006) + (1.0 if self.caught else 0.0)
                  + (1.0 if self.caught and self.passive_bonus_catch else 0.0))
        return self.observe_pixels(), reward, self.done

    def render(self, title: str = "FischAI Training Simulator", hint: str = "") -> np.ndarray:
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:] = (24, 29, 39)
        cv2.putText(frame, title, (36, 45), cv2.FONT_HERSHEY_DUPLEX, 0.9, (240, 244, 250), 2)
        cv2.putText(frame, f"Rod: {self.rod.name} | Lure {self.rod.lure_speed:g}% | Luck {self.rod.luck:g}%",
                    (36, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 184, 200), 1)
        passive_label = self.rod.passive or "No listed passive"
        cv2.putText(frame, f"Passive: {passive_label[:92]}", (36, 570),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 205, 220), 1)
        if self.phase == "WAITING":
            cv2.putText(frame, "Waiting for a bite...", (340, 300),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (120, 210, 245), 2)
            cv2.putText(frame, f"Lure speed: {self.rod.lure_speed:g}% (lower = longer wait)",
                        (300, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 210), 1)
        elif self.phase == "SHAKE":
            cv2.rectangle(frame, (265, 205), (695, 390), (35, 25, 45), -1)
            cv2.rectangle(frame, (265, 205), (695, 390), (255, 0, 255), 5)
            cv2.putText(frame, "SHAKE!", (390, 265), cv2.FONT_HERSHEY_DUPLEX,
                        1.25, (255, 100, 255), 3)
            cv2.putText(frame, "Press ENTER", (365, 315), cv2.FONT_HERSHEY_DUPLEX,
                        0.9, (245, 245, 245), 2)
            cv2.putText(frame, f"{self.shakes_done}/{self.shakes_required} presses",
                        (365, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 220, 240), 2)
        else:
            cv2.putText(frame, "FISHING: hold mouse / SPACE to move up; release to move down",
                        (36, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 184, 200), 1)

        left, top, right, bottom = TRACK
        cv2.rectangle(frame, (left, top), (right, bottom), (70, 82, 99), 2)
        cv2.rectangle(frame, (left + 7, top + 7), (right - 7, bottom - 7), (35, 41, 54), -1)

        # Control zone (cyan) and fish marker (yellow) are intentionally
        # high-contrast so the OpenCV detector can locate them.
        track_h = bottom - top - 14
        bar_h = int(track_h * self.current_control)
        bar_center = top + 7 + int(self.bar_y * track_h)
        bar_top = max(top + 7, min(bottom - 7 - bar_h, bar_center - bar_h // 2))
        cv2.rectangle(frame, (left + 18, bar_top), (right - 18, bar_top + bar_h), (255, 220, 40), -1)

        fish_y = top + 7 + int(self.fish_y * track_h)
        cv2.circle(frame, ((left + right) // 2, fish_y), 13, (0, 220, 255), -1)
        cv2.circle(frame, ((left + right) // 2, fish_y), 13, (255, 255, 255), 2)

        # Falling passive objects are drawn in the fishing track.
        for obj in self.falling_objects:
            ox = int(left + 18 + obj["x"] * (right - left - 36))
            oy = int(top + 7 + obj["y"] * (bottom - top - 14))
            if "harpoon" in self.rod.name.casefold():
                cv2.line(frame, (ox, oy - 13), (ox, oy + 13), (80, 190, 255), 4)
                cv2.line(frame, (ox - 5, oy + 7), (ox, oy + 13), (80, 190, 255), 2)
                cv2.line(frame, (ox + 5, oy + 7), (ox, oy + 13), (80, 190, 255), 2)
            else:
                cv2.circle(frame, (ox, oy), 7, (80, 220, 255), -1)
                cv2.circle(frame, (ox, oy), 10, (255, 245, 170), 1)
        if self.effects.get("falling_collectibles"):
            cv2.putText(frame, f"Passive hits: {self.passive_hits}", (720, 295),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 220, 245), 1)
            threshold = int(self.effects["falling_collectibles"].get("weight_threshold", 0))
            if threshold:
                cv2.putText(frame, f"Weight bonus: {self.passive_weight_multiplier:.2f}x ({threshold} hits)",
                            (690, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 220, 245), 1)

        # Event-based passive prompt. The marker is visible and F triggers the
        # special action; alignment is checked against the catch-bar centre.
        if self.passive_event:
            target_y = top + 7 + int(float(self.passive_event["target"]) * track_h)
            cv2.line(frame, (left + 4, target_y), (right - 4, target_y), (255, 80, 220), 3)
            cv2.putText(frame, f"{self.passive_event['kind'].upper()}  [F]", (700, 365),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 220), 2)
        if self.passive_status:
            cv2.putText(frame, self.passive_status[:70], (690, 395),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 170, 220), 1)
        if self.rod.name.casefold() == "record breaker":
            cv2.putText(frame, f"Flowstate energy: {self.passive_engine.energy}/7",
                        (690, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
        if self.rod.name.casefold() == "stellarwave melody":
            cv2.putText(frame, f"Zodiac signs: {self.passive_engine.zodiac_signs}/12",
                        (690, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 210, 255), 1)
        if self.passive_bonus_catch:
            cv2.putText(frame, "BONUS CATCH EARNED", (690, 485),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 220, 255), 1)
        if self.passive_sparkling_bonus:
            cv2.putText(frame, f"Sparkling bonus: +{self.passive_sparkling_bonus:.0%}",
                        (690, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 220, 255), 1)
        if self.stellar_status_steps > 0:
            cv2.putText(frame, f"Stellar Status: {self.stellar_status_steps / 60:.0f}s",
                        (690, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 220, 255), 1)

        # Progress meter.
        px, py, pw, ph = 650, 155, 34, 300
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), (100, 110, 125), 2)
        fill_h = int((ph - 4) * self.progress)
        cv2.rectangle(frame, (px + 2, py + ph - 2 - fill_h), (px + pw - 2, py + ph - 2),
                      (65, 210, 115), -1)
        cv2.putText(frame, f"{self.progress:.0%}", (px - 8, py - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 238, 245), 2)
        cv2.putText(frame, f"Difficulty {self.difficulty:.1f}x", (720, 225),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 205, 220), 1)
        cv2.putText(frame, f"Control {self.current_control:.2f}", (720, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 205, 220), 1)
        if hint:
            cv2.putText(frame, hint, (36, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (100, 230, 150), 2)
        if self.done:
            msg = "FISH CAUGHT!" if self.caught else "FISH ESCAPED"
            if self.catch_mutation:
                msg += f" - {self.catch_mutation}"
            if self.passive_weight_multiplier > 1.0:
                msg += f" | harpoon weight x{self.passive_weight_multiplier:.2f}"
            if self.caught and self.catch_weight > 0:
                msg += f" | simulated weight {self.catch_weight:.1f}"
            cv2.putText(frame, msg, (270, 525), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                        (80, 230, 140) if self.caught else (80, 100, 245), 2)
        return frame

    def observe_pixels(self):
        return detect_screen(self.render())


def _largest_center(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 30:
        return None
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    return moments["m01"] / moments["m00"]


def detect_screen(frame: np.ndarray) -> dict[str, float]:
    """Extract normalised fish/bar/progress positions from pixels only."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    left, top, right, bottom = TRACK
    roi = hsv[top:bottom, left:right]
    # Cyan bar and yellow fish are separated by hue and saturation.
    bar_mask = cv2.inRange(roi, np.array([80, 100, 100]), np.array([105, 255, 255]))
    fish_mask = cv2.inRange(roi, np.array([20, 120, 150]), np.array([35, 255, 255]))
    bar_y = _largest_center(bar_mask)
    fish_y = _largest_center(fish_mask)
    span = float(bottom - top - 14)
    # The shake prompt has a distinctive magenta border, detected from pixels.
    prompt_roi = frame[195:400, 255:705]
    shake_pixels = ((prompt_roi[:, :, 0] > 200) & (prompt_roi[:, :, 1] < 100) &
                    (prompt_roi[:, :, 2] > 200))
    shake_prompt = float(np.count_nonzero(shake_pixels) > 100)
    result = {
        "shake_prompt": shake_prompt,
        "bar_y": float(np.clip(((bar_y if bar_y is not None else span / 2) - 7) / span, 0, 1)),
        "fish_y": float(np.clip(((fish_y if fish_y is not None else span / 2) - 7) / span, 0, 1)),
        "bar_found": float(bar_y is not None),
        "fish_found": float(fish_y is not None),
        "progress": 0.0,
    }
    # Detect the green fill inside the progress meter.
    meter = frame[155:455, 650:684]
    green = cv2.inRange(meter, np.array([40, 150, 50]), np.array([100, 255, 180]))
    rows = np.where(np.count_nonzero(green, axis=1) > 5)[0]
    result["progress"] = float(len(rows) / 296.0)
    return result


def state_key(obs: dict[str, float]) -> str:
    error = int(np.clip(round((obs["fish_y"] - obs["bar_y"]) * 12), -12, 12))
    progress = min(9, int(obs["progress"] * 10))
    bar_missing = int(float(obs.get("bar_found", 1.0)) < 0.5)
    fish_missing = int(float(obs.get("fish_found", 1.0)) < 0.5)
    shake_prompt = int(float(obs.get("shake_prompt", 0.0)) > 0.5)
    return f"{error},{progress},{bar_missing},{fish_missing},{shake_prompt}"


class VisionQLearner:
    """Tiny tabular policy whose state is derived from OpenCV detections."""
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.q: dict[str, list[float]] = {}

    def values(self, key: str):
        return self.q.setdefault(key, [0.0] * len(ACTIONS))

    def act(self, obs, epsilon=0.0):
        epsilon = float(np.clip(epsilon, 0.0, 1.0))
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(ACTIONS))
        values = self.values(state_key(obs))
        best = max(values)
        return self.rng.choice([i for i, value in enumerate(values) if value == best])

    def update(self, obs, action, reward, next_obs, done, alpha=0.12, gamma=0.96):
        if not 0 <= int(action) < len(ACTIONS):
            raise ValueError("action index is outside the configured action set")
        old = self.values(state_key(obs))[action]
        future = 0.0 if done else max(self.values(state_key(next_obs)))
        self.values(state_key(obs))[action] = old + alpha * (reward + gamma * future - old)

    def save(self, path: Path, episodes: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": 2, "algorithm": "vision-tabular-q-learning",
                   "episodes": episodes, "actions": list(ACTIONS), "q": self.q}
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, seed: int = 7):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("algorithm") != "vision-tabular-q-learning":
            raise ValueError("File is not a supported vision fishing policy")
        if data.get("format") not in (1, 2):
            raise ValueError("Unsupported vision policy format")
        if data.get("actions") != list(ACTIONS):
            raise ValueError("Saved vision policy action set does not match this version")
        model = cls(seed)
        q_values = {}
        for key, values in data.get("q", {}).items():
            if not isinstance(values, list) or len(values) != len(ACTIONS):
                raise ValueError(f"Invalid Q-values for state {key!r}")
            # Format 1 states had only error and progress bins. Map them to
            # the new state with all detector flags set to their old defaults.
            state = str(key)
            if len(state.split(",")) == 2:
                state = f"{state},0,0,0"
            elif len(state.split(",")) != 5:
                raise ValueError(f"Invalid vision state key {key!r}")
            q_values[state] = [float(value) for value in values]
        model.q = q_values
        return model, int(data.get("episodes", 0))


def train(episodes: int, output: Path, seed: int = 7, rod_name: str = "Heaven's Rod",
          resume: bool = False, checkpoint_every: int = 100):
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be at least 1")
    previous_episodes = 0
    if resume and output.exists():
        model, previous_episodes = VisionQLearner.load(output, seed=seed)
        print(f"Resumed visual policy after {previous_episodes} episodes.")
    else:
        model = VisionQLearner(seed)
    wins = 0
    for episode in range(1, episodes + 1):
        global_episode = previous_episodes + episode
        difficulty = random.Random(seed + global_episode).uniform(0.7, 1.8)
        env = FishingSim(seed=seed + global_episode, difficulty=difficulty, rod_name=rod_name)
        # Train the catch-bar policy separately; the visible shake prompt is
        # handled by the Enter action in play/AI mode.
        env.phase = "FISHING"
        obs = env.observe_pixels()
        epsilon = max(0.04, 1.0 - global_episode / max(1, previous_episodes + episodes))
        while not env.done:
            action = model.act(obs, epsilon)
            next_obs, reward, done = env.step(action)
            model.update(obs, action, reward, next_obs, done)
            obs = next_obs
        wins += int(env.caught)
        if episode % checkpoint_every == 0:
            model.save(output, global_episode)
            print(f"Visual checkpoint saved at episode {global_episode} -> {output}")
        if episode % max(1, episodes // 10) == 0 or episode == episodes:
            print(f"episode {global_episode} | catch rate this run {wins / episode:.1%} | states {len(model.q)}")
    model.save(output, previous_episodes + episodes)
    print(f"Saved vision-based policy: {output} (trained with {rod_name})")


def play(model_path: Path | None, difficulty: float, human: bool, rod_name: str,
         lure_speed: float | None = None):
    model = None
    if model_path and model_path.exists():
        model, _ = VisionQLearner.load(model_path)
    env = FishingSim(difficulty=difficulty, rod_name=rod_name, lure_speed_override=lure_speed)
    held = False
    ai_enter_cooldown = 0
    result_text = ""
    window = "FischAI - OpenCV fishing simulator"
    cv2.namedWindow(window)

    def mouse(event, x, y, flags, param):
        nonlocal held
        if event == cv2.EVENT_LBUTTONDOWN:
            held = True
        elif event == cv2.EVENT_LBUTTONUP:
            held = False
    cv2.setMouseCallback(window, mouse)

    while True:
        frame = env.render(hint=result_text)
        cv2.imshow(window, frame)
        key = cv2.waitKey(16) & 0xFF
        if key in (ord("q"), 27):
            break
        if env.done:
            if key == ord("r"):
                env.reset()
                result_text = "New round!"
            continue
        pixels = detect_screen(frame)
        if ai_enter_cooldown > 0:
            ai_enter_cooldown -= 1
        if env.phase == "SHAKE":
            # Human mode requires a fresh Enter key press. The AI uses a short
            # cooldown so each detected prompt produces a distinct press.
            if human:
                enter = key in (10, 13)
            else:
                enter = pixels["shake_prompt"] > 0.5 and ai_enter_cooldown == 0
                if enter:
                    ai_enter_cooldown = 10
        else:
            enter = False
        if human:
            action = 1 if held or key == ord(" ") else 0
        elif model and env.phase == "FISHING":
            action = model.act(pixels)
        else:
            action = 0
        env.step(action, enter=enter, special=(key == ord("f")))
        if env.done:
            result_text = "Caught! Press R for another round." if env.caught else "Escaped. Press R to retry."
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="OpenCV Fisch-style fishing simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="train a policy using OpenCV-detected pixels")
    p_train.add_argument("--episodes", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--model", type=Path, default=Path("models/vision_fishing_agent.json"))
    p_train.add_argument("--rod", default="Heaven's Rod", help="rod used for catch-bar training")
    p_train.add_argument("--resume", action="store_true", help="resume from the existing visual policy")
    p_train.add_argument("--checkpoint-every", type=int, default=100,
                         help="save a resumable checkpoint every N episodes")
    p_play = sub.add_parser("play", help="play the visual simulator yourself")
    p_play.add_argument("--difficulty", type=float, default=1.0)
    p_play.add_argument("--rod", default="Heaven's Rod", help="exact rod name from simulator/rods.json")
    p_play.add_argument("--lure-speed", type=float, default=None,
                        help="optional 0.05-1.5 override; normally use the selected rod's stat")
    p_ai = sub.add_parser("ai", help="watch a saved AI play")
    p_ai.add_argument("--model", type=Path, default=Path("models/vision_fishing_agent.json"))
    p_ai.add_argument("--difficulty", type=float, default=1.0)
    p_ai.add_argument("--rod", default="Heaven's Rod", help="exact rod name from simulator/rods.json")
    p_ai.add_argument("--lure-speed", type=float, default=None,
                      help="optional 0.05-1.5 override; normally use the selected rod's stat")
    sub.add_parser("rods", help="list every rod in the local catalog")
    args = parser.parse_args()
    if args.command == "train":
        train(args.episodes, args.model, args.seed, args.rod,
              resume=args.resume, checkpoint_every=args.checkpoint_every)
    elif args.command == "play":
        play(None, args.difficulty, True, args.rod, args.lure_speed)
    elif args.command == "ai":
        play(args.model, args.difficulty, False, args.rod, args.lure_speed)
    else:
        for rod in load_rods():
            passive = rod.passive or "No listed passive"
            print(f"{rod.name} | lure {rod.lure_speed:g}% | luck {rod.luck:g}% | "
                  f"control {rod.control:g} | resilience {rod.resilience:g}% | "
                  f"passive ({rod.passive_status}): {passive}")


if __name__ == "__main__":
    main()
