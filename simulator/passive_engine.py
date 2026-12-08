"""Event-driven passive mechanics for the local Fisch-style simulator.

This module models visible, player-triggered passive events. Timings and rewards
are configurable approximations where public descriptions disagree; it does
not inspect or interact with Roblox.
"""
from __future__ import annotations

import random
from typing import Any


CONFIGS: dict[str, dict[str, Any]] = {
    "record breaker": {
        "event": "rhythm", "first": 1.5, "interval": 10.0, "window": 2.5,
        "target_tolerance": 0.085, "energy_max": 7, "energy_per_hit": 1,
        "crit_bonus": 1, "progress_hit": 0.10, "progress_crit": 0.15,
        "locked_seconds": 30.0,
    },
    "oppressor": {
        "event": "parry", "first_min": 8.0, "first_max": 15.0,
        "interval_min": 8.0, "interval_max": 15.0, "window": 2.0,
        "target_tolerance": 0.10, "progress_hit": 0.25,
        "miss_progress_multiplier": 0.88, "miss_control_multiplier": 0.85,
    },
    "black fairy": {
        "event": "judgement", "first_min": 5.0, "first_max": 8.0,
        "interval_min": 5.0, "interval_max": 8.0, "window": 2.5,
        "target_tolerance": 0.09, "progress_hit": 0.55,
        "stun_seconds": 4.0, "mutation": "Purgatorial",
        "mutation_chance": 0.13,
    },
}


class PassiveEngine:
    """Small deterministic-per-seed state machine for rod-specific events."""

    def __init__(self, rod_name: str, rng: random.Random):
        self.rod_name = rod_name.casefold()
        self.rng = rng
        self.config = CONFIGS.get(self.rod_name)
        self.energy = 0
        self.locked_until = 0.0
        self.successful_parries = 0
        self.missed_parries = 0
        self.progress_multiplier = 1.0
        self.control_multiplier = 1.0
        self.stun_until = 0.0
        self.penalty_until = 0.0
        self.start_round()

    def start_round(self) -> None:
        self.event = None
        self.next_event = 0.0
        self.last_status = ""
        self.round_started = True
        if not self.config:
            return
        if self.config["event"] == "rhythm":
            self.next_event = float(self.config["first"])
        else:
            self.next_event = self.rng.uniform(
                float(self.config["first_min"]), float(self.config["first_max"]))

    def tick(self, elapsed: float, bar_y: float, special: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"progress": 0.0, "status": "", "event": None,
                                  "progress_multiplier": self.progress_multiplier,
                                  "control_multiplier": self.control_multiplier}
        cfg = self.config
        if not cfg:
            return result

        if self.event and elapsed > self.event["expires"]:
            kind = self.event["kind"]
            self.event = None
            if kind == "parry":
                self.missed_parries += 1
                self.progress_multiplier = float(cfg["miss_progress_multiplier"])
                self.control_multiplier = float(cfg["miss_control_multiplier"])
                self.stun_until = elapsed + 2.0
                self.penalty_until = elapsed + 2.0
                result["status"] = "Parry missed: temporary penalty"
            elif kind == "judgement":
                result["status"] = "Soul Judgement missed"
            else:
                result["status"] = "Rhythm check missed"
            if kind == "rhythm":
                self.next_event = elapsed + float(cfg["interval"])
            else:
                self.next_event = elapsed + self.rng.uniform(float(cfg["interval_min"]), float(cfg["interval_max"]))

        if elapsed >= self.penalty_until:
            self.progress_multiplier = 1.0
            self.control_multiplier = 1.0

        if self.event is None and elapsed >= self.next_event:
            kind = cfg["event"]
            self.event = {
                "kind": kind,
                "target": self.rng.uniform(0.18, 0.82),
                "expires": elapsed + float(cfg["window"]),
                "parry_stage": 1,
            }
            result["status"] = {
                "rhythm": "RHYTHM CHECK — press F on the marker",
                "parry": "OPPRESSOR PROJECTILE — line up and press F",
                "judgement": "SOUL JUDGEMENT — line up and press F",
            }[kind]

        if special and self.event:
            event = self.event
            aligned = abs(float(bar_y) - float(event["target"])) <= float(cfg["target_tolerance"])
            if aligned:
                if event["kind"] == "rhythm":
                    crit = abs(float(bar_y) - float(event["target"])) <= 0.025
                    gained = int(cfg["energy_per_hit"]) + (int(cfg["crit_bonus"]) if crit else 0)
                    self.energy = min(int(cfg["energy_max"]), self.energy + gained)
                    result["progress"] += float(cfg["progress_crit"] if crit else cfg["progress_hit"])
                    result["status"] = f"Flowstate {self.energy}/{cfg['energy_max']}" + (" — CRIT!" if crit else "")
                    if self.energy >= int(cfg["energy_max"]):
                        self.locked_until = elapsed + float(cfg["locked_seconds"])
                        self.energy = 0
                        result["status"] += " — LOCKED IN!"
                elif event["kind"] == "parry":
                    self.successful_parries += 1
                    if int(event["parry_stage"]) == 1:
                        event["parry_stage"] = 2
                        event["target"] = self.rng.uniform(0.18, 0.82)
                        event["expires"] = elapsed + float(cfg["window"])
                        result["status"] = "Projectile returned — parry again!"
                    else:
                        result["progress"] += float(cfg["progress_hit"])
                        result["status"] = "OPPRESSOR PARRY SUCCESS!"
                        self.progress_multiplier = 1.0
                        self.control_multiplier = 1.0
                        self.event = None
                        self.next_event = elapsed + self.rng.uniform(
                            float(cfg["interval_min"]), float(cfg["interval_max"]))
                else:
                    result["progress"] += float(cfg["progress_hit"])
                    result["status"] = "SOUL JUDGEMENT HIT!"
                    result["mutation"] = cfg["mutation"] if self.rng.random() < float(cfg["mutation_chance"]) else ""
                    result["stun_seconds"] = float(cfg["stun_seconds"])
                    self.event = None
                    self.next_event = elapsed + self.rng.uniform(
                        float(cfg["interval_min"]), float(cfg["interval_max"]))
                if event["kind"] != "parry" or self.event is None:
                    if event["kind"] != "parry":
                        pass
            else:
                result["status"] = "Special missed — align the bar with the marker"
            if event["kind"] != "parry" or self.event is None:
                if event["kind"] != "parry":
                    self.event = None
                    self.next_event = elapsed + (float(cfg["interval"]) if "interval" in cfg else
                        self.rng.uniform(float(cfg["interval_min"]), float(cfg["interval_max"])))
        if elapsed < self.locked_until:
            result["status"] = (result["status"] + " | LOCKED IN").strip(" |")
            result["progress_multiplier"] = 1.5
        result["event"] = dict(self.event) if self.event else None
        result["energy"] = self.energy
        result["progress_multiplier"] = max(result["progress_multiplier"], self.progress_multiplier)
        result["control_multiplier"] = self.control_multiplier
        return result
