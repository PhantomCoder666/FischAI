"""Event-driven passive mechanics for the local Fisch-style simulator.

Rod-specific events are intentionally kept in one registry. The catalogue's
mutation, weight and progress descriptors continue to be handled by the core
simulator. Timings without a single authoritative value are explicit local
approximations; this module never reads Roblox memory or sends game input.
"""
from __future__ import annotations

import random
from typing import Any


# event: player-timed event; auto: passive progress proc; cadence: seconds
RULES: dict[str, dict[str, Any]] = {
    "record breaker": {"event": "rhythm", "first": 1.5, "cadence": 10.0, "window": 2.5, "tol": .085},
    "stellarwave melody": {"event": "zodiac", "first": 1.5, "cadence": 1.5, "window": 2.5, "tol": .10},
    "oppressor": {"event": "parry", "first_min": 8, "first_max": 15, "cadence_min": 8, "cadence_max": 15, "window": 2, "tol": .10},
    "black fairy": {"event": "judgement", "first_min": 5, "first_max": 8, "cadence_min": 5, "cadence_max": 8, "window": 2.5, "tol": .09},
    "trident rod": {"auto": "stab", "cadence": 3.0, "chance": .30, "progress": .06, "stun": .4},
    "leviathan's fang rod": {"auto": "stab", "cadence": 2.5, "chance": .25, "progress": .06, "stun": .4},
    "evil pitchfork": {"auto": "stab", "cadence": 3.0, "chance": .25, "progress": .06, "stun": .4},
    "nates blade": {"auto": "stab", "cadence": 1.5, "chance": .25, "progress": .06, "stun": .35},
    "breeze caster": {"auto": "slash", "cadence_min": 14, "cadence_max": 22, "chance": 1, "progress": .015, "stun_chance": .10, "stun": .4},
    "dreambreaker": {"auto": "slash", "cadence": .25, "chance": .33, "progress": .05, "condition": "night"},
    "free spirit rod": {"auto": "slash", "cadence_min": 4, "cadence_max": 8, "chance": .35, "progress": .025},
    "azure of lagoon": {"auto": "slash", "cadence_min": 4, "cadence_max": 8, "chance": .25, "progress": .025},
    "cerulean fang rod": {"auto": "slash", "cadence_min": 3, "cadence_max": 6, "chance": .20, "progress": .03},
    "igneous rupturer": {"auto": "eruption", "cadence_min": 5, "cadence_max": 9, "chance": .50, "progress": .04},
    "cryolash": {"auto": "icicle", "cadence_min": 4, "cadence_max": 7, "chance": .50, "progress": .035, "stun": .25},
    "zeus's thundermaul": {"auto": "lightning", "cadence": 4, "chance": 1, "progress": .03},
    "treasure rod": {"auto": "coinfall", "cadence_min": 8, "cadence_max": 14, "chance": .30, "progress": .02},
    "poseidon rod": {"auto": "ghost", "cadence_min": 7, "cadence_max": 13, "chance": .10, "progress": .04},
    "great dreamer rod": {"auto": "extra_catch", "cadence_min": 2, "cadence_max": 4, "chance": 1, "progress": .025},
    "kraken rod": {"auto": "tentacle", "cadence": 5, "chance": .20, "progress": .03},
    "apollo's sunshot": {"event": "charge", "first": 5, "cadence": 12, "window": 3, "tol": .12},
    "ancient idol rod": {"event": "idol", "first_min": 5, "first_max": 9, "cadence_min": 7, "cadence_max": 12, "window": 3, "tol": .12},
    "rod of the eternal king": {"event": "royal_escort", "first": 30, "cadence": 30, "window": 3, "tol": .12},
    "rod of the forgotten fang": {"auto": "meg_cycle", "cadence": 3, "chance": 1, "progress": .025},
    "celestial rod": {"auto": "celestial", "cadence": 15, "chance": 1, "progress": .025},
    "duskwire": {"auto": "instant", "cadence": 8, "chance": .05, "progress": .20},
    "scalding hook": {"auto": "forced", "cadence": 1, "chance": 1, "progress": .006},
}


class PassiveEngine:
    """Stateful event scheduler; tick is called once per simulated frame."""

    def __init__(self, rod_name: str, rng: random.Random):
        self.rod_name = rod_name.casefold()
        self.rng = rng
        self.config = RULES.get(self.rod_name)
        self.energy = 0
        self.locked_until = 0.0
        self.successful_parries = 0
        self.missed_parries = 0
        self.zodiac_signs = 0
        self.zodiac_complete = False
        self.progress_multiplier = 1.0
        self.control_multiplier = 1.0
        self.penalty_until = 0.0
        self.start_round()

    def _delay(self, elapsed: float) -> float:
        cfg = self.config or {}
        if "cadence" in cfg:
            return elapsed + float(cfg["cadence"])
        return elapsed + self.rng.uniform(float(cfg.get("cadence_min", 5)), float(cfg.get("cadence_max", 10)))

    def start_round(self) -> None:
        """Reset all per-catch state so one fish cannot leak buffs into the next."""
        self.event = None
        self.last_status = ""
        self.energy = 0
        self.locked_until = 0.0
        self.successful_parries = 0
        self.missed_parries = 0
        self.zodiac_signs = 0
        self.zodiac_complete = False
        self.progress_multiplier = 1.0
        self.control_multiplier = 1.0
        self.penalty_until = 0.0
        self.next_event = 0.0
        if not self.config:
            return
        cfg = self.config
        if "first" in cfg:
            self.next_event = float(cfg["first"])
        elif cfg.get("auto"):
            # Automatic passives begin after their own configured cadence,
            # not the generic 3–8 second delay used by prompted events.
            self.next_event = self._delay(0.0)
        else:
            self.next_event = self.rng.uniform(float(cfg.get("first_min", 3)), float(cfg.get("first_max", 8)))

    def tick(self, elapsed: float, bar_y: float, special: bool = False,
             conditions: dict[str, bool] | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {"progress": 0.0, "status": "", "event": None,
                                  "progress_multiplier": self.progress_multiplier,
                                  "control_multiplier": self.control_multiplier}
        cfg = self.config
        if not cfg:
            return result

        if self.event and elapsed >= self.event["expires"]:
            kind = self.event["kind"]
            self.event = None
            if kind == "parry":
                self.missed_parries += 1
                self.progress_multiplier = .88
                self.control_multiplier = .85
                self.penalty_until = elapsed + 2.0
                result["status"] = "Parry missed: temporary penalty"
            else:
                result["status"] = f"{kind.replace('_', ' ').title()} missed"
            self.next_event = self._delay(elapsed)

        if elapsed >= self.penalty_until:
            self.progress_multiplier = 1.0
            self.control_multiplier = 1.0
        result["progress_multiplier"] = self.progress_multiplier

        # Timed automatic passives: no extra keypress is required.
        if cfg.get("auto") and elapsed >= self.next_event:
            condition = cfg.get("condition")
            condition_met = not condition or bool((conditions or {}).get(str(condition), False))
            if condition_met and self.rng.random() <= float(cfg.get("chance", 1.0)):
                result["progress"] += float(cfg.get("progress", 0.0))
                result["status"] = f"{cfg['auto'].replace('_', ' ').title()} passive!"
                if cfg.get("stun") and self.rng.random() <= float(cfg.get("stun_chance", 1.0)):
                    result["stun_seconds"] = float(cfg["stun"])
            self.next_event = self._delay(elapsed)

        if (self.event is None and cfg.get("event") and elapsed >= self.next_event
                and not (cfg.get("event") == "zodiac" and self.zodiac_complete)):
            kind = str(cfg["event"])
            self.event = {"kind": kind, "target": self.rng.uniform(.18, .82),
                          "expires": elapsed + float(cfg.get("window", 2.5)), "stage": 1}
            result["status"] = {
                "rhythm": "RHYTHM CHECK — align and press F",
                "parry": "OPPRESSOR PROJECTILE — align and press F",
                "judgement": "SOUL JUDGEMENT — align and press F",
                "charge": "SUNSHOT CHARGE — align and press F",
                "idol": "IDOL'S JUDGEMENT — align and press F",
                "royal_escort": "ROYAL ESCORT — align and press F",
                "zodiac": "ZODIAC SIGN — align and press F",
            }.get(kind, "SPECIAL EVENT — press F")

        if special and self.event:
            event = self.event
            aligned = abs(float(bar_y) - float(event["target"])) <= float(cfg.get("tol", .1))
            if aligned:
                kind = event["kind"]
                if kind == "rhythm":
                    crit = abs(float(bar_y) - float(event["target"])) <= .025
                    self.energy = min(7, self.energy + (2 if crit else 1))
                    result["progress"] += .15 if crit else .10
                    result["status"] = f"Flowstate {self.energy}/7" + (" — CRIT!" if crit else "")
                    if self.energy >= 7:
                        self.locked_until = elapsed + 30
                        self.energy = 0
                        result["status"] += " — LOCKED IN!"
                    self.event = None
                    self.next_event = self._delay(elapsed)
                elif kind == "parry":
                    if event["stage"] == 1:
                        event["stage"] = 2
                        event["target"] = self.rng.uniform(.18, .82)
                        event["expires"] = elapsed + float(cfg["window"])
                        result["status"] = "Projectile returned — parry again!"
                    else:
                        result["progress"] += .25
                        self.successful_parries += 1
                        self.event = None
                        result["status"] = "OPPRESSOR PARRY SUCCESS!"
                        self.next_event = self._delay(elapsed)
                elif kind == "judgement":
                    result["progress"] += .55
                    result["stun_seconds"] = 4.0
                    result["mutation"] = "Purgatorial" if self.rng.random() < .13 else ""
                    result["status"] = "SOUL JUDGEMENT HIT!"
                    self.event = None
                    self.next_event = self._delay(elapsed)
                elif kind == "zodiac":
                    self.zodiac_signs = min(12, self.zodiac_signs + 1)
                    result["progress"] += .03
                    result["zodiac_signs"] = self.zodiac_signs
                    result["status"] = f"ZODIAC SIGN {self.zodiac_signs}/12!"
                    if self.zodiac_signs in (4, 8):
                        result["status"] += " — CONSTELLATION MILESTONE!"
                    if self.zodiac_signs >= 12:
                        self.zodiac_complete = True
                        result["extra_catch"] = True
                        result["sparkling_bonus"] = .10
                        result["stellar_status_seconds"] = 120.0
                        result["status"] += " — STELLARWAVE COMPLETE!"
                    self.event = None
                    self.next_event = self._delay(elapsed)
                else:
                    result["progress"] += .09 if kind == "charge" else .04
                    result["status"] = f"{kind.replace('_', ' ').title()} successful!"
                    self.event = None
                    self.next_event = self._delay(elapsed)
            else:
                # A mistimed press does not erase the prompt; the player can
                # realign and retry until the event's expiry window closes.
                result["status"] = "Not aligned — realign and retry before the timer ends"

        if elapsed < self.locked_until:
            result["status"] = (result["status"] + " | LOCKED IN").strip(" |")
            result["progress_multiplier"] = 1.5
        result["event"] = dict(self.event) if self.event else None
        result["energy"] = self.energy
        result["zodiac_signs"] = self.zodiac_signs
        result["progress_multiplier"] = max(float(result["progress_multiplier"]), self.progress_multiplier)
        result["control_multiplier"] = self.control_multiplier
        return result
