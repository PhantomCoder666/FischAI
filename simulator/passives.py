"""Translate catalog passive text into mechanics supported by the toy simulator.

This is intentionally a small game model. It interprets common catalog patterns
and a few documented multi-stage passives; it does not emulate Fisch's servers.
"""

from __future__ import annotations

import re
from typing import Any


def _clean(text: str) -> str:
    text = re.sub(r"(?<=\d)�(?=\d)", "-", text)
    return (text.replace("Ã—", "x").replace("�", "x").replace("â€“", "-").replace("â€”", "-")
            .replace("â€™", "'").replace("’", "'").replace("×", "x"))


def effects_for_rod(name: str, passive: str, status: str) -> dict[str, Any]:
    """Build executable effect descriptors from passive text and targeted rules."""
    if status not in {"documented", "partial"} or not passive:
        return {"mutations": [], "progress_speed": 0.0, "periodic_progress": [], "weight_multiplier": 1.0,
                "bonus_cash_chance": 0.0, "bonus_cash_fraction": 0.0, "notes": []}

    text = _clean(passive)
    effects: dict[str, Any] = {"mutations": [], "progress_speed": 0.0, "conditional_progress_speed": [], "periodic_progress": [],
                               "weight_multiplier": 1.0, "bonus_cash_chance": 0.0,
                               "bonus_cash_fraction": 0.0, "instant_fill_chance": 0.0,
                               "forced_progress": None, "tree_bonus": None, "after_perfect": [],
                               "perfect_luck_stack": None, "luck_multiplier": 1.0, "active_after_catches": None,
                               "lost_mutation_window": None, "day_night_progress": {}, "day_night_weight": {}, "ignores_time_preference": False, "notes": []}

    # Compact wiki notation, e.g. "Solar 25%x5.3" or "Kaito's Blessing 25%x2.8".
    mutation_pattern = re.compile(
        r"(?<![\w])([A-Z][A-Za-z0-9' -]{0,30}?)\s+(\d+(?:\.\d+)?)%\s*x\s*(\d+(?:\.\d+)?)"
    )
    seen: set[tuple[str, float, float]] = set()
    for match in mutation_pattern.finditer(text):
        mutation = re.sub(r"\s+", " ", match.group(1)).strip(" -")
        # Avoid treating the tail of descriptive prose as a mutation label.
        mutation = mutation.split(";")[-1].strip()
        if len(mutation.split()) > 4:
            mutation = " ".join(mutation.split()[-3:])
        chance, multiplier = float(match.group(2)) / 100.0, float(match.group(3))
        item = (mutation, chance, multiplier)
        if mutation and item not in seen:
            seen.add(item)
            effects["mutations"].append({"name": mutation, "chance": min(1.0, chance), "multiplier": multiplier})
    prose_mutation_pattern = re.compile(
        r"(\d+(?:\.\d+)?)%\s+chance\s+for\s+(?:fish\s+to\s+be\s+)?([A-Z][A-Za-z0-9' -]{0,24}?)\s*\((\d+(?:\.\d+)?)x\)", re.I
    )
    for match in prose_mutation_pattern.finditer(text):
        mutation = re.sub(r"\s+", " ", match.group(2)).strip(" -")
        item = (mutation, float(match.group(1)) / 100.0, float(match.group(3)))
        if mutation and item not in seen:
            seen.add(item)
            effects["mutations"].append({"name": mutation, "chance": min(1.0, item[1]), "multiplier": item[2]})

    # Progress-speed language is common across rods. Simulator uses a scalar rate.
    for match in re.finditer(r"(?:\+\s*(\d+(?:\.\d+)?)%\s*)?progress\s*speed\s*(?:of\s*)?(\d+(?:\.\d+)?)%?", text, re.I):
        nearby = text[match.start():match.end() + 32].casefold()
        if re.search(r"at\s+(?:night|daytime)|during\s+rainbow", nearby):
            continue
        value = match.group(1) or match.group(2)
        effects["progress_speed"] = max(effects["progress_speed"], float(value) / 100.0)
    conditional = re.search(r"\+(\d+(?:\.\d+)?)%\s+progress\s+speed\s+at\s+(night|daytime|during rainbow(?: weather)?)", text, re.I)
    if conditional:
        effects["conditional_progress_speed"].append({"amount": float(conditional.group(1)) / 100.0,
                                                      "condition": conditional.group(2).casefold()})

    # Timed passive progress, including falling stars and periodic slashes.
    timed = re.search(r"every\s+(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*seconds?.{0,100}?(\d+(?:\.\d+)?)%?\s*progress", text, re.I)
    if timed:
        effects["periodic_progress"].append({"interval_min": float(timed.group(1)),
                                             "interval_max": float(timed.group(2)),
                                             "amount": float(timed.group(3)) / 100.0,
                                             "label": "timed passive progress"})
    # Astralhook has a named starfall passive; it is stored explicitly so its
    # exact interval and amount are not lost in prose ordering.
    if name.casefold() == "astralhook rod":
        effects["progress_speed"] = 0.15
        effects["periodic_progress"] = []  # Rendered falling stars award this progress on collision.
        effects["astral_pool"] = {"after_catches": 15, "duration_seconds": 45,
                                  "chance_min": 0.75, "chance_max": 1.0,
                                  "mutation": "Astral", "multiplier": 3.0}
        effects["notes"].append("Perfect-cast bestiary grants are cataloged but not simulated in the one-fish episode model.")

    instant = re.search(r"(\d+(?:\.\d+)?)%\s+chance\s+to\s+instantly\s+fill\s+progress", text, re.I)
    if instant:
        effects["instant_fill_chance"] = float(instant.group(1)) / 100.0
    forced = re.search(r"forced\s+progress\s+speed\s+builds\s+by\s+(\d+(?:\.\d+)?)%\s+per\s+second.{0,80}?cap\s*\+?(\d+(?:\.\d+)?)%", text, re.I)
    if forced:
        effects["forced_progress"] = {"ramp_per_second": float(forced.group(1)) / 100.0,
                                      "cap": float(forced.group(2)) / 100.0,
                                      "mutation_per_percent": 0.017}
    tree = re.search(r"(\d+(?:\.\d+)?)%\s+chance\s+to\s+sprout\s+a\s+tree.{0,100}?triple\s+its\s+worth", text, re.I)
    if tree:
        effects["tree_bonus"] = {"chance": float(tree.group(1)) / 100.0, "multiplier": 3.0}
    if name.casefold() == "firefly rod" and "progress_speed" not in effects:
        effects["conditional_progress_speed"].append({"amount": 0.15, "condition": "night"})
    if name.casefold() == "rainbow cluster rod":
        effects["progress_speed"] = 0.0
        effects["conditional_progress_speed"].append({"amount": 0.5, "condition": "during rainbow weather"})
    if name.casefold() == "scalding hook" and not effects["forced_progress"]:
        effects["forced_progress"] = {"ramp_per_second": 0.06, "cap": 0.35, "mutation_per_percent": 0.017}
    if name.casefold() == "scalding hook":
        effects["progress_speed"] = 0.20
    if name.casefold() == "frog rod":
        effects["perfect_luck_stack"] = {"perfect_bonus": 0.5, "max_stacks": 3, "duration_seconds": 120}
    if name.casefold() == "nocturnal rod":
        effects["ignores_time_preference"] = True
    # Visual event passives: projectiles fall through the catch-bar track.
    if name.casefold() == "astralhook rod":
        effects["falling_collectibles"] = {
            "interval_min": 1.2, "interval_max": 2.4, "count_min": 1, "count_max": 1,
            "hit_progress": 0.15, "label": "Falling Star"
        }
    if name.casefold() == "halibut harpoon":
        effects["falling_collectibles"] = {
            "interval": 5.0, "count_min": 15, "count_max": 35, "start_immediately": True,
            "hit_progress": 0.01, "weight_threshold": 15, "weight_multiplier": 1.7,
            "label": "Harpoon Volley"
        }
        effects["weight_multiplier"] = 1.20
        effects["mutations"] = [
            {"name": "Bathyal", "chance": 0.20, "multiplier": 7.0},
            {"name": "Thalassic", "chance": 0.20, "multiplier": 9.0},
            {"name": "Hadal", "chance": 0.20, "multiplier": 11.0},
        ]
        effects["after_perfect"] = [{"name": "Hadal", "chance": 0.10, "multiplier": 11.0, "replace": True}]
        effects["harpoon_volley"] = {"count_min": 15, "count_max": 35, "interval": 5.0,
                                     "hit_progress": 0.01, "weight_threshold": 15, "weight_multiplier": 1.7}
    if name.casefold() == "blazebringer rod":
        effects["blaze_stages"] = {
            "stage1": {"perfects": 4, "duration": 120, "luck": 10,
                       "mutations": [{"name": "Ember", "chance": 0.20, "multiplier": 3.0},
                                     {"name": "Cracked", "chance": 0.05, "multiplier": 4.0}]},
            "stage2": {"perfects": 8, "duration": 180, "luck": 25,
                       "mutations": [{"name": "Ember", "chance": 0.35, "multiplier": 3.0},
                                     {"name": "Cracked", "chance": 0.10, "multiplier": 4.0},
                                     {"name": "Emberflame", "chance": 0.05, "multiplier": 5.0}]},
        }
    if name.casefold() == "leviathan's fang rod":
        effects["movement_stab"] = {"chance": 0.25, "amount": 0.06, "stun_duration": 0.4}
        effects["notes"].append("Stab cadence is approximated from the wiki's cited No-Life/Trident comparison.")
        effects["notes"].append("Scylla-only resilience bonus is not applied without a target-fish model.")
    if name.casefold() == "dreambreaker":
        effects["mutations"] = [{"name": "Distraught", "chance": 0.25, "multiplier": 8.5}]
        effects["day_night_progress"] = {"day": 0.15, "night": -0.15}
        effects["day_night_weight"] = {"day": 0.5, "night": 1.5}
        effects["mutations_night_chance"] = {"Distraught": 0.35}
        effects["periodic_progress"].append({"interval_min": 0.25, "interval_max": 0.25,
                                              "chance": 0.33, "amount": 0.05,
                                              "condition": "night", "label": "Dreambreaker slash"})
        effects["notes"].append("The progress-triggered control reversal is omitted from the one-bar model.")
    if name.casefold() == "voyager rod":
        effects["initial_progress"] = 0.20
        effects["mutations"] = [{"name": "Fossilized", "chance": 0.35, "multiplier": 2.5}]
    if name.casefold() == "apollo's sunshot":
        effects["input_charge"] = {"hold_rate": 0.01, "day_rate": 0.005, "release_threshold": 1.0,
                                    "release_progress": 0.09}
        effects["notes"].append("Charge gain while holding input is approximated because the wiki does not give its base charge rate.")
        effects["mutations"] = [{"name": "Sunlit", "chance": 1.0, "multiplier": 6.8}]
    if name.casefold() == "bellona's waraxe":
        effects["multi_catch"] = 2
        effects["mutations"] = [{"name": "Bellona's Fury", "chance": 0.20, "multiplier": 7.0}]
        effects["movement_stab"] = {"chance": 0.30, "amount": 0.10, "stun_duration": 0.35}
    if name.casefold() == "toxinburst rod":
        effects["progress_speed"] = 0.30
        effects["mutations"] = [{"name": "Noxious", "chance": 0.35, "multiplier": 0.3},
                                {"name": "Toxic", "chance": 0.15, "multiplier": 6.0}]
        effects["periodic_progress"] = [{"interval_min": 1.0, "interval_max": 2.0,
                                         "amount": 0.04, "label": "Poison burst", "toxin_scaled": True}]
        effects["toxin_stacks"] = {"max": 50, "rate_per_stack": 0.025,
                                   "fungus_min": 20.0, "fungus_max": 40.0,
                                   "fungus_chance": 0.20, "extra_fish_min": 2, "extra_fish_max": 3}
    if name.casefold() == "zeus's thundermaul":
        effects["thunder_charge"] = {"seconds": 120, "perfect_cast_progress": 0.60,
                                     "lightning_interval": 4.0, "lightning_progress": 0.03}
        effects["notes"].append("The wiki gives no lightning-bolt progress amount; a small simulator estimate is used.")
    if name.casefold() == "rod of the eternal king":
        effects["mutations"] = [{"name": "Greedy", "chance": 0.60, "multiplier": 5.0}]
        effects["royal_escort"] = {"interval": 30.0, "chance": 0.10, "luck_bonus": 150.0,
                                   "duration": 10.0, "miss_chance": 0.15}
    if name.casefold() == "rod of the forgotten fang":
        effects["mutations"] = [{"name": "Tidal", "chance": 0.25, "multiplier": 7.0}]
        effects["meg_cycle"] = {"perfects": 3, "extra_weight_min": 1.25, "extra_weight_max": 1.50}
    if name.casefold() == "evil pitchfork":
        effects["progress_speed"] = 0.25
        effects["mutations"] = [{"name": "Evil", "chance": 0.20, "multiplier": 6.5}]
        effects["movement_stab"] = {"chance": 0.25, "amount": 0.06}
        effects["cash_swing"] = {"gain_chance": 0.50, "loss_chance": 0.30, "base_multiplier": 5.0}
        effects["notes"].append("Stabbing chance is approximated from the wiki's Trident comparison.")
    if name.casefold() == "anchor n' chain":
        effects["multi_catch"] = 3
        effects["progress_speed"] = -0.10
        effects["notes"].append("'Several catches' is represented as three catches; the wiki does not state an exact count.")
    if name.casefold() == "daybreaker rod":
        effects["mutations"] = [{"name": "Solar", "chance": 0.25, "multiplier": 5.3}]
        effects["notes"].append("High-temperature stat doubling is not modeled.")
    if name.casefold() == "aurora rod":
        effects["mutations"] = [{"name": "Aurora", "chance": 0.15, "multiplier": 1.0}]
    if name.casefold() == "great dreamer rod":
        effects["mutations"] = [{"name": "Cursed Touch", "chance": 0.50, "multiplier": 5.0}]
        effects["bonus_catch_cycle"] = {"minimum": 2, "maximum": 4,
                                        "mutation": "Cursed Touch", "chance": 0.50, "multiplier": 5.0}
    if name.casefold() == "celestial rod":
        effects["active_after_catches"] = {"count": 15, "duration_seconds": 120, "luck_bonus": 100.0,
                                           "mutation_multiplier": 4.0}
        effects["notes"].append("Celestial XP reward is not modeled; its mutation multiplier is not listed in the catalog.")
    if name.casefold() == "lucid rod":
        effects["mutations"] = [{"name": "Lucid", "chance": 0.20, "multiplier": 3.5}]
        effects["conditional_mutation_chances"] = {"Lucid": {"condition": "clear", "chance": 0.30}}
        effects["lucid_clone"] = True
    if name.casefold() == "riptide rod":
        effects["riptide_tide"] = {"perfect_catches": 5, "buffed_catches": 5, "luck_bonus": 30.0,
                                    "lure_bonus": 35.0}
        effects["notes"].append("Perfect Catch is used as the simulator's proxy for Perfect Cast.")
    if name.casefold() == "challenger's rod":
        effects["progress_speed"] = 0.25
        effects["notes"].append("Chilled mutation odds are unspecified in the wiki and are not simulated.")
    if name.casefold() == "zeus rod":
        effects["mutations"] = [{"name": "Electric Shock", "chance": 0.9, "multiplier": 1.0},
                                {"name": "Charred", "chance": 0.1, "multiplier": 1.0}]
    if name.casefold() == "breeze caster":
        effects["conditional_mutation_chances"] = {"Gusty": {"condition": "windy", "chance": 0.70}}
        effects["fish_attraction"] = 0.004
    if name.casefold() == "duskwire":
        effects["progress_speed"] = 0.25
        effects["instant_fill_chance"] = 0.05
        effects["after_perfect"] = [{"name": "Chaotic", "chance": 0.97, "multiplier": 6.2},
                                    {"name": "Serene", "chance": 0.03, "multiplier": 8.5}]
    if name.casefold() == "the lost rod":
        effects["lost_mutation_window"] = {"catches": 2, "mutation": "Lost", "chance": 0.36}
    if name.casefold() == "black fairy":
        effects["soul_orbs"] = {"chance": 0.45, "count_min": 1, "count_max": 4,
                                "value_fraction": 0.25, "purgatorial_count": 4}
        effects["notes"].append("Soul-orb chance and value are local simulator approximations; mastery buffs are not modeled.")
    if name.casefold() == "vineweaver rod":
        effects["progress_speed"] += 0.10
        effects["notes"].append("The +10% forced-progress speed is approximated as +10% simulator progress speed.")
    if name.casefold() == "toxic spire rod":
        effects["toxic_spire"] = {"toxic_chance": 0.25, "mutation": "Toxic",
                                  "mutation_multiplier": 6.0, "progress_speed_bonus": 0.70}
    if name.casefold() == "verdant shear rod":
        effects["tree_bonus"] = {"chance": 0.20, "multiplier": 3.0}

    # Static weight and catch-value effects.
    larger = re.search(r"all fish (?:caught )?are\s+(\d+(?:\.\d+)?)%\s+(?:larger|bigger)", text, re.I)
    weight = re.search(r"\+\s*(\d+(?:\.\d+)?)%\s+(?:fish\s+)?weight", text, re.I)
    if larger:
        effects["weight_multiplier"] *= 1.0 + float(larger.group(1)) / 100.0
    if weight:
        effects["weight_multiplier"] *= 1.0 + float(weight.group(1)) / 100.0
    if name.casefold() == "halibut harpoon":
        # The structured Halibut rule defines this base bonus once; the prose
        # parser also finds it above, so avoid applying the same 20% twice.
        effects["weight_multiplier"] = 1.20
    bonus = re.search(r"(\d+(?:\.\d+)?)%\s+chance\s+of\s+(?:receiving|getting)\s+(\d+(?:\.\d+)?)%\s+of\s+(?:your\s+)?fish\s+value\s+as\s+(?:a\s+)?bonus", text, re.I)
    if bonus:
        effects["bonus_cash_chance"] = float(bonus.group(1)) / 100.0
        effects["bonus_cash_fraction"] = float(bonus.group(2)) / 100.0

    # Common direct stab proc. Other bespoke attack text is kept visible as an
    # unsupported note until its trigger can be represented faithfully.
    stab = re.search(r"(\d+(?:\.\d+)?)%\s+chance\s+per\s+fish\s+movement\s+to\s+stab\s+for\s+(\d+(?:\.\d+)?)%\s+progress", text, re.I)
    if stab:
        effects["movement_stab"] = {"chance": float(stab.group(1)) / 100.0,
                                     "amount": float(stab.group(2)) / 100.0}
    stun = re.search(r"(\d+(?:\.\d+)?)%\s+chance\s+to\s+stun\s+for\s+(\d+(?:\.\d+)?)\s*(seconds?|s)", text, re.I)
    if stun:
        effects["stun"] = {"chance": float(stun.group(1)) / 100.0, "duration": float(stun.group(2))}

    # Leave unrecognized prose explicit rather than implying it was learned.
    if re.search(r"perfect|streak|weather|daytime|night|temperature|below y|above y|crate|bait|friend|spawn|slash|stun|luck|xp|instant|coinfall|tree|bonus|gift|second bar|charge|timer|scylla|relic|bestiary|clone|season", text, re.I):
        effects["notes"].append("Some conditional, progression, or special-event clauses need a dedicated simulator rule.")
    has_runtime_effect = any((
        bool(effects["mutations"]), bool(effects["progress_speed"]), bool(effects["conditional_progress_speed"]),
        bool(effects["periodic_progress"]), effects["weight_multiplier"] != 1.0,
        bool(effects["bonus_cash_chance"]), bool(effects["instant_fill_chance"]), bool(effects["forced_progress"]),
        bool(effects["tree_bonus"]), bool(effects["after_perfect"]), bool(effects["perfect_luck_stack"]),
        bool(effects["active_after_catches"]), bool(effects.get("harpoon_volley")), bool(effects.get("movement_stab")),
        bool(effects.get("bonus_catch_cycle")), bool(effects.get("blaze_stages")), bool(effects.get("day_night_progress")),
        bool(effects.get("conditional_mutation_chances")), bool(effects.get("fish_attraction")), bool(effects.get("stun")),
        bool(effects.get("riptide_tide")), bool(effects.get("lucid_clone")), bool(effects.get("ignores_time_preference")),
        bool(effects.get("initial_progress")), bool(effects.get("input_charge")), bool(effects.get("multi_catch")),
        bool(effects.get("royal_escort")), bool(effects.get("meg_cycle")), bool(effects.get("cash_swing")),
        bool(effects.get("lost_mutation_window")), bool(effects.get("soul_orbs")),
        bool(effects.get("toxin_stacks")), bool(effects.get("thunder_charge")),
    ))
    if not has_runtime_effect:
        effects["notes"].append("No executable rule is available for this passive in the current catch-bar simulator.")
    return effects


def modeled_effect_summary(effects: dict[str, Any]) -> list[str]:
    summary = []
    if effects["mutations"]:
        summary.append(f"{len(effects['mutations'])} mutation roll(s)")
    if effects["progress_speed"]:
        summary.append(f"+{effects['progress_speed']:.0%} progress speed")
    if effects["periodic_progress"]:
        summary.append(f"{len(effects['periodic_progress'])} timed progress effect(s)")
    if effects["weight_multiplier"] != 1.0:
        summary.append(f"{effects['weight_multiplier']:.2g}x fish weight")
    if effects["bonus_cash_chance"]:
        summary.append("bonus sale value proc")
    if effects.get("movement_stab"):
        summary.append("movement stab proc")
    if effects.get("forced_progress"):
        summary.append("ramping forced progress")
    if effects.get("instant_fill_chance"):
        summary.append("instant progress proc")
    if effects.get("conditional_progress_speed"):
        summary.append("conditional progress speed")
    if effects.get("tree_bonus"):
        summary.append("tree bonus value proc")
    if effects.get("after_perfect"):
        summary.append("perfect-catch mutation proc")
    if effects.get("harpoon_volley"):
        summary.append("harpoon volleys and weight bonus")
    if effects.get("falling_collectibles"):
        summary.append("visible falling " + effects["falling_collectibles"].get("label", "passive objects"))
    if effects.get("blaze_stages"):
        summary.append("perfect-catch Blaze stages")
    if effects.get("day_night_progress"):
        summary.append("day/night modifiers")
    if effects.get("bonus_catch_cycle"):
        summary.append("periodic extra fish")
    if effects.get("riptide_tide"):
        summary.append("perfect-catch Tide meter")
    if effects.get("lucid_clone"):
        summary.append("Lucid duplication")
    if effects.get("initial_progress"):
        summary.append("starting progress beam")
    if effects.get("input_charge"):
        summary.append("hold/release charge meter")
    if effects.get("multi_catch"):
        summary.append(f"{effects['multi_catch']} simultaneous catches")
    if effects.get("royal_escort"):
        summary.append("timed Royal Escort buff")
    if effects.get("meg_cycle"):
        summary.append("perfect-catch Meg cycle")
    if effects.get("cash_swing"):
        summary.append("bonus/penalty cash roll")
    if effects.get("toxin_stacks"):
        summary.append("stacking toxin/fungus mechanics")
    if effects.get("thunder_charge"):
        summary.append("Thundermaul charge/lightning")
    if effects.get("ignores_time_preference"):
        summary.append("time-preference luck penalty removed")
    if effects.get("perfect_luck_stack"):
        summary.append("perfect-catch luck stacks")
    if effects.get("fish_attraction"):
        summary.append("fish drift toward bar")
    if effects.get("astral_pool"):
        summary.append("Astral pool charge")
    if effects.get("active_after_catches"):
        summary.append("catch-count buff")
    return summary
