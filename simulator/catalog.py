"""Load the locally maintained rod catalog."""

from __future__ import annotations

import json
from pathlib import Path

from simulator.environment import Rod
from simulator.passives import effects_for_rod

CATALOG_PATH = Path(__file__).with_name("rods.json")


def load_rods() -> list[Rod]:
    """Load all rod entries, including entries with incomplete passive data."""
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    rods = [Rod(**{**row, "passive_effects": effects_for_rod(row["name"], row.get("passive", ""), row.get("passive_status", "unverified"))})
            for row in payload["rods"]]
    if not any(rod.name.casefold() == "astralhook rod" for rod in rods):
        rods.append(Rod(
            name="Astralhook Rod", lure_speed=100, luck=200, control=0.2, resilience=20,
            max_weight_kg=None,
            passive="+15% Progress Speed; Falling Star every 1.2–2.4 seconds adds +15% progress; after 15 catches, Enchanted Pool lasts 45 seconds and applies Astral (3×) at 75–100%; perfect cast followed by perfect catch has a 10% chance to grant an undiscovered bestiary fish with Stardust (4×).",
            passive_status="documented",
            wiki_description="A level 2500 rod with starfall progress and Enchanted Pool effects.",
            source_url="https://fisch.wiki/wiki/astralhook-rod/",
            passive_source_url="https://fisch.wiki/wiki/astralhook-rod/",
            source_note="Added from the Fisch Wiki Astralhook Rod page; its perfect-cast bestiary reward is not represented in the one-fish simulator.",
            passive_effects=effects_for_rod("Astralhook Rod", "+15% Progress Speed; Falling Star every 1.2–2.4 seconds adds +15% progress", "documented"),
        ))
    return rods


def find_rod(name: str) -> Rod:
    query = name.casefold().strip()
    for rod in load_rods():
        if rod.name.casefold() == query:
            return rod
    raise KeyError(f"Unknown rod: {name}")
