"""Load the locally maintained rod catalog."""

from __future__ import annotations

import json
from pathlib import Path

from simulator.environment import Rod

CATALOG_PATH = Path(__file__).with_name("rods.json")


def load_rods() -> list[Rod]:
    """Load all rod entries, including entries with incomplete passive data."""
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return [Rod(**row) for row in payload["rods"]]


def find_rod(name: str) -> Rod:
    query = name.casefold().strip()
    for rod in load_rods():
        if rod.name.casefold() == query:
            return rod
    raise KeyError(f"Unknown rod: {name}")
