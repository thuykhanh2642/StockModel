"""What followed gaps like a mover's since 2016. The table is made by research/gap_history_table.py; no model is involved."""

import json
from functools import cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "DATA" / "gap_history.json"
FEWEST = 100  # movers before a group is shown
CHEAPEST = 1  # the table holds no stock under $1


def _bands(edges, names):
    """The name of the band a number falls in. A number on an edge belongs to the band above it."""
    return lambda x: names[int(np.searchsorted(edges, x, side="right"))]


PRICES = ["Under $2", "$2 to $5", "$5 to $10", "$10 to $25", "$25 and up"]
SIZES = ["5% to 10%", "10% to 20%", "20% to 50%", "50% and up"]
price_group, size_group = _bands([2, 5, 10, 25], PRICES), _bands([10, 20, 50], SIZES)


@cache
def groups() -> dict[tuple[str, str, str], dict]:
    try:
        table = json.loads(FILE.read_text("utf-8"))
        return {(g["price"], g["size"], g["way"]): {**g, "first": table["first"], "last": table["last"]} for g in table["groups"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}  # the page works without it


def like(price: float | None, gap: float | None) -> dict | None:
    """The group of a mover with this price and gap in percent. None if there is no gap to speak of, or too few cases."""
    if not price or price < CHEAPEST or gap is None or abs(gap) < 5 - 1e-9:
        return None
    found = groups().get((price_group(price), size_group(abs(gap)), "up" if gap > 0 else "down"))
    return found if found and found["movers"] >= FEWEST and found["low"] is not None else None
