"""What movers did after the scan, broken down by what was known about them that morning, and how sure that is.

This describes the past. It is not a forecast, and nothing here was tested as one: with many groups, some will look
special by chance. Every range therefore treats a day as one observation, because the movers of one day move together.
"""

import sqlite3
from typing import Literal

from fastapi import APIRouter, HTTPException

import movers
import intraday
import outcomes
from gap_history import PRICES, SIZES, price_group, size_group
from ranges import middle

RARE = 5  # movers below which a kind of event is not shown alone
OVERLAP = {"open": 1, "close": 1, "next": 2, "week": 5}  # trading days that a move reaches into
router = APIRouter(prefix="/api/patterns")


# ---------- the groups ----------

NOTHING, OTHER = "No event found", "Other events"


def _news(r: dict) -> str | None:
    if r["news"] == "event":
        return (r["category"] or "other").capitalize()
    return NOTHING if r["news"] == "none" else None


def _market(r: dict) -> str | None:
    return None if r.get("market") is None else "Market rose" if r["market"] > 0 else "Market fell"


BY = {
    "direction": (lambda r: "Gapped up" if r["gap"] > 0 else "Gapped down", ["Gapped up", "Gapped down"]),
    "price": (lambda r: price_group(r["price"]), PRICES),
    "size": (lambda r: size_group(abs(r["gap"])), SIZES),
    "news": (_news, None),  # the kinds of event there are, the most frequent first
    "market": (_market, ["Market rose", "Market fell"]),
}


def summary(name: str, rows: list[dict], until: str) -> dict:
    known = [(r[until], r["day"]) for r in rows if r[until] is not None]
    values, days = [v for v, _ in known], [d for _, d in known]
    move, low, high = middle(values, days, block=OVERLAP[until])
    return {
        "name": name, "movers": len(known), "days": len(set(days)), "move": move, "low": low, "high": high,
        "rose": sum(v > 0 for v in values) / len(values) if values else None}


def breakdown(rows: list[dict], by: str, until: str) -> list[dict]:
    """One line per group. A mover without the property asked about is in none."""
    group_of, names = BY[by]
    groups = {}
    for r in rows:
        if (name := group_of(r)) is not None:
            groups.setdefault(name, []).append(r)
    if names is None:
        for name in [n for n in groups if n != NOTHING and (len(groups[n]) < RARE or n == "Other")]:
            groups.setdefault(OTHER, []).extend(groups.pop(name))
        names = sorted(groups, key=lambda n: (n == NOTHING, n == OTHER, -len(groups[n]), n))
    return [summary(name, groups.get(name, []), until) for name in names]


# ---------- the page ----------

def rows() -> list[dict]:
    """Every mover with its outcome, and how the market went from the open to the close of its day."""
    market = {day: (bars[-1][4] / bars[0][1] - 1) * 100 for (day, symbol), bars in intraday.saved().items() if symbol == intraday.CONTROL}
    return [{**r, "market": market.get(r["day"])} for r in outcomes.rows()]


@router.get("")
def show(
    by: Literal["direction", "price", "size", "news", "market"] = "price",
    until: Literal["open", "close", "next", "week"] = "close",
    direction: Literal["both", "up", "down"] = "both",
    rebuilt: bool = True,
):
    movers.ready()
    try:
        chosen = [
            r for r in rows()
            if (rebuilt or not r["rebuilt"]) and (direction == "both" or (r["gap"] > 0) == (direction == "up"))]
        whole, groups = summary("All of these", chosen, until), breakdown(chosen, by, until)
        return {
            "groups": groups, "all": whole, "days": whole["days"], "enough": outcomes.ENOUGH,
            "without": whole["movers"] - sum(g["movers"] for g in groups)}  # movers that are in no group
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise HTTPException(500, movers.UNREADABLE) from exc
