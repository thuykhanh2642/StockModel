"""What is missing or odd in the record of the movers, and what can still be done about it."""

import math
import sqlite3

import pandas as pd
from fastapi import APIRouter, HTTPException

import intraday
import movers
import outcomes
import rebuild
import retrivingStock

SPLITS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50)
router = APIRouter(prefix="/api/health")


def odd_gap(gap: float, row: dict) -> str | None:
    """Why the gap of a mover deserves a look, if it does. Tried on 853 movers: 5 were gone at the open, 3 were like a split."""
    moved = gap / 100
    if row["open"] is not None and abs(moved) >= 0.2 and row["open"] / moved < 0.35:
        return "The gap was mostly gone at the open, so it may rest on a few odd trades."
    if row["close"] is None or row["next"] is None:
        return None
    size = abs(math.log(1 + moved))
    ratio = next((n for n in SPLITS if abs(size - math.log(n)) < 0.05), None)
    if ratio and all(abs((1 + row[k]) / (1 + moved) - 1) < 0.12 for k in ("close", "next")):
        return f"The price stayed at about {'' if moved > 0 else '1/'}{ratio}{' times' if moved > 0 else ' of'} the old one, like a split that Yahoo does not list."
    return None


def page() -> dict:
    from market_screener import storage

    found, latest = outcomes.seen(), retrivingStock.latest_session()
    known = outcomes.known_of(found)
    sessions = outcomes.calendar((m["day"] for m in found), latest)
    today = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}")
    kept = lambda day: today - pd.Timestamp(day) <= pd.Timedelta(days=rebuild.KEPT_DAYS)  # noqa: E731

    shown = outcomes.coverage(storage.recent_scans(limit=100_000))
    mornings = {
        "of": shown["of"], "scanned": shown["days"], "rebuilt": len(shown["rebuilt"]),
        "missing": [{"day": d, "can": kept(d)} for d in shown["missed"]]}

    complete, waiting, missing, gaps = 0, 0, [], []
    for m in found:
        day, row = pd.Timestamp(m["day"]), known.get((m["day"], m["symbol"]))
        age = len(sessions) - 1 - sessions.get_loc(day) if day in sessions else -1
        lacks = [f for f, ahead in outcomes.AHEAD.items() if ahead <= age and (row is None or row[f] is None)]
        if lacks:
            missing.append({
                "day": m["day"], "symbol": m["symbol"], "fields": lacks,
                "why": (row or {}).get("problem") or "No trades, or no prices on Yahoo", "over": bool(row and outcomes.given_up(m["day"], row, sessions))})
        elif age < outcomes.AHEAD["week"]:
            waiting += 1
        else:
            complete += 1
        if row and (why := odd_gap(m["gap"], row)):
            gaps.append({"day": m["day"], "symbol": m["symbol"], "gap": round(m["gap"], 1), "why": why})
    missing.sort(key=lambda x: (x["day"], x["symbol"]))

    days = intraday.saved()
    over = [m for m in found if pd.Timestamp(m["day"]) in sessions]
    lacking = sorted((m["day"], m["symbol"]) for m in over if (m["day"], m["symbol"]) not in days)
    five = {
        "movers": len(over), "saved": len(over) - len(lacking),
        "missing": [{
            "day": d, "symbol": s, "until": f"{pd.Timestamp(d) + pd.Timedelta(days=rebuild.KEPT_DAYS):%Y-%m-%d}" if kept(d) else None} for d, s in lacking]}
    return {
        "fine": not (mornings["missing"] or missing or lacking), "mornings": mornings,
        "outcomes": {"movers": len(found), "complete": complete, "waiting": waiting, "missing": missing}, "intraday": five, "gaps": gaps}


@router.get("")
def show():
    movers.ready()
    try:
        return page()
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise HTTPException(500, movers.UNREADABLE) from exc
