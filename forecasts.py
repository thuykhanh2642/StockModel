"""A record of every forecast, written before its outcome is known and never changed afterwards.

This is the only test nobody can tune to. Each row is one forecast of one close:
- evening: made after the last close and before the next open
- premarket, open: the range redrawn around a price from that morning
- direction: the model's chance of a rise, made on the same terms as the evening range

Moves are kept as shares of the last close, so a later stock split does not spoil them.
"""

import csv
import threading
from datetime import datetime
from datetime import time as clock
from pathlib import Path

import pandas as pd

from retrivingStock import close_times, follows, next_session

LOG = Path(__file__).resolve().parent / "Forecasts" / "log.csv"
COLUMNS = ["made_at", "symbol", "after", "kind", "close", "price", "low", "high", "chance_up", "due", "widened", "version"]
VERSION = 2  # raise when a forecast's method changes, so records are not mixed
KINDS = ("evening", "direction", "premarket", "open")
OPENS = clock(9, 30)
ENOUGH = 60  # forecasts before a share inside means much
_lock = threading.Lock()


def read() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(LOG, dtype={"symbol": str, "after": str, "kind": str})
    # The page and the scheduled run can record at the same moment: the first row stands.
    return log.drop_duplicates(["symbol", "after", "kind"], ignore_index=True)


def in_time(kind: str, after: str, now: datetime) -> bool:
    """Only a forecast made before the outcome could be known may be recorded."""
    session = next_session(pd.Timestamp(after))
    ends = close_times([session])[0].time() if kind == "open" else OPENS  # that close, or the open before it
    return now < datetime.combine(session.date(), ends, tzinfo=now.tzinfo)


def add(rows: list[dict], now: datetime) -> int:
    """Append new forecasts. The first one of each kind for a close stands: later ones are ignored."""
    with _lock:
        seen = {tuple(k) for k in read()[["symbol", "after", "kind"]].itertuples(index=False)}
        fresh = []
        for row in rows:
            key = (row["symbol"], row["after"], row["kind"])
            if key not in seen and in_time(row["kind"], row["after"], now):
                seen.add(key)
                fresh.append({**row, "made_at": now.isoformat(timespec="seconds"), "version": VERSION})
        if fresh:
            LOG.parent.mkdir(exist_ok=True)
            new = not LOG.exists()
            with LOG.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerows(fresh)
        return len(fresh)


def evening_row(symbol: str, close: float, forecast: dict) -> dict:
    return {
        "symbol": symbol, "after": forecast["after"], "kind": "evening", "close": close, "price": close,
        "low": round(forecast["low"] / close - 1, 6), "high": round(forecast["high"] / close - 1, 6),
        "due": forecast["earnings"]["due"], "widened": forecast["widened"],
    }


def morning_row(symbol: str, close: float, reading: dict, forecast: dict) -> dict:
    grown = 1 + reading["gap"]
    return {
        "symbol": symbol, "after": forecast["after"], "kind": reading["kind"], "close": close, "price": reading["price"],
        "low": round(grown * (1 - forecast["move"]) - 1, 6), "high": round(grown * (1 + forecast["move"]) - 1, 6),
    }


def direction_row(symbol: str, close: float, after: str, chance: float) -> dict:
    return {"symbol": symbol, "after": after, "kind": "direction", "close": close, "price": close, "chance_up": chance}


def scored(prices) -> pd.DataFrame:
    """Every recorded forecast whose close is now known. prices(symbol) gives the saved history."""
    log = read()
    if log.empty:
        return log.assign(move=[], hit=[])
    parts = []
    for symbol, rows in log.groupby("symbol"):
        df = prices(symbol)
        if df is None:
            continue
        move = (df["Close"].shift(-1) / df["Close"] - 1).where(follows(df["Date"]))
        move.index = df["Date"].dt.strftime("%Y-%m-%d")
        parts.append(rows.assign(move=rows["after"].map(move)))
    if not parts:
        return log.head(0).assign(move=[], hit=[])
    done = pd.concat(parts).dropna(subset=["move"])
    ranged = done["kind"] != "direction"
    inside = (done["move"] >= done["low"].astype(float)) & (done["move"] <= done["high"].astype(float))
    right = (done["chance_up"].astype(float) > 0.5) == (done["move"] > 0)
    return done.assign(hit=inside.where(ranged, right).astype(bool))


def scorecard(prices, symbol: str | None = None) -> dict:
    """How recorded forecasts did, by kind, for every stock and for one."""
    log, done = read(), scored(prices)
    card = {}
    for kind in KINDS:
        rows, waiting = done[done["kind"] == kind], int((log["kind"] == kind).sum())
        entry = {"recorded": waiting, "scored": len(rows), "hits": int(rows["hit"].sum())}
        if kind == "direction" and len(rows):
            entry["rises"] = int((rows["move"] > 0).sum())  # what always saying "up" would have got right
        if symbol:
            own = rows[rows["symbol"] == symbol]
            entry["own"] = {"scored": len(own), "hits": int(own["hit"].sum())}
        card[kind] = entry
    return {"since": None if log.empty else str(log["made_at"].min())[:10], "enough": ENOUGH, "kinds": card}
