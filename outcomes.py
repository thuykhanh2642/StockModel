"""What each premarket mover did next: at the open, at the close, and one and five trading days later.

    python outcomes.py      looks up what is still missing; the scheduled recorder does the same

This describes the past. It is not a forecast, and nothing here was tested as one.

A mover counts once a day, at the last price a scan saw before the open. Every move is kept as a share of the close
before that day, so a stock split later on cannot spoil it. Prices come from Yahoo, only for days that are over, and a
recorded one is never changed. The movers and their news stay in the screener's own history: delete a scan there and
its movers leave this page too.
"""

import sqlite3
import statistics
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime
from datetime import time as clock

import pandas as pd
import yfinance as yf
from fastapi import APIRouter, Header, HTTPException

import movers  # puts the screener's code within reach
import retrivingStock

OPENS = clock(9, 30)
AHEAD = {"close": 0, "next": 1, "week": 5}  # trading days after the scan's own
FIELDS = ("open", "high", "low", "close", "next", "week")
GIVE_UP = 15  # trading days after which a stock Yahoo has no prices for is no longer asked about
SAME_CLOSE = 0.02  # how far Yahoo's last close may be from the one the scan saw
CONTROL = "SPY"  # asked for every time: without it, the download itself failed
ENOUGH = 40  # days with movers before a pattern means much: movers of one day move together

router = APIRouter(prefix="/api/outcomes")


# ---------- the movers ----------

def seen() -> list[dict]:
    """Every saved mover, once per day, newest day first and then by size of gap."""
    from market_screener import storage
    from market_screener.diagnostics import NEW_YORK

    found, news = {}, {}
    for scan_id, quote, analysis in storage.all_candidates():
        at = quote.get("premarket_time")
        if not at or not quote.get("premarket_price") or not quote.get("previous_close"):
            continue
        at = datetime.fromisoformat(at).astimezone(NEW_YORK)
        if at.time() >= OPENS or movers.doubtful_change(quote) is not None:
            continue
        key = (f"{at:%Y-%m-%d}", quote["symbol"])
        outcome = (analysis or {}).get("outcome")
        if outcome in ("Documented event", "No verified catalyst found"):
            category = analysis.get("category")
            news[key] = ("event", category.replace("_", " ")) if outcome == "Documented event" else ("none", None)
        if key not in found or at >= found[key]["at"]:
            found[key] = {
                "day": key[0], "symbol": key[1], "at": at, "scan_id": scan_id,
                "name": movers.company_name(key[1], quote.get("name") or ""),
                "price": quote["premarket_price"], "before": quote["previous_close"],
                "gap": (quote["premarket_price"] / quote["previous_close"] - 1) * 100,
            }
    for key, item in found.items():
        item["news"], item["category"] = news.get(key, ("unknown", None))
    return sorted(found.values(), key=lambda m: (m["day"], abs(m["gap"])), reverse=True)


# ---------- the record ----------

def _db() -> closing:
    from market_screener.settings import data_directory

    folder = data_directory()
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "outcomes.sqlite3")
    connection.row_factory = sqlite3.Row
    connection.execute(
        "CREATE TABLE IF NOT EXISTS outcomes (day TEXT, symbol TEXT, checked TEXT NOT NULL, problem TEXT, "
        "open REAL, high REAL, low REAL, close REAL, next REAL, week REAL, PRIMARY KEY (day, symbol))")
    return closing(connection)


def recorded() -> dict[tuple[str, str], dict]:
    with _db() as connection:
        return {(r["day"], r["symbol"]): dict(r) for r in connection.execute("SELECT * FROM outcomes")}


def calendar(days: Iterable[str], latest: pd.Timestamp) -> pd.DatetimeIndex:
    """Trading days from before the first mover to the latest finished one."""
    first = min(map(pd.Timestamp, days), default=latest)
    return retrivingStock.sessions(min(first, latest) - pd.Timedelta(days=10), latest)


def due(found: list[dict], known: dict, latest: pd.Timestamp) -> list[dict]:
    """The movers with a price still to come that could be on Yahoo by now."""
    sessions, waiting = calendar((m["day"] for m in found), latest), []
    for mover in found:
        day = pd.Timestamp(mover["day"])
        if day not in sessions:
            continue  # today, or a day without trading
        age = len(sessions) - 1 - sessions.get_loc(day)
        row = known.get((mover["day"], mover["symbol"]))
        if row is None:
            waiting.append(mover)
        elif row["checked"] < f"{latest:%Y-%m-%d}" and age <= GIVE_UP and row["week"] is None:
            if any(row[field] is None and ahead <= age for field, ahead in AHEAD.items()):
                waiting.append(mover)
    return waiting


def fetch(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Daily prices and splits, end day included. A stock Yahoo does not know is left out."""
    with retrivingStock.YAHOO:
        table = yf.download(
            symbols, start=f"{start:%Y-%m-%d}", end=f"{end + pd.Timedelta(days=1):%Y-%m-%d}",
            auto_adjust=False, actions=True, progress=False, group_by="ticker")
    found = {}
    for symbol in symbols if table is not None and len(table) else []:
        if symbol in table.columns.get_level_values(0):
            df = table[symbol].dropna(subset=["Open", "High", "Low", "Close"])
            if len(df):
                found[symbol] = df[~df.index.duplicated(keep=False)]
    return found


def follow(mover: dict, df: pd.DataFrame | None, sessions: pd.DatetimeIndex) -> tuple[dict, str | None]:
    """The mover's moves since the close before its day, as far as they are known, and what is wrong if anything."""
    at = sessions.get_loc(pd.Timestamp(mover["day"]))
    before, day = sessions[at - 1], sessions[at]
    if df is None or before not in df.index or day not in df.index:
        return {}, None
    base = float(df.at[before, "Close"])
    # Yahoo rewrites old prices when a stock splits. Only splits after that day separate its close from the scan's.
    splits = df["Stock Splits"][df.index > day] if "Stock Splits" in df else pd.Series(dtype=float)
    since = float(splits[splits > 0].prod())
    if base <= 0 or abs(mover["before"] / (base * since) - 1) > SAME_CLOSE:
        return {}, "Prices do not match"
    moves = {k: float(df.at[day, k.capitalize()]) / base - 1 for k in ("open", "high", "low", "close")}
    for field in ("next", "week"):
        if at + AHEAD[field] < len(sessions) and (later := sessions[at + AHEAD[field]]) in df.index:
            moves[field] = float(df.at[later, "Close"]) / base - 1
    return moves, None


def record() -> int:
    """Look up what is still missing. Returns how many movers got a new price."""
    movers.ready()
    latest, found, known = retrivingStock.latest_session(), seen(), recorded()
    waiting = due(found, known, latest)
    if not waiting:
        return 0
    sessions = calendar((m["day"] for m in found), latest)
    first = min(pd.Timestamp(m["day"]) for m in waiting) - pd.Timedelta(days=10)
    prices = fetch([*sorted({m["symbol"] for m in waiting} - {CONTROL}), CONTROL], first, latest)
    if CONTROL not in prices:
        raise ConnectionError("Yahoo returned no prices")
    updated = 0
    with _db() as connection, connection:
        for mover in waiting:
            key = (mover["day"], mover["symbol"])
            moves, problem = follow(mover, prices.get(mover["symbol"]), sessions)
            old = known.get(key) or {}
            updated += any(old.get(field) is None for field in moves)
            connection.execute(
                "INSERT INTO outcomes (day, symbol, checked, problem, open, high, low, close, next, week) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (day, symbol) DO UPDATE SET "
                "checked = excluded.checked, problem = excluded.problem, "
                + ", ".join(f"{f} = COALESCE({f}, excluded.{f})" for f in FIELDS),  # the first price stands
                (*key, f"{latest:%Y-%m-%d}", problem, *(moves.get(f) for f in FIELDS)))
    return updated


# ---------- what the page shows ----------

def rows() -> list[dict]:
    """Every mover with its moves from the price in the scan, in percent."""
    found, known, latest = seen(), recorded(), retrivingStock.latest_session()
    sessions, shown = calendar((m["day"] for m in found), latest), []
    for mover in found:
        row = known.get((mover["day"], mover["symbol"])) or {}
        start = 1 + mover["gap"] / 100
        moves = {f: None if row.get(f) is None else ((1 + row[f]) / start - 1) * 100 for f in FIELDS}
        problem = row.get("problem")
        if row and row["close"] is None and not problem and len(sessions[sessions > mover["day"]]) > GIVE_UP:
            problem = "No prices on Yahoo"
        shown.append({
            **{k: mover[k] for k in ("day", "symbol", "name", "scan_id", "price", "news", "category")},
            "gap": round(mover["gap"], 4), "time": f"{mover['at']:%H:%M}", **moves,
            "ended": ending(mover["gap"], row.get("close")), "problem": problem,
        })
    return shown


def ending(gap: float, close: float | None) -> str | None:
    """How the day ended: at least as far as the gap, between it and the last close, or past the last close."""
    if close is None:
        return None
    reached, needed = (close, gap / 100) if gap > 0 else (-close, -gap / 100)
    return "further" if reached >= needed - 1e-9 else "partly" if reached >= 0 else "reversed"


GROUPS = (
    ("All movers", lambda r: True),
    ("Gapped up", lambda r: r["gap"] > 0),
    ("Gapped down", lambda r: r["gap"] < 0),
    ("With a documented event", lambda r: r["news"] == "event"),
    ("No event found", lambda r: r["news"] == "none"),
    ("Not written up", lambda r: r["news"] == "unknown"),
)


def groups(shown: list[dict]) -> list[dict]:
    """Counts of how days ended, and the middle move from the scan's price.

    Moves keep their own sign: turned to follow the gap, a fall in every group would cancel out and be missed.
    """
    done = [r for r in shown if r["ended"]]

    def middle(chosen, field):
        values = [r[field] for r in chosen if r[field] is not None]
        return statistics.median(values) if values else None

    table = []
    for name, belongs in GROUPS:
        chosen = [r for r in done if belongs(r)]
        table.append({
            "name": name, "movers": len(chosen), "days": len({r["day"] for r in chosen}),
            **{e: sum(r["ended"] == e for r in chosen) for e in ("further", "partly", "reversed")},
            **{f: middle(chosen, f) for f in ("open", "close", "next", "week")},
        })
    return table


def page() -> dict:
    from market_screener import storage

    shown, found, scans = rows(), seen(), storage.recent_scans(limit=100_000)
    now, missed = movers.new_york_now(), movers.missed_days(scans)
    scanned = {d for d in movers.scanned_days(scans) if retrivingStock.is_session(pd.Timestamp(d))}
    return {
        "rows": shown, "groups": groups(shown), "enough": ENOUGH,
        "days": len({r["day"] for r in shown if r["ended"]}),
        "due": bool(due(found, recorded(), retrivingStock.latest_session())),
        "scanned": {"days": len(scanned), "of": len(scanned | set(missed)), "missed": missed},
        "since": min(scanned, default=None), "today": f"{now:%Y-%m-%d}",
    }


@router.get("")
def show():
    movers.ready()
    try:
        return page()
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise HTTPException(500, movers.UNREADABLE) from exc


@router.post("")
def update(x_stockmodel: str | None = Header(default=None)):
    """Look up the missing prices, then show everything."""
    movers.local_page(x_stockmodel)
    try:
        record()
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        if isinstance(exc, ConnectionError):
            raise HTTPException(502, "Yahoo's prices could not be read. Try again in a few minutes.") from exc
        raise HTTPException(500, movers.UNREADABLE) from exc
    return show()


if __name__ == "__main__":
    print(f"{record()} movers followed up, {sum(r['ended'] is not None for r in rows())} of {len(rows())} have a finished day")
