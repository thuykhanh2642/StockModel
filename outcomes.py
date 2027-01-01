"""What each premarket mover did next: at the open, at the close, and one and five trading days later.

    python outcomes.py      looks up what is still missing; the scheduled recorder does the same

This describes the past. It is not a forecast, and nothing here was tested as one.

A mover counts once a day, at the last price a scan saw before the open. Every move is kept as a share of the close
before that day, so a stock split later on cannot spoil it. Prices come from Yahoo, only for days that are over, and a
recorded one is never changed. The movers and their news stay in the screener's own history: delete a scan there and
its movers leave this page too.

A morning without a scan can be rebuilt from Yahoo's 5-minute prices (rebuild.py). Those movers are kept here, marked as
rebuilt and without news. A real scan of the same morning always takes their place.
"""

import itertools
import json
import sqlite3
import statistics
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime
from datetime import time as clock

import pandas as pd
from fastapi import APIRouter, Header, HTTPException

import movers  # puts the screener's code within reach
import retrivingStock

OPENS = clock(9, 30)
AHEAD = {"close": 0, "next": 1, "week": 5}  # trading days after the scan's own
FIELDS = ("open", "high", "low", "close", "next", "week")
GIVE_UP = 15  # trading days for which a missing price is asked about again, from the first try on
PRICES = retrivingStock.PRICES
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
        item["rebuilt"] = False
    real = movers.scanned_days(storage.recent_scans(limit=100_000))
    for item in rebuilt():
        if item["day"] not in real:
            found[item["day"], item["symbol"]] = item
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
    # Added 31 Dec 2026: the day of the first try, and the last close that the scan compared with.
    there = [column["name"] for column in connection.execute("PRAGMA table_info(outcomes)")]
    for name, kind in (("first", "TEXT"), ("reference", "REAL")):
        if name not in there:
            connection.execute(f"ALTER TABLE outcomes ADD COLUMN {name} {kind}")
    connection.execute("CREATE TABLE IF NOT EXISTS rebuilt_days (day TEXT PRIMARY KEY)")
    connection.execute("CREATE TABLE IF NOT EXISTS rebuilt_filters (day TEXT PRIMARY KEY, filters TEXT NOT NULL)")  # none for the days rebuilt before 1 Jan 2027
    connection.execute(
        "CREATE TABLE IF NOT EXISTS rebuilt (day TEXT, symbol TEXT, name TEXT, at TEXT, price REAL, before REAL, "
        "gap REAL, PRIMARY KEY (day, symbol))")
    return closing(connection)


def rebuilt_days() -> set[str]:
    with _db() as connection:
        return {day for (day,) in map(tuple, connection.execute("SELECT day FROM rebuilt_days"))}


def rebuilt_filters() -> dict[str, dict]:
    """The screening settings each morning was rebuilt with, as a scan keeps its own."""
    with _db() as connection:
        return {day: json.loads(filters) for day, filters in map(tuple, connection.execute("SELECT day, filters FROM rebuilt_filters"))}


def rebuilt() -> list[dict]:
    with _db() as connection:
        saved = [dict(r) for r in connection.execute("SELECT * FROM rebuilt")]
    return [
        {**r, "at": datetime.fromisoformat(r["at"]), "name": movers.company_name(r["symbol"], r["name"]), "scan_id": None,
         "news": "rebuilt", "category": None, "rebuilt": True}
        for r in saved]


def save_rebuilt(day: str, found: list[dict], filters: dict | None = None) -> None:
    """Keep the movers of a rebuilt morning. The first version of a day stands."""
    with _db() as connection, connection:
        if connection.execute("INSERT OR IGNORE INTO rebuilt_days VALUES (?)", (day,)).rowcount:
            connection.executemany(
                "INSERT INTO rebuilt VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(day, m["symbol"], m["name"], m["at"].isoformat(), m["price"], m["before"], m["gap"]) for m in found])
            if filters:
                connection.execute("INSERT OR REPLACE INTO rebuilt_filters VALUES (?, ?)", (day, json.dumps(filters)))


def recorded() -> dict[tuple[str, str], dict]:
    with _db() as connection:
        return {(r["day"], r["symbol"]): dict(r) for r in connection.execute("SELECT * FROM outcomes")}


def known_of(found: list[dict]) -> dict[tuple[str, str], dict]:
    """What is recorded of these movers. An outcome measured from another last close than the mover's does not count."""
    known, fitting = recorded(), {}
    for mover in found:
        row = known.get((mover["day"], mover["symbol"]))
        if row and (row["reference"] is None or abs(row["reference"] / mover["before"] - 1) <= SAME_CLOSE):
            fitting[mover["day"], mover["symbol"]] = row
    return fitting


def calendar(days: Iterable[str], latest: pd.Timestamp) -> pd.DatetimeIndex:
    """Trading days from before the first mover to the latest finished one."""
    first = min(map(pd.Timestamp, days), default=latest)
    return retrivingStock.sessions(min(first, latest) - pd.Timedelta(days=10), latest)


def given_up(day: str, row: dict, sessions: pd.DatetimeIndex) -> bool:
    """A rebuilt morning can be weeks old at the first try, and gets as many days of retries as a new one."""
    return (sessions > max(pd.Timestamp(day), pd.Timestamp(row["first"] or day))).sum() > GIVE_UP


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
        elif row["checked"] < f"{latest:%Y-%m-%d}" and any(row[field] is None and ahead <= age for field, ahead in AHEAD.items()):
            if not given_up(mover["day"], row, sessions):
                waiting.append(mover)
    return waiting


def fetch(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Daily prices and splits, end day included, and the stocks whose request failed. One Yahoo has nothing for is in neither."""
    found, failed = retrivingStock.download_many(
        symbols, start=f"{start:%Y-%m-%d}", end=f"{end + pd.Timedelta(days=1):%Y-%m-%d}", actions=True)
    empty = [s for s, df in found.items() if not len(df.dropna(subset=PRICES))]
    return {s: df for s, df in found.items() if s not in empty}, failed + empty


def restore(df: pd.DataFrame, day: pd.Timestamp, close: float, reference: float) -> tuple[float, pd.DatetimeIndex, float] | None:
    """What the daily prices of a day are multiplied by to get those of that morning, the splits they lack, and what the close
    before the day is to be divided by first: a split of that very day, if that close lacks it.

    Yahoo rewrites old prices when a stock splits, so later splits have to be undone. Usually all of them are in the daily
    prices, but IP's of December 2026 never was. The close before the day, as the scan saw it, tells. None if nothing fits.
    """
    splits = df["Stock Splits"][(df.index > day) & (df["Stock Splits"] > 0)]
    today = df["Stock Splits"].get(day, 0.0)
    for first in (1.0, float(today)) if today > 0 else (1.0,):
        for inside in itertools.product((True, False), repeat=len(splits)):
            inside = pd.Series(inside, splits.index, dtype=bool)
            factor = float(splits[inside].prod())
            if abs(reference / (close / first * factor) - 1) <= SAME_CLOSE:
                return factor, splits.index[~inside], first
    return None


def follow(mover: dict, df: pd.DataFrame | None, sessions: pd.DatetimeIndex) -> tuple[dict, str | None]:
    """The mover's moves since the close before its day, as far as they are known, and what is wrong if anything."""
    at = sessions.get_loc(pd.Timestamp(mover["day"]))
    before, day = sessions[at - 1], sessions[at]
    if df is None:
        return {}, None
    prices, _ = retrivingStock.possible(df)
    if before not in prices.index or pd.isna(prices.at[before, "Close"]):
        return {}, None
    base = float(prices.at[before, "Close"])
    # On a day without trades nobody could buy or sell. Its row has no prices, or the last close again and no volume.
    prices = prices[prices["Volume"] > 0] if "Volume" in prices else prices
    closes = prices["Close"].dropna()
    if day not in prices.dropna(subset=PRICES).index:
        return {}, None
    if (same := restore(df, day, base, mover["before"])) is None:
        return {}, "Prices do not match"
    base /= same[2]
    moves = {k: float(prices.at[day, k.capitalize()]) / base - 1 for k in ("open", "high", "low", "close")}
    for field in ("next", "week"):
        if at + AHEAD[field] < len(sessions) and (later := sessions[at + AHEAD[field]]) in closes.index:
            if not (same[1] <= later).any():  # prices after a split that the ones before it lack cannot be compared
                moves[field] = float(closes[later]) / base - 1
    return moves, None


def record() -> int:
    """Look up what is still missing. Returns how many movers got a new price."""
    movers.ready()
    latest, found = retrivingStock.latest_session(), seen()
    known = known_of(found)
    waiting = due(found, known, latest)
    if not waiting:
        return 0
    sessions = calendar((m["day"] for m in found), latest)
    first = min(pd.Timestamp(m["day"]) for m in waiting) - pd.Timedelta(days=10)
    prices, failed = fetch([CONTROL, *sorted({m["symbol"] for m in waiting} - {CONTROL})], first, latest)
    if CONTROL not in prices:
        raise ConnectionError("Yahoo returned no prices")
    updated, open_days = 0, prices[CONTROL].dropna(subset=PRICES).index
    with _db() as connection, connection:
        for mover in waiting:
            at = sessions.get_loc(pd.Timestamp(mover["day"]))
            needed = sessions[[n for n in (at - 1, *(at + ahead for ahead in AHEAD.values())) if n < len(sessions)]]
            if mover["symbol"] in failed or not needed.isin(open_days).all():
                continue  # its request failed, or a day is missing for the whole market: it is asked for again next time
            key = (mover["day"], mover["symbol"])
            moves, problem = follow(mover, prices.get(mover["symbol"]), sessions)
            old = known.get(key) or {}
            if not old:  # there may be one from another last close
                connection.execute("DELETE FROM outcomes WHERE day = ? AND symbol = ?", key)
            updated += any(old.get(field) is None for field in moves)
            connection.execute(
                "INSERT INTO outcomes (day, symbol, checked, problem, open, high, low, close, next, week, first, reference) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (day, symbol) DO UPDATE SET "
                "checked = excluded.checked, problem = excluded.problem, "
                + ", ".join(f"{f} = COALESCE({f}, excluded.{f})" for f in FIELDS),  # the first price stands
                (*key, f"{latest:%Y-%m-%d}", problem, *(moves.get(f) for f in FIELDS), f"{latest:%Y-%m-%d}", mover["before"]))
    return updated


# ---------- what the page shows ----------

def rows() -> list[dict]:
    """Every mover with its moves from the price in the scan, in percent."""
    found, latest = seen(), retrivingStock.latest_session()
    known = known_of(found)
    sessions, shown = calendar((m["day"] for m in found), latest), []
    for mover in found:
        row = known.get((mover["day"], mover["symbol"])) or {}
        start = 1 + mover["gap"] / 100
        moves = {f: None if row.get(f) is None else ((1 + row[f]) / start - 1) * 100 for f in FIELDS}
        problem = row.get("problem")
        if row and row["close"] is None and not problem and given_up(mover["day"], row, sessions):
            problem = "No prices on Yahoo"
        shown.append({
            **{k: mover[k] for k in ("day", "symbol", "name", "scan_id", "price", "news", "category", "rebuilt")},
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


def coverage(scans: list[dict]) -> dict:
    """The trading days since the first one with movers: how many have a scan, which were rebuilt, and which have neither."""
    missed = movers.missed_days(scans)
    scanned = {d for d in movers.scanned_days(scans) if retrivingStock.is_session(pd.Timestamp(d))}
    filled = rebuilt_days() - scanned
    known = scanned | filled  # rebuilt days can come before the first scan
    if known:
        missed = sorted({*missed, *retrivingStock.sessions(min(known), max(known)).strftime("%Y-%m-%d")} - scanned)
    return {
        "days": len(scanned), "of": len(scanned | set(missed)), "rebuilt": sorted(filled),
        "missed": [d for d in missed if d not in filled], "since": min(known, default=None)}


def page() -> dict:
    from market_screener import storage

    shown, found, scanned = rows(), seen(), coverage(storage.recent_scans(limit=100_000))

    def part(chosen):
        return {"groups": groups(chosen), "days": len({r["day"] for r in chosen if r["ended"]})}

    return {
        "rows": shown, "enough": ENOUGH,
        "everything": part(shown), "scans_only": part([r for r in shown if not r["rebuilt"]]),
        "due": bool(due(found, known_of(found), retrivingStock.latest_session())),
        "since": scanned.pop("since"), "scanned": scanned, "today": f"{movers.new_york_now():%Y-%m-%d}",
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
