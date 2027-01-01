"""How each premarket mover's day went, from the open to the close, in 5-minute prices.

    python intraday.py      collects what is missing; the scheduled recorder does the same

Yahoo keeps 5-minute prices for 59 days only, so every finished day of every mover is saved here once, beside the
outcomes. This describes the past. It is not a forecast, and nothing here was tested as one.

Prices are kept as they were that morning, with later splits undone, so they can be compared with the scan's own price.
"""

import json
import sqlite3
import statistics
from contextlib import closing

import pandas as pd
from fastapi import APIRouter, Header, HTTPException

import movers  # puts the screener's code within reach
import outcomes
import rebuild
import retrivingStock
from ranges import middle

BAR = 5  # minutes
TIMES = {"09:30": 0, "09:45": 15, "10:00": 30, "11:00": 90, "12:00": 150}  # minutes after the open. The close comes from the daily prices
COVERED = 0.95  # share of the day's bars that SPY must have, or the download has a hole
CONTROL = outcomes.CONTROL
router = APIRouter(prefix="/api/intraday")


# ---------- collecting ----------

def _db() -> closing:
    from market_screener.settings import data_directory

    folder = data_directory()
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "intraday.sqlite3")
    # bars: a list of [minutes after the open, open, high, low, close, volume], or nothing if there were none yet.
    connection.execute(
        "CREATE TABLE IF NOT EXISTS days (day TEXT, symbol TEXT, checked TEXT NOT NULL, bars TEXT, PRIMARY KEY (day, symbol))")
    return closing(connection)


def saved() -> dict[tuple[str, str], list[list[float]]]:
    with _db() as connection:
        return {(d, s): json.loads(b) for d, s, b in connection.execute("SELECT day, symbol, bars FROM days WHERE bars IS NOT NULL")}


def entire(day: str, bars: list[list[float]] | None) -> bool:
    """Whether the bars go from the open to the last half hour. Nearly all movers trade in the first five minutes: of 851 in
    November and December 2026 two did not, and one more stopped early."""
    if not bars:
        return False
    close = retrivingStock.close_times([pd.Timestamp(day)])[0] - pd.Timestamp(day) - rebuild.OPENS
    return bars[0][0] == 0 and bars[-1][0] + BAR >= close / pd.Timedelta(minutes=1) - 30


def merge(old: list[list[float]] | None, new: list[list[float]] | None) -> list[list[float]] | None:
    """Two answers about the same day put together, since each may lack what the other has. Of a minute in both, the bar with
    more volume. If the prices of the minutes in both are not alike, the answers are on different scales: then only the
    longer one, or the first."""
    if not old or not new:
        return old or new
    first, second = {b[0]: b for b in old}, {b[0]: b for b in new}
    both = [second[m][4] / first[m][4] for m in first.keys() & second.keys()]
    if both and abs(statistics.median(both) - 1) > outcomes.SAME_CLOSE:
        return new if len(new) > len(old) else old
    return [max((x[m] for x in (first, second) if m in x), key=lambda b: b[5]) for m in sorted(first.keys() | second.keys())]


def waiting() -> list[dict]:
    """Movers of finished days that Yahoo still has 5-minute prices for, that are not saved from the open to the close, and that
    were not asked about today. A day that came in part is asked for again too: the rest may come later."""
    today = f"{movers.new_york_now():%Y-%m-%d}"
    first, last = pd.Timestamp(today) - pd.Timedelta(days=rebuild.KEPT_DAYS), retrivingStock.latest_session()
    with _db() as connection:
        done = {(d, s) for d, s, checked, bars in connection.execute("SELECT * FROM days") if checked >= today or (bars and entire(d, json.loads(bars)))}
    days = set(retrivingStock.sessions(first, last).strftime("%Y-%m-%d"))  # once: the holidays take a while to work out
    return [m for m in outcomes.seen() if m["day"] in days and (m["day"], m["symbol"]) not in done]


def without_market() -> set[str]:
    """Days with saved movers, but without the market's own day. Yahoo must still have them."""
    first = f"{pd.Timestamp(f'{movers.new_york_now():%Y-%m-%d}') - pd.Timedelta(days=rebuild.KEPT_DAYS):%Y-%m-%d}"
    days = saved()
    return {d for d, _ in days if d >= first and (d, CONTROL) not in days}


def covered(day: pd.Timestamp, control: pd.DataFrame) -> bool:
    """Whether the download has this whole day: SPY trades in every five minutes of it."""
    close = pd.Timestamp.combine(day, retrivingStock.close_times(pd.DatetimeIndex([day]))[0].time())
    opened = day + rebuild.OPENS
    there = control.index[(control.index >= opened) & (control.index < close)]
    expected = (close - opened) / pd.Timedelta(minutes=BAR)
    return len(there) >= COVERED * expected and there[-1] >= close - pd.Timedelta(minutes=3 * BAR)


def day_bars(mover: dict, five: pd.DataFrame, daily: pd.DataFrame) -> list[list[float]] | None:
    """The mover's bars of its day, at the prices of that morning. None if there are none, or if they do not fit the scan."""
    day = pd.Timestamp(mover["day"])
    before = rebuild.day_before(day)
    if before not in daily.index or not daily.at[before, "Close"] > 0:
        return None
    # Of the ways later splits can be in the two price series, the one that gives the close the scan compared with.
    close = float(daily.at[before, "Close"])
    ways = [w for w in rebuild.ways(day, daily, five) if abs(close * w[1] / mover["before"] - 1) <= outcomes.SAME_CLOSE]
    bars = five[(five.index >= day + rebuild.OPENS) & (five.index < day + pd.Timedelta(days=1))]
    if not ways or not len(bars):
        return None
    times, scale = ((bars.index - day - rebuild.OPENS) / pd.Timedelta(minutes=1)).astype(int), ways[0][0]
    prices = bars[retrivingStock.PRICES] * scale
    top = bottom = None
    if day in daily.index and daily.at[day, "High"] > 0:  # the day's own high and low, from the daily prices
        on_the_day = _daily_scale(day, daily, close, mover["before"])
        top, bottom = float(daily.at[day, "High"]) * on_the_day * 1.02, float(daily.at[day, "Low"]) * on_the_day * 0.98
    kept = []
    for minute, (o, h, l, c), volume in zip(times, prices.to_numpy(float), bars["Volume"].fillna(0)):  # noqa: E741
        if not all(map(rebuild.usable, (o, h, l, c))) or (top and not (bottom <= o <= top and bottom <= c <= top)):
            continue
        if top:  # a single wrong trade: the bar's own open and close are what is left of it
            h, l = h if h <= top else max(o, c), l if l >= bottom else min(o, c)  # noqa: E741
        kept.append([int(minute), *(float(f"{x:.6g}") for x in (o, h, l, c)), int(volume)])
    return kept or None


def _daily_scale(day: pd.Timestamp, daily: pd.DataFrame, close: float, reference: float) -> float:
    """What the daily prices of the day itself are multiplied by: later splits only, not one of that day."""
    same = outcomes.restore(daily, day, close, reference)
    return same[0] if same else 1.0


def record() -> int:
    """Save the days that are missing, and the market's with them. Returns how many movers there were."""
    movers.ready()
    asked, market = waiting(), without_market()
    if not asked and not market:
        return 0
    symbols = sorted({m["symbol"] for m in asked} - {CONTROL})
    days = sorted({pd.Timestamp(d) for d in (*market, *(m["day"] for m in asked))})
    five, failed = retrivingStock.download_many(
        [CONTROL, *symbols], start=f"{days[0]:%Y-%m-%d}", end=f"{days[-1] + pd.Timedelta(days=1):%Y-%m-%d}", interval="5m")
    if CONTROL not in five:
        raise ConnectionError("Yahoo returned no 5-minute prices")
    daily, unknown = outcomes.fetch([CONTROL, *symbols], days[0] - pd.Timedelta(days=10), retrivingStock.latest_session())
    failed = {*failed, *unknown}
    for symbol, df in five.items():
        df = df.dropna(subset=["Close"])
        five[symbol] = df.set_axis(df.index.tz_convert("America/New_York").tz_localize(None))
    whole = {day for day in days if covered(day, five[CONTROL])}
    today, count, before = f"{movers.new_york_now():%Y-%m-%d}", 0, saved()
    with _db() as connection, connection:
        for day in whole:  # SPY never splits, so its prices need no scale
            bars = five[CONTROL][(five[CONTROL].index >= day + rebuild.OPENS) & (five[CONTROL].index < day + pd.Timedelta(days=1))]
            minutes = ((bars.index - day - rebuild.OPENS) / pd.Timedelta(minutes=1)).astype(int)
            kept = [
                [int(m), *map(float, p), int(v)]
                for m, p, v in zip(minutes, bars[retrivingStock.PRICES].to_numpy(float), bars["Volume"].fillna(0)) if all(map(rebuild.usable, p))]
            connection.execute("INSERT OR IGNORE INTO days VALUES (?, ?, ?, ?)", (f"{day:%Y-%m-%d}", CONTROL, today, json.dumps(kept)))
        for mover in asked:
            symbol = mover["symbol"]
            if symbol in failed or pd.Timestamp(mover["day"]) not in whole:
                continue  # asked for again on the next run
            bars = day_bars(mover, five[symbol], daily[symbol]) if symbol in five and symbol in daily else None
            old = before.get((mover["day"], symbol))
            bars = merge(old, bars)
            connection.execute(
                "INSERT INTO days VALUES (?, ?, ?, ?) ON CONFLICT (day, symbol) DO UPDATE SET checked = excluded.checked, bars = excluded.bars",
                (mover["day"], symbol, today, json.dumps(bars) if bars else None))
            count += bars != old
    return count


# ---------- reading ----------

def path(bars: list[list[float]], price: float) -> dict:
    """The moves from the scan's price, in percent: at each time, and the highest and lowest with their minute."""
    def move(x):
        return (x / price - 1) * 100

    at = {}
    for name, minutes in TIMES.items():
        until = [b for b in bars if b[0] + BAR <= minutes]
        at[name] = move(until[-1][4]) if until else move(bars[0][1]) if minutes == 0 and bars[0][0] == 0 else None
    high, low = max(bars, key=lambda b: b[2]), min(bars, key=lambda b: b[3])
    return {"at": at, "high": move(high[2]), "high_at": high[0], "low": move(low[3]), "low_at": low[0]}


def timeline(rows: list[dict]) -> list[dict]:
    """For all movers, those that gapped up and those that gapped down: the middle move at each time of the day."""
    table = []
    for name, belongs in (("All movers", lambda r: True), ("Gapped up", lambda r: r["gap"] > 0), ("Gapped down", lambda r: r["gap"] < 0)):
        chosen = [r for r in rows if belongs(r)]
        if not chosen:
            continue
        points = []
        for time in (*TIMES, "16:00"):
            known = [(m, r["day"]) for r in chosen if (m := r["close"] if time == "16:00" else r["at"][time]) is not None]
            moves, days = [m for m, _ in known], [d for _, d in known]
            move, low, high = middle(moves, days)
            points.append({
                "time": time, "movers": len(moves), "move": move, "low": low, "high": high,
                "up": sum(m > 0 for m in moves) / len(moves) if moves else None})
        ahead = [r["high"] if r["gap"] > 0 else -r["low"] for r in chosen]
        back = [-r["low"] if r["gap"] > 0 else r["high"] for r in chosen]
        table.append({
            "name": name, "movers": len(chosen), "days": len({r["day"] for r in chosen}), "path": points,
            "with_gap": max(0.0, statistics.median(ahead)), "against": max(0.0, statistics.median(back))})
    return table


def rows() -> list[dict]:
    """Every mover with a saved day: its outcome and its path."""
    days = saved()
    return [{**r, **path(days[key], r["price"])} for r in outcomes.rows() if (key := (r["day"], r["symbol"])) in days]


def page(rebuilt: bool = True) -> dict:
    found = [r for r in rows() if rebuilt or not r["rebuilt"]]
    paths = {}
    for r in found:
        paths.setdefault(r["day"], {})[r["symbol"]] = [None if m is None else round(m, 1) for m in r["at"].values()]
    return {"paths": paths, "movers": len(found), "days": len({r["day"] for r in found}), "groups": timeline(found), "due": bool(waiting() or without_market())}


@router.get("")
def show(rebuilt: bool = True):
    movers.ready()
    try:
        return page(rebuilt)
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise HTTPException(500, movers.UNREADABLE) from exc


@router.post("")
def update(rebuilt: bool = True, x_stockmodel: str | None = Header(default=None)):
    """Collect the missing days, then show everything."""
    movers.local_page(x_stockmodel)
    try:
        record()
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        if isinstance(exc, ConnectionError):
            raise HTTPException(502, "Yahoo's prices could not be read. Try again in a few minutes.") from exc
        raise HTTPException(500, movers.UNREADABLE) from exc
    return show(rebuilt)


if __name__ == "__main__":
    new, days = record(), [s for _, s in saved()]
    print(f"{new} new mover days saved. In all {len(days) - days.count(CONTROL)} of movers and {days.count(CONTROL)} of {CONTROL}")
