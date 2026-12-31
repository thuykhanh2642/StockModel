"""Rebuild premarket scans that never ran, from Yahoo's saved 5-minute prices.

    python rebuild.py      fills in every missed morning Yahoo still has prices for (some minutes; about 11,000 requests)

Yahoo keeps 5-minute prices for about 60 days. A rebuilt morning has movers but no news, is marked as rebuilt, and never
replaces a real scan. How well it matches real scans was tested first: see research/rules/9_rebuilt_scans.md.
"""

import json
import sys
from datetime import datetime
from datetime import time as clock

import pandas as pd

import movers  # puts the screener's code within reach
import outcomes
import retrivingStock

BAR = pd.Timedelta(minutes=5)
SCAN_AT = clock(9, 15)
OPENS = pd.Timedelta(hours=9, minutes=30)
VOLUME_DAYS = 63  # about three months, like Yahoo's own average
SAME_PRICE = 0.2  # how far apart the two opens may be: over this it is a split, under it a fast mover
KEPT_DAYS = 55  # Yahoo drops 5-minute prices after about 60 days
COMPLETE = 0.9  # share of the stocks that must have prices, for the download as a whole and for each morning
DAILY = 0.95  # share of the stocks that must have complete daily prices: 98.6% or more had, on each of 21 mornings
BUSIEST = 30  # stocks a scan can always use: at least 29 of them on each of 21 mornings, against a fifth of all stocks
ANY = {"minimum_gap": 0.0, "minimum_price": 0.0, "minimum_average_volume": 1.0, "maximum_candidates": BUSIEST}
CONTROL = "SPY"


def download(symbols: list[str], **options) -> dict[str, pd.DataFrame]:
    """Prices by symbol. A stock Yahoo has nothing for is left out; one it gave no answer for stops the rebuild, because
    a morning is saved once and a mover missing from it would stay missing."""
    found, failed = retrivingStock.download_many(symbols, **options)
    if failed:
        raise ConnectionError(f"Yahoo's prices are missing for {len(failed)} of {len(symbols)} stocks, starting with {failed[0]}")
    return found


def today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)


def daily_prices(symbols: list[str], first: str, last: str) -> dict[str, pd.DataFrame]:
    """Daily prices and splits from three months before the first day. They run to today, not to the last day: a split
    since then has already changed the old prices, and has to be seen to be undone."""
    start = pd.Timestamp(first) - pd.Timedelta(days=100)
    end = max(pd.Timestamp(last), today()) + pd.Timedelta(days=1)
    return download(symbols, start=f"{start:%Y-%m-%d}", end=f"{end:%Y-%m-%d}", actions=True)


def minute_prices(symbols: list[str], first: str, last: str) -> dict[str, pd.DataFrame]:
    """5-minute prices with premarket, up to and including the first regular bar of each day."""
    end = pd.Timestamp(last) + pd.Timedelta(days=1)
    found = download(symbols, start=first, end=f"{end:%Y-%m-%d}", interval="5m", prepost=True)
    kept = {}
    for symbol, df in found.items():
        df = df[["Open", "Close"]].dropna(subset=["Close"])
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
        kept[symbol] = df[df.index.time <= clock(9, 30)]
    return kept


def liquid(daily: dict[str, pd.DataFrame], volume: float) -> list[str]:
    """Stocks that could pass the volume floor on some morning, to spare the rest a download.

    Yahoo rewrites old volumes after a split, so each average is put back to the shares of the next morning, as quote()
    does. That morning may be missing from the prices, and then a split on the day after it counts too. The price floor
    is left to the scan: these prices are rewritten as well, and leave premarket out.
    """
    def most(df: pd.DataFrame) -> float:
        splits = df["Stock Splits"].where(df["Stock Splits"] > 0, 1.0)
        later = splits[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)  # all splits after each day
        average = df["Volume"][df["Close"].notna()].rolling(VOLUME_DAYS, min_periods=1).mean().reindex(df.index)
        return max((average / later).max(), (average / later.shift(-1, fill_value=1.0)).max())

    return sorted(s for s, df in daily.items() if most(df) >= volume)


def scale(day: pd.Timestamp, daily: pd.DataFrame, minutes: pd.DataFrame) -> float | None:
    """What to multiply 5-minute prices by to compare them with daily ones: they must agree about the open.

    Yahoo changes old daily prices for a split at once, but 5-minute prices sometimes only a day later. Then the latest
    splits are still missing from them. None if they disagree for another reason.
    """
    opened = day + OPENS
    if day not in daily.index or opened not in minutes.index or pd.isna(daily.at[day, "Open"]):
        return 1.0
    apart = float(daily.at[day, "Open"]) / float(minutes.at[opened, "Open"])
    splits = daily["Stock Splits"][(daily.index > day) & (daily["Stock Splits"] > 0)]
    for factor in (1.0, *(1 / splits[::-1].cumprod())):
        if abs(factor / apart - 1) <= SAME_PRICE:
            return float(factor)
    return None


def quote(symbol: str, at: datetime, daily: pd.DataFrame, minutes: pd.DataFrame, before: pd.Timestamp) -> dict | None:
    """What a scan at this New York time would have seen of one stock, or None without a fresh price."""
    at, day = pd.Timestamp(at), pd.Timestamp(at).normalize()
    bars = minutes[(minutes.index >= day + pd.Timedelta(hours=4)) & (minutes.index + BAR <= at)]
    if not len(bars) or at - (bars.index[-1] + BAR) > BAR:
        return None
    traded = daily[daily["Close"].notna()]
    if before not in traded.index:
        return None
    close, price = float(traded.at[before, "Close"]), float(bars["Close"].iloc[-1])
    if close <= 0 or price <= 0 or (factor := scale(day, daily, minutes)) is None:
        return None
    price *= factor
    later = daily["Stock Splits"][daily.index > day]
    since = float(later[later > 0].prod())  # back to the prices of that morning
    volume = traded["Volume"][traded.index <= before].tail(VOLUME_DAYS).mean() / since
    return {
        "symbol": symbol, "at": bars.index[-1] + BAR, "price": price * since, "before": close * since,
        "gap": (price / close - 1) * 100, "volume": float(volume),
    }


def day_before(day: pd.Timestamp) -> pd.Timestamp:
    return retrivingStock.sessions(day - pd.Timedelta(days=10), day - pd.Timedelta(days=1))[-1]


def scan(at: datetime, daily: dict, minutes: dict, limits: dict) -> list[dict]:
    """The movers a scan at this time would have listed, largest gap first."""
    from market_screener.scan import reaches

    before = day_before(pd.Timestamp(at).normalize())
    seen = [q for s in minutes if s in daily and (q := quote(s, at, daily[s], minutes[s], before))]
    passing = [
        q for q in seen
        if reaches(q["gap"], limits["minimum_gap"]) and q["price"] >= limits["minimum_price"]
        and q["volume"] >= limits["minimum_average_volume"]]
    return sorted(passing, key=lambda q: abs(q["gap"]), reverse=True)[: int(limits["maximum_candidates"])]


# ---------- filling in ----------

def shares() -> dict[str, str]:
    """Names by symbol of every company share in the saved scans, or in the newest stock list if there are none."""
    from market_screener.settings import data_directory
    from market_screener.universe import cached_listings

    found = {}
    for path in sorted((data_directory() / "scans").glob("scan-*.json")):
        try:
            found |= {r["symbol"]: r["name"] for r in json.loads(path.read_text("utf-8"))["rows"] if r.get("quote_type") == "EQUITY"}
        except (OSError, ValueError, KeyError, TypeError):
            continue  # one damaged file costs only the stocks that no other scan lists
    return found or {x.symbol: x.name for x in cached_listings()}


def still_listed() -> set[str]:
    """The stocks in the newest saved scan."""
    from market_screener.settings import data_directory

    for path in sorted((data_directory() / "scans").glob("scan-*.json"), reverse=True):
        try:
            return {r["symbol"] for r in json.loads(path.read_text("utf-8"))["rows"]}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return set()


def gaps() -> list[str]:
    """Missed mornings whose day is over and whose 5-minute prices Yahoo still has."""
    from market_screener import storage

    last = retrivingStock.latest_session()
    first = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}") - pd.Timedelta(days=KEPT_DAYS)
    done = outcomes.rebuilt_days()
    missed = movers.missed_days(storage.recent_scans(limit=100_000))
    return [d for d in missed if first <= pd.Timestamp(d) <= last and d not in done]


def arrived(found: dict, asked: list[str]) -> dict:
    if CONTROL not in found or len(found) < COMPLETE * len(asked):
        raise ConnectionError(f"Yahoo returned prices for only {len(found)} of {len(asked)} stocks")
    return found


def whole(day: str, daily: dict, minutes: dict) -> bool:
    """Whether everything a scan of this morning needs is there.

    The scan itself is asked, about the busiest stocks and without a minimum gap: it must be able to use nearly all of
    them, most at a price from the last five minutes. Quiet stocks often have no such price. Of all stocks that traded
    that day it is asked whether they have some 5-minute price, if only the opening one, and complete daily prices: the
    day, the close before it, the volume of three months, and every day since, or a later split would go unseen.
    """
    day = pd.Timestamp(day)
    at, before = pd.Timestamp.combine(day, SCAN_AT), day_before(day)
    since = retrivingStock.sessions(before, retrivingStock.latest_session())
    turnover, timed, complete = {}, 0, 0
    for symbol, bars in minutes.items():
        if symbol not in daily:
            continue
        df, times = daily[symbol], bars.index
        opened = times.searchsorted(day + pd.Timedelta(days=1)) > times.searchsorted(day)
        if not opened and not (day in df.index and df.at[day, "Volume"] > 0):
            continue
        prices = df[df["Close"].notna()]
        past = prices.iloc[: prices.index.searchsorted(day)].tail(VOLUME_DAYS)
        turnover[symbol] = (past["Close"] * past["Volume"]).sum()  # 0, not empty, for a stock listed later
        timed += opened
        complete += (
            past["Volume"].count() == VOLUME_DAYS and before in prices.index and day in prices.index
            and bool(since.isin(df.index).all()))
    busiest = sorted(turnover, key=turnover.get, reverse=True)[:BUSIEST]
    usable = scan(at, daily, {s: minutes[s] for s in busiest}, ANY)
    return (
        bool(turnover) and timed >= COMPLETE * len(turnover) and complete >= DAILY * len(turnover)
        and len(usable) >= COMPLETE * len(busiest) and sum(q["at"] == at for q in usable) >= len(busiest) / 2)


def unsure(at: datetime, daily: dict, minutes: dict, limits: dict, listed: set[str]) -> list[str]:
    """Stocks that may have been movers, but whose price of that morning cannot be told.

    Either a day since then is missing, and a split may hide in it; a day without trades is not missing, it has a row
    without prices. Or the two price series disagree and no split explains it. listed: the stocks still on an exchange;
    the prices of the others may end early.
    """
    from market_screener.scan import reaches

    day, found = pd.Timestamp(at).normalize(), []
    before = day_before(day)
    since = retrivingStock.sessions(before, retrivingStock.latest_session())
    for symbol, bars in minutes.items():
        if symbol not in daily:
            continue
        df = daily[symbol]
        until = since if symbol in listed else since[since <= df.index[-1]]
        missing, agree = not until.isin(df.index).all(), scale(day, df, bars) is not None
        if agree and not missing:
            continue
        filled = df.reindex(df.index.union(until))
        filled = filled.assign(**{"Close": filled["Close"].ffill(), "Stock Splits": filled["Stock Splits"].fillna(0.0)})
        q = quote(symbol, at, filled, bars[bars.index < day + OPENS], before)  # without the open there is nothing to disagree about
        if q and (not agree or reaches(q["gap"], limits["minimum_gap"])):
            found.append(symbol)
    return found


def fill() -> dict[str, int]:
    """Rebuild every missed morning that can be. Returns how many movers each one had."""
    from market_screener.settings import load_settings

    movers.ready()
    days, limits = gaps(), load_settings().model_dump()
    if not days:
        return {}
    today = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}")
    if retrivingStock.is_session(today) and retrivingStock.latest_session() < today:
        raise RuntimeError("Run this after the close, from 16:15 New York time. Until then, a stock that splits today can get wrong prices.")
    names = shares()
    asked = sorted({*names, CONTROL})
    daily = arrived(daily_prices(asked, days[0], days[-1]), asked)
    if not any((df["Stock Splits"] > 0).any() for df in daily.values()):
        raise ConnectionError("Yahoo returned no stock splits, and there are always some")
    asked = sorted({*liquid(daily, limits["minimum_average_volume"]), CONTROL})
    minutes = arrived(minute_prices(asked, days[0], days[-1]), asked)
    return save(days, daily, minutes, names, limits)


def save(days: list[str], daily: dict, minutes: dict, names: dict[str, str], limits: dict) -> dict[str, int]:
    """Saves each morning once and for good, so one that looks incomplete is not saved: it stays open for another run."""
    counts, known, listed = {}, {s: df for s, df in minutes.items() if s in names}, still_listed()
    for day in days:
        at = datetime.combine(pd.Timestamp(day), SCAN_AT)
        if not whole(day, daily, known):
            print(f"{day}: not rebuilt, because Yahoo's prices of that morning look incomplete. Run this again later.")
            continue
        if doubts := unsure(at, daily, known, limits, listed):
            print(f"{day}: not rebuilt, because Yahoo's prices do not fit together for {', '.join(doubts)}. Run this again later.")
            continue
        found = scan(at, daily, known, limits)
        if not found:
            continue  # every real morning has movers, so this is a fault nobody thought of
        outcomes.save_rebuilt(day, [{**m, "name": names[m["symbol"]]} for m in found])
        counts[day] = len(found)
    return counts


if __name__ == "__main__":
    try:
        filled = fill()
    except (ConnectionError, RuntimeError) as e:
        sys.exit(f"Nothing was saved. {e}")
    for day, count in filled.items():
        print(f"{day}: {count} movers rebuilt")
    print(f"{outcomes.record()} movers followed up")
