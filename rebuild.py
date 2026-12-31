"""Rebuild premarket scans that never ran, from Yahoo's saved 5-minute prices.

    python rebuild.py      fills in every missed morning Yahoo still has prices for (some minutes; about 9,000 requests)

Yahoo keeps 5-minute prices for about 60 days. A rebuilt morning has movers but no news, is marked as rebuilt, and never
replaces a real scan. How well it matches real scans was tested first: see research/rules/9_rebuilt_scans.md.
"""

import json
from datetime import datetime
from datetime import time as clock

import pandas as pd

import movers  # puts the screener's code within reach
import outcomes
import retrivingStock

BAR = pd.Timedelta(minutes=5)
SCAN_AT = clock(9, 15)
VOLUME_DAYS = 63  # about three months, like Yahoo's own average
SAME_PRICE = 0.2  # how far apart the two opens may be: over this it is a split, under it a fast mover
KEPT_DAYS = 55  # Yahoo drops 5-minute prices after about 60 days
COMPLETE = 0.9  # share of the stocks that must have prices, for the download as a whole and for each morning
CONTROL = "SPY"


def download(symbols: list[str], **options) -> dict[str, pd.DataFrame]:
    """Prices by symbol. A stock Yahoo has nothing for is left out; one it gave no answer for stops the rebuild, because
    a morning is saved once and a mover missing from it would stay missing."""
    found, failed = retrivingStock.download_many(symbols, **options)
    if failed:
        raise ConnectionError(f"Yahoo did not answer for {len(failed)} of {len(symbols)} stocks")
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
        df = df[["Open", "Close"]].copy()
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
        splits = df["Stock Splits"].where(df["Stock Splits"] > 0, 1.0) if "Stock Splits" in df else pd.Series(1.0, df.index)
        later = splits[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)  # all splits after each day
        average = df["Volume"].rolling(VOLUME_DAYS, min_periods=1).mean()
        return max((average / later).max(), (average / later.shift(-1, fill_value=1.0)).max())

    return sorted(s for s, df in daily.items() if most(df) >= volume)


def quote(symbol: str, at: datetime, daily: pd.DataFrame, minutes: pd.DataFrame, before: pd.Timestamp) -> dict | None:
    """What a scan at this New York time would have seen of one stock, or None without a fresh price."""
    at, day = pd.Timestamp(at), pd.Timestamp(at).normalize()
    bars = minutes[(minutes.index >= day + pd.Timedelta(hours=4)) & (minutes.index + BAR <= at)]
    if not len(bars) or at - (bars.index[-1] + BAR) > BAR or before not in daily.index:
        return None
    close, price = float(daily.at[before, "Close"]), float(bars["Close"].iloc[-1])
    opened = day + pd.Timedelta(hours=9, minutes=30)
    if close <= 0 or price <= 0:
        return None
    # Both series are rewritten after a split, but not always at the same time: they must agree about the open.
    if day in daily.index and opened in minutes.index:
        if abs(float(minutes.at[opened, "Open"]) / float(daily.at[day, "Open"]) - 1) > SAME_PRICE:
            return None
    later = daily["Stock Splits"][daily.index > day] if "Stock Splits" in daily else pd.Series(dtype=float)
    since = float(later[later > 0].prod())  # back to the prices of that morning
    volume = daily["Volume"][daily.index <= before].tail(VOLUME_DAYS).mean() / since
    return {
        "symbol": symbol, "at": bars.index[-1] + BAR, "price": price * since, "before": close * since,
        "gap": (price / close - 1) * 100, "volume": float(volume),
    }


def scan(at: datetime, daily: dict, minutes: dict, limits: dict) -> list[dict]:
    """The movers a scan at this time would have listed, largest gap first."""
    from market_screener.scan import reaches

    day = pd.Timestamp(at).normalize()
    before = retrivingStock.sessions(day - pd.Timedelta(days=10), day - pd.Timedelta(days=1))[-1]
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
    """Whether nearly every stock that traded that day also has 5-minute prices from its morning."""
    day = pd.Timestamp(day)
    traded = [s for s in minutes if s in daily and day in daily[s].index and daily[s].at[day, "Volume"] > 0]
    there = sum((minutes[s].index.normalize() == day).any() for s in traded)
    return bool(traded) and there >= COMPLETE * len(traded)


def fill() -> dict[str, int]:
    """Rebuild every missed morning that can be. Returns how many movers each one had."""
    from market_screener.settings import load_settings

    movers.ready()
    days, limits = gaps(), load_settings().model_dump()
    if not days:
        return {}
    names = shares()
    asked = sorted({*names, CONTROL})
    daily = arrived(daily_prices(asked, days[0], days[-1]), asked)
    asked = sorted({*liquid(daily, limits["minimum_average_volume"]), CONTROL})
    minutes = arrived(minute_prices(asked, days[0], days[-1]), asked)
    return save(days, daily, minutes, names, limits)


def save(days: list[str], daily: dict, minutes: dict, names: dict[str, str], limits: dict) -> dict[str, int]:
    counts, known = {}, {s: df for s, df in minutes.items() if s in names}
    for day in days:
        if not (minutes[CONTROL].index.normalize() == pd.Timestamp(day)).any() or not whole(day, daily, known):
            continue  # Yahoo has nothing for that morning, or not everything: it stays open for another run
        found = scan(datetime.combine(pd.Timestamp(day), SCAN_AT), daily, known, limits)
        outcomes.save_rebuilt(day, [{**m, "name": names[m["symbol"]]} for m in found])
        counts[day] = len(found)
    return counts


if __name__ == "__main__":
    for day, count in fill().items():
        print(f"{day}: {count} movers rebuilt")
    for day in gaps():
        print(f"{day}: not rebuilt, because Yahoo's prices of that morning were incomplete. Run this again later.")
    print(f"{outcomes.record()} movers followed up")
