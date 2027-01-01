"""Rebuild premarket scans that never ran, from Yahoo's saved 5-minute prices.

    python rebuild.py                fills in every missed morning since the first scan that Yahoo still has prices for (some
                                     minutes; about 11,000 requests)
    python rebuild.py --earlier      also the mornings before the first scan

Yahoo keeps 5-minute prices for about 60 days. A rebuilt morning has movers but no news, is marked as rebuilt, and never
replaces a real scan. How well it matches real scans was tested first: see research/rules/9_rebuilt_scans.md.
"""

import itertools
import json
import math
import sys
from datetime import datetime
from datetime import time as clock

import numpy as np
import pandas as pd

import movers  # puts the screener's code within reach
import outcomes
import retrivingStock

BAR = pd.Timedelta(minutes=5)
SCAN_AT = clock(9, 15)
OPENS = pd.Timedelta(hours=9, minutes=30)
VOLUME_DAYS = 63  # about three months, like Yahoo's own average
CERTAIN = 0.02  # how closely the two opens must agree to rule out every other way. 98% of all opens do
FARTHEST = math.log(4)  # between two ways, the one with a gap beyond 75% down or 300% up is not a real one
BETTER = 0.01  # how much closer a split must bring the two opens before it counts as missing from one series
SAME_PRICE = 0.35  # how far apart the two opens may be when no split explains it: 19% was the most in 21 mornings, 3 for 2 is 50%
CATCH_UP = 5  # trading days in which the scheduled run tries a missed morning again. Each try is about 11,000 requests
KEPT_DAYS = 59  # Yahoo refuses 5-minute prices from 60 days ago on
COMPLETE = 0.9  # share of the stocks that must have prices, for the download as a whole and for each morning
DAILY = 0.95  # share of the stocks that must have complete daily prices: 98.6% or more had, on each of 21 mornings
BUSIEST = 30  # stocks a scan can always use: at least 29 of them on each of 21 mornings, against a fifth of all stocks
ANY = {"minimum_gap": 0.0, "minimum_price": 0.0, "minimum_average_volume": 1.0, "maximum_candidates": BUSIEST}
CONTROL = "SPY"
FILTERS = ("minimum_gap", "maximum_candidates", "minimum_price", "minimum_average_volume", "freshness_minutes")  # the settings a scan keeps with its movers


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

    Yahoo rewrites old volumes after a split. Which splits are in them is for ways() to find out, so here each average is
    the highest it can have been: with all later reverse splits undone, and no others. A stock with a missing day is
    always kept: the day may hold a split, and only unsure() can judge that. The price floor is left to the scan: these
    prices are rewritten as well, and leave premarket out.
    """
    def most(df: pd.DataFrame) -> float:
        reverse = df["Stock Splits"].where(df["Stock Splits"] > 0, 1.0).clip(upper=1.0)
        later = reverse[::-1].cumprod()[::-1].shift(-2, fill_value=1.0)  # after the morning that follows each day
        average = df["Volume"][df["Close"].notna()].rolling(VOLUME_DAYS, min_periods=1).mean().reindex(df.index)
        that_morning = df["Stock Splits"].clip(lower=1.0).shift(-1, fill_value=1.0)  # a split of that day makes more shares of the old ones
        return (average * that_morning / later).max()

    days = retrivingStock.sessions(min(df.index[0] for df in daily.values()), retrivingStock.latest_session())
    return sorted(
        s for s, df in daily.items()
        if most(df) >= volume or not days[days.searchsorted(df.index[0]) :].isin(df.index).all())


def usable(price) -> bool:
    return math.isfinite(price) and price > 0


def apart(day: pd.Timestamp, daily: pd.DataFrame, minutes: pd.DataFrame) -> float | None:
    """The open of a day in the 5-minute prices, as a share of the one in the daily prices."""
    if day not in daily.index or day + OPENS not in minutes.index:
        return None
    five, one = float(minutes.at[day + OPENS, "Open"]), float(daily.at[day, "Open"])
    return five / one if usable(five) and usable(one) else None


def lacks(daily: pd.DataFrame, date: pd.Timestamp, split: float) -> bool | None:
    """Whether the daily prices never got a split: then they jump by it on that date. None if an ordinary move could be the
    reason. Mostly it is a split on a day without trades: 6 of 194 in November and December 2026."""
    closes = daily["Close"].dropna()
    at = closes.index.searchsorted(date)
    if at in (0, len(closes)):
        return None
    opened = float(daily.at[closes.index[at], "Open"])
    jump = (opened if usable(opened) else float(closes.iloc[at])) / float(closes.iloc[at - 1])
    if not usable(jump):
        return None
    with_it, without = abs(math.log(jump)), abs(math.log(jump * split))
    return without < with_it if abs(with_it - without) >= math.log(2) else None


def later_splits(daily: pd.DataFrame) -> pd.Series:
    """What the price of each day must be multiplied by, and its volume divided by, to get those of that day: all later
    splits undone, except those the daily prices never got."""
    factor = pd.Series(1.0, daily.index)
    for date, split in daily["Stock Splits"][daily["Stock Splits"] > 0].items():
        if not lacks(daily, date, float(split)):
            factor[daily.index < date] *= float(split)
    return factor


def ways(day: pd.Timestamp, daily: pd.DataFrame, minutes: pd.DataFrame) -> list[tuple[float, float]]:
    """What to multiply 5-minute prices and the close before the day by to get the prices of that morning: the likeliest way
    first, and every other one that cannot be ruled out. Empty if nothing explains how far the two series are apart.

    Yahoo changes old prices after a split, but not always in both series: OMSW's 5-minute prices lacked its split for a
    day, and IP's daily prices never got theirs. Both must agree about the open, so each way the later splits can be in
    one or both is tried. Without an open that day, or between small splits, the other days before the next split help.
    A split on the day itself is in the open already, but may be missing from the close before.
    """
    actions = daily["Stock Splits"][daily["Stock Splits"] > 0]
    later, earlier = actions[actions.index > day], actions.index[actions.index <= day]
    days = daily.index[daily.index >= (earlier.max() if len(earlier) else daily.index[0])]
    if len(later):
        known = [x for d in days[days < later.index[0]] if (x := apart(d, daily, minutes))]
        off_by = float(np.median(known)) if known else None
    else:
        off_by = apart(day, daily, minutes)

    can_be = []  # for each later split, whether it is in the 5-minute and in the daily prices
    for date, v in later.items():
        v, missing = float(v), lacks(daily, date, float(v))
        if off_by is None and missing is not None:
            can_be.append([(v, 1.0), (1.0, 1.0)] if missing else [(v, v), (1.0, v)])
        else:
            can_be.append([(1.0, 1.0)] * bool(missing) + [(v, v), (1.0, v), (v, 1.0)])
    every = [
        (float(np.prod([m for m, _ in way])), float(np.prod([d for _, d in way]))) for way in itertools.product(*can_be)]
    if off_by is not None:
        off = [abs(math.log(off_by * m / d)) for m, d in every]
        # The first way is the usual one. Another has to fit clearly better.
        best = 0 if off[0] <= min(off) + BETTER else off.index(min(off))
        if off[best] > math.log(1 + SAME_PRICE):
            return []
        others = [i for i, x in enumerate(off) if i != best and x <= math.log(1 + SAME_PRICE)] if off[best] > CERTAIN else []
        every = [every[best], *(every[i] for i in others)]
    if day not in actions.index:
        return every

    split = float(actions[day])
    missing = lacks(daily, day, split)
    before = [x for d in daily.index[(daily.index < day) & (daily.index >= (earlier[:-1].max() if len(earlier) > 1 else daily.index[0]))]
              if (x := apart(d, daily, minutes))]
    if before:  # the 5-minute prices have a split of this day, and tell whether the daily ones do
        x = float(np.median(before)) * every[0][0] / every[0][1]
        both, five_only, daily_only = (abs(math.log(x * k)) for k in (1.0, split, 1 / split))
        if min(both, five_only, daily_only) <= math.log(1 + SAME_PRICE):
            if five_only + BETTER < min(both, daily_only):
                missing = True
            elif daily_only + BETTER < both or missing is None:
                missing = False
    out = []
    for m, d in every:
        out += [(m, d / split)] if missing else [(m, d)] if missing is False else [(m, d), (m, d / split)]
    return out


def quote(symbol: str, at: datetime, daily: pd.DataFrame, minutes: pd.DataFrame, before: pd.Timestamp,
          way: tuple[float, float] | None = None) -> dict | None:
    """What a scan at this New York time would have seen of one stock, or None without a fresh price. way: see ways()."""
    at, day = pd.Timestamp(at), pd.Timestamp(at).normalize()
    bars = minutes[(minutes.index >= day + pd.Timedelta(hours=4)) & (minutes.index + BAR <= at)]
    if not len(bars) or at - (bars.index[-1] + BAR) > BAR:
        return None
    traded = daily[daily["Close"].notna()]
    if before not in traded.index:
        return None
    close, price = float(traded.at[before, "Close"]), float(bars["Close"].iloc[-1])
    if not (usable(close) and usable(price)):
        return None
    if way is None:
        if not (likely := ways(day, daily, minutes)):
            return None
        way = likely[0]
    price, close = price * way[0], close * way[1]
    volume = traded["Volume"][traded.index <= before].tail(VOLUME_DAYS).mean() / way[1]
    return {
        "symbol": symbol, "at": bars.index[-1] + BAR, "price": price, "before": close,
        "gap": (price / close - 1) * 100, "volume": float(volume),
    }


def day_before(day: pd.Timestamp) -> pd.Timestamp:
    return retrivingStock.sessions(day - pd.Timedelta(days=10), day - pd.Timedelta(days=1))[-1]


def passes(q: dict, limits: dict) -> bool:
    from market_screener.scan import reaches

    return (
        reaches(q["gap"], limits["minimum_gap"]) and q["price"] >= limits["minimum_price"]
        and q["volume"] >= limits["minimum_average_volume"])


def scan(at: datetime, daily: dict, minutes: dict, limits: dict) -> list[dict]:
    """The movers a scan at this time would have listed, largest gap first."""
    before = day_before(pd.Timestamp(at).normalize())
    seen = [q for s in minutes if s in daily and (q := quote(s, at, daily[s], minutes[s], before))]
    passing = [q for q in seen if passes(q, limits)]
    return sorted(passing, key=lambda q: (-abs(q["gap"]), q["symbol"]))[: int(limits["maximum_candidates"])]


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


def gaps(earlier: bool = False) -> list[str]:
    """Missed mornings whose day is over and whose 5-minute prices Yahoo still has. earlier: also those before the first scan."""
    from market_screener import storage

    last = retrivingStock.latest_session()
    first = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}") - pd.Timedelta(days=KEPT_DAYS)
    done, scans = outcomes.rebuilt_days(), storage.recent_scans(limit=100_000)
    if earlier:
        scanned = movers.scanned_days(scans)
        missed = [d for d in retrivingStock.sessions(first, last).strftime("%Y-%m-%d") if d not in scanned]
    else:
        missed = movers.missed_days(scans)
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


def unsure(at: datetime, daily: dict, minutes: dict, limits: dict, listed: set[str], broken: dict | None = None) -> list[str]:
    """Stocks that may have been movers, but whose gap or size of that morning cannot be told.

    - A day since then is missing, and a split may hide in it. A day without trades is not missing: it has a row without
      prices. listed: the stocks still on an exchange; the prices of the others may end early.
    - A price that the gap is made of was impossible. broken: by stock and day, the close it can have been at best.
    - The two price series disagree and no split explains it, or splits explain it in more than one way.
    """
    from market_screener.scan import reaches

    day, found = pd.Timestamp(at).normalize(), []
    before = day_before(day)
    since = retrivingStock.sessions(before, retrivingStock.latest_session())
    for symbol, bars in minutes.items():
        if symbol not in daily:
            continue
        # Most stocks have nothing to doubt and leave at the first check.
        df, morning = daily[symbol], bars[(bars.index >= day + pd.Timedelta(hours=4)) & (bars.index <= day + OPENS)]
        until = since if symbol in listed else since[since <= df.index[-1]]
        missing, likely = not until.isin(df.index).all(), ways(day, df, bars)
        values = morning.to_numpy(float)
        stand_in = (broken or {}).get(symbol, {})
        odd = (
            (before in stand_in and pd.isna(df.at[before, "Close"])) or (day in stand_in and pd.isna(df.at[day, "Open"]))
            or not (np.isfinite(values) & (values > 0)).all())
        if len(likely) == 1 and not missing and not odd:
            continue
        early = morning[morning.index + BAR <= pd.Timestamp(at)]
        if not len(early) or pd.Timestamp(at) - early.index[-1] > 2 * BAR:
            continue  # no fresh price, so no mover in any case
        filled = df.reindex(df.index.union(until))
        close = filled["Close"].where(filled.index.isin(df.index), filled["Close"].ffill())  # not for days without trades
        if before in stand_in:
            close[before] = stand_in[before]
        filled = filled.assign(**{"Close": close, "Stock Splits": filled["Stock Splits"].fillna(0.0)})
        seen = [q for way in likely or [(1.0, 1.0)] if (q := quote(symbol, at, filled, bars, before, way))]
        if not seen:
            doubt = odd  # a stock without trades the day before is left out by every scan here, and that is no doubt
        elif missing:  # its price and volume can be on any scale, and so can its gap if the opens are apart
            x = apart(day, df, bars)
            shifted = x is not None and bool(likely) and abs(math.log(x * likely[0][0] / likely[0][1])) > 0.05
            doubt = not likely or shifted or any(reaches(q["gap"], limits["minimum_gap"]) for q in seen)
        elif not likely:
            doubt = True
        else:  # the first is what the scan takes. The others count if they are possible at all
            real = [q for q in seen if q is seen[0] or abs(math.log(1 + q["gap"] / 100)) <= FARTHEST]
            doubt = (odd or len({round(q["gap"], 6) for q in real}) > 1) and any(passes(q, limits) for q in real)
        if doubt:
            found.append(symbol)
    return found


def fill(days: list[str] | None = None) -> dict[str, int]:
    """Rebuild these mornings, or every missed one that can be. Returns how many movers each one had."""
    from market_screener.settings import load_settings

    movers.ready()
    days, limits = gaps() if days is None else days, load_settings().model_dump()
    if not days:
        return {}
    today = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}")
    if retrivingStock.is_session(today) and retrivingStock.latest_session() < today:
        raise RuntimeError("Run this at least 15 minutes after the close. Until then, a stock that splits today can get wrong prices.")
    names = shares()
    asked = sorted({*names, CONTROL})
    daily = arrived(daily_prices(asked, days[0], days[-1]), asked)
    if not any((df["Stock Splits"] > 0).any() for df in daily.values()):
        raise ConnectionError("Yahoo returned no stock splits, and there are always some")
    asked = sorted({*liquid(daily, limits["minimum_average_volume"]), CONTROL})
    # From a week before, to see whether a split of the first morning is in the close before it.
    start = max(pd.Timestamp(days[0]) - pd.Timedelta(days=7), today - pd.Timedelta(days=KEPT_DAYS))
    minutes = arrived(minute_prices(asked, f"{start:%Y-%m-%d}", days[-1]), asked)
    return save(days, daily, minutes, names, limits)


def catch_up() -> dict[str, int]:
    """For the scheduled run: rebuild the mornings missed in the last few trading days, once the day is over."""
    today, last = pd.Timestamp(f"{movers.new_york_now():%Y-%m-%d}"), retrivingStock.latest_session()
    if retrivingStock.is_session(today) and last < today:
        return {}
    recent = set(retrivingStock.sessions(last - pd.Timedelta(days=30), last)[-CATCH_UP:].strftime("%Y-%m-%d"))
    return fill([d for d in gaps() if d in recent])


def save(days: list[str], daily: dict, minutes: dict, names: dict[str, str], limits: dict) -> dict[str, int]:
    """Saves each morning once and for good, so one that looks incomplete is not saved: it stays open for another run."""
    counts, known, listed = {}, {s: df for s, df in minutes.items() if s in names}, still_listed()
    sound, broken = {}, {}
    for symbol, df in daily.items():
        sound[symbol], odd_days = retrivingStock.possible(df)
        if len(odd_days):
            odd = df.loc[odd_days]
            broken[symbol] = odd["Close"].clip(odd["Low"], odd["High"]).to_dict()
    daily = sound
    for day in days:
        at = datetime.combine(pd.Timestamp(day), SCAN_AT)
        if not whole(day, daily, known):
            print(f"{day}: not rebuilt, because Yahoo's prices of that morning look incomplete. Run this again later.")
            continue
        if doubts := unsure(at, daily, known, limits, listed, broken):
            print(f"{day}: not rebuilt, because Yahoo's prices do not fit together for {', '.join(doubts)}. Run this again later.")
            continue
        found = scan(at, daily, known, limits)
        if not found:
            continue  # every real morning has movers, so this is a fault nobody thought of
        outcomes.save_rebuilt(day, [{**m, "name": names[m["symbol"]]} for m in found], {k: limits[k] for k in FILTERS if k in limits})
        counts[day] = len(found)
    return counts


if __name__ == "__main__":
    try:
        filled = fill(gaps(earlier="--earlier" in sys.argv))
    except (ConnectionError, RuntimeError) as e:
        sys.exit(f"Nothing was saved. {e}")
    for day, count in filled.items():
        print(f"{day}: {count} movers rebuilt")
    print(f"{outcomes.record()} movers followed up")
