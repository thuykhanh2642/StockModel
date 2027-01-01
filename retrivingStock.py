"""Daily prices: Yahoo first, the saved file in Backup/ if that fails."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from yfinance.data import YfData
from yfinance.exceptions import YFException

BACKUP_DIR = "Backup"
FIRST_DATE = "2017-01-01"
PRICES = ["Open", "High", "Low", "Close"]
COLUMNS = ["Date", *PRICES, "Adj Close", "Volume"]
# yfinance collects downloads in shared variables, so two at once could mix up their prices.
YAHOO = threading.Lock()
SETTLES = pd.Timedelta(minutes=15)  # from the close until the closing price is final
CHUNK = 200  # stocks in one bulk download
WAITS = (0, 5, 30)  # seconds before each try of a bulk download
CHART = "https://query2.finance.yahoo.com/v8/finance/chart/"  # where yfinance gets its prices
SUMMARY = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/"  # what Yahoo knows about a stock besides prices
NO_PRICES = ("No data found", "Data doesn't exist")  # how Yahoo's error starts when it has none for a stock or a period


class MarketHolidays(AbstractHolidayCalendar):
    """Days the US stock market is closed.

    Add one-off closures by hand. Until then, forecasts for the day before one stay unscored.
    """

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        Holiday("Day of mourning for Ronald Reagan", year=2004, month=6, day=11),
        Holiday("Day of mourning for Gerald Ford", year=2007, month=1, day=2),
        Holiday("Hurricane Sandy", year=2012, month=10, day=29),
        Holiday("Hurricane Sandy, second day", year=2012, month=10, day=30),
        Holiday("Day of mourning for George H. W. Bush", year=2018, month=12, day=5),
        Holiday("Day of mourning for Jimmy Carter", year=2025, month=1, day=9),
    ]


def is_session(day: pd.Timestamp) -> bool:
    return day.weekday() < 5 and MarketHolidays().holidays(day, day).empty


def sessions(first, last) -> pd.DatetimeIndex:
    """Every trading day from first to last."""
    return pd.bdate_range(first, last).difference(MarketHolidays().holidays(first, last))


def close_times(days) -> pd.DatetimeIndex:
    """When trading ends on each of these days, in New York.

    16:00, but 13:00 on 3 July, on 24 December and on the day after Thanksgiving. That held for every year since 2004.
    """
    days = pd.DatetimeIndex(days).normalize()
    eve = ((days.month == 7) & (days.day == 3)) | ((days.month == 12) & (days.day == 24))
    # Thanksgiving is the fourth Thursday of November, so the Friday after it falls on the 23rd to the 29th.
    friday = (days.month == 11) & (days.day_of_week == 4) & (days.day >= 23) & (days.day <= 29)
    return days + pd.to_timedelta(np.where(eve | friday, 13, 16), unit="h")


def next_sessions(days, count: int = 1) -> pd.DatetimeIndex:
    """The trading day that comes `count` sessions after each of these days."""
    days = pd.DatetimeIndex(days)
    if days.empty:
        return days
    first, last = days.min(), days.max() + pd.Timedelta(days=2 * count + 10)
    known = sessions(first, last)
    return known[known.searchsorted(days, side="right") + count - 1]


def next_session(day: pd.Timestamp) -> pd.Timestamp:
    return next_sessions([day])[0]


def follows(dates: pd.Series, count: int = 1) -> pd.Series:
    """Whether the row `count` places down is really that many trading days later.

    When a day is missing, repeated or not a trading day at all, the row must not pass for the next close.
    """
    day = pd.Timedelta(days=1)
    real = pd.Series(next_sessions(dates - day), index=dates.index) == dates
    return real & (dates.shift(-count) == pd.Series(next_sessions(dates, count), index=dates.index))


def latest_session(now=None) -> pd.Timestamp:
    """The last trading day whose US closing price is final."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    day = now.normalize().tz_localize(None)
    if now.tz_localize(None) < close_times([day])[0] + SETTLES:
        day -= pd.Timedelta(days=1)
    while not is_session(day):
        day -= pd.Timedelta(days=1)
    return day


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # An early version of this file saved Close as "Open", Open as "Close" and Volume as "Adj Close".
    if "Volume" not in df and "Adj Close" in df:
        last, high = (pd.to_numeric(df[c], errors="coerce").median() for c in ("Adj Close", "High"))
        if last > 100 * high:
            df = df.rename(columns={"Open": "Close", "Close": "Open", "Adj Close": "Volume"})
    df = df[[c for c in COLUMNS if c in df]]
    # Some files carry a leftover ticker row under the header: it has no date, so it drops out.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in df.columns.drop("Date"):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    df = df.dropna(subset=["Date", *PRICES]).sort_values("Date").drop_duplicates()
    # Two different prices for one day: nobody can say which is right, so the day counts as missing.
    return df[~df["Date"].duplicated(keep=False)].reset_index(drop=True)


def read_backup(path) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    df = tidy(pd.read_csv(path))
    return None if df.empty else df


def download(stock, start, end) -> pd.DataFrame:
    # Yahoo writes share classes with a dash: BRK.B is BRK-B there.
    with YAHOO:
        df = yf.download(stock.replace(".", "-"), start=start, end=end, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError("No rows returned from yfinance")
    df = df.reset_index()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    missing = [c for c in ["Date", *PRICES] if c not in df]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    df = tidy(df)
    # While the market is open, Yahoo's last row is an unfinished day.
    df = df[df["Date"] <= latest_session()]
    if df.empty:
        raise ValueError("No finished trading days returned from yfinance")
    return df


def possible(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Daily prices without the impossible ones, and the days those were on. Yahoo sends about one such day in 75,000.

    A price must be a positive number. If the close is more than 2% above the high or below the low, no price of that day
    can be trusted. The open may be outside: it is only used where it is compared with another one.
    """
    prices = df[PRICES]
    low, high = prices["Low"], prices["High"]
    odd = (prices <= 0) | np.isinf(prices)
    whole = (prices["Close"] < low * 0.98) | (prices["Close"] > high * 1.02)
    odd = odd.where(~whole, True)
    days = df.index[odd.any(axis=1)]
    return (df.assign(**prices.mask(odd)), days) if len(days) else (df, days)


def says_none(symbol: str, options: dict) -> bool:
    """Whether Yahoo itself says that it has no prices for this stock: in an error that says so, or in an answer about the
    stock without any price. Everything else is a failed request, and yfinance does not tell the two apart."""
    first, end = (int(pd.Timestamp(options[k], tz="America/New_York").timestamp()) for k in ("start", "end"))
    asked = {
        "period1": first, "period2": end, "interval": options.get("interval", "1d"),
        "includePrePost": options.get("prepost", False)}
    try:
        chart = YfData().get(CHART + symbol, params=asked).json()["chart"]
        if chart["error"]:
            return chart["error"]["description"].startswith(NO_PRICES)
        (answer,) = chart["result"]
        times, quote = answer.get("timestamp") or [], answer["indicators"]["quote"][0]
        if not times:
            return bool(answer["meta"]["symbol"]) and not any(quote.values())
        # A quiet stock may come with only today's price, whatever the period. In the period all four prices must be empty.
        asked_for = [first <= t < end for t in times]
        return bool(answer["meta"]["symbol"]) and not any(
            inside and price is not None
            for k in ("open", "high", "low", "close") for inside, price in zip(asked_for, quote[k], strict=True))
    except Exception:
        return False


def download_many(symbols: list[str], **options) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Prices by symbol, and the stocks Yahoo gave no answer for.

    A bulk download leaves out both the stocks without prices and those whose request failed. Asking for each missing one
    alone tells them apart: the first kind is in neither result, the second is tried again. If that does not help, the
    download ends there, and the stocks not asked for yet are returned as failed too.

    A day on which a stock did not trade keeps its row, with empty prices: a split can fall on it. A day that Yahoo left
    out has no row.
    """
    options, found = {"auto_adjust": False, "keepna": True, **options}, {}
    first, end = pd.Timestamp(options["start"]), pd.Timestamp(options["end"])
    for start in range(0, len(symbols), CHUNK):
        asked = symbols[start : start + CHUNK]
        for wait in WAITS:
            time.sleep(wait)
            with YAHOO:
                YfData.cache_get.cache_clear()  # yfinance remembers answers about past days, failed ones too
                try:
                    table = yf.download(asked, progress=False, group_by="ticker", threads=8, **options)
                except (OSError, YFException):
                    continue  # the connection, not the stocks: the same ones again
                there = set(table.columns.get_level_values(0)) if table is not None and len(table) else ()
                for symbol in [s for s in asked if s in there]:
                    df = table[symbol].dropna(how="all")  # the days that only other stocks have
                    times = df.index.tz_convert("America/New_York").tz_localize(None) if df.index.tz else df.index
                    df = df[(times >= first) & (times < end) & ~df.index.duplicated(keep=False)]
                    if df["Close"].notna().any():
                        found[symbol] = df
                missing = [s for s in asked if s not in found]
                with ThreadPoolExecutor(8) as pool:
                    none = list(pool.map(lambda s: says_none(s, options), missing))
            asked = [s for s, nothing in zip(missing, none) if not nothing]
            if not asked:
                break
        else:
            return found, asked + symbols[start + CHUNK :]
    return found, []


def details(symbol: str, part: str) -> dict:
    """One part of what Yahoo knows about a stock, or {} when it has nothing. A refused or failed request raises.

    yfinance's own readers turn a refusal into an empty answer.
    """
    name = symbol.replace(".", "-")
    asked = {"modules": part, "corsDomain": "finance.yahoo.com", "formatted": "false", "symbol": name}
    try:
        reply = YfData().get_raw_json(SUMMARY + name, params=asked)["quoteSummary"]
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 404:  # Yahoo does not know the stock
            return {}
        raise
    if reply.get("error"):
        raise ValueError(reply["error"])
    return (reply.get("result") or [{}])[0].get(part) or {}


def new_key() -> None:
    """Forget the key that Yahoo gave this run. After a refusal yfinance keeps the refusal itself as its key."""
    data = YfData()
    data._crumb = data._cookie = None


def replaces(new: pd.DataFrame, saved: pd.DataFrame | None) -> bool:
    """A download may only replace a saved file when it covers the same period or more."""
    if saved is None:
        return True
    week = pd.Timedelta(days=7)
    return new["Date"].iloc[0] <= saved["Date"].iloc[0] + week and new["Date"].iloc[-1] >= saved["Date"].iloc[-1]


def retrieveStock(stock, start_date=FIRST_DATE, end_date=None, retries=2):
    """Prices from start_date up to, not including, end_date. No end_date means up to the latest close.

    The whole history is fetched each time, so splits never leave old and new prices on different scales.
    """
    os.makedirs(BACKUP_DIR, exist_ok=True)
    path = os.path.join(BACKUP_DIR, f"{stock}.csv")
    saved = read_backup(path)

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) if end_date else latest_session() + pd.Timedelta(days=1)
    fetch_from = start if saved is None else min(start, saved["Date"].iloc[0])

    df = saved
    for attempt in range(retries):
        try:
            df = download(stock, f"{fetch_from:%Y-%m-%d}", f"{end:%Y-%m-%d}")
            if replaces(df, saved):
                df.to_csv(f"{path}.tmp", index=False)
                os.replace(f"{path}.tmp", path)
            else:
                print(f"{stock}: the download covers less than {path}, so the saved file was kept.")
            break
        except Exception as e:
            print(f"{stock}: attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(3)
    else:
        print(f"{stock}: using the saved file." if saved is not None else f"{stock}: no saved file to fall back on.")

    if df is None:
        return None
    df = df[(df["Date"] >= start) & (df["Date"] < end)].reset_index(drop=True)
    return None if df.empty else df
