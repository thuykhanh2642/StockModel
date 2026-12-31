"""Daily prices: Yahoo first, the saved file in Backup/ if that fails."""

import os
import threading
import time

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

BACKUP_DIR = "Backup"
FIRST_DATE = "2017-01-01"
PRICES = ["Open", "High", "Low", "Close"]
COLUMNS = ["Date", *PRICES, "Adj Close", "Volume"]
# yfinance collects downloads in shared variables, so two at once could mix up their prices.
YAHOO = threading.Lock()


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
        Holiday("Day of mourning for George H. W. Bush", year=2018, month=12, day=5),
        Holiday("Day of mourning for Jimmy Carter", year=2025, month=1, day=9),
    ]


def is_session(day: pd.Timestamp) -> bool:
    return day.weekday() < 5 and MarketHolidays().holidays(day, day).empty


def next_sessions(days, count: int = 1) -> pd.DatetimeIndex:
    """The trading day that comes `count` sessions after each of these days."""
    days = pd.DatetimeIndex(days)
    if days.empty:
        return days
    first, last = days.min(), days.max() + pd.Timedelta(days=2 * count + 10)
    sessions = pd.bdate_range(first, last).difference(MarketHolidays().holidays(first, last))
    return sessions[sessions.searchsorted(days, side="right") + count - 1]


def next_session(day: pd.Timestamp) -> pd.Timestamp:
    return next_sessions([day])[0]


def follows(dates: pd.Series, count: int = 1) -> pd.Series:
    """Whether the row `count` places down is really that many trading days later.

    When a day is missing from the data it is not, and the row must not pass for the next close.
    """
    return dates.shift(-count) <= pd.Series(next_sessions(dates, count), index=dates.index)


def latest_session(now=None) -> pd.Timestamp:
    """The last trading day whose US closing price is final."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    day = now.normalize()
    if now < day + pd.Timedelta(hours=16, minutes=15):
        day -= pd.Timedelta(days=1)
    day = day.tz_localize(None)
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
    return df.dropna(subset=["Date", *PRICES]).sort_values("Date").reset_index(drop=True)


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
