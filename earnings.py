"""When each company reported, and when it is expected to next, from Yahoo. Times are New York time."""

import os

import pandas as pd
import yfinance as yf
from yfinance.data import YfData

EARNINGS_DIR = "Earnings"
PAGE = "https://finance.yahoo.com/calendar/earnings?symbol={}&offset=0&size={}"  # where yfinance reads the dates


def read_reports(path) -> pd.DatetimeIndex | None:
    """None means never checked. An empty result means Yahoo lists no reports, as for a fund."""
    if not os.path.exists(path):
        return None
    return pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path)["Report"]))


def table(stock: str, limit: int) -> pd.DataFrame | None:
    """Yahoo's list of reports, or None when it lists none. A page that failed raises."""
    name = stock.replace(".", "-")
    YfData.cache_get.cache_clear()  # it keeps pages for as long as the app runs, failed ones too
    found = yf.Ticker(name).get_earnings_dates(limit=limit)
    if found is not None and len(found):
        return found
    # yfinance says the same about a page that failed. This looks at the page it has just read.
    YfData().cache_get(PAGE.format(name, limit)).raise_for_status()
    return None


def fetch_reports(stock: str) -> pd.DatetimeIndex:
    found = table(stock, 60)
    if found is None:
        return pd.DatetimeIndex([])
    return found.index.tz_convert("America/New_York").tz_localize(None)


def refresh_reports(stock: str) -> bool:
    """Save the latest dates. On failure the saved ones stay as they are."""
    path = os.path.join(EARNINGS_DIR, f"{stock}.csv")
    try:
        found = fetch_reports(stock)
    except Exception as e:
        print(f"{stock}: earnings dates could not be fetched: {e}")
        return False
    saved = read_reports(path)
    if saved is not None and len(saved):
        if not len(found):
            print(f"{stock}: Yahoo returned no earnings dates, so the saved ones were kept.")
            found = saved
        # Yahoo is right about everything it still lists, including dates that moved.
        found = found.append(saved[saved < found.min()])
    os.makedirs(EARNINGS_DIR, exist_ok=True)
    pd.DataFrame({"Report": found.unique().sort_values()}).to_csv(f"{path}.tmp", index=False)
    os.replace(f"{path}.tmp", path)
    return True
