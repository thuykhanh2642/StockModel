"""When each company reported, and when it is expected to next, from Yahoo. Times are New York time."""

import os

import pandas as pd
import yfinance as yf

EARNINGS_DIR = "Earnings"


def read_reports(path) -> pd.DatetimeIndex | None:
    """None means never checked. An empty result means Yahoo lists no reports, as for a fund."""
    if not os.path.exists(path):
        return None
    return pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path)["Report"]))


def fetch_reports(stock: str) -> pd.DatetimeIndex:
    table = yf.Ticker(stock.replace(".", "-")).get_earnings_dates(limit=60)
    if table is None or not len(table):
        return pd.DatetimeIndex([])
    return table.index.tz_convert("America/New_York").tz_localize(None)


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
