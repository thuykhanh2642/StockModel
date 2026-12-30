"""Spots days when the expected range cannot be trusted, for any stock.

In a crisis most stocks break out of their ranges together. So this looks at 30 large companies, not at the one
on screen: a few misses in a row by a single stock are usually bad luck and say little about the next day.

The alarm is on when at least 40% of the last 5 days' closes landed outside their 80% ranges (20% is normal).

Tested on every day of 2019-2026. The rule was chosen on 2019-2024, where it was on for 30 days, and 60% of the
next closes landed inside, against 80% otherwise. It came on by the fourth day of the 2020 crash and stayed on
for most of it. On 2025-2026 it was on for 6 days and 75% landed inside: in April 2025 it came on only after the
two worst days. It recognises trouble that lasts. It cannot see a first shock coming.
"""

import threading

import pandas as pd
import yfinance as yf

import retrivingStock
from move_size import outside_range

# Fixed, so the alarm means the same whichever stocks you follow.
COMPANIES = (
    "A AAPL AMD BABA CME GME GOGO GOOG HON NVDA MSFT AMZN META TSLA JPM "
    "BAC XOM CVX JNJ PFE UNH WMT KO PG DIS NFLX INTC BA CAT NKE"
).split()
DAYS = 5
ALARM = 0.4
ENOUGH = 20  # companies needed for the share to mean anything

_lock = threading.Lock()
_latest: dict = {}


def measure(prices: dict[str, pd.DataFrame], session: pd.Timestamp) -> dict | None:
    """The share of closes outside their ranges over the last days up to the session."""
    current = [df for df in prices.values() if len(df) and df["Date"].iloc[-1] == session]
    misses = [m for m in (outside_range(df, DAYS) for df in current) if m is not None]
    if len(misses) < ENOUGH:
        return None
    share = sum(m.mean() for m in misses) / len(misses)
    return {
        "date": f"{session:%Y-%m-%d}",
        "share": round(float(share), 4),
        "alarm": bool(share >= ALARM),
        "companies": len(misses),
        "days": DAYS,
    }


def download(session: pd.Timestamp) -> dict[str, pd.DataFrame]:
    end = f"{session + pd.Timedelta(days=1):%Y-%m-%d}"
    with retrivingStock.YAHOO:
        table = yf.download(COMPANIES, start=retrivingStock.FIRST_DATE, end=end, auto_adjust=False, progress=False)
    prices = {}
    for company in COMPANIES:
        try:
            prices[company] = retrivingStock.tidy(table.xs(company, axis=1, level=1).reset_index())
        except KeyError:
            continue  # Yahoo left this one out today
    return prices


def state() -> dict | None:
    """Today's reading, worked out once per trading day. None when it could not be checked."""
    session = retrivingStock.latest_session()
    with _lock:
        if _latest.get("date") != f"{session:%Y-%m-%d}":
            try:
                reading = measure(download(session), session)
            except Exception as e:
                print(f"The market check failed: {e}")
                reading = None
            if reading is None:
                return None  # not remembered, so the next look tries again
            _latest.clear()
            _latest.update(reading)
        return dict(_latest)
