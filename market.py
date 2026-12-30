"""Spots days when the expected range cannot be trusted, for any stock.

In a crisis most stocks break out of their ranges together. So this looks at 30 large companies, not at the one
on screen: a few misses in a row by a single stock are usually bad luck and say little about the next day.

The alarm is on when at least 40% of the last 5 days' closes landed outside their 80% ranges (20% is normal).

Tested on every day of 2019-2026. The rule was chosen on 2019-2024, where it was on for 30 days, and 60% of the
next closes landed inside, against 80% otherwise. It came on by the fourth day of the 2020 crash and stayed on
for most of it. On 2025-2026 it was on for 6 days and 75% landed inside: in April 2025 it came on only after the
two worst days. It recognises trouble that lasts. It cannot see a first shock coming.

Those figures are for bands before move_size.widening(). With it, about 7 in 10 closes held on alarm days.
"""

import os
import threading
from pathlib import Path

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

HISTORY = Path(__file__).resolve().parent / "DATA" / "market_misses.csv"

_lock = threading.Lock()
_latest: dict = {}


def daily_shares(prices: dict[str, pd.DataFrame], session: pd.Timestamp, days: int) -> pd.Series | None:
    """For each of the last days, the share of companies that closed outside their bands."""
    current = [df for df in prices.values() if len(df) and df["Date"].iloc[-1] == session]
    misses = [m for m in (outside_range(df, days) for df in current) if m is not None]
    if len(misses) < ENOUGH:
        return None
    table = pd.concat(misses, axis=1).sort_index()
    return table[table.notna().sum(axis=1) >= ENOUGH].mean(axis=1).astype(float)


def measure(shares: pd.Series, session: pd.Timestamp) -> dict | None:
    """The reading for one evening, from the last five days."""
    recent = shares[shares.index <= session].tail(DAYS)
    if len(recent) < DAYS or recent.index[-1] != session:
        return None
    share = float(recent.mean())
    return {
        "date": f"{session:%Y-%m-%d}", "share": round(share, 4), "alarm": share >= ALARM,
        "companies": len(COMPANIES), "days": DAYS,
    }


def shares() -> pd.Series | None:
    """Every day's share since 2019, for move_size.widening()."""
    if not HISTORY.exists():
        return None
    return pd.read_csv(HISTORY, parse_dates=["Date"]).set_index("Date")["Share"]


def save(found: pd.Series) -> pd.Series:
    """Add new days. A day already on file is never rewritten, so past bands stay as they were made."""
    old = shares()
    merged = found if old is None else pd.concat([old, found[~found.index.isin(old.index)]])
    merged = merged.sort_index().round(4)
    merged.rename("Share").rename_axis("Date").to_csv(f"{HISTORY}.tmp")
    os.replace(f"{HISTORY}.tmp", HISTORY)
    return merged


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
                known = shares()
                if known is None or known.index[-1] < session:
                    # Catch up on every day since the app was last open.
                    days = 2500 if known is None else len(pd.bdate_range(known.index[-1], session)) + DAYS
                    found = daily_shares(download(session), session, days)
                    known = save(found) if found is not None else known
                reading = measure(known, session)
            except Exception as e:
                print(f"The market check failed: {e}")
                reading = None
            if reading is None:
                return None  # not remembered, so the next look tries again
            _latest.clear()
            _latest.update(reading)
        return dict(_latest)


if __name__ == "__main__":
    # Rebuilds DATA/market_misses.csv from nothing if it is deleted. Takes a minute or two.
    print(state())
