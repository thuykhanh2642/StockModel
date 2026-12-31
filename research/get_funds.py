"""Sector labels and the sector, rates and credit funds, up to the end of 2024."""

import warnings

warnings.filterwarnings("ignore")
import pandas as pd, yfinance as yf, time
from concurrent.futures import ThreadPoolExecutor
from lists import *

F = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "VNQ",
    "Communication Services": "VOX",
}
px = yf.download(
    sorted(set(F.values())) + ["^TNX", "^IRX", "LQD", "IEF", "HYG"],
    start="2004-01-01",
    end="2025-01-01",
    auto_adjust=True,
    progress=False,
    threads=8,
)["Close"]


def sec(s):
    for _ in range(3):
        try:
            return s, yf.Ticker(s).info.get("sector")
        except Exception:
            time.sleep(1)
    return s, None


with ThreadPoolExecutor(6) as ex:
    m = dict(ex.map(sec, TUNE))
print("no sector:", [s for s, v in m.items() if v not in F])
print(px.apply(lambda c: c.first_valid_index().date()).to_dict())
print(pd.Series(m).value_counts().to_dict())
pd.to_pickle((px, {s: F.get(v, "SPY") for s, v in m.items()}), "extra.pkl")
