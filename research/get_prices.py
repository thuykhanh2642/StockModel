"""Download prices and earnings reports from Yahoo: python ../get_prices.py TUNE 2025-01-01"""

import sys, time, warnings

warnings.filterwarnings("ignore")
import pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
from lists import *

which, end = sys.argv[1], sys.argv[2]
assert which == "TUNE", "the reserved stocks stay unseen"
names = globals()[which]
t = time.time()
px = yf.download(
    names + ["SPY", "^VIX"], start="2004-01-01", end=end, auto_adjust=True, progress=False, threads=8, group_by="ticker"
)
px.to_pickle(f"px_{which}.pkl")
print("prices", round(time.time() - t), "s", px.shape, "missing:", [n for n in names if px[n]["Close"].count() < 750])


def rep(s):
    for _ in range(2):
        try:
            d = yf.Ticker(s).get_earnings_dates(limit=100)
            d = d.rename(columns=str)
            d["symbol"] = s
            return d
        except Exception as e:
            err = e
            time.sleep(1)
    return f"{s}: {type(err).__name__} {str(err)[:80]}"


with ThreadPoolExecutor(6) as ex:
    out = list(ex.map(rep, names))
bad = [o for o in out if isinstance(o, str)]
good = [o for o in out if not isinstance(o, str)]
r = pd.concat(good)
r.to_pickle(f"rep_{which}.pkl")
print("reports", round(time.time() - t), "s", len(r), list(r.columns), "failed", len(bad), bad[:3])
print(r.index.min(), r.groupby("symbol").size().describe()[["min", "50%"]].to_dict())
