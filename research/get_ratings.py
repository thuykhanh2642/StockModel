"""Download dated analyst ratings from Yahoo for the 110 stocks."""

import time, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor

import lists

P = pd.read_pickle("px_TUNE.pkl")
S = sorted(s for s in lists.TUNE if P[s]["Close"].count() >= 750)  # the 110 with enough prices

assert not set(S) & set(lists.FINAL)


def one(s):
    for k in range(3):
        try:
            u = yf.Ticker(s.replace(".", "-")).upgrades_downgrades
            return u.reset_index().assign(symbol=s) if u is not None and len(u) else None
        except Exception as e:
            err = e
            time.sleep(2)
    print(s, "failed", type(err).__name__)


if __name__ == "__main__":
    t = time.time()
    yf.Ticker("MSFT").upgrades_downgrades
    with ThreadPoolExecutor(4) as ex:
        R = [r for r in ex.map(one, S) if r is not None]
    U = pd.concat(R, ignore_index=True)
    pd.to_pickle(U, "upg_TUNE.pkl")
    print(len(S), "asked", U.symbol.nunique(), "got", len(U), "rows", round(time.time() - t), "s")
    print("without:", set(S) - set(U.symbol))
