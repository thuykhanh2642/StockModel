"""Try 15: seven financial clues, 60 trading days ahead, on members of the 2012 index."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from finfeats import *

w = pd.read_pickle("wiki2012.pkl")
sec0 = dict(zip(w["Ticker symbol"].str.replace(".", "-", regex=False), w["GICS Sector"].str.strip()))
M = members
sec = pd.Series({s: sec0.get(U[s]["old"]) for s in M})
sec["GOOG"] = "Information Technology"
print("sectors", sec.isna().sum(), "unknown", sec.value_counts().to_dict())
days = P.index[P["Close"]["SPY"].notna()]
F = filings()
X = daily(F, days)
a = np.stack([X[s][0] for s in M]).transpose(1, 0, 2)  # day, stock, clue
Ac = P["Adj Close"].reindex(days)
Ao = P["Open"].reindex(days) * Ac / P["Close"].reindex(days)
l = np.log(Ac[M])
d = l.diff()
m = np.log(Ac["SPY"]).diff()
vol = d.rolling(60).std()
beta = d.rolling(250).cov(m).div(m.rolling(250).var(), axis=0)
mom = l.shift(20) - l.shift(250)
size = np.log((P["Volume"][M] * P["Close"][M]).reindex(days).rolling(250, min_periods=100).mean())
ctrl = np.stack([x.values for x in (beta, vol, mom, size)], 2)
dum = pd.get_dummies(sec).astype(float).values


def pr(v):
    n = np.isfinite(v).sum(1, keepdims=True)
    return (pd.DataFrame(v).rank(axis=1).values - 0.5) / n


R = np.stack([pr(a[:, :, j]) for j in range(7)], 2)


def score(keep):
    r = R[:, :, keep]
    c = np.isfinite(r).sum(2)
    return np.where(c >= min(5, len(keep)), np.nanmean(r, 2), np.nan)


V = {"ALL SEVEN CLUES": score(list(range(7)))}
V.update({CLUES[j]: R[:, :, j] for j in range(7)})
V.update({"without " + CLUES[j]: score([i for i in range(7) if i != j]) for j in range(7)})


def ics(h, V, neutral=True):
    f = (Ac.shift(-h) / Ao.shift(-1) - 1)[M].values
    T = np.flatnonzero((days >= "2012-01-04") & (np.arange(len(days)) + h < len(days)))
    O = {k: np.full(len(T), np.nan) for k in V}
    base = V[next(iter(V))]
    for n, t in enumerate(T):
        for k, v in V.items():
            ok = np.isfinite(f[t]) & np.isfinite(v[t]) & np.isfinite(ctrl[t]).all(1)
            r = pd.Series(f[t][ok]).rank().values
            c = pd.Series(v[t][ok]).rank().values
            if neutral:
                Z = ctrl[t][ok]
                Z = (Z - Z.mean(0)) / Z.std(0)
                Q = np.c_[dum[ok], Z]
                Q = Q[:, np.abs(Q).sum(0) > 0]
                e = np.c_[r, c]
                e = e - Q @ np.linalg.lstsq(Q, e, rcond=None)[0]
                r, c = e.T
            O[k][n] = np.corrcoef(r, c)[0, 1]
    return days[T], O


rng = np.random.default_rng(0)


def ci(v, b, q):
    n = len(v) // b
    x = v[: n * b].reshape(n, b).mean(1)
    return np.percentile(x[rng.integers(0, n, (20000, n))].mean(1), q)


def show(k, t, v, b):
    y = pd.Series(v).groupby(t.year).mean()
    wo = v[t.year != y.idxmax()].mean()
    lo = ci(v, b, [2.5, 97.5])
    st = ci(v, b, [0.15, 99.85])
    print(
        f"  {k:26s} {v.mean():+.4f}  95% [{lo[0]:+.4f},{lo[1]:+.4f}]  99.7% [{st[0]:+.4f},{st[1]:+.4f}]  years above 0: {(y > 0).sum()}/{len(y)}  without best year {wo:+.4f}"
    )
    return y


if __name__ == "__main__":
    print(
        "members with a score per day", np.isfinite(V["ALL SEVEN CLUES"][days >= "2012-01-04"]).sum(1).mean().round(0)
    )
    from concurrent.futures import ProcessPoolExecutor

    S = {"ALL SEVEN CLUES": V["ALL SEVEN CLUES"]}
    with ProcessPoolExecutor(4) as ex:
        a60, a20, a5, raw = [ex.submit(ics, *x) for x in ((60, V), (20, S), (5, S), (60, S, False))]
        a60, a20, a5, raw = [x.result() for x in (a60, a20, a5, raw)]
    print("60 SESSIONS AHEAD (the test)")
    t, O = a60
    y = [show(k, t, v, 120) for k, v in O.items()][0]
    print("  by year", y.round(3).to_dict())
    print(
        "  2012-17 %+.4f, 2018-24 %+.4f"
        % (O["ALL SEVEN CLUES"][t.year < 2018].mean(), O["ALL SEVEN CLUES"][t.year >= 2018].mean())
    )
    for n, (t, O), b in (
        ("20 sessions", a20, 120),
        ("5 sessions", a5, 60),
        ("60 sessions, sector and market effects left in", raw, 120),
    ):
        print(n)
        show("ALL SEVEN CLUES", t, O["ALL SEVEN CLUES"], b)
    pd.to_pickle((a60, a20, a5, raw), "t15.pkl")
