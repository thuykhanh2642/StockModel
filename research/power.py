"""How weak a slow-moving clue could be and still be seen, 5, 20 and 60 sessions ahead."""

# How well can a test see a slow-moving clue at 5, 20 and 60 sessions ahead? No financials used: random slow clues planted at a known strength.
import warnings, time

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

D = pd.read_pickle("D2.pkl")[0]
S = list(D.symbol.unique())
raw = pd.read_pickle("px_TUNE.pkl")
C = raw.xs("Close", axis=1, level=1)
C = C[C["SPY"].notna()]
O = raw.xs("Open", axis=1, level=1).reindex(C.index)
rng = np.random.default_rng(0)


def rk(a):
    return pd.DataFrame(a).rank(axis=1).sub(pd.DataFrame(a).rank(axis=1).mean(axis=1), axis=0).values


def ic(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a = rk(np.where(m, a, np.nan))
    b = rk(np.where(m, b, np.nan))
    return np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))


l = np.log(C[S])
v = l.diff().rolling(60).std()
real = {
    "1-year trend": (l.shift(20) - l.shift(250)).values,
    "calm stocks": -v.values,
    "small price range": -(l.rolling(250).max() - l.rolling(250).min()).values,
}
for h in (5, 20, 60):
    ex = (C.shift(-h) / O.shift(-1) - 1)[S]
    row = np.arange(len(C))
    y = C.index.year
    pick = row[(y >= 2012) & (y <= 2024)][::h]
    pick = pick[pick + h < len(C)]
    X = ex.values[pick]
    n = len(pick)
    out = []
    se = [np.std(ic(a[pick], X)) / np.sqrt(n) for a in real.values()]
    means = [ic(a[pick], X).mean() for a in real.values()]
    q = 1 / np.sqrt(len(S) - 1) / np.sqrt(n)
    print(
        f"{h:2d} sessions: {n} separate periods | noise if clues were pure chance {q:.4f} | noise of real slow clues {np.round(se, 4)} | smallest strength seen 4 times in 5 at the strict 99.6% level: {(2.88 + 0.84) * np.mean(se):.3f}, at 95%: {(1.96 + 0.84) * np.mean(se):.3f}"
    )
