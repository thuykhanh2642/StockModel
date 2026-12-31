"""The same with sector and market effects removed, and with more stocks."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

D = pd.read_pickle("D2.pkl")[0]
S = list(D.symbol.unique())
raw = pd.read_pickle("px_TUNE.pkl")
C = raw.xs("Close", axis=1, level=1)
C = C[C["SPY"].notna()]
O = raw.xs("Open", axis=1, level=1).reindex(C.index)
V = raw.xs("Volume", axis=1, level=1).reindex(C.index)
E = pd.read_pickle("extra.pkl")
sec = pd.Series(E[1]).reindex(S).fillna("?")
l = np.log(C[S])
d = l.diff()
m = np.log(C["SPY"]).diff()
vol = d.rolling(60).std()
beta = d.rolling(250).cov(m).div(m.rolling(250).var(), axis=0)
mom = l.shift(20) - l.shift(250)
size = np.log((V[S] * C[S]).rolling(250, min_periods=100).mean())
ex = d.sub(beta.mul(m, axis=0))
vx = np.log(C["^VIX"].ffill()).diff()
tn = E[0]["^TNX"].reindex(C.index).ffill().diff()
sens = lambda x: ex.rolling(500, min_periods=250).cov(x).div(x.rolling(500, min_periods=250).var(), axis=0)
clue = {
    "3-year past return": (l.shift(250) - l.shift(750)).values,
    "sensitivity to interest rates": sens(tn).values,
    "sensitivity to fear": sens(vx).values,
    "cheapness against 5 years ago": -(l - l.rolling(1250, min_periods=750).mean()).values,
}
dum = pd.get_dummies(sec).astype(float).values
rank = lambda a: pd.Series(a).rank().values
rng = np.random.default_rng(0)


def noise(h, neutral, cols):
    f = (C.shift(-h) / O.shift(-1) - 1)[S].values
    y = C.index.year
    pick = np.arange(len(C))[(y >= 2012) & (y <= 2024)][::h]
    pick = pick[pick + h < len(C)]
    out = {k: [] for k in clue}
    for t in pick:
        base = np.c_[beta.values[t], vol.values[t], mom.values[t], size.values[t]]
        ok = np.isfinite(f[t]) & np.isfinite(base).all(1)
        ok &= np.isin(np.arange(len(S)), cols)
        for k, a in clue.items():
            g = ok & np.isfinite(a[t])
            r = rank(f[t][g])
            c = rank(a[t][g])
            if neutral:
                B = base[g]
                B = (B - B.mean(0)) / B.std(0)
                X = np.c_[dum[g][:, dum[g].sum(0) > 0], B]
                r = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
                c = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
            out[k].append(np.corrcoef(r, c)[0, 1])
    return np.mean([np.std(v) / np.sqrt(len(v)) for v in out.values()]), len(pick)


al = np.arange(len(S))
for h in (5, 20, 60):
    a, n = noise(h, False, al)
    b, _ = noise(h, True, al)
    hf = np.mean([noise(h, True, rng.permutation(al)[:60])[0] for _ in range(3)])
    # variance = shared part + own part / number of stocks
    own = (hf**2 - b**2) / (1 / 60 - 1 / 110)
    shared = max(b**2 - own / 110, 0)
    f = lambda N: np.sqrt(shared + own / N)
    print(
        f"{h:2d} sessions, {n} periods: noise as is {a:.4f}, effects removed {b:.4f} (60 stocks {hf:.4f}) -> 400 stocks about {f(400):.4f} | strength needed, 95% level: 110 stocks {2.8 * b:.3f}, 400 stocks {2.8 * f(400):.3f}; strict level: {3.72 * b:.3f}, {3.72 * f(400):.3f}"
    )
