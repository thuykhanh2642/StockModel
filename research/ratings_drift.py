"""What prices do on the day of a rating change and afterwards."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from try14 import events

U = events()
raw = pd.read_pickle("px_TUNE.pkl")
C = raw.xs("Close", axis=1, level=1)
C = C[C["SPY"].notna()]
days = C.index
O = raw.xs("Open", axis=1, level=1).reindex(days)
rng = np.random.default_rng(0)
U["pos"] = days.searchsorted(U.when)
col = {s: i for i, s in enumerate(C.columns)}
own = [s for s in U.symbol.unique()]
K = {
    "upgrades": U.ud == 1,
    "downgrades": U.ud == -1,
    "target raised 10% or more": U.chg >= np.log(1.1),
    "target cut 10% or more": U.chg <= np.log(0.9),
}
print("average move against SPY, less the average of all 110 stocks, from the NEXT open; in %; [95% by quarter]")
d0 = C / C.shift(1) - 1
d0 = d0.sub(d0[own].mean(axis=1), axis=0).values
F = {}
for h in (5, 20, 60):
    f = C.shift(-h) / O.shift(-1) - 1
    F[h] = f.sub(f[own].mean(axis=1), axis=0).values
for n, m in K.items():
    g = U[m & (U.pos < len(days) - 1)].drop_duplicates(["symbol", "pos"])
    j = g.symbol.map(col).values
    out = f"{n:27s} {len(g):5d}  that day {np.nanmean(d0[g.pos.values, j]) * 100:+.2f}"
    for h in (5, 20, 60):
        v = pd.Series(F[h][g.pos.values, j] * 100).dropna()
        q = pd.PeriodIndex(days[g.pos.values[v.index]], freq="Q")
        s = v.groupby(q.astype(str)).agg(["sum", "size"]).values
        w = s[rng.integers(0, len(s), (5000, len(s)))].sum(1)
        w = w[:, 0] / w[:, 1]
        out += f" | next {h}: {v.mean():+.2f} [{np.percentile(w, 2.5):+.2f},{np.percentile(w, 97.5):+.2f}]"
    print(out)
