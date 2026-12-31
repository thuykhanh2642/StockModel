"""Try 14, scored."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sel import ranks, daily
from try14 import NAMES, VAR
from sklearn.metrics import roc_auc_score

P, I = pd.read_pickle("upg_out.pkl")
D, days = pd.read_pickle("um.pkl")
yr = D.date.dt.year.values
rng = np.random.default_rng(0)
xo = D.xo.values
k = np.flatnonzero((yr >= 2015) & np.isfinite(xo))
dv = D.date.values[k]
day, u = pd.factorize(dv, sort=True)
uy = pd.DatetimeIndex(u).year.values
r = ranks(xo[k], day)
Y = D.B5.values


def ci(v, q):
    n = len(v) // 60
    b = v[: n * 60].reshape(n, 60).mean(1)
    return np.percentile(b[rng.integers(0, n, (20000, n))].mean(1), q)


S = {n: daily(P[n][k], r, day) for n in VAR}
a = S["A: the app's inputs"]
print("scored days", len(u), "stock-days", len(k))
for n, v in S.items():
    d = v - a
    y = np.array([d[uy == t].mean() for t in range(2015, 2025)])
    l = ci(d, [2.5, 97.5])
    m = ci(d, [0.2, 99.8])
    wo = d[uy != 2015 + y.argmax()].mean()
    print(
        f"{n:32s} rank corr {v.mean():+.4f} AUC {np.mean([roc_auc_score(Y[k][yr[k] == t], P[n][k][yr[k] == t]) for t in range(2015, 2025)]):.4f} | minus A {d.mean():+.4f} 95% [{l[0]:+.4f},{l[1]:+.4f}] 99.6% [{m[0]:+.4f},{m[1]:+.4f}] better {int((y > 0).sum())}/10, without best year {wo:+.4f}"
    )
b = S["B: with ratings"]
print("B minus A by year", {t: round(float((b - a)[uy == t].mean()), 4) for t in range(2015, 2025)})
q = P["B: with ratings"][k]
h = np.isfinite(q)
act = pd.Series(np.load("UM.npy", mmap_mode="r")[k, 50] > 0)  # a note in the last 5 sessions
R = {
    "beats": np.ones(len(D)),
    "lags": np.zeros(len(D)),
    "trend20": (D.x20 > 0).values,
    "trend250": (D.x250 > 0).values,
    "reverse5": (D.x5 <= 0).values,
}
for n in list(VAR)[:3]:
    c = np.zeros(len(D), bool)
    z = np.abs(P[n] - 0.5)
    for t in range(2015, 2025):
        c |= (yr == t) & (z > np.quantile(z[(yr >= t - 2) & (yr < t)], 0.9))
    ok = ((P[n] > 0.5) == Y)[c].astype(float)
    acc = {s: (v[c] == Y[c]).mean() for s, v in R.items()}
    best = max(acc, key=acc.get)
    bb = (R[best][c] == Y[c]).astype(float)
    g = (
        pd.DataFrame({"d": D.date.values[c], "a": ok, "b": bb})
        .groupby("d")
        .agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
        .reindex(u, fill_value=0)
    )
    G = g.groupby(np.arange(len(g)) // 60).sum().values
    w = G[rng.integers(0, len(G), (20000, len(G)))].sum(1)
    d = (w[:, 0] - w[:, 1]) / w[:, 2] * 100
    e = g.groupby(uy).sum()
    e = (e.a - e.b) / e.n
    print(
        f"calls, {n:24s} {c.sum() / (yr >= 2015).sum():.1%} of days, right {ok.mean() * 100:.2f}%, best simple rule {best} {acc[best] * 100:.2f}%, edge {(ok - bb).mean() * 100:+.2f} 95% [{np.percentile(d, 2.5):+.2f},{np.percentile(d, 97.5):+.2f}] 99.6% [{np.percentile(d, 0.2):+.2f},{np.percentile(d, 99.8):+.2f}] years {int((e > 0).sum())}/10"
    )
g = np.mean([I["B: with ratings", t] for t in range(2015, 2025)], 0)
print(
    "share of the model's splitting gain that goes to ratings: %.1f%% (12 of 54 inputs = 22%%)" % (g[42:].sum() * 100),
    {x: round(v * 100, 1) for x, v in sorted(zip(NAMES, g[42:]), key=lambda t: -t[1])},
)
