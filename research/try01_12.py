"""Tries 1 to 12: up or down, and beating SPY, 5, 10 or 15 days ahead: python ../try01_12.py 5"""

import sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

h = int(sys.argv[1])
D, X, days = pd.read_pickle("D.pkl")
rng = np.random.default_rng(0)
t0 = time.time()
Y = range(2012, 2025)


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.01)),
        "trees": HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.03,
            max_leaf_nodes=8,
            min_samples_leaf=500,
            l2_regularization=10,
            random_state=0,
        ),
    }


def report(tag, T, right, base, p, y):
    g = (
        pd.DataFrame({"date": T.date.values, "a": right.astype(float), "b": base.astype(float)})
        .groupby("date")
        .agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    )
    blk = np.arange(len(g)) // 60
    G = g.groupby(blk).sum().values
    pick = rng.integers(0, len(G), (4000, len(G)))
    q = G[pick].sum(1)
    d = (q[:, 0] - q[:, 1]) / q[:, 2] * 100
    lo, hi = np.percentile(d, [0.2, 99.8])
    l5, h5 = np.percentile(d, [2.5, 97.5])
    yr = g.groupby(g.index.year).sum()
    yd = (yr.a - yr.b) / yr.n * 100
    tot = g.sum()
    e = (tot.a - tot.b) / tot.n * 100
    rest = yr.drop(yd.idxmax()).sum()
    wo = (rest.a - rest.b) / rest.n * 100
    ok = lo > 0 and (yd > 0).sum() >= 9 and wo > 0
    print(
        f"{tag:24s} right {tot.a / tot.n * 100:5.2f}%  simple {tot.b / tot.n * 100:5.2f}%  edge {e:+5.2f} [95% {l5:+.2f},{h5:+.2f}] [99.6% {lo:+.2f},{hi:+.2f}]  years {(yd > 0).sum()}/13  w/o best {wo:+.2f}  auc {roc_auc_score(y, p):.4f}  {'PASS' if ok else 'fail'}"
    )


for q in "AB":
    lab = f"{q}{h}"
    E = D[D[lab].notna()].copy()
    y = E[lab].values
    end = days[np.minimum(E.i.values + h, len(days) - 1)]
    P = {k: np.full(len(E), np.nan) for k in models()}
    common = np.full(len(E), np.nan)
    leak = 0.05 * (2 * y - 1) + rng.standard_normal(len(E))
    P["planted signal"] = np.full(len(E), np.nan)
    for yr in Y:
        tr = (end < pd.Timestamp(yr, 1, 1)) & (E.i.values % 5 == 0)
        te = (E.date.dt.year == yr).values
        common[te] = float(y[tr].mean() > 0.5)
        for k, m in models().items():
            P[k][te] = m.fit(E[X].values[tr], y[tr]).predict_proba(E[X].values[te])[:, 1]
        if q == "B":
            Z = np.c_[E[X].values, leak]
            P["planted signal"][te] = models()["logistic"].fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    te = ~np.isnan(common)
    T = E[te]
    yt = y[te]
    r20, r250, r5 = ("r20", "r250", "r5") if q == "A" else ("x20", "x250", "x5")
    S = {
        "commoner": common[te],
        "trend20": (T[r20] > 0).values,
        "trend250": (T[r250] > 0).values,
        "reverse5": (T[r5] <= 0).values,
    }
    acc = {k: (v == yt).mean() for k, v in S.items()}
    best = max(acc, key=acc.get)
    print(
        f"\n{h} days, {'UP?' if q == 'A' else 'BEATS SPY?'}  rows {len(yt)}  simple rules:",
        {k: round(v * 100, 2) for k, v in acc.items()},
        "best:",
        best,
    )
    for k in P:
        if np.isnan(P[k][te]).all():
            continue
        report(k, T, (P[k][te] > 0.5) == yt, S[best] == yt, P[k][te], yt)
print("seconds", round(time.time() - t0))
