"""Try 13: XGBoost that makes a call on about 1 day in 10. The line that counts is 'XGBoost, all inputs', 10%."""

import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

SCR = "scramble" in sys.argv
H = 5
from functools import lru_cache


@lru_cache(1)
def data():
    D, X, oth, ins, days = pd.read_pickle("D2.pkl")
    D = D[D.B5.notna()].reset_index(drop=True)
    y = D.B5.values.copy()
    rng = np.random.default_rng(1)
    if SCR:
        y = rng.permutation(y)
    leak = 0.05 * (2 * y - 1) + rng.standard_normal(len(y))
    return D, y, X, oth, ins, leak, days[np.minimum(D.i.values + H, len(days) - 1)]


def xg(seed):
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.5,
        colsample_bytree=0.5,
        min_child_weight=300,
        reg_lambda=10,
        tree_method="hist",
        n_jobs=3,
        random_state=seed,
        base_score=0.5,
    )


def job(a):
    name, yr = a
    D, y, X, oth, ins, leak, end = data()
    te = (D.date.dt.year == yr).values
    tr = (end < pd.Timestamp(yr, 1, 1)) & (D.i.values % 5 == 0)
    cols = {"XGBoost, all inputs": X + oth + ins, "XGBoost, old inputs": X, "XGBoost, no insiders": X + oth}.get(
        name, X + oth + ins
    )
    Z = D[cols].astype("float32").values
    if name == "planted signal":
        Z = np.c_[Z, leak]
    if name.startswith(("XGB", "planted")):
        p = np.mean([xg(s).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1] for s in range(3)], 0)
    elif name == "Random forest":
        Z = np.nan_to_num(Z)
        p = (
            RandomForestClassifier(
                100, max_depth=8, min_samples_leaf=200, max_features=0.15, max_samples=0.5, n_jobs=3, random_state=0
            )
            .fit(Z[tr], y[tr])
            .predict_proba(Z[te])[:, 1]
        )
    else:
        Z = np.clip(np.nan_to_num(Z), -50, 50)
        p = (
            make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))
            .fit(Z[tr], y[tr])
            .predict_proba(Z[te])[:, 1]
        )
    return name, yr, p, y[tr].mean()


NAMES = [
    "XGBoost, all inputs",
    "XGBoost, no insiders",
    "XGBoost, old inputs",
    "Random forest",
    "Logistic regression",
    "planted signal",
]
if __name__ == "__main__":
    t0 = time.time()
    D, y, *_ = data()
    Y = range(2010, 2025)
    P = {n: np.full(len(D), np.nan) for n in NAMES}
    yrs = D.date.dt.year.values
    with ProcessPoolExecutor(7) as ex:
        for n, yr, p, _ in ex.map(job, [(n, yr) for yr in reversed(Y) for n in NAMES]):
            P[n][yrs == yr] = p
    pd.to_pickle(P, "P_scr.pkl" if SCR else "P.pkl")
    rng = np.random.default_rng(0)
    S = {
        "beats": np.ones(len(D)),
        "lags": np.zeros(len(D)),
        "trend20": (D.x20 > 0).values,
        "trend250": (D.x250 > 0).values,
        "reverse5": (D.x5 <= 0).values,
    }
    for n in NAMES:
        for share in (0.10, 0.20, 1.0):
            c = np.zeros(len(D), bool)
            dist = np.abs(P[n] - 0.5)
            for yr in range(2012, 2025):
                past = dist[(yrs >= yr - 2) & (yrs < yr)]
                c |= (yrs == yr) & (dist > (np.quantile(past, 1 - share) if share < 1 else -1))
            T = D[c]
            yt = y[c]
            r = ((P[n][c] > 0.5) == yt).astype(float)
            acc = {k: (v[c] == yt).mean() for k, v in S.items()}
            best = max(acc, key=acc.get)
            b = (S[best][c] == yt).astype(float)
            side = np.where(P[n][c] > 0.5, 1, -1)
            g = (
                pd.DataFrame({"d": T.date.values, "a": r, "b": b, "x": T.ex5.values * side})
                .groupby("d")
                .agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"), x=("x", "sum"))
                .reindex(np.unique(D.date[yrs >= 2012]), fill_value=0)
            )
            G = g.groupby(np.arange(len(g)) // 60).sum().values
            q = G[rng.integers(0, len(G), (4000, len(G)))].sum(1)
            d = (q[:, 0] - q[:, 1]) / q[:, 2] * 100
            lo, hi = np.percentile(d, [0.2, 99.8])
            l5, h5 = np.percentile(d, [2.5, 97.5])
            ra = np.percentile(q[:, 0] / q[:, 2] * 100, [2.5, 97.5])
            yr = g.groupby(g.index.year).sum()
            e = (yr.a - yr.b) / yr.n.clip(lower=1) * 100
            w = yr.drop(e.idxmax()).sum()
            right = r.mean() * 100
            wo = (w.a - w.b) / w.n * 100
            ok = right >= 52 and lo > 0 and (e > 0).sum() >= 9 and wo > 0 and (yr.n > 0).all()
            print(
                f"{n:22s} {share:4.0%} calls {len(r):6d} ({c.sum() / (yrs >= 2012).sum():.1%}) right {right:5.2f}% [{ra[0]:.1f},{ra[1]:.1f}]  {best} {acc[best] * 100:5.2f}%  edge {(r - b).mean() * 100:+.2f} [95% {l5:+.2f},{h5:+.2f}] [99.6% {lo:+.2f},{hi:+.2f}]  years {(e > 0).sum()}/13 w/o best {wo:+.2f}  up-calls {(side > 0).mean():.0%} gain/call {g.x.sum() / len(r) * 100:+.3f}%  {'PASS' if ok else 'fail'}"
            )
        if n == NAMES[0]:
            print("   by year, 10%: see P.pkl")
    print("seconds", round(time.time() - t0))
