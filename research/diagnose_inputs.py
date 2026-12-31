"""Diagnosis: which groups of inputs help on new years."""

import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, xgboost as xgb

G = {
    "last 1-20 days' move": ["r1", "r5", "r10", "r20"],
    "60-250 day trend": ["r60", "r120", "r250", "hi", "lo"],
    "short move against SPY": ["x5", "x20"],
    "long move against SPY": ["x60", "x250"],
    "against its sector": ["insec5", "insec20", "insec60"],
    "sector against SPY": ["sec5", "sec20", "sec60"],
    "volatility": ["vol", "volr"],
    "volume": ["vm"],
    "earnings": ["sur", "react", "near"],
    "insiders": None,
    "market mood (SPY, VIX)": ["m5", "m20", "m60", "m250", "mvol", "vix", "vix5"],
    "rates and credit": ["tnx5", "tnx20", "tnx60", "ig5", "ig20", "ig60", "hy5", "hy20", "hy60", "slope"],
    "5 junk columns": None,
}


def job(y):
    M = np.load("M.npy", mmap_mode="r")
    sets, cols, info, syms = pd.read_pickle("m.pkl")
    f = sets["base"] + sets["junk"]
    ix = [cols.index(c) for c in f]
    g = dict(G)
    g["insiders"] = [c for c in f if c.startswith(("buy", "sell"))]
    g["5 junk columns"] = sets["junk"]
    T = np.flatnonzero((info.end < pd.Timestamp(y, 1, 1)).values & (info.i % 5 == 0).values)
    E = np.flatnonzero((info.date.dt.year == y).values)
    Y = info.y.values
    A = np.asarray(M[T][:, ix])
    B = np.asarray(M[E][:, ix]).copy()
    d = info.date.values[E]
    rng = np.random.default_rng(y)
    ms = [
        xgb.XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.5,
            colsample_bytree=0.5,
            min_child_weight=300,
            reg_lambda=10,
            tree_method="hist",
            n_jobs=3,
            random_state=s,
            base_score=0.5,
        ).fit(A, Y[T])
        for s in range(2)
    ]
    pr = lambda Z: np.mean([m.predict_proba(Z)[:, 1] for m in ms], 0)
    rk = pd.Series(info.ex.values[E]).groupby(d).rank(pct=True).values
    ic = lambda p: float(
        pd.DataFrame(dict(d=d, p=pd.Series(p).groupby(d).rank(pct=True).values, r=rk))
        .groupby("d")
        .apply(lambda q: q.p.corr(q.r))
        .mean()
    )
    from sklearn.metrics import roc_auc_score

    p0 = pr(B)
    b = (roc_auc_score(Y[E], p0), ic(p0))
    out = {}
    for k, c in g.items():
        j = [f.index(v) for v in c]
        r = []
        for _ in range(3):
            Z = B.copy()
            q = rng.permutation(len(B))
            Z[:, j] = B[q][:, j]
            p = pr(Z)
            r.append((b[0] - roc_auc_score(Y[E], p), b[1] - ic(p)))
        out[k] = np.mean(r, 0)
    gain = np.mean([m.feature_importances_ for m in ms], 0)
    return y, b, out, dict(zip(f, gain))


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(job, range(2012, 2025)))
    gain = pd.DataFrame([r[3] for r in R])
    share = gain.mean().sort_values(ascending=False) / gain.mean().sum()
    print("what the model leans on (share of gain):")
    print((share * 100).round(1).head(15).to_dict())
    print(
        "junk columns:",
        (share[[c for c in share.index if c.startswith("JUNK")]] * 100).round(2).to_dict(),
        "| real columns below the best junk one:",
        int(
            (
                share[[c for c in share.index if not c.startswith("JUNK")]]
                < share[[c for c in share.index if c.startswith("JUNK")]].max()
            ).sum()
        ),
        "of 50",
    )
    print("\nwhat helps on new years: loss when a group is shuffled")
    t = []
    for k in G:
        a = np.array([r[2][k] for r in R])
        se = a.std(0, ddof=1) / np.sqrt(len(a))
        t.append(
            (
                k,
                a[:, 0].mean() * 1e4,
                a[:, 0].mean() / se[0],
                int((a[:, 0] > 0).sum()),
                a[:, 1].mean() * 1e3,
                a[:, 1].mean() / se[1],
                int((a[:, 1] > 0).sum()),
            )
        )
    print(
        pd.DataFrame(t, columns=["group", "AUC loss x1e4", "t", "years>0", "rankcorr loss x1e3", "t2", "years2>0"])
        .sort_values("AUC loss x1e4", ascending=False)
        .round(2)
        .to_string(index=False)
    )
    I = pd.read_pickle("m.pkl")
    info = I[2]
    M = np.load("M.npy", mmap_mode="r")
    s = np.flatnonzero((info.date.dt.year >= 2012).values)
    d = info.date.values[s]
    r = pd.Series(info.ex.values[s]).groupby(d).rank(pct=True)
    r = r - r.groupby(d).transform("mean")
    rows = []
    days = pd.factorize(d)[0]
    n = days.max() + 1
    b2 = np.bincount(days, (r**2).values)
    for c in I[0]["base"] + I[0]["rich"] + I[0]["junk"]:
        if c in G["market mood (SPY, VIX)"] + G["rates and credit"]:
            continue
        x = pd.Series(np.asarray(M[s, I[1].index(c)])).groupby(d).rank(pct=True)
        x = (x - x.groupby(d).transform("mean")).fillna(0)
        ic = np.bincount(days, (x * r).values) / np.sqrt(np.bincount(days, (x**2).values) * b2 + 1e-12)
        k = n // 60
        bl = ic[: k * 60].reshape(k, 60).mean(1)
        yrs = pd.Series(ic).groupby(pd.DatetimeIndex(np.unique(d)).year).mean()
        rows.append((c, ic.mean(), bl.mean() / bl.std(ddof=1) * np.sqrt(k), max((yrs > 0).sum(), (yrs < 0).sum())))
    F = pd.DataFrame(rows, columns=["feature", "rank corr", "t", "years same sign /13"]).sort_values(
        "t", key=abs, ascending=False
    )
    print("\neach feature alone against the next 5 days, strongest of", len(F))
    print(F.head(14).round(4).to_string(index=False))
    print(
        "features with |t|>2:",
        int((F.t.abs() > 2).sum()),
        "| expected by luck:",
        round(len(F) * 0.05, 1),
        "| |t|>3.3 (allowing for",
        len(F),
        "looks):",
        int((F.t.abs() > 3.3).sum()),
    )
    print("seconds", round(time.time() - t0))
