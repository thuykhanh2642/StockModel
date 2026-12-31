"""Try 16: the seven clues added to the 5-day model."""

import sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sel import fit, ranks, daily as dcorr

A = list(range(42))
VAR = {
    "A: the app's inputs": A,
    "B: with financials": A + list(range(42, 49)),
    "control: another company's": A + list(range(49, 56)),
    "planted 0.02": A + [56],
}


def job(a):
    n, y = a
    Z = np.load("Z.npy", mmap_mode="r")
    info, _ = pd.read_pickle("um.pkl")
    T = np.flatnonzero((info.end < pd.Timestamp(y, 1, 1)).values & (info.i % 5 == 0).values)
    E = np.flatnonzero((info.date.dt.year == y).values)
    c = VAR[n]
    Q = np.asarray(Z[T])[:, c]
    W = np.asarray(Z[E])[:, c]
    ms = [fit(Q, info.B5.values[T], s) for s in range(3)]
    return n, y, np.mean([m.predict_proba(W)[:, 1] for m in ms], 0), np.mean([m.feature_importances_ for m in ms], 0)


if __name__ == "__main__":
    t0 = time.time()
    from finfeats import daily, filings, CLUES

    D, days = pd.read_pickle("um.pkl")
    X = daily(filings(), days)
    S = list(D.symbol.unique())
    o = np.random.default_rng(3).permutation(S)
    wrong = dict(zip(o, np.roll(o, 1)))
    B = np.full((len(D), 7), np.nan, "float32")
    W = B.copy()
    for s, ix in D.groupby("symbol").indices.items():
        i = D.i.values[ix]
        B[ix] = X[s][0][i]
        W[ix] = X[wrong[s]][0][i]
    M = np.load("UM.npy", mmap_mode="r")
    np.save("Z.npy", np.c_[M[:, :42], B, W, M[:, 78]].astype("float32"))
    yr = D.date.dt.year.values
    print(
        "stock-days with financials",
        {int(y): round(float(np.isfinite(B[yr == y, 0]).mean()), 2) for y in (2009, 2010, 2011, 2013, 2018, 2024)},
    )
    Pd = {n: np.full(len(D), np.nan) for n in VAR}
    I = {}
    with ProcessPoolExecutor(6) as ex:
        for n, y, p, g in ex.map(job, [(n, y) for y in range(2024, 2012, -1) for n in VAR]):
            Pd[n][yr == y] = p
            I[n, y] = g
    pd.to_pickle((Pd, I), "t16.pkl")
    rng = np.random.default_rng(0)
    xo = D.xo.values
    k = np.flatnonzero((yr >= 2013) & np.isfinite(xo))
    day, u = pd.factorize(D.date.values[k], sort=True)
    uy = pd.DatetimeIndex(u).year.values
    r = ranks(xo[k], day)
    a = dcorr(Pd["A: the app's inputs"][k], r, day)
    from sklearn.metrics import roc_auc_score

    for n in VAR:
        v = dcorr(Pd[n][k], r, day)
        d = v - a
        q = len(d) // 60
        b = d[: q * 60].reshape(q, 60).mean(1)
        z = b[rng.integers(0, q, (20000, q))].mean(1)
        y = np.array([d[uy == t].mean() for t in range(2013, 2025)])
        print(
            f"{n:28s} rank corr {v.mean():+.4f} AUC {np.mean([roc_auc_score(D.B5.values[k][yr[k] == t], Pd[n][k][yr[k] == t]) for t in range(2013, 2025)]):.4f} | minus A {d.mean():+.4f} 95% [{np.percentile(z, 2.5):+.4f},{np.percentile(z, 97.5):+.4f}] 99.7% [{np.percentile(z, 0.15):+.4f},{np.percentile(z, 99.85):+.4f}] better {(y > 0).sum()}/12 without best year {d[uy != 2013 + y.argmax()].mean():+.4f}"
        )
        if n[0] == "B":
            print("   by year", dict(zip(range(2013, 2025), y.round(4))))
    g = np.mean([I["B: with financials", t] for t in range(2013, 2025)], 0)
    print(
        "share of splitting gain from financials %.1f%% (7 of 49 = 14%%)" % (g[42:].sum() * 100),
        dict(zip(CLUES, (g[42:] * 100).round(1))),
    )
    print("seconds", round(time.time() - t0))
