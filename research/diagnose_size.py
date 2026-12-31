"""Diagnosis: smaller and larger models, more inputs, fewer stocks, fewer years."""

import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score

C = {  # name: (feature sets, depth, trees, min child, column share, L2, stocks, years back)
    "tiny (1 split, 100 trees)": ("base", 1, 100, 300, 0.5, 10, 110, 99),
    "small (depth 2, 100)": ("base", 2, 100, 300, 0.5, 10, 110, 99),
    "OURS (depth 3, 300)": ("base", 3, 300, 300, 0.5, 10, 110, 99),
    "big (depth 5, 500)": ("base", 5, 500, 100, 0.5, 5, 110, 99),
    "huge (depth 8, 600)": ("base", 8, 600, 10, 0.5, 1, 110, 99),
    "+48 richer features": ("base rich", 3, 300, 300, 0.5, 10, 110, 99),
    "+48 richer +77 ranks": ("base rich ranks", 3, 300, 300, 0.3, 10, 110, 99),
    "all 175, deeper (5, 400)": ("base rich ranks", 5, 400, 200, 0.3, 10, 110, 99),
    "ours, 28 stocks": ("base", 3, 300, 75, 0.5, 10, 28, 99),
    "ours, 55 stocks": ("base", 3, 300, 150, 0.5, 10, 55, 99),
    "ours, last 4 years only": ("base", 3, 300, 100, 0.5, 10, 110, 4),
}


def meta():
    return np.load("M.npy", mmap_mode="r"), pd.read_pickle("m.pkl")


def job(a):
    n, y = a
    fs, dep, tr_, mc, cs, l2, ns, back = C[n]
    M, (sets, cols, info, syms) = meta()
    ix = [cols.index(c) for k in fs.split() for c in sets[k]]
    keep = info.sym.isin(syms[:ns]).values
    T = np.flatnonzero(
        (info.end < pd.Timestamp(y, 1, 1)).values
        & (info.date.dt.year >= y - back).values
        & (info.i % 5 == 0).values
        & keep
    )
    E = np.flatnonzero((info.date.dt.year == y).values)
    Y = info.y.values
    A = np.asarray(M[T][:, ix])
    m = xgb.XGBClassifier(
        n_estimators=tr_,
        max_depth=dep,
        learning_rate=0.03,
        subsample=0.5,
        colsample_bytree=cs,
        min_child_weight=mc,
        reg_lambda=l2,
        tree_method="hist",
        n_jobs=3,
        random_state=0,
        base_score=0.5,
    ).fit(A, Y[T])
    return (
        n,
        y,
        roc_auc_score(Y[T], m.predict_proba(A)[:, 1]),
        ((m.predict_proba(A)[:, 1] > 0.5) == Y[T]).mean(),
        m.predict_proba(np.asarray(M[E][:, ix]))[:, 1].astype("float32"),
    )


if __name__ == "__main__":
    t0 = time.time()
    A, sets, days = pd.read_pickle("A.pkl")
    cols = [c for k in sets for c in sets[k]]
    np.save("M.npy", A[cols].astype("float32").values)
    info = pd.DataFrame(
        dict(
            date=A.date,
            sym=A.symbol,
            i=A.i,
            y=A.B5,
            ex=A.ex5,
            x5=A.x5,
            end=days[np.minimum(A.i.values + 5, len(days) - 1)],
        )
    )
    syms = list(np.random.default_rng(3).permutation(A.symbol.unique()))
    pd.to_pickle((sets, cols, info, syms), "m.pkl")
    del A
    yr = info.date.dt.year.values
    P = {n: np.full(len(info), np.nan, "float32") for n in C}
    tr = {n: [] for n in C}
    with ProcessPoolExecutor(8) as ex:
        for n, y, a, acc, p in ex.map(
            job,
            [(n, y) for n in sorted(C, key=lambda k: -C[k][1] * C[k][2] * len(C[k][0])) for y in range(2024, 2009, -1)],
        ):
            P[n][yr == y] = p
            tr[n].append((a, acc)) if y >= 2012 else None
    pd.to_pickle(P, "P_diag.pkl")
    s = yr >= 2012
    I = info[s]
    rx = I.ex.groupby(I.date).rank(pct=True)
    rng = np.random.default_rng(0)
    ics = {}
    for n in C:
        p = pd.Series(P[n][s], I.index)
        rp = p.groupby(I.date).rank(pct=True)
        g = pd.DataFrame(
            dict(d=I.date, a=rp - rp.groupby(I.date).transform("mean"), b=rx - rx.groupby(I.date).transform("mean"))
        )
        g["ab"] = g.a * g.b
        g["aa"] = g.a**2
        g["bb"] = g.b**2
        q = g.groupby("d")[["ab", "aa", "bb"]].sum()
        ics[n] = q.ab / np.sqrt(q.aa * q.bb)

    def ci(v):
        v = v.dropna().values
        k = len(v) // 60
        b = v[: k * 60].reshape(k, 60).mean(1)
        z = b[rng.integers(0, k, (4000, k))].mean(1)
        return np.percentile(z, [2.5, 97.5])

    ref = ics["OURS (depth 3, 300)"]
    for n in C:
        p = P[n]
        dist = abs(p - 0.5)
        c = np.zeros(len(info), bool)
        for y in range(2012, 2025):
            c |= (yr == y) & (dist > np.quantile(dist[(yr >= y - 2) & (yr < y)], 0.9))
        ok = ((p[c] > 0.5) == info.y.values[c]).mean() * 100
        sim = ((info.x5.values[c] <= 0) == info.y.values[c]).mean() * 100
        a = np.mean(tr[n], 0)
        te = np.mean([roc_auc_score(info.y.values[yr == y], p[yr == y]) for y in range(2012, 2025)])
        lo, hi = ci(ics[n])
        dl, dh = ci(ics[n] - ref)
        print(
            f"{n:27s} learned years: AUC {a[0]:.3f} right {a[1] * 100:.1f}% | new years: AUC {te:.4f} right {((p[s] > 0.5) == I.y.values).mean() * 100:.2f}% | rank corr {ics[n].mean():+.4f} [{lo:+.4f},{hi:+.4f}] vs ours [{dl:+.4f},{dh:+.4f}] | calls {c.sum()} right {ok:.2f}% simple {sim:.2f}%",
            flush=True,
        )
    print("seconds", round(time.time() - t0))
