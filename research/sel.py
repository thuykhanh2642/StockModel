"""Diagnosis: does choosing fewer inputs help? Also holds the model and score used by tries 14 and 16."""

import time, warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score

PAPER = ["r20", "r5", "r250", "x250", "vol", "vm", "sur"]


def load():
    sets, cols, info, syms = pd.read_pickle("m.pkl")
    return np.load("M.npy", mmap_mode="r"), sets, cols, info, np.load("xo.npy")


def fit(A, y, seed, depth=3):
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=depth,
        learning_rate=0.03,
        subsample=0.5,
        colsample_bytree=0.5 if A.shape[1] > 8 else 0.8,
        min_child_weight=300,
        reg_lambda=10,
        tree_method="hist",
        n_jobs=3,
        random_state=seed,
        base_score=0.5,
    ).fit(A, y)


def ranks(p, day):
    o = np.lexsort((p, day))
    n = np.bincount(day)
    st = np.r_[0, np.cumsum(n)[:-1]]
    r = np.empty(len(p))
    r[o] = np.arange(len(p)) - np.repeat(st, n)
    return r - (n[day] - 1) / 2


def daily(p, r, day):
    a = ranks(p, day)
    x = np.bincount(day, a * r)
    return x / np.sqrt(np.bincount(day, a * a) * np.bincount(day, r * r) + 1e-9)


def cut(info, xo, lo, hi):
    E = np.flatnonzero(((info.date.dt.year >= lo) & (info.date.dt.year <= hi)).values & np.isfinite(xo))
    day = pd.factorize(info.date.values[E], sort=True)[0]
    return E, day, ranks(xo[E], day)


def shuffle_loss(ms, B, day, r, rng, reps):
    pr = lambda Z: np.mean([m.predict_proba(Z)[:, 1] for m in ms], 0)
    b = daily(pr(B), r, day).mean()
    L = np.zeros(B.shape[1])
    for j in range(B.shape[1]):
        for _ in range(reps):
            k = B[:, j].copy()
            B[:, j] = k[rng.permutation(len(k))]
            L[j] += (b - daily(pr(B), r, day).mean()) / reps
            B[:, j] = k
    return L


def year(y):
    M, sets, cols, info, xo = load()
    pool = sets["base"] + sets["junk"]
    ix = [cols.index(c) for c in pool]
    Y = info.y.values
    rng = np.random.default_rng(y)
    past = lambda t: np.flatnonzero((info.end < pd.Timestamp(t, 1, 1)).values & (info.i % 5 == 0).values)
    T0 = past(y - 3)
    E0, d0, r0 = cut(info, xo, y - 3, y - 1)
    k = d0 % 2 == 0
    E0 = E0[k]
    d0 = pd.factorize(d0[k])[0]
    r0 = ranks(xo[E0], d0)
    A0 = np.asarray(M[T0][:, ix])
    loss = shuffle_loss([fit(A0, Y[T0], s) for s in (0, 1)], np.asarray(M[E0][:, ix]).copy(), d0, r0, rng, 1)
    best = [pool[j] for j in np.argsort(-loss)]
    T = past(y)
    A = np.asarray(M[T][:, ix])
    E = np.flatnonzero((info.date.dt.year == y).values)
    B = np.asarray(M[E][:, ix])
    pos = {c: i for i, c in enumerate(pool)}
    out = {}

    def run(name, fs, seeds=(0, 1, 2)):
        j = [pos[c] for c in fs]
        ms = [fit(A[:, j], Y[T], s) for s in seeds]
        out[name] = np.mean([m.predict_proba(B[:, j])[:, 1] for m in ms], 0)
        return ms

    ms = run("all 50", sets["base"])
    for n in (5, 10, 20):
        run(f"fair: best {n}", best[:n])
    run("7 from published work", PAPER)
    q = np.random.default_rng(11)
    for i in range(8):
        run(f"random 10 #{i}", list(q.choice(sets["base"], 10, replace=False)), (0,))
    from sklearn.linear_model import LogisticRegression

    f = [pos[c] for c in sets["base"]]
    mu, sd = np.nanmean(A[:, f], 0), np.nanstd(A[:, f], 0)
    z = lambda Z: np.clip(np.nan_to_num((Z[:, f] - mu) / sd), -5, 5)
    v0 = np.asarray(M[E0][:, [ix[i] for i in f]])
    z0 = lambda Z: np.clip(np.nan_to_num((Z - mu) / sd), -5, 5)
    best_c = max(
        (0.0003, 0.001, 0.003, 0.01),
        key=lambda c: daily(
            LogisticRegression(l1_ratio=1, C=c, solver="liblinear").fit(z0(A0[:, f]), Y[T0]).decision_function(z0(v0)),
            r0,
            d0,
        ).mean(),
    )
    l = LogisticRegression(l1_ratio=1, C=best_c, solver="liblinear").fit(z(A), Y[T])
    out["L1 logistic"] = l.decision_function(z(B))
    nl = int((l.coef_ != 0).sum())
    # hindsight: the same shuffle, but judged on the test year itself
    E1, d1, r1 = cut(info, xo, y, y)
    hl = shuffle_loss(ms, np.asarray(M[E1][:, ix[:50]]).copy(), d1, r1, rng, 1)
    return y, best, out, nl, hl


def cheat(a):
    y, fs = a
    M, sets, cols, info, xo = load()
    ix = [cols.index(c) for c in fs]
    T = np.flatnonzero((info.end < pd.Timestamp(y, 1, 1)).values & (info.i % 5 == 0).values)
    E = np.flatnonzero((info.date.dt.year == y).values)
    A = np.asarray(M[T][:, ix])
    return y, np.mean([fit(A, info.y.values[T], s).predict_proba(np.asarray(M[E][:, ix]))[:, 1] for s in range(3)], 0)


if __name__ == "__main__":
    t0 = time.time()
    sets, cols, info, syms = pd.read_pickle("m.pkl")
    raw = pd.read_pickle("px_TUNE.pkl")
    C = raw.xs("Close", axis=1, level=1)
    O = raw.xs("Open", axis=1, level=1)
    C = C[C["SPY"].notna()]
    O = O.reindex(C.index)
    F = C.shift(-5) / O.shift(-1) - 1
    np.save("xo.npy", F.sub(F["SPY"], axis=0).stack().reindex(pd.MultiIndex.from_arrays([info.date, info.sym])).values)
    with ProcessPoolExecutor(8) as ex:
        R = sorted(ex.map(year, range(2012, 2025)), key=lambda r: r[0])
        hl = np.mean([r[4] for r in R], 0)
        top = [sets["base"][j] for j in np.argsort(-hl)[:10]]
        H = dict(ex.map(cheat, [(y, top) for y in range(2012, 2025)]))
    pd.to_pickle((R, top, H), "sel.pkl")
    xo = np.load("xo.npy")
    yr = info.date.dt.year.values
    rng = np.random.default_rng(0)
    D = {}
    auc = {}
    right = {}
    for r in R:
        y = r[0]
        r[2]["HINDSIGHT best 10"] = H[y]
        E = np.flatnonzero(yr == y)
        ok = np.isfinite(xo[E])
        E = E[ok]
        day = pd.factorize(info.date.values[E], sort=True)[0]
        rr = ranks(xo[E], day)
        for n, p in r[2].items():
            p = p[ok]
            D.setdefault(n, {})[y] = daily(p, rr, day)
            auc.setdefault(n, []).append(roc_auc_score(info.y.values[E], p))
            right.setdefault(n, []).append(((p > (0.5 if n != "L1 logistic" else 0)) == info.y.values[E]).mean())

    def ci(v):
        k = len(v) // 60
        b = v[: k * 60].reshape(k, 60).mean(1)
        return np.percentile(b[rng.integers(0, k, (4000, k))].mean(1), [2.5, 97.5])

    ref = np.concatenate(list(D["all 50"].values()))
    rnd = []
    for n in D:
        v = np.concatenate(list(D[n].values()))
        dif = v - ref
        yrs = sum(D[n][y].mean() > D["all 50"][y].mean() for y in D[n])
        a = ci(v)
        b = ci(dif)
        if n.startswith("random"):
            rnd.append((v.mean(), np.mean(auc[n]), yrs))
            continue
        print(
            f"{n:24s} rank corr {v.mean():+.4f} [{a[0]:+.4f},{a[1]:+.4f}]  vs all 50: {dif.mean():+.4f} [{b[0]:+.4f},{b[1]:+.4f}] better in {yrs}/13  AUC {np.mean(auc[n]):.4f}  right {np.mean(right[n]) * 100:.2f}%"
        )
    print(
        "random 10, eight draws:  rank corr",
        [round(x[0], 4) for x in rnd],
        "mean",
        round(np.mean([x[0] for x in rnd]), 4),
    )
    from collections import Counter

    c = Counter(f for r in R for f in r[1][:10])
    print("\nfair top 10: times picked of 13:", c.most_common(16))
    print(
        "different features ever picked:",
        len(c),
        "| junk picks in top 10:",
        sum(v for k, v in c.items() if k.startswith("JUNK")),
        "of 130; by chance",
        round(130 * 5 / 55, 1),
    )
    print(
        "overlap of 2012 and 2024 lists:",
        len(set(R[0][1][:10]) & set(R[-1][1][:10])),
        "of 10; by chance 1.8 | average overlap 4+ years apart:",
        round(np.mean([len(set(R[i][1][:10]) & set(R[j][1][:10])) for i in range(13) for j in range(i + 4, 13)]), 2),
    )
    print("hindsight list:", top)
    print("L1 kept:", [r[3] for r in R])
    print("seconds", round(time.time() - t0))
