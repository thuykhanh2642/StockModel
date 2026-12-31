"""Try 14: analyst ratings added to the 5-day model. ratings_report.py scores it."""

import time, warnings, sys

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sel import fit, ranks, daily


def events():
    U = pd.read_pickle("upg_TUNE.pkl")
    ny = U.GradeDate.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    U = U[~((U.symbol == "CB") & (ny < "2016-01-15"))]
    ny = ny[U.index]
    U["when"] = ny.dt.normalize() + pd.to_timedelta((ny.dt.hour >= 16).astype(int), unit="D")
    r = np.log(U.currentPriceTarget.where(U.currentPriceTarget > 0) / U.priorPriceTarget.where(U.priorPriceTarget > 0))
    U["chg"] = r.where(r.abs() <= np.log(1.6))
    U["ud"] = U.Action.map({"up": 1, "down": -1}).fillna(0)
    return U


NAMES = ["net5", "net20", "net60", "tn5", "tn20", "tn60", "tm20", "tm60", "busy5", "busy20", "last", "lastr"]


def inputs(g, days, react, delay=0):
    n = len(days)
    pos = days.searchsorted(g.when) + delay
    ok = pos < n
    g = g[ok]
    pos = pos[ok]
    add = lambda v: np.bincount(pos, v, n) if len(pos) else np.zeros(n)
    roll = lambda a, k: np.cumsum(a) - np.r_[np.zeros(k), np.cumsum(a)[:-k]]
    ud = add(g.ud.values)
    c = g.chg.fillna(0).values
    has = g.chg.notna().values.astype(float)
    tn = add(np.sign(c))
    tc = add(c)
    th = add(has)
    nt = add(np.ones(len(g)))
    f = (
        [roll(ud, k) for k in (5, 20, 60)]
        + [roll(tn, k) for k in (5, 20, 60)]
        + [roll(tc, k) / np.maximum(roll(th, k), 1) for k in (20, 60)]
        + [np.log1p(roll(nt, 5)), np.log((roll(nt, 20) + 1) / (roll(nt, 250) * 0.08 + 1))]
    )
    hit = ud != 0
    k = np.where(hit, np.arange(n), -1)
    k = np.maximum.accumulate(k)
    fade = np.where(k >= 0, np.clip(1 - (np.arange(n) - k) / 20, 0, 1), 0)
    kk = np.maximum(k, 0)
    f += [np.sign(ud[kk]) * fade, np.nan_to_num(react[kk]) * fade]
    F = np.array(f).T
    F[: pos.min() if len(pos) else n] = np.nan
    return F


def build():
    D, X, oth, ins, days = pd.read_pickle("D2.pkl")
    D = D[D.B5.notna()].reset_index(drop=True)
    U = events()
    raw = pd.read_pickle("px_TUNE.pkl")
    C = raw.xs("Close", axis=1, level=1).reindex(days)
    O = raw.xs("Open", axis=1, level=1).reindex(days)
    F = C.shift(-5) / O.shift(-1) - 1
    xo = F.sub(F["SPY"], axis=0).stack().reindex(pd.MultiIndex.from_arrays([D.date, D.symbol])).values
    l = np.log(C).diff()
    R = (l.sub(l["SPY"], axis=0) / l.rolling(60).std().shift(1)).clip(-10, 10)
    S = list(D.symbol.unique())
    rng = np.random.default_rng(3)
    o = rng.permutation(S)
    wrong = dict(zip(o, np.roll(o, 1)))
    G = dict(tuple(U.groupby("symbol")))
    none = U.iloc[:0]
    B, L, W = (np.empty((len(D), 12), "float32") for _ in range(3))
    for s, ix in D.groupby("symbol").indices.items():
        i = D.i.values[ix]
        r = R[s].values
        B[ix] = inputs(G.get(s, none), days, r)[i]
        L[ix] = inputs(G.get(s, none), days, r, 1)[i]
        W[ix] = inputs(G.get(wrong[s], none), days, r)[i]
    day = pd.factorize(D.date, sort=True)[0]
    ok = np.isfinite(xo)
    z = np.zeros(len(D))
    q = ranks(xo[ok], day[ok])
    z[ok] = q / np.bincount(day[ok])[day[ok]] * np.sqrt(12)
    e = rng.standard_normal((len(D), 2))
    P = np.c_[0.0209 * z + e[:, 0], 0.0419 * z + e[:, 1]].astype("float32")
    np.save("UM.npy", np.c_[D[X + oth].astype("float32").values, B, L, W, P])
    pd.to_pickle(
        (
            D[["date", "symbol", "i", "B5", "x20", "x250", "x5", "ex5"]].assign(
                xo=xo, end=days[np.minimum(D.i.values + 5, len(days) - 1)]
            ),
            days,
        ),
        "um.pkl",
    )
    return D, B, X + oth


n0 = 42
A = list(range(n0))
VAR = {
    "A: the app's inputs": A,
    "B: with ratings": A + list(range(42, 54)),
    "B, ratings a day late": A + list(range(54, 66)),
    "control: another stock's ratings": A + list(range(66, 78)),
    "planted 0.02": A + [78],
    "planted 0.04": A + [79],
    "ratings alone": list(range(42, 54)),
}


def job(a):
    name, y = a
    M = np.load("UM.npy", mmap_mode="r")
    info, _ = pd.read_pickle("um.pkl")
    T = np.flatnonzero((info.end < pd.Timestamp(y, 1, 1)).values & (info.i % 5 == 0).values)
    E = np.flatnonzero((info.date.dt.year == y).values)
    c = VAR[name]
    Z = np.asarray(M[T])[:, c]
    V = np.asarray(M[E])[:, c]
    Y = info.B5.values[T]
    ms = [fit(Z, Y, s) for s in range(3)]
    g = np.mean([m.feature_importances_ for m in ms], 0)
    return name, y, np.mean([m.predict_proba(V)[:, 1] for m in ms], 0), g


if __name__ == "__main__":
    t = time.time()
    D, B, base = build()
    assert len(base) == n0
    yr = D.date.dt.year.values
    print(
        "built",
        round(time.time() - t),
        "s; ratings known on",
        {int(y): round(float(np.isfinite(B[yr == y, 0]).mean()), 2) for y in (2012, 2013, 2015, 2020, 2024)},
    )
    print(
        "share of stock-days with an up/downgrade in 5 sessions",
        round(float((np.nan_to_num(B[yr >= 2015, 0]) != 0).mean()), 3),
        "| any note",
        round(float((np.nan_to_num(B[yr >= 2015, 8]) > 0).mean()), 3),
    )
    P = {n: np.full(len(D), np.nan) for n in VAR}
    I = {}
    J = [(n, y) for y in range(2024, 2014, -1) for n in VAR] + [(n, y) for y in (2014, 2013) for n in list(VAR)[:3]]
    with ProcessPoolExecutor(8) as ex:
        for n, y, p, g in ex.map(job, J):
            P[n][yr == y] = p
            I[n, y] = g
    pd.to_pickle((P, I), "upg_out.pkl")
    print("fits", 3 * len(J), "seconds", round(time.time() - t))
