"""Diagnosis: is the faint ranking signal real, and does it survive waiting for the next open?"""

import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sets, cols, info, syms = pd.read_pickle("m.pkl")
P = pd.read_pickle("P_diag.pkl")
M = np.load("M.npy", mmap_mode="r")
raw = pd.read_pickle("px_TUNE.pkl")
C = raw.xs("Close", axis=1, level=1)
O = raw.xs("Open", axis=1, level=1)
C = C[C["SPY"].notna()]
O = O.reindex(C.index)


def rel(F):
    return F.sub(F["SPY"], axis=0).stack()


R = {
    "close to close (as tested)": rel(C.shift(-5) / C - 1),
    "from the next open": rel(C.shift(-5) / O.shift(-1) - 1),
    "from the next close": rel(C.shift(-6) / C.shift(-1) - 1),
}
s = (info.date.dt.year >= 2012).values
I = info[s].reset_index(drop=True)
key = pd.MultiIndex.from_arrays([I.date, I.sym])
rng = np.random.default_rng(0)
d = I.date


def dm(v):
    return v - v.groupby(d).transform("mean")


def ic(p, r, own=False):
    a, b = (dm(x.groupby(d).rank(pct=True)) for x in (p, r))
    if own:
        a = a - a.groupby(I.sym).transform("mean")
        b = b - b.groupby(I.sym).transform("mean")
    g = pd.DataFrame(dict(d=d, x=a * b, y=a * a, z=b * b)).groupby("d").sum()
    v = (g.x / np.sqrt(g.y * g.z)).dropna()
    k = len(v) // 60
    B = v.values[: k * 60].reshape(k, 60).mean(1)
    z = B[rng.integers(0, k, (4000, k))].mean(1)
    yr = v.groupby(v.index.year).mean()
    return f"{v.mean():+.4f} [{np.percentile(z, 2.5):+.4f},{np.percentile(z, 97.5):+.4f}] {int((yr > 0).sum())}/13"


col = lambda c: pd.Series(np.asarray(M[np.flatnonzero(s), cols.index(c)]))
S = {
    "model": pd.Series(P["OURS (depth 3, 300)"][s]),
    "earnings surprise alone": col("sur"),
    "last 5 days, reversed": -col("x5"),
    "past year's trend": col("x250"),
    "place in day's range, reversed": -col("place"),
}
for n, r in R.items():
    r = pd.Series(r.reindex(key).values)
    print(n)
    for k, p in S.items():
        print(f"   {k:32s} {ic(p, r)}   each stock's own average removed: {ic(p, r, True)}")
    if n != "from the next close":
        p = S["model"]
        q = p.groupby(d).rank(pct=True)
        t = pd.DataFrame(dict(d=d, g=np.where(q > 0.9, 1, np.where(q <= 0.1, -1, 0)), r=r))
        w = t[t.g != 0].groupby(["d", "g"]).r.mean().unstack()
        sp = (w[1] - w[-1]).dropna()
        k = len(sp) // 60
        B = sp.values[: k * 60].reshape(k, 60).mean(1)
        z = B[rng.integers(0, k, (4000, k))].mean(1)
        wy = (sp.groupby(sp.index.year).mean() * 100).round(2)
        print(
            f"   best 11 minus worst 11 of 110 over 5 days: {sp.mean() * 100:+.3f}% [{np.percentile(z, 2.5) * 100:+.3f},{np.percentile(z, 97.5) * 100:+.3f}]  best {(w[1].mean()) * 100:+.3f}% worst {(w[-1].mean()) * 100:+.3f}% vs SPY; by year {wy.to_dict()}"
        )
# what a 10-stock list gets from it
p = S["model"]
r = pd.Series(R["from the next open"].reindex(key).values)
hits = []
for k in range(200):
    pick = rng.choice(syms, 10, replace=False)
    m = I.sym.isin(pick)
    a = pd.DataFrame(dict(d=d[m], p=p[m], r=r[m])).dropna()
    a = a.sort_values(["d", "p"])
    hits.append((a.groupby("d").r.last() > a.groupby("d").r.first()).mean())
print("10 random stocks: top pick beats bottom pick", f"{np.mean(hits):.2%}", np.percentile(hits, [5, 95]).round(3))
