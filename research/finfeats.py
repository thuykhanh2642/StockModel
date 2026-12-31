"""The seven financial clues, day by day, using each filing only from the session after its filing date."""

import pickle, numpy as np, pandas as pd

CLUES = [
    "profitability",
    "cash backing",
    "low asset growth",
    "few new shares",
    "profit surprise",
    "sales surprise",
    "cheapness",
]
U, members, dl, P, SPL = pd.read_pickle("px_FIN.pkl")


def filings():
    F = pd.DataFrame(pickle.load(open("filings.pkl", "rb")))
    F["filed"] = pd.to_datetime(F.filed)
    F["end"] = pd.to_datetime(F.end)
    F = (
        F[F.filed <= "2024-12-31"]
        .sort_values(["symbol", "filed", "end"])
        .drop_duplicates(["symbol", "filed"], keep="last")
    )
    s = F.shares_yr.map(lambda z: np.log(z[0] / z[1]) if isinstance(z, tuple) and z[0] > 0 and z[1] > 0 else np.nan)
    F["iss"] = s.where(s.abs() < np.log(3))
    return F


def daily(F, days, late=0):
    n, m = len(days), len(CLUES)
    out = {}
    for s, g in F.groupby("symbol"):
        if s not in SPL or not P["Close"][s].notna().any():
            continue  # BK and EA: no Yahoo prices, never part of the 110
        pos = days.searchsorted(g.filed.values, side="right") + late
        k = np.full(n, -1)
        ok = pos < n
        np.maximum.at(k, pos[ok], np.arange(len(g))[ok])
        k = np.maximum.accumulate(k)
        h = k >= 0
        k0 = np.maximum(k, 0)
        age = (days.values - g.filed.values[k0]).astype("timedelta64[D]").astype(int)
        h &= age <= 200
        A = g.assets.values.astype(float)
        ni, oc, rv = (g[c].values.astype(float) for c in ("ni", "ocf", "rev"))
        sp = SPL[s][SPL[s] > 0]
        adj = np.array([sp[sp.index > t].prod() for t in g.filed])
        sh = g.shares.values.astype(float) * adj
        q = pd.Series(sh)
        med = q.rolling(9, center=False, min_periods=1).median()
        sh = np.where((q / med).between(1 / 4, 4) & (q > 1e7), sh, np.nan)
        cap = P["Close"][s].reindex(days).values * sh[k0]
        cap = np.where((cap > 2e8) & (s != "BRK-B"), cap, np.nan)
        f = np.c_[
            ni / A,
            (oc - ni) / A,
            -(A / g.assets_1y.values.astype(float) - 1),
            -g.iss.values,
            (ni - g.ni_prev.values.astype(float)) / A,
            (rv - g.rev_prev.values.astype(float)) / rv,
        ][k0]
        f = np.c_[f, ni[k0] / cap]
        f[~h] = np.nan
        m = pd.Series(A).rolling(5, min_periods=1).median().values
        f[~((A / m) < 5)[k0] | ~((A / m) > 0.2)[k0]] = np.nan
        f[:, [0, 1, 4, 5]] = np.where(np.abs(f[:, [0, 1, 4, 5]]) < 2, f[:, [0, 1, 4, 5]], np.nan)
        f[:, 2] = np.where(f[:, 2] > -5, f[:, 2], np.nan)
        f[:, 6] = np.where(np.abs(f[:, 6]) < 3, f[:, 6], np.nan)
        f[~np.isfinite(f)] = np.nan
        out[s] = (f, cap)
    return out
