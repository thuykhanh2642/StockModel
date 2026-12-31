"""Adds insider trades, sector moves, rates and credit to the inputs."""

import sys, numpy as np, pandas as pd


def extend(ins_file):
    D, X, days = pd.read_pickle("D.pkl")
    px, sect = pd.read_pickle("extra.pkl")
    a = pd.read_pickle(ins_file)
    raw = pd.read_pickle("px_TUNE.pkl")
    px = px.reindex(days).ffill()
    D = D.copy()
    spy = np.log(raw["SPY"]["Close"].reindex(days))
    M = pd.DataFrame(index=days)
    for n in (5, 20, 60):
        M[f"tnx{n}"] = px["^TNX"].diff(n)
        M[f"ig{n}"] = np.log(px["LQD"] / px["IEF"]).diff(n) * 100
        M[f"hy{n}"] = np.log(px["HYG"] / px["IEF"]).diff(n) * 100
    M["slope"] = px["^TNX"] - px["^IRX"]
    new = list(M.columns)
    parts = []
    # a filing is used only from the first session strictly after the day it was filed
    a = a.assign(i=days.searchsorted(a.day.values, side="right"))
    a = a[a.i < len(days)]
    for s, g in D.groupby("symbol", sort=False):
        f = pd.DataFrame(index=days)
        etf = spy if sect[s] == "SPY" else np.log(px[sect[s]])
        l = np.log(raw[s]["Close"].reindex(days))
        for n in (5, 20, 60):
            f[f"sec{n}"] = (etf - spy).diff(n) * 100
            f[f"insec{n}"] = (l - etf).diff(n) * 100
        dv = (raw[s]["Close"] * raw[s]["Volume"]).reindex(days).rolling(60, min_periods=20).mean()
        mine = a[a.symbol == s]
        for code, tag in (("P", "buy"), ("S", "sell")):
            m = mine[mine.TRANS_CODE == code]
            usd = np.bincount(m.i, m.usd.fillna(0), minlength=len(days))
            who = np.zeros(len(days))
            for w in (20, 60):
                f[f"{tag}usd{w}"] = np.log1p(100 * pd.Series(usd, days).rolling(w).sum() / dv).clip(upper=np.log1p(500))
                # different people filing within the window
                own = m[["i", "RPTOWNERCIK"]].drop_duplicates().sort_values(["RPTOWNERCIK", "i"])
                nxt = own.groupby("RPTOWNERCIK").i.shift(-1).fillna(10**9)
                stop = np.minimum(own.i + w, nxt).clip(upper=len(days)).astype(int)
                k = np.zeros(len(days) + 1)
                np.add.at(k, own.i.values, 1)
                np.add.at(k, stop.values, -1)
                f[f"{tag}n{w}"] = np.cumsum(k)[:-1]
        parts.append(f.iloc[g.i.values].set_index(g.index))
    F = pd.concat(parts).loc[D.index]
    ins = [c for c in F if c.startswith(("buy", "sell"))]
    oth = [c for c in F if c not in ins]
    for c in F:
        D[c] = F[c].astype("float32")
    for c in new:
        D[c] = M[c].values[D.i.values]
    y = raw.xs("Close", axis=1, level=1).reindex(days)
    fwd = y.shift(-5) / y - 1
    D["ex5"] = fwd.sub(fwd["SPY"], axis=0).stack().reindex(pd.MultiIndex.from_frame(D[["date", "symbol"]])).values
    return D, X, oth + new, ins, days
