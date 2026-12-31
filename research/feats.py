"""The 26 price, volume, market and earnings inputs, one row per stock and day, and the outcomes."""

import numpy as np, pandas as pd


def build(which, names):
    px = pd.read_pickle(f"px_{which}.pkl")
    rep = pd.read_pickle(f"rep_{which}.pkl")
    spy = px["SPY"]["Close"].dropna()
    days = spy.index
    vix = px["^VIX"]["Close"].reindex(days).ffill()
    ls = np.log(spy)
    sd = ls.diff()
    sv = sd.rolling(60).std()
    M = {}
    for n in (5, 20, 60, 250):
        M[f"m{n}"] = (ls - ls.shift(n)) / (sv * np.sqrt(n))
    M["mvol"] = np.log(sd.rolling(20).std())
    M["vix"] = np.log(vix)
    M["vix5"] = np.log(vix / vix.shift(5))
    M = pd.DataFrame(M)
    out = []
    for s in names:
        p = px[s].reindex(days)
        c = p["Close"]
        if c.count() < 750:
            continue
        l = np.log(c)
        d = l.diff()
        v = d.rolling(60).std()
        f = {}
        for n in (1, 5, 10, 20, 60, 120, 250):
            f[f"r{n}"] = (l - l.shift(n)) / (v * np.sqrt(n))
        rel = l - ls
        for n in (5, 20, 60, 250):
            f[f"x{n}"] = (rel - rel.shift(n)) / (v * np.sqrt(n))
        f["vol"] = np.log(v)
        f["volr"] = np.log(d.rolling(20).std() / v)
        f["hi"] = (l - l.rolling(250).max()) / v
        f["lo"] = (l - l.rolling(250).min()) / v
        vol = p["Volume"].replace(0, np.nan)
        f["vm"] = np.log(vol.rolling(5).mean() / vol.rolling(60).mean())
        f = pd.DataFrame(f)
        # last report: first session whose close came after it
        r = rep[(rep.symbol == s) & rep["Reported EPS"].notna()].sort_index()
        t = r.index.tz_convert("America/New_York").tz_localize(None)
        pos = days.searchsorted(t.normalize() + pd.to_timedelta((t.hour >= 16).astype(int), unit="D"))
        ok = pos < len(days)
        e = (
            pd.DataFrame({"sur": r["Surprise(%)"].clip(-50, 50).values[ok] / 10, "pos": pos[ok]})
            .drop_duplicates("pos", keep="last")
            .set_index("pos")
        )
        react = ((d - sd) / v.shift(1)).clip(-10, 10).values
        S = pd.Series(np.nan, range(len(days)))
        A = S.copy()
        K = S.copy()
        S.loc[e.index] = e["sur"].fillna(0)
        A.loc[e.index] = react[e.index]
        K.loc[e.index] = e.index
        since = (np.arange(len(days)) - K.ffill()).values
        near = np.where(since <= 63, 1 - since / 64, 0)
        f["sur"] = np.nan_to_num(S.ffill().values) * near
        f["react"] = np.nan_to_num(A.ffill().values) * near
        f["near"] = np.nan_to_num(near)
        f = f.join(M)
        f["symbol"] = s
        f["i"] = np.arange(len(days))
        for h in (5, 10, 15):
            a = c.shift(-h) / c - 1
            b = a - (spy.shift(-h) / spy - 1)
            f[f"A{h}"] = (a > 0).astype(float).where(a.notna())
            f[f"B{h}"] = (b > 0).astype(float).where(b.notna())
        out.append(f)
    D = pd.concat(out)
    D.index.name = "date"
    D = D.reset_index()
    X = [k for k in D.columns if k not in ("date", "symbol", "i") and k[0] not in "AB"]
    return D.dropna(subset=X).reset_index(drop=True), X, days
