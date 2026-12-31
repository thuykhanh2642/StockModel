"""48 further price indicators, daily ranks and 5 junk columns, for the diagnosis."""

import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
D, X, oth, ins, days = pd.read_pickle("D2.pkl")
raw = pd.read_pickle("px_TUNE.pkl")
spy = np.log(raw["SPY"]["Close"].reindex(days))
m = spy.diff()
mv = m.rolling(250).var()
parts = []
for s, g in D.groupby("symbol", sort=False):
    p = raw[s].reindex(days)
    o, h, l, c = (np.log(p[k]) for k in ("Open", "High", "Low", "Close"))
    v = p["Volume"].replace(0, np.nan)
    d = c.diff()
    on = o - c.shift(1)
    day = c - o
    f = {}
    beta = d.rolling(250).cov(m) / mv
    e = d - beta * m
    iv = e.rolling(60).std()
    f["beta"] = beta
    f["idio"] = np.log(iv)
    f["corr60"] = d.rolling(60).corr(m)
    for n in (3, 5, 10, 20, 60, 120):
        f[f"resid{n}"] = e.rolling(n).sum() / (iv * np.sqrt(n))
    for n in (5, 20, 60):
        f[f"night{n}"] = on.rolling(n).sum() / (iv * np.sqrt(n))
        f[f"intraday{n}"] = day.rolling(n).sum() / (iv * np.sqrt(n))
    f["mom12_1"] = c.shift(20) - c.shift(250)
    f["mom6_1"] = c.shift(20) - c.shift(125)
    f["accel"] = (c - c.shift(60)) - (c.shift(60) - c.shift(120))
    r = h - l
    f["range5"] = np.log(r.rolling(5).mean() / r.rolling(60).mean())
    f["place"] = (c - l) / r.replace(0, np.nan)
    f["place5"] = f["place"].rolling(5).mean()
    f["gap1"] = on / iv
    for n in (20, 60):
        f[f"skew{n}"] = d.rolling(n).skew()
        f[f"kurt{n}"] = d.rolling(n).kurt()
        f[f"max{n}"] = d.rolling(n).max() / iv
        f[f"min{n}"] = d.rolling(n).min() / iv
        f[f"up{n}"] = (d > 0).rolling(n).mean()
    up = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn)
    f["macd"] = (c.ewm(span=12).mean() - c.ewm(span=26).mean()) / iv
    f["macdh"] = f["macd"] - f["macd"].ewm(span=9).mean()
    f["boll"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    f["ma50"] = (c - c.rolling(50).mean()) / iv
    f["ma200"] = (c - c.rolling(200).mean()) / iv
    f["volvol"] = np.log(d.rolling(10).std().rolling(60).std() / iv)
    lv = np.log(v)
    f["v1"] = lv - lv.rolling(20).mean()
    f["vtrend"] = lv.rolling(20).mean() - lv.rolling(120).mean()
    f["pvcorr"] = d.rolling(20).corr(lv.diff())
    f["signedvol"] = (np.sign(d) * v).rolling(20).sum() / v.rolling(20).sum()
    f["illiq"] = np.log((d.abs() / (v * p["Close"])).rolling(20).mean())
    f["season"] = c.shift(245) - c.shift(250)
    f["bigday"] = (e.abs() > 3 * iv).rolling(20).sum()
    parts.append(pd.DataFrame(f).iloc[g.i.values].set_index(g.index))
R = pd.concat(parts).loc[D.index].replace([np.inf, -np.inf], np.nan).astype("float32")
rich = list(R.columns)
for k in ("beta", "resid5"):
    R[k + "_vix"] = R[k] * D["vix"].values
base = [k for k in X + ins + oth if D[k].groupby(D.date).nunique().median() > 5]
ranks = pd.concat([D[base], R[rich]], axis=1).groupby(D.date).rank(pct=True).astype("float32").add_prefix("rank_")
rng = np.random.default_rng(5)
N = pd.DataFrame(
    rng.standard_normal((len(D), 5)).astype("float32"), index=D.index, columns=[f"JUNK{i}" for i in range(5)]
)
A = pd.concat([D, R, ranks, N], axis=1).copy()
A = A[A.B5.notna()].reset_index(drop=True)
sets = dict(base=X + oth + ins, rich=list(R.columns), ranks=list(ranks.columns), junk=list(N.columns))
pd.to_pickle((A, sets, days), "A.pkl")
print(A.shape, {k: len(v) for k, v in sets.items()}, "missing", round(float(A[sets["rich"]].isna().mean().max()), 3))
