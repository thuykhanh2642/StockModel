"""After try 17 passed: is it counted right, what is it, and is it any use? Written after the result, so nothing here is a test."""

import sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from try17 import daily, data, interval, line

t = time.time()
info, P, out = pd.read_pickle("P17.pkl")
keep = (info.date.dt.year >= 2012).to_numpy()
info2, Z, cols, *_ = data()
assert info.equals(info2)
I, out = info[keep].reset_index(drop=True), out[keep].reset_index(drop=True)
p = pd.Series(P["all 51 inputs"][keep])
X = lambda c: pd.Series(Z[keep, cols.index(c)].astype(float))
r = out["open to close"]

print("1. counted again: outcomes looked up stock by stock from the raw prices, correlation from scipy")
raw = pd.read_pickle("px_TUNE.pkl")
spy = raw["SPY"].dropna(subset=["Close"])
follow = pd.Series(spy.index[1:], spy.index[:-1])
S = (spy.Close / spy.Open - 1)
again = np.full(len(I), np.nan)
for s, g in I.groupby("symbol"):
    day = follow.reindex(g.date).to_numpy()
    q = raw[s].reindex(day)
    again[g.index] = (q.Close / q.Open - 1).to_numpy() - S.reindex(day).to_numpy()
T = pd.DataFrame({"d": I.date, "p": p, "a": again}).dropna()
v = [spearmanr(g.p, g.a)[0] for _, g in T.groupby("d")]
print(f"   {np.mean(v):+.4f} over {len(v)} days, largest gap between the two sets of outcomes {np.nanmax(np.abs(again - r)):.1e}")

print("\n2. Yahoo's opening prices")
O, H, L, C = (raw.xs(k, axis=1, level=1).loc["2012":].drop(columns=["SPY", "^VIX"]) for k in ("Open", "High", "Low", "Close"))
print(f"   open equals the last close {(O == C.shift(1)).sum().sum() / O.count().sum():.2%}, open outside the day's range {((O > H * 1.0001) | (O < L * 0.9999)).sum().sum() / O.count().sum():.3%}")
odd = (out["close to open"].abs() > 0.05) | (r.abs() > 0.10)
line(f"   without big jumps ({odd.mean():.1%} of rows)", daily(p[~odd], r[~odd], I[~odd]))

print("\n3. what it is")
line("   the model", daily(p, r, I))
line("   calm stocks first (low 60-day volatility)", daily(-X("vol"), r, I))
line("   the same forecast, overnight before it", daily(p, out["close to open"], I))
line("   calm stocks first, overnight", daily(-X("vol"), out["close to open"], I))
own = p.groupby(I.symbol).expanding().mean().reset_index(level=0, drop=True).sort_index()
line("   only which stock it is (average forecast so far)", daily(own, r, I))
line("   only today's change from that average", daily(p - own, r, I))
R = pd.DataFrame({k: s.groupby(I.date).rank(pct=True) - 0.5 for k, s in dict(p=p, vol=X("vol"), beta=X("beta")).items()}).fillna(0)
B = R[["vol", "beta"]].to_numpy()
line("   with volatility and beta taken out", daily(R.p - B @ np.linalg.lstsq(B, R.p, rcond=None)[0], r, I))
print("   rank correlation of the forecast with volatility", round(daily(p, X("vol"), I).mean(), 2), "and with beta", round(daily(p, X("beta"), I).mean(), 2))

print("\n4. over time")
v = daily(p, r, I)
for a, b in (("2012", "2016"), ("2017", "2021"), ("2022", "2024")):
    w = v.loc[a:b]
    lo, hi = interval(w, 0.95)
    print(f"   {a}-{b} {w.mean():+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

print("\n5. is it any use? hundredths of a percent a day, against SPY, before costs")
q = p.groupby(I.date).rank(pct=True)
for name, k in (("open to close", r), ("close to close", out["close to close"])):
    top, low = (k[m].groupby(I.date).mean() * 1e4 for m in (q > 0.9, q <= 0.1))
    a, b = interval(top, 0.95), interval(low, 0.95)
    print(f"   {name}: best 11 {top.mean():+.1f} [{a[0]:+.1f}, {a[1]:+.1f}], worst 11 {low.mean():+.1f} [{b[0]:+.1f}, {b[1]:+.1f}] | since 2022: {top.loc['2022':].mean():+.1f}, {low.loc['2022':].mean():+.1f}")

print("\n6. what one run on the 60 reserved stocks over 2025-2026 could see")
rng, means = np.random.default_rng(0), []
names = I.symbol.unique()
for _ in range(40):
    m = I.symbol.isin(rng.choice(names, 60, replace=False)).to_numpy()
    w = daily(p[m], r[m], I[m])
    k = rng.integers(0, len(w) - 500)
    lo, hi = interval(w.iloc[k : k + 500], 0.95, 2000)
    means.append((w.iloc[k : k + 500].mean(), lo > 0))
means = np.array(means)
print(f"   60 of these stocks over 500 days: average {means[:, 0].mean():+.4f}, from {np.quantile(means[:, 0], .05):+.4f} to {np.quantile(means[:, 0], .95):+.4f}; interval above 0 in {means[:, 1].mean():.0%} of 40 draws")
print("seconds", round(time.time() - t))
