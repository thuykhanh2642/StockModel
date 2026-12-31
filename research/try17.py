"""Try 17: ranking stocks by the next session, open to close, against SPY. Rules: rules/7_try_17_next_day.md.

Run in the data folder, after build.py:
python ../try17.py check     junk, planted signals and a look for inputs that see ahead
python ../try17.py           the test
"""

import hashlib, os, sys, tempfile, time, warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, xgboost as xgb

YEARS = range(2012, 2025)
NEW = ["x1", "insec1", "sec1", "breadth", "vix1", "beta", "resid1", "resid5", "place"]
CHECK = "check" in sys.argv


def new_inputs(raw, funds, sector, days):
    """The 9 new inputs, one table of days by stocks each. Row i uses rows up to i only."""
    names = [s for s in sector if s in raw.columns.get_level_values(0) and raw[s]["Close"].reindex(days).count() >= 750]
    get = lambda k: raw.xs(k, axis=1, level=1).reindex(days)
    C, H, L = (get(k) for k in ("Close", "High", "Low"))
    d = np.log(C).diff()
    spy, d = d["SPY"], d[names]
    funds = np.log(funds.reindex(days).ffill()).diff()
    sec = pd.DataFrame({s: spy if sector[s] == "SPY" else funds[sector[s]] for s in names})
    usual = d.rolling(60).std()
    beta = d.rolling(250).cov(spy).div(spy.rolling(250).var(), axis=0)
    left = d - beta.mul(spy, axis=0)
    size = left.rolling(60).std()
    wide = lambda s: pd.DataFrame({k: s for k in names})
    return {
        "x1": d.sub(spy, axis=0) / usual,
        "insec1": (d - sec) * 100,
        "sec1": sec.sub(spy, axis=0) * 100,
        "breadth": wide((d > 0).sum(axis=1) / d.notna().sum(axis=1)),
        "vix1": wide(np.log(C["^VIX"].ffill()).diff()),
        "beta": beta,
        "resid1": left / size,
        "resid5": left.rolling(5).sum() / (size * np.sqrt(5)),
        "place": ((C - L) / (H - L).replace(0, np.nan))[names],
    }


@lru_cache(1)
def data():
    D, X, oth, ins, days = pd.read_pickle("D2.pkl")
    raw, (funds, sector) = pd.read_pickle("px_TUNE.pkl"), pd.read_pickle("extra.pkl")
    O, C = (raw.xs(k, axis=1, level=1).reindex(days) for k in ("Open", "Close"))
    at = pd.MultiIndex.from_frame(D[["date", "symbol"]])
    look = lambda T: T.stack().reindex(at).to_numpy()
    against = lambda T: T.sub(T["SPY"], axis=0).shift(-1)
    out = {"open to close": look(against(C / O - 1)), "close to close": look(against(C / C.shift(1) - 1)), "close to open": look(against(O / C.shift(1) - 1))}
    out["today"] = look(C / C.shift(1) - 1)
    N = new_inputs(raw, funds, sector, days)
    Z = np.column_stack([D[X + oth].to_numpy("float32"), *(look(N[k]).astype("float32") for k in NEW)])
    ok = ~np.isnan(out["open to close"]) & (D.i.to_numpy() < len(days) - 1)
    out = pd.DataFrame(out)[ok].reset_index(drop=True)
    info = D.loc[ok, ["date", "symbol", "i"]].reset_index(drop=True)
    return info, Z[ok], X + oth + NEW, out, days[info.i.to_numpy() + 1]


def planted(strength):
    """Junk inputs, one of them carrying a known share of the outcome. No real input."""
    info, _, _, out, _ = data()
    rng = np.random.default_rng(7)
    q = out["open to close"].groupby(info.date).rank(pct=True).to_numpy()
    J = rng.standard_normal((len(q), 10))
    J[:, 0] += strength * (q - 0.5) * np.sqrt(12)
    return J.astype("float32")


def job(a):
    name, year = a
    info, Z, cols, out, end = data()
    if name.startswith("planted"):
        Z = planted(float(name.split()[1]))
    elif name == "the 42 old inputs":
        Z = Z[:, : -len(NEW)]
    elif name == "the 9 new inputs":
        Z = Z[:, -len(NEW) :]
    y = (out["open to close"] > 0).to_numpy(float)
    past, now = end < pd.Timestamp(year, 1, 1), (info.date.dt.year == year).to_numpy()
    p = 0
    for seed in range(3):
        m = xgb.XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.5, colsample_bytree=0.5, min_child_weight=300,
            reg_lambda=10, tree_method="hist", n_jobs=3, random_state=seed, base_score=0.5,
        )
        p = p + m.fit(Z[past], y[past]).predict_proba(Z[now])[:, 1] / 3
    return name, year, p


def daily(p, r, info):
    """Each day's rank correlation over the stocks."""
    T = pd.DataFrame({"d": info.date, "p": p, "r": r}).dropna()
    g = T.groupby("d")
    a, b = g.p.rank(), g.r.rank()
    a, b = a - a.groupby(T.d).transform("mean"), b - b.groupby(T.d).transform("mean")
    s = pd.DataFrame({"d": T.d, "ab": a * b, "aa": a * a, "bb": b * b}).groupby("d").sum()
    return (s.ab / np.sqrt(s.aa * s.bb)).dropna()


def interval(v, share, times=20000):
    k = len(v) // 60
    B = np.array([x.mean() for x in np.array_split(v.to_numpy(), k)])
    z = B[np.random.default_rng(0).integers(0, k, (times, k))].mean(1)
    return np.quantile(z, [(1 - share) / 2, (1 + share) / 2])


def line(name, v):
    a, b, y = interval(v, 0.95), interval(v, 0.997), v.groupby(v.index.year).mean()
    rest = v[v.index.year != y.idxmax()].mean()
    print(f"{name:46s} {v.mean():+.4f} [95% {a[0]:+.4f}, {a[1]:+.4f}] [99.7% {b[0]:+.4f}, {b[1]:+.4f}]  years {(y > 0).sum()}/{len(y)}  w/o best {rest:+.4f}")
    return dict(mean=v.mean(), low=b[0], low95=a[0], years=int((y > 0).sum()), rest=rest, by=y)


def forecasts(names):
    info, *_ = data()
    P = {n: np.full(len(info), np.nan) for n in names}
    year = info.date.dt.year.to_numpy()
    with ProcessPoolExecutor(8) as ex:
        for n, y, p in ex.map(job, [(n, y) for y in reversed(YEARS) for n in names]):
            P[n][year == y] = p
    return P


def sees_ahead():
    """Rebuild every input from files cut off at a date: up to that date nothing may change."""
    from feats import build
    from feats2 import extend

    raw, (funds, sector), rep = pd.read_pickle("px_TUNE.pkl"), pd.read_pickle("extra.pkl"), pd.read_pickle("rep_TUNE.pkl")
    info, Z, cols, *_ = data()
    here = os.getcwd()
    for cut in ("2015-03-31", "2020-03-16"):
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                raw.loc[:cut].to_pickle("px_TUNE.pkl")
                rep[rep.index < pd.Timestamp(cut, tz="America/New_York") + pd.Timedelta(hours=20)].to_pickle("rep_TUNE.pkl")
                pd.to_pickle((funds.loc[:cut], sector), "extra.pkl")
                pd.to_pickle(build("TUNE", list(sector)), "D.pkl")
                pd.DataFrame({"day": pd.to_datetime([]), "symbol": [], "TRANS_CODE": [], "usd": [], "RPTOWNERCIK": []}).to_pickle("ins.pkl")
                D, X, oth, _, days = extend("ins.pkl")
            finally:
                os.chdir(here)
        N = new_inputs(raw.loc[:cut], funds.loc[:cut], sector, days)
        last = D[D.date == days[-1]]
        a = np.column_stack([last[X + oth].to_numpy(float), *(N[k].iloc[-1].reindex(last.symbol).to_numpy(float) for k in NEW)])
        full = pd.DataFrame(Z[info.date == days[-1]], index=info.symbol[info.date == days[-1]]).reindex(last.symbol).to_numpy(float)
        off = np.abs(a - full) / (1 + np.abs(full))
        worst = pd.Series(np.nanmax(off, axis=0), index=cols)
        print(f"cut at {days[-1]:%Y-%m-%d}: {len(last)} stocks, {len(cols)} inputs, largest difference {worst.max():.1e} ({worst.idxmax()}), gaps differ {int((np.isnan(a) != np.isnan(full)).sum())}")


if __name__ == "__main__":
    t = time.time()
    info, Z, cols, out, end = data()
    s = (info.date.dt.year >= 2012).to_numpy()
    print("rules", hashlib.sha256((Path(__file__).parent / "rules" / "7_try_17_next_day.md").read_bytes()).hexdigest()[:16])
    print(info.symbol.nunique(), "stocks,", len(cols), "inputs,", len(info), "rows,", int(s.sum()), "scored,", f"{info.date.min():%Y-%m-%d} to {end.max():%Y-%m-%d}")
    target = out["open to close"]
    if CHECK:
        sees_ahead()
        P = forecasts(["planted 0", "planted 0.01", "planted 0.02"])
        for n, p in P.items():
            line(n, daily(p[s], target[s], info[s]))
        sys.exit(print("seconds", round(time.time() - t)))
    P = forecasts(["all 51 inputs", "the 42 old inputs", "the 9 new inputs"])
    pd.to_pickle((info, P, out), "P17.pkl")
    rule = daily(-out.today[s], target[s], info[s])
    I = {n: daily(p[s], target[s], info[s]) for n, p in P.items()}
    print("\nrank correlation with the next session, open to close, against SPY")
    line("simple rule: the opposite of today's move", rule)
    for n, v in I.items():
        f = line(n, v)
        first = first if n != "all 51 inputs" else f
    beat = line("all 51, better than the simple rule by", (I["all 51 inputs"] - rule).dropna())
    marks = {
        "above 0, whole 99.7% interval": first["low"] > 0,
        "better than the simple rule, whole 99.7% interval": beat["low"] > 0,
        "better than it in 9 of 13 years, and without the best": beat["years"] >= 9 and beat["rest"] > 0,
    }
    for m, ok in marks.items():
        print("  ", "yes" if ok else "NO ", m)
    print("RESULT:", "PASS" if all(marks.values()) else "FAIL")
    more = line("\nmarket context: all 51 better than the 42 by", I["all 51 inputs"] - I["the 42 old inputs"])
    print("   market context helps:", "yes" if more["low95"] > 0 and more["years"] >= 9 else "no")

    print("\nfor understanding only, cannot pass")
    print("by year, all 51:", first["by"].round(3).to_dict())
    p = pd.Series(P["all 51 inputs"][s])
    I2, O2 = info[s].reset_index(drop=True), out[s].reset_index(drop=True)
    line("   close alone, reversed", daily(-Z[s, cols.index("place")], target[s], info[s]))
    for k in ("close to open", "close to close"):
        line(f"   all 51, {k}", daily(p, O2[k], I2))
    q = p.groupby(I2.date).rank(pct=True)
    for k in ("open to close", "close to close"):
        gap = O2[k][q > 0.9].groupby(I2.date).mean() - O2[k][q <= 0.1].groupby(I2.date).mean()
        a = interval(gap.dropna(), 0.95) * 1e4
        print(f"   best 11 minus worst 11, {k}: {gap.mean() * 1e4:+.1f} hundredths of a percent a day [95% {a[0]:+.1f}, {a[1]:+.1f}]")
    right = ((p > 0.5) == (O2["open to close"] > 0)).mean()
    edge = (p - 0.5).abs()
    sure = edge.groupby(I2.date.dt.year).rank(pct=True) > 0.9
    print(f"   right on beating SPY: {right:.2%} of all days, {((p > 0.5) == (O2['open to close'] > 0))[sure].mean():.2%} on the surest tenth; always 'lags' {(O2['open to close'] <= 0).mean():.2%}")
    print("seconds", round(time.time() - t))
