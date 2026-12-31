"""The one check of try 17 on the 60 reserved stocks. Rules: rules/8_final_check.md. Run in the data folder, after try17.py.

python ../final_check.py prices | reports     downloads into data/final (they can run side by side)
python ../final_check.py check                the pipeline on the 110 used stocks, and what the check can see
python ../final_check.py run                  the check, once
"""

import hashlib, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, xgboost as xgb, yfinance as yf
from lists import FINAL, TUNE
from try17 import NEW, daily, new_inputs

FOLDER, END = Path("final"), "2026-12-31"  # up to, not including


def prices():
    FOLDER.mkdir(exist_ok=True)
    options = dict(start="2004-01-01", end=END, auto_adjust=True, progress=False, threads=8)
    raw = yf.download(TUNE + FINAL + ["SPY", "^VIX"], group_by="ticker", **options)
    funds = yf.download(list(pd.read_pickle("extra.pkl")[0].columns), **options)["Close"]
    raw.to_pickle(FOLDER / "px_TUNE.pkl")
    funds.to_pickle(FOLDER / "funds.pkl")
    count = raw.xs("Close", axis=1, level=1).count()
    print("prices", raw.shape, f"to {raw.index.max():%Y-%m-%d}, fewer than 750 days:", count[count < 750].to_dict(), "funds", funds.shape)


def fetch(s):
    ticker, table, sector = yf.Ticker(s), None, None
    for _ in range(3):
        try:
            table = ticker.get_earnings_dates(limit=100).rename(columns=str) if table is None else table
            sector = ticker.info.get("sector") if s in FINAL and sector is None else sector
            break
        except Exception:
            time.sleep(1)
    return s, None if table is None else table.assign(symbol=s), sector


SECTORS = {
    "Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV", "Energy": "XLE", "Industrials": "XLI", "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP", "Utilities": "XLU", "Basic Materials": "XLB", "Real Estate": "VNQ", "Communication Services": "VOX",
}  # as in get_funds.py


def reports():
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        found = list(ex.map(fetch, TUNE + FINAL))
    pd.concat([t for _, t, _ in found if t is not None]).to_pickle(FOLDER / "rep_TUNE.pkl")
    sector = dict(pd.read_pickle("extra.pkl")[1])
    sector.update({s: SECTORS.get(k, "SPY") for s, _, k in found if s in FINAL})
    pd.to_pickle(sector, FOLDER / "sector.pkl")
    print("no reports:", [s for s, t, _ in found if t is None], "| no sector:", [s for s in FINAL if sector[s] == "SPY"])


def data():
    """All 170 stocks through the same code as try 17. feats.py and feats2.py read fixed names in the current folder."""
    from feats import build
    from feats2 import extend

    sector, funds = pd.read_pickle(FOLDER / "sector.pkl"), pd.read_pickle(FOLDER / "funds.pkl")
    here = os.getcwd()
    os.chdir(FOLDER)
    try:
        raw = pd.read_pickle("px_TUNE.pkl")
        pd.to_pickle((funds, sector), "extra.pkl")
        pd.to_pickle(build("TUNE", TUNE + FINAL), "D.pkl")
        pd.DataFrame({"day": pd.to_datetime([]), "symbol": [], "TRANS_CODE": [], "usd": [], "RPTOWNERCIK": []}).to_pickle("ins.pkl")
        D, X, oth, _, days = extend("ins.pkl")
    finally:
        os.chdir(here)
    N = new_inputs(raw, funds, sector, days)
    used = new_inputs(raw, funds, {s: sector[s] for s in TUNE}, days)["breadth"].iloc[:, 0]
    N["breadth"] = N["breadth"].apply(lambda column: used)  # the 110 used stocks only
    O, C = (raw.xs(k, axis=1, level=1).reindex(days) for k in ("Open", "Close"))
    at = pd.MultiIndex.from_frame(D[["date", "symbol"]])
    look = lambda T: T.stack().reindex(at).to_numpy()
    against = lambda T: T.sub(T["SPY"], axis=0).shift(-1)
    out = pd.DataFrame({
        "open to close": look(against(C / O - 1)), "close to open": look(against(O / C.shift(1) - 1)),
        "close to close": look(against(C / C.shift(1) - 1)), "today": look(C / C.shift(1) - 1),
    })
    Z = np.column_stack([D[X + oth].to_numpy("float32"), *(look(N[k]).astype("float32") for k in NEW)])
    ok = out["open to close"].notna().to_numpy() & (D.i.to_numpy() < len(days) - 1)
    info = D.loc[ok, ["date", "symbol", "i"]].reset_index(drop=True)
    return info, Z[ok], X + oth + NEW, out[ok].reset_index(drop=True), days[info.i.to_numpy() + 1], raw


def forecast(info, Z, out, end, year, seeds=3):
    """Trained on the used stocks up to the year, asked about every stock in it."""
    y = (out["open to close"] > 0).to_numpy(float)
    past = (end < pd.Timestamp(year, 1, 1)) & info.symbol.isin(TUNE).to_numpy()
    now, p = (info.date.dt.year == year).to_numpy(), 0
    for seed in range(seeds):
        m = xgb.XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.5, colsample_bytree=0.5, min_child_weight=300,
            reg_lambda=10, tree_method="hist", n_jobs=3, random_state=seed, base_score=0.5,
        )
        p = p + m.fit(Z[past], y[past]).predict_proba(Z[now])[:, 1] / 3
    return now, p


def interval(v, rng, share=0.95, block=20, times=10000):
    B = np.array([x.mean() for x in np.array_split(np.asarray(v), len(v) // block)])
    return np.quantile(B[rng.integers(0, len(B), (times, len(B)))].mean(1), [(1 - share) / 2, (1 + share) / 2])


def check():
    rng = np.random.default_rng(0)
    info, Z, cols, out, end, raw = data()
    old_info, P, old_out = pd.read_pickle("P17.pkl")
    from try17 import data as old_data

    _, old_Z, old_cols, *_ = old_data()
    assert cols == old_cols
    where = pd.Series(np.arange(len(info)), pd.MultiIndex.from_frame(info[["date", "symbol"]]))
    row = where.reindex(pd.MultiIndex.from_frame(old_info[["date", "symbol"]])).to_numpy()
    late = (old_info.date.dt.year >= 2012).to_numpy()
    print(f"old rows found again: {np.mean(~np.isnan(row)):.2%}")
    k = late & ~np.isnan(row)
    a, b = old_Z[k], Z[row[k].astype(int)]
    same = pd.Series([pd.Series(a[:, j]).corr(pd.Series(b[:, j])) for j in range(len(cols))], cols)
    print("lowest agreement between old and new inputs:", same.nsmallest(4).round(5).to_dict())
    now, p = forecast(info, Z, out, end, 2024)
    N = pd.concat([info[now].reset_index(drop=True), pd.Series(p, name="new")], axis=1).set_index(["date", "symbol"]).new
    m = (old_info.date.dt.year == 2024).to_numpy()
    o = pd.Series(P["all 51 inputs"][m], pd.MultiIndex.from_frame(old_info.loc[m, ["date", "symbol"]]))
    N = N.reindex(o.index)
    print(f"2024 forecasts on the used stocks, old against new: correlation {o.corr(N):.4f}")
    for name, q in (("old", o), ("new", N)):
        print(f"   {name}: rank correlation in 2024 {daily(q.to_numpy(), old_out.loc[m, 'open to close'].to_numpy(), old_info[m].reset_index(drop=True)).mean():+.4f}")

    f = info[info.symbol.isin(FINAL)]
    C = raw.xs("Close", axis=1, level=1)[sorted(f.symbol.unique())].loc["2024-12":]
    O, H, L = (raw.xs(x, axis=1, level=1)[C.columns].loc["2024-12":] for x in ("Open", "High", "Low"))
    print(f"\nreserved stocks with inputs: {f.symbol.nunique()}, missing {sorted(set(FINAL) - set(f.symbol))}")
    s = f[f.date >= "2025-01-01"].groupby("symbol").size()
    print(f"evenings each: {s.min()} to {s.max()}, gaps in prices {int(C.isna().sum().sum())}, open outside the day's range {int(((O > H * 1.0001) | (O < L * .9999)).sum().sum())}, largest move {C.pct_change().abs().max().max():.0%} ({C.pct_change().abs().max().idxmax()})")

    keep = late
    I = old_info[keep].reset_index(drop=True)
    p, r = pd.Series(P["all 51 inputs"][keep]), old_out.loc[keep, "open to close"].reset_index(drop=True)
    seen = {"2012-2024": [], "2022-2024": []}
    for _ in range(60):
        g = I.symbol.isin(rng.choice(I.symbol.unique(), 60, replace=False)).to_numpy()
        v = daily(p[g], r[g], I[g])
        for name, w in (("2012-2024", v), ("2022-2024", v.loc["2022":])):
            k = rng.integers(0, len(w) - 498)
            seen[name].append(interval(w.iloc[k : k + 498], rng, times=1000)[0] > 0)
    print("\nhow often mark 1 would be met, 60 used stocks over 498 days:", {k: f"{np.mean(x):.0%}" for k, x in seen.items()})


def run():
    rng = np.random.default_rng(0)
    print("rules", hashlib.sha256((Path(__file__).parent / "rules" / "8_final_check.md").read_bytes()).hexdigest()[:16])
    info, Z, cols, out, end, _ = data()
    p = np.full(len(info), np.nan)
    for year in (2025, 2026):
        now, q = forecast(info, Z, out, end, year)
        p[now] = q
    pd.to_pickle((info, p, out), FOLDER / "P_final.pkl")

    def look(names):
        k = info.symbol.isin(names).to_numpy() & ~np.isnan(p)
        I, f, o = info[k].reset_index(drop=True), pd.Series(p[k]), out[k].reset_index(drop=True)
        r = o["open to close"]
        v, rule = daily(f, r, I), daily(-o.today, r, I)
        q = f.groupby(I.date).rank(pct=True)
        gap = {c: (o[c][q > 0.9].groupby(I.date).mean() - o[c][q <= 0.1].groupby(I.date).mean()).dropna() * 1e4 for c in ("open to close", "close to close")}
        lo, hi = interval(v, rng)
        print(f"   {I.symbol.nunique()} stocks, {len(v)} days, {len(I)} forecasts, {I.date.min():%Y-%m-%d} to {I.date.max():%Y-%m-%d}")
        print(f"   rank correlation {v.mean():+.4f} [95% {lo:+.4f}, {hi:+.4f}], by year", v.groupby(v.index.year).mean().round(4).to_dict())
        d = (v - rule).dropna()
        a, b = interval(d, rng)
        print(f"   simple rule {rule.mean():+.4f}, the model better by {d.mean():+.4f} [95% {a:+.4f}, {b:+.4f}]")
        for c, g in gap.items():
            a, b = interval(g, rng)
            print(f"   best tenth minus worst tenth, {c}: {g.mean():+.1f} hundredths of a percent a day [95% {a:+.1f}, {b:+.1f}]")
        print(f"   overnight before it: rank correlation {daily(f, o['close to open'], I).mean():+.4f}")
        print(f"   right on beating SPY {((f > .5) == (r > 0)).mean():.2%}, always 'lags' {(r <= 0).mean():.2%}")
        return v.mean(), lo, hi, d.mean(), gap["open to close"].mean()

    print("\nTHE RESERVED STOCKS")
    mean, lo, hi, better, gap = look(FINAL)
    marks = {"rank correlation above 0, whole 95% interval": lo > 0, "better than the simple rule": better > 0, "best tenth beats worst tenth": gap > 0}
    for m, ok in marks.items():
        print("     ", "yes" if ok else "NO ", m)
    print("   RESULT:", "CONFIRMED" if all(marks.values()) else "NOT CONFIRMED", "| weaker than 2012-2024:", "yes" if hi < 0.0252 else "cannot say")
    print("\nfor understanding only: the same forecasts on the 110 used stocks")
    look(TUNE)


if __name__ == "__main__":
    t = time.time()
    {"prices": prices, "reports": reports, "check": check, "run": run}[sys.argv[1]]()
    print("seconds", round(time.time() - t))
