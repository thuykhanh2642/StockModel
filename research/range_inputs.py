"""Do three more inputs improve the evening range? The rules are in rules/6_range_inputs.md.

python range_inputs.py pick     draws the companies and downloads them into data/range (once)
python range_inputs.py check    tries the test itself on the 10 saved stocks
python range_inputs.py run      the test
"""

import hashlib, io, json, sys, time, urllib.request, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import market, move_size as ms
from earnings import fetch_reports, read_reports
from lists import FINAL, TUNE
from retrivingStock import download, read_backup, sessions

DATA = HERE / "data" / "range"
FIRST, LAST = "2017-01-03", "2026-12-30"
SAVED = "A AAPL ADR AMD BABA CME GME GOGO GOOG HON NVDA".split()
OTHER_CLASS = "GOOGL BRK.B BF.B FOX NWS UA".split()  # a second share class, or one Yahoo spells differently
WANT = {"500": 30, "400": 15, "600": 15}
YEARS = range(2021, 2027)
LOGS = {"all three": ["volume", "range", "volatility"], "volume alone": ["volume"]}


def members(index):
    url = f"https://en.wikipedia.org/wiki/List_of_S%26P_{index}_companies"
    page = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "stock-list-reader/1.0"}), timeout=30)
    table = next(t for t in pd.read_html(io.StringIO(page.read().decode())) if "Symbol" in t and len(t) > 300)
    return sorted(set(table["Symbol"].astype(str)))


def pick():
    assert not (DATA / "picked.json").exists(), "already drawn: the companies are fixed"
    DATA.mkdir(parents=True, exist_ok=True)
    used = {*TUNE, *FINAL, *SAVED, *market.COMPANIES, *OTHER_CLASS}
    rng, days = np.random.default_rng(20261231), sessions(FIRST, LAST)
    picked, passed_over = {}, {}
    for index, want in WANT.items():
        names = [s for s in members(index) if s not in used]
        got = []
        for s in rng.permutation(names):
            if len(got) == want:
                break
            try:
                df, reports = download(s, FIRST, "2026-12-31"), fetch_reports(s)
            except Exception as e:
                passed_over[s] = f"{type(e).__name__}: {str(e)[:60]}"
                continue
            share, early = days.isin(df["Date"]).mean(), int((reports < "2021-01-01").sum())
            if share < 0.98 or early < 8:
                passed_over[s] = f"{share:.0%} of sessions, {early} early reports"
                continue
            df.to_csv(DATA / f"{s}.csv", index=False)
            pd.DataFrame({"Report": reports.unique().sort_values()}).to_csv(DATA / f"{s}_reports.csv", index=False)
            got.append(str(s))
        assert len(got) == want
        picked[index] = got
    (DATA / "picked.json").write_text(json.dumps({"picked": picked, "passed over": passed_over}, indent=1))
    print(json.dumps({"picked": picked, "passed over": passed_over}, indent=1))


def logs(df):
    volume = (df["Volume"] / df["Volume"].rolling(20).mean()).replace([np.inf, -np.inf], np.nan)
    volume = volume.where(df["Volume"] > 0).fillna(1).clip(lower=0.05)
    spread = (df["High"] - df["Low"]) / df["Close"]
    swing = df["Close"].pct_change().rolling(20).std()
    return pd.DataFrame({"volume": np.log(volume), "range": np.log(spread.clip(lower=1e-4)), "volatility": np.log(swing.clip(lower=1e-4))})


def score(df, reports, extra=None):
    """Each day's loss, and whether the close landed inside, for the evening and the morning band."""
    stock = ms._Stock(df, reports, ms.shared_widths(), market.shares())
    if extra is not None:
        extra = np.asarray(extra, dtype=float)
        assert not np.isnan(extra[stock.known]).any()  # both models learn from and are scored on the same days
        stock.X = np.column_stack([stock.X, extra])
    target = df["Date"].shift(-1)
    stock.test = stock.known[target[stock.known].dt.year.isin(YEARS).to_numpy()]
    out = {"used reports": stock.use_reports}
    for name, moves, forecast in (
        ("evening", stock.next_move, lambda past, days: stock.evening(past, days)[1]),
        ("morning", np.abs(stock.next_after_open), lambda past, days: stock.morning(past, days, stock.next_gap[days])),
    ):
        band, move = stock.backtest(forecast) * stock.widen[stock.test], moves[stock.test]
        loss = np.where(move > band, ms.COVERAGE * (move - band), (1 - ms.COVERAGE) * (band - move))
        out[name] = pd.DataFrame({"loss": loss, "inside": move <= band}, index=target[stock.test])
    return out


def interval(gain, rng, times=4000, block=20):
    """gain: days by companies. Resamples blocks of days and companies together."""
    v, (n, k) = gain.fillna(0).to_numpy(), gain.shape
    have, out = gain.notna().to_numpy().astype(float), []
    sums, counts = (np.vstack([np.zeros(k), x.cumsum(0)]) for x in (v, have))
    for _ in range(times):
        start = rng.integers(0, n - block + 1, n // block)
        total, days = ((x[start + block] - x[start]).sum(0) for x in (sums, counts))
        out.append((total / days)[rng.integers(0, k, k)].mean())
    return np.quantile(out, [0.025, 0.975])


def compare(now, new, part, name, rng):
    a, b = (pd.DataFrame({s: r[part]["loss"] for s, r in x.items()}) for x in (now, new))
    gain = (a - b) / a.mean()
    each, years = gain.mean(), gain.groupby(gain.index.year).mean().mean(axis=1)
    low, high = interval(gain, rng)
    inside = [np.mean([r[part]["inside"].mean() for r in x.values()]) for x in (now, new)]
    early, late = (gain[mask].mean().mean() for mask in (gain.index.year < 2025, gain.index.year >= 2025))
    found = dict(gain=each.mean(), low=low, high=high, better=int((each > 0).sum()), of=len(each), early=early, late=late,
                 years=int((years > 0).sum()), inside=inside[1], worst=each.min())
    print(f"\n{part}, {name}: error {-found['gain']:+.2%} [95% {-high:+.2%}, {-low:+.2%}], better on {found['better']} of {found['of']}")
    print(f"   2021-2024 {-early:+.2%}, 2025-2026 {-late:+.2%}, by year", {int(y): f"{-g:+.2%}" for y, g in years.items()})
    print(f"   inside {inside[0]:.1%} now, {inside[1]:.1%} new | worst: {each.idxmin()} {-each.min():+.2%}, best: {each.idxmax()} {-each.max():+.2%}")
    return found, each


def check():
    """On stocks already looked at: does the test find what is there, and nothing in noise?"""
    rng = np.random.default_rng(0)
    data = {s: (read_backup(HERE.parent / "Backup" / f"{s}.csv"), read_reports(HERE.parent / "Earnings" / f"{s}.csv")) for s in SAVED if s != "ADR"}
    now = {s: score(*d) for s, d in data.items()}
    for name, columns in LOGS.items():
        compare(now, {s: score(*d, logs(d[0])[columns]) for s, d in data.items()}, "evening", name, rng)

    def mixed(df):  # the same inputs, on the wrong days
        x = logs(df)
        good = np.flatnonzero(x.notna().all(axis=1))
        y = x.to_numpy().copy()
        y[good] = y[rng.permutation(good)]
        return y

    compare(now, {s: score(*d, mixed(d[0])) for s, d in data.items()}, "evening", "same inputs on the wrong days", rng)
    compare(now, {s: score(*d, logs(d[0]).shift(-1).fillna(0)) for s, d in data.items()}, "evening", "tomorrow's inputs, a planted leak", rng)


def run():
    t, rng = time.time(), np.random.default_rng(0)
    print("rules", hashlib.sha256((HERE / "rules" / "6_range_inputs.md").read_bytes()).hexdigest()[:16])
    picked = json.loads((DATA / "picked.json").read_text())["picked"]
    names = [s for group in picked.values() for s in group]
    assert len(set(names)) == 60 and not set(names) & {*TUNE, *FINAL, *SAVED, *market.COMPANIES}
    data = {s: (read_backup(DATA / f"{s}.csv"), read_reports(DATA / f"{s}_reports.csv")) for s in names}
    now = {s: score(*d) for s, d in data.items()}
    new = {k: {s: score(*d, logs(d[0])[c]) for s, d in data.items()} for k, c in LOGS.items()}
    print(len(names), "companies,", sum(len(r["evening"]) for r in now.values()), "forecasts, earnings used for", sum(r["used reports"] for r in now.values()))
    f, each = compare(now, new["all three"], "evening", "all three (the one that counts)", rng)
    marks = {
        "error falls by at least 0.3%, interval above 0": f["gain"] >= 0.003 and f["low"] > 0,
        "better on at least 36 of 60": f["better"] >= 36,
        "better in both periods and 4 of 6 years": f["early"] > 0 and f["late"] > 0 and f["years"] >= 4,
        "78% to 82% inside": 0.78 <= f["inside"] <= 0.82,
        "no company more than 5% worse": f["worst"] >= -0.05,
    }
    print()
    for mark, ok in marks.items():
        print("  ", "yes" if ok else "NO ", mark)
    print("RESULT:", "PASS" if all(marks.values()) else "FAIL")
    print("\nby size of company", {k: f"{-each[v].mean():+.2%}" for k, v in picked.items()})
    compare(now, new["volume alone"], "evening", "volume alone (for understanding)", rng)
    compare(now, new["all three"], "morning", "all three", rng)
    print("\nseconds", round(time.time() - t))


if __name__ == "__main__":
    {"pick": pick, "check": check, "run": run}[sys.argv[1]]()
