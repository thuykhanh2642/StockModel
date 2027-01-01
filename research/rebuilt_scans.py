"""Does a rebuilt premarket scan match the real one? The rules are in rules/9_rebuilt_scans.md.

python research/rebuilt_scans.py FOLDER            the first comparison. FOLDER holds daily.pkl and minutes.pkl, as downloaded
                                                   by rebuild.py's functions
python research/rebuilt_scans.py FOLDER retest     the two scheduled scans of 31 December 2026; downloads their prices
"""

import hashlib, pickle, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "screener")]
import numpy as np, pandas as pd
import movers, outcomes, rebuild
from market_screener import storage

folder, RETEST, DAY = Path(sys.argv[1]), "retest" in sys.argv, "2026-12-31"
if RETEST:
    for name in ("rebuild.py", "research/rules/9_rebuilt_scans.md"):
        print(name, hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest()[:16])
    asked = sorted({*rebuild.shares(), rebuild.CONTROL})
    daily = rebuild.arrived(rebuild.daily_prices(asked, DAY, DAY), asked)
    asked = sorted({*rebuild.liquid(daily, 100_000), rebuild.CONTROL})
    minutes = rebuild.arrived(rebuild.minute_prices(asked, DAY, DAY), asked)
    pickle.dump((daily, minutes), open(folder / "retest.pkl", "wb"))
else:
    daily, minutes = (pickle.load(open(folder / f"{n}.pkl", "rb")) for n in ("daily", "minutes"))
LIMITS = dict(minimum_gap=5.0, minimum_price=1.0, minimum_average_volume=100_000, maximum_candidates=20)


def ended(day, symbol, price, before):
    """How the day ended, from the scan's price, in percent, on the prices of that morning."""
    df, day = daily.get(symbol), pd.Timestamp(day).normalize()
    if df is None or day not in df.index:
        return None, np.nan
    earlier = df["Close"][df.index < day].dropna()
    same = outcomes.restore(df, day, float(earlier.iloc[-1]), before) if len(earlier) else None
    if same is None:
        return None, np.nan
    close = float(df.at[day, "Close"]) * same[0]
    return outcomes.ending((price / before - 1) * 100, close / before - 1), (close / price - 1) * 100


scans = {}
for s in reversed(storage.recent_scans()):  # oldest first, so the last scan of a morning stays
    at = pd.Timestamp(s["started_at"]).tz_convert("America/New_York").tz_localize(None)
    if not s["candidates"] or at.time() >= outcomes.OPENS:
        continue
    if RETEST and f"{at:%Y-%m-%d %H:%M}" in (f"{DAY} 08:30", f"{DAY} 09:15"):
        scans[f"{at:%Y-%m-%d %H:%M}"] = (s["id"], at)
    elif not RETEST and at < pd.Timestamp(DAY):
        scans[f"{at:%Y-%m-%d}"] = (s["id"], at)
expected = [f"{DAY} 08:30", f"{DAY} 09:15"] if RETEST else ["2026-12-02", "2026-12-07", "2026-12-10", "2026-12-17", "2026-12-29", "2026-12-30"]
assert list(scans) == expected, list(scans)

real, new, both, share = [], [], [], {}
for day, (scan_id, at) in scans.items():
    a = {q["symbol"]: q for c in storage.scan_candidates(scan_id) if movers.doubtful_change(q := c["quote"]) is None}
    b = {q["symbol"]: q for q in rebuild.scan(at, daily, minutes, LIMITS)}
    share[day] = len(a.keys() & b.keys()) / len(a)
    real += [(day, s, *ended(day, s, q["premarket_price"], q["previous_close"])) for s, q in a.items()]
    new += [(day, s, *ended(day, s, q["price"], q["before"])) for s, q in b.items()]
    both += [abs(b[s]["price"] / a[s]["premarket_price"] - 1) * 100 for s in a.keys() & b.keys()]
    print(f"{at:%Y-%m-%d %H:%M}: {len(a)} real, {len(b)} rebuilt, {len(a.keys() & b.keys())} in both ({share[day]:.0%}) | only real: {' '.join(sorted(a.keys() - b.keys()))} | only rebuilt: {' '.join(sorted(b.keys() - a.keys()))}")

total = len(both) / len(real)
half, most = np.median(both), np.quantile(both, 0.9)
A, B = (pd.DataFrame(x, columns=["day", "symbol", "ended", "close"]).dropna() for x in (real, new))
kinds = ["further", "partly", "reversed"]
pa, pb = ([(x.ended == k).mean() * 100 for k in kinds] for x in (A, B))
print(f"\nin both, over all mornings: {total:.0%}")
print(f"price difference: half within {half:.2f}%, 90% within {most:.2f}%")
print("further, partly, reversed: real", np.round(pa, 1), "rebuilt", np.round(pb, 1), f"| middle move to the close: real {A.close.median():+.1f}%, rebuilt {B.close.median():+.1f}%")
marks = {
    "1. 75% of real movers found, at least 60% on every morning": total >= 0.75 and min(share.values()) >= 0.6,
    "2. half of prices within 0.5%, 90% within 3%": half <= 0.5 and most <= 3,
    "3. shares within 10 points, middle move within 2": max(abs(x - y) for x, y in zip(pa, pb)) <= 10 and abs(A.close.median() - B.close.median()) <= 2,
}
if RETEST:
    print("mark 3 is printed only, on prices so far today:", "yes" if marks.pop("3. shares within 10 points, middle move within 2") else "no")
for m, ok in marks.items():
    print("  ", "yes" if ok else "NO ", m)
print("RESULT:", "GOOD ENOUGH" if all(marks.values()) else "NOT GOOD ENOUGH")
