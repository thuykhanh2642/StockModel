"""What question 1 of rules/10_movers.md would leave after costs. A description of the same 41 days, so it is flattering: the
question was picked because these days looked like that. Not a test, and not advice.

python research/mover_costs.py DAILY.pkl
"""

import contextlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from mover_questions import AHEAD, C, cheap, five, intraday, np, pd

H = pd.concat({s: d["High"] for s, d in __import__("pickle").load(open(sys.argv[1], "rb")).items() if s in {c["symbol"] for c in cheap}}, axis=1).reindex(C.index)
rows = []
for c in cheap:
    bars, day = five.get((c["day"], c["symbol"])), pd.Timestamp(c["day"])
    entry = next((b for b in reversed(bars or []) if b[0] + 5 <= 20), None)
    if not entry or not intraday.entire(c["day"], bars):
        continue
    at = C.index.get_loc(day)
    # Both prices as shares of the day's close, since the two series can be on different scales after a later split.
    close, end = bars[-1][4], C[c["symbol"]].iloc[at + AHEAD] / C[c["symbol"]].iloc[at]
    worst_later = H[c["symbol"]].iloc[at + 1 : at + AHEAD + 1].max() / C[c["symbol"]].iloc[at] * close
    worst = max([b[2] for b in bars if b[0] >= 20] + [worst_later])
    moves = np.diff(np.log([b[4] for b in bars[4:]]))
    bounce = -np.cov(moves[1:], moves[:-1])[0, 1] if len(moves) > 10 else np.nan
    rows.append({
        "day": c["day"], "symbol": c["symbol"], "price": entry[4], "gain": -(close * end / entry[4] - 1) * 100, "against": (worst / entry[4] - 1) * 100,
        "spread": 2 * np.sqrt(bounce) * 100 if bounce > 0 else 0.0, "traded": sum(b[5] * b[4] for b in bars if 20 <= b[0] < 50)})
T = pd.DataFrame(rows)
print(f"{len(T)} cheap movers on {T.day.nunique()} days, sold short at 09:50 and bought back at the close 5 trading days later")
print(f"before costs: average {T.gain.mean():+.1f}%, middle {T.gain.median():+.1f}%, {np.mean(T.gain > 0):.0%} gained. Worst five {T.gain.nsmallest(5).round(0).tolist()}")
print(f"on the way: {np.mean(T.against > 50):.0%} rose more than 50% against it, {np.mean(T.against > 100):.0%} more than 100%")
print(f"spread between buyers and sellers, estimated from the 5-minute prices: middle {T.spread.median():.1f}%, a quarter above {T.spread.quantile(.75):.1f}%")
print(f"traded from 09:50 to 10:20: middle ${T.traded.median():,.0f}, a quarter below ${T.traded.quantile(.25):,.0f}")
print("\naverage gain in percent after the spread and the fee for borrowing the shares (a year, 7 days charged)")
print("borrowing fee   " + "".join(f"{f:>9}%" for f in (0, 50, 150, 300, 600)))
for name, times in (("spread as is", 1), ("spread doubled", 2)):
    print(f"{name:16}" + "".join(f"{(T.gain - T.spread * times - f * 7 / 365).mean():>+10.1f}" for f in (0, 50, 150, 300, 600)))
stopped = np.where(T.against >= 50, -50.0, T.gain)
print(f"with every position closed at 50% against it: average {stopped.mean():+.1f}% before costs, {np.mean(T.against >= 50):.0%} stopped")
by_day = T.groupby("day").gain.mean()
print(f"days: {np.mean(by_day > 0):.0%} gained on average, worst day {by_day.min():+.0f}%")
print("\nNOT KNOWN HERE: whether the shares could be borrowed at all, and at what fee. For stocks like these that is often not possible,")
print("and it is hardest for just the ones that fall most. Yahoo has no such data, so no simulation can settle it.")
