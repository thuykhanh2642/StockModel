"""Doubts about rules/11_gaps_ten_years.md, looked at after its answer. Nothing here can change that verdict.

python research/gaps_ten_years_doubts.py
"""

import contextlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from gaps_ten_years import AHEAD, ahead, cheap, days, gap, np, pd, ranges, score, show, size, year


def mean(chosen, values, cut=0.0):
    if cut:
        values = np.clip(values, *np.quantile(values, [cut, 1 - cut]))
    names, which = np.unique([i for i, *_ in chosen], return_inverse=True)
    total, count = np.bincount(which, values), np.bincount(which)
    drawn = ranges.redraw(len(names), 1000, AHEAD)
    keep = (drawn @ count) > 0
    return float(values.mean()), *ranges.spread(float(values.mean()), (drawn[keep] @ total) / (drawn[keep] @ count), len(names) / AHEAD)


against = lambda chosen: np.array([ahead[i, j] - np.nanmean(ahead[i, c]) for i, j, c in chosen])
print("average of the movers minus the average of their controls, from the close to 5 days later, 95% ranges")
for name, keep in (
    ("all cheap movers", lambda i, j: True), ("gap under 20%", lambda i, j: size[i, j] < 0.2), ("gap 20% to 50%", lambda i, j: 0.2 <= size[i, j] < 0.5),
    ("gap 50% and more", lambda i, j: size[i, j] >= 0.5), ("50% and more, up", lambda i, j: gap[i, j] >= 0.5), ("2025 and 2026", lambda i, j: year(i) >= 2025)):
    x = [c for c in cheap if keep(*c[:2])]
    v = against(x)
    print(f"  {name:20} {show(mean(x, v))}   outer 2% cut off {show(mean(x, v, 0.02))}   {len(x)} movers, own move above +50%: {np.mean([ahead[i, j] > 50 for i, j, _ in x]):.1%}")
big = [c for c in cheap if size[c[0], c[1]] >= 0.5]
print("  50% and more, average by year:", pd.Series(against(big)).groupby([year(i) for i, *_ in big]).agg(["mean", "size"]).round(1).to_dict("index"))
months = pd.Series(score(cheap)).groupby([days[i].to_period("2M") for i, *_ in cheap]).median()
print(f"\nmiddle of every two months: {len(months)} of them, lowest {months.min():+.1f} ({months.idxmin()}), {np.mean(months < 0):.0%} below 0, a tenth below {months.quantile(.1):+.1f}")
