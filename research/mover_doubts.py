"""Doubts about question 1 of rules/10_movers.md, looked at after its answer. Nothing here can change that verdict.

python research/mover_doubts.py DAILY.pkl
"""

import contextlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from mover_questions import AHEAD, C, DRAWS, O, R, against, ahead, cheap, np, pd, ranges

LEVEL = 0.95


def average(chosen, block=AHEAD):
    """The mean, with days drawn again."""
    values, on = np.array([v for v, _ in chosen]), [d for _, d in chosen]
    names = sorted(set(on)); which = np.array([names.index(d) for d in on])
    drawn = ranges.redraw(len(names), DRAWS, block)[:, which]
    found = float(values.mean())
    return found, *ranges.spread(found, drawn @ values / drawn.sum(1), len(names) / block, LEVEL)


show = lambda r: f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]"
own = lambda c, t=ahead: t.at[pd.Timestamp(c["day"]), c["symbol"]]
mean_of = lambda c, t=ahead: own(c, t) - t.loc[pd.Timestamp(c["day"]), c["controls"]].mean()
print("95% ranges. Mover minus controls, open to the close 5 days later")
print("middle, as tested            ", show(ranges.middle([against(ahead, c["day"], c["symbol"], c["controls"]) for c in cheap], [c["day"] for c in cheap], draws=DRAWS, block=AHEAD)))
A = [(mean_of(c), c["day"]) for c in cheap]
print("AVERAGE minus controls' average", show(average(A)))
cut = lambda x: float(np.clip(x, *np.quantile([v for v, _ in A], [0.02, 0.98])))
print("  the same, 2% at each end cut off", show(average([(cut(v), d) for v, d in A])))
x = np.array([own(c) for c in cheap]); y = np.array([ahead.loc[pd.Timestamp(c["day"]), c["controls"]].mean() for c in cheap])
print(f"  movers: average {x.mean():+.1f}%, middle {np.median(x):+.1f}%, spread {x.std():.0f}, best five {np.sort(x)[-5:].round(0).tolist()} | controls: average {y.mean():+.1f}%")
wild = np.array([np.log1p(ahead.loc[pd.Timestamp(c['day']), c['controls']] / 100).std() for c in cheap])
print(f"  spread of log moves: movers {np.log1p(x / 100).std():.2f}, controls {np.median(wild):.2f}. That alone would put the middle about {(np.exp(-np.log1p(x / 100).std() ** 2 / 2) - np.exp(-np.median(wild) ** 2 / 2)) * 100:+.0f} points apart")
seen, once = {}, []
for c in sorted(cheap, key=lambda c: c["day"]):
    if c["symbol"] not in seen or (pd.Timestamp(c["day"]) - seen[c["symbol"]]).days > 14:
        once.append(c); seen[c["symbol"]] = pd.Timestamp(c["day"])
print("each stock once in two weeks:", len(once), "| average", show(average([(mean_of(c), c["day"]) for c in once])), "| middle", show(ranges.middle([against(ahead, c["day"], c["symbol"], c["controls"]) for c in once], [c["day"] for c in once], draws=DRAWS, block=AHEAD)))
after = (C.shift(-AHEAD) / C - 1) * 100
print("from the first close on: average", show(average([(mean_of(c, after), c["day"]) for c in cheap])))
for name, keep in (("gapped up", lambda c: c["gap"] > 0), ("gapped down", lambda c: c["gap"] < 0), ("November", lambda c: c["day"] < "2026-12"), ("December", lambda c: c["day"] >= "2026-12")):
    print(f"  {name}: average", show(average([(mean_of(c), c["day"]) for c in cheap if keep(c)])))
print("by horizon, average minus controls:", {k: round(float(np.mean([mean_of(c, (C.shift(-k) / O - 1) * 100) for c in cheap])), 1) for k in range(0, AHEAD + 1)})
big = R[(R.gap.abs() >= 50) & R.back.notna()]; rest = R[R.gap.abs().between(10, 50, inclusive="left") & R.back.notna()]
print(f"question 2, averages: extreme {big.back.mean():+.1f}%, others {rest.back.mean():+.1f}% in the direction of the gap")
print("  extreme:", show(average([(v, d) for v, d in zip(big.back, big.day)], 1)), "| others:", show(average([(v, d) for v, d in zip(rest.back, rest.day)], 1)))
