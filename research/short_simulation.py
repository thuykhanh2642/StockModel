"""Selling cheap gappers short, after costs, and the losses on the way. The assumptions are in rules/14_short_simulation.md.

python research/short_simulation.py                       2016 to 2026
GAPS_PERIOD=older python research/short_simulation.py     2007 to 2015
A description of days that are used up. Not a test, and not advice.
"""

import contextlib, hashlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from gaps_ten_years import AHEAD, C, O, S, days, end, gap, largest, np, pd, ranges, size, start, usual

SIZE, COST, FEE = 0.01, 0.02, 1.0
filled = pd.DataFrame(C).ffill().to_numpy()  # without a trade the last price stands
passed = np.diff(days.to_numpy(), prepend=days.to_numpy()[:1]) / np.timedelta64(1, "D")  # calendar days: the fee runs on weekends too
trades, split = [], 0
for i in range(start, end + 1):
    for j in largest(O[i], gap[i], usual[i]):
        if O[i, j] >= 5:
            continue
        later = np.flatnonzero(~np.isnan(C[i + AHEAD :, j]))
        out = i + AHEAD + int(later[0]) if len(later) else len(days) - 1
        if S[i + 1 : out + 1, j].any():
            split += 1
            continue
        trades.append((i, out, j))


def leave(i, out, j):
    """The day a trade is closed if it is given up after the first close 50% or more against it: at the next close there is,
    since that first one is only known once it is too late to trade at it."""
    bad = np.flatnonzero(filled[i:out, j] >= 1.5 * filled[i, j])
    later = np.flatnonzero(~np.isnan(C[i + bad[0] + 1 : out + 1, j])) if len(bad) else []
    return i + int(bad[0]) + 1 + int(later[0]) if len(later) else out


def gains(chosen, cost, fee):
    """What each trade brought, as a share of what was sold. Half of the cost is paid on each end, on what the shares are worth there."""
    worth = [filled[i : out + 1, j] / filled[i, j] for i, out, j in chosen]
    return np.array([1 - w[-1] - cost / 2 * (1 + w[-1]) - fee / 365 * (w[:-1] * passed[i + 1 : out + 1]).sum() for w, (i, out, _) in zip(worth, chosen)])


def money(chosen, cost, fee, grow=True):
    """The money at the close of every day, from 1 on. grow: each trade is a share of the money there is, not of the first."""
    opening = {}
    for i, out, j in chosen:
        opening.setdefault(i, []).append((out, j))
    now, held, line = 1.0, [], []
    for t in range(start, max(out for _, out, _ in chosen) + 1):
        now -= sum(n * (filled[t, j] - filled[t - 1, j] + fee / 365 * passed[t] * filled[t - 1, j]) for n, _, j in held)
        now -= sum(n * filled[t, j] * cost / 2 for n, out, j in held if out == t)
        held = [h for h in held if h[1] > t]
        put = SIZE * (max(now, 0) if grow else 1)
        for out, j in opening.get(t, []):
            held.append((put / filled[t, j], out, j)); now -= put * cost / 2
        line.append(now)
    return pd.Series(line, days[start : start + len(line)])


def mean(chosen, values):
    names, which = np.unique([i for i, *_ in chosen], return_inverse=True)
    total, count = np.bincount(which, values), np.bincount(which)
    drawn = ranges.redraw(len(names), 1000, AHEAD)
    low, high = ranges.spread(float(values.mean()), (drawn @ total) / (drawn @ count), len(names) / AHEAD)
    return f"{values.mean():+.1%} [{low:+.1%}, {high:+.1%}]"


def fall(line):
    """The deepest fall from a high, when it ended, and the longest time below a high."""
    high = line.cummax().clip(lower=1)
    below = line / high - 1
    at_high = pd.Series(line.index.where(below >= 0), line.index).ffill().fillna(line.index[0])
    return f"deepest fall {below.min():.0%} ({below.idxmin():%b %Y}), longest time below a high {(line.index - at_high).max().days / 365:.1f} years"


if __name__ == "__main__":
    print("rules", hashlib.sha256((HERE / "rules/14_short_simulation.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16])
    print(f"{len(trades)} trades from {days[start]:%d %b %Y} to {days[end]:%d %b %Y}, {split} more left out for a split before the end")
    for name, least in (("all cheap movers", 0), ("gaps of 20% and more", 0.2), ("gaps of 50% and more", 0.5)):
        chosen = [t for t in trades if size[t[0], t[2]] >= least]
        free, a_year = gains(chosen, 0, 0), gains(chosen, 0, 0) - gains(chosen, 0, 1)
        print(f"\n{name}: {len(chosen)} trades, {len(chosen) / ((days[end] - days[start]).days / 365):.0f} a year")
        print(f"  a trade before costs: average {mean(chosen, free)}, middle {np.median(free):+.1%}, {np.mean(free > 0):.0%} gained")
        print(f"  lost more than half {np.mean(free < -0.5):.1%}, more than was put in {np.mean(free < -1):.1%}, worst {free.min():.0%}")
        print("  average after costs       fee" + "".join(f"{f:>8.0%}" for f in (0, 0.5, 1, 3)) + "   nothing left at a fee of")
        for cost in (0.01, 0.02, 0.04):
            left = gains(chosen, cost, 0).mean()
            print(f"    buying and selling {cost:.0%}      " + "".join(f"{left - f * a_year.mean():>+8.1%}" for f in (0, 0.5, 1, 3)) + (f"   {left / a_year.mean():.0%} a year" if left > 0 else "   any"))
        alone = 1 + SIZE * gains(chosen, COST, FEE).sum()  # the account of every day has to come to the same as the trades one by one
        assert abs(money(chosen, COST, FEE, grow=False).iloc[-1] - alone) < 1e-9
        stopped = [(i, leave(i, out, j), j) for i, out, j in chosen]
        for label, some, cost, fee in (("without costs", chosen, 0, 0), ("2% and 100% a year", chosen, COST, FEE), ("the same, given up after a close 50% against", stopped, COST, FEE)):
            line = money(some, cost, fee)
            by_year = line.groupby(line.index.year).last(); by_year = by_year / by_year.shift(1, fill_value=1.0) - 1
            print(f"  {label}: {mean(some, gains(some, cost, fee))} a trade; money {line.iloc[-1] - 1:+.0%} in all, {fall(line)}, worst day {line.pct_change().min():+.1%}")
            print("    by year: " + ", ".join(f"{y} {v:+.0%}" for y, v in by_year.items()))
