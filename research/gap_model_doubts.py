"""Doubts about rules/12_gap_model.md, looked at after its answer. Nothing here can change that verdict.

python research/gap_model_doubts.py
"""

import contextlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from gap_model import mean, rankdata, show, year
    from gap_inputs import AHEAD, C, X, days, found, i, j, np, pd, shift, usual
from sklearn.ensemble import HistGradientBoostingRegressor

ranked = lambda v: pd.Series(v).groupby(i).transform(lambda g: (rankdata(g) - 0.5) / len(g) - 0.5).to_numpy()


def trees(inputs, target, known=None):
    """Forecasts of 2019 to 2026 as in the test. known: which movers have a target."""
    out, known = np.full(len(target), np.nan), ~np.isnan(target) if known is None else known
    for test in range(2019, 2027):
        begins = np.flatnonzero(days.year == test)[0]
        train, now = (i + AHEAD < begins) & known, year == test
        out[now] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(
            inputs[train], target[train]).predict(inputs[now])
    return out


def score(forecast, target, rows=None):
    data = pd.DataFrame({"day": i, "f": forecast, "t": target})[year >= 2019]
    data = data[data.f.notna() & data.t.notna()]
    if rows is not None:
        data = data[rows[data.index]]
    data = data[data.groupby("day").t.transform("size") >= 10]
    return data.groupby("day")[["f", "t"]].apply(lambda g: float(np.corrcoef(rankdata(g.f), rankdata(g.t))[0, 1]) if g.f.std() > 0 else 0.0)


base = np.array([(C[a + AHEAD, b] / C[a, b] - 1) * 100 - np.median((C[a + AHEAD, c] / C[a, c] - 1) * 100) for a, b, c in found])
f = trees(X, ranked(base))
print("as tested:", show(mean(score(f, base))))
with np.errstate(all="ignore"):
    later = np.array([(C[a + AHEAD, b] / C[a + 1, b] - 1) * 100 - np.nanmedian((C[a + AHEAD, c] / C[a + 1, c] - 1) * 100) for a, b, c in found])
print("the same forecasts, outcome from the NEXT day's close on, so no price is in both:", show(mean(score(f, later))))
day_before = X[["price", "gap", "size of gap", "usual value traded", "usual swing", "5 days before", "20 days before", "gaps in 20 days", "split in 60 days"]]
g = trees(day_before, ranked(base))
print("only what is known at the open:", show(mean(score(g, base))))
print("  and from the next close on:", show(mean(score(g, later))))
liquid = pd.Series((usual * shift(C, 1))[i, j] >= 1e6)
print("only stocks that trade $1 million a day or more:", show(mean(score(f, base, liquid))), f"({liquid.mean():.0%} of the movers)")
own = np.array([(C[a + AHEAD, b] / C[a, b] - 1) * 100 for a, b, _ in found])
print("against the stock's own move, without controls:", show(mean(score(f, own))))
name = pd.Series(j)
half = np.random.default_rng(0).permutation(len(set(j)))
split = pd.Series(dict(zip(sorted(set(j)), half % 2 == 0)))[name].to_numpy()
out = np.full(len(base), np.nan)
for side in (True, False):  # learn from half of the stocks, forecast the other half
    out[split != side] = trees(X, ranked(base), known=split == side)[split != side]
print("on stocks it never learned from:", show(mean(score(out, base))))
top = X["5 days before"]
print("\nwhat it goes on, average against similar stocks (outcome cut at 100 points):")
for label, values in (("5 days before", X["5 days before"]), ("gaps in 20 days", X["gaps in 20 days"]), ("volume against the usual", np.exp(X["volume"]))):
    bins = pd.qcut(values, 5, duplicates="drop") if label != "gaps in 20 days" else pd.cut(values, [-1, 0, 1, 3, 20])
    print(" ", label, {str(k): f"{v:+.1f}" for k, v in pd.Series(np.clip(base, -100, 100)).groupby(bins, observed=True).mean().items()})
