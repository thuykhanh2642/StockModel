"""Can a model rank a day's gappers better than a table? The rules are in rules/12_gap_model.md, written before any training.

python research/gap_model.py check      with the outcomes of each day mixed up
python research/gap_model.py            the answer
"""

import hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
MIXED, sys.argv = "check" in sys.argv, sys.argv[:1]
from gap_inputs import AHEAD, O, X, days, group, i, j, np, pd, ranges, raw
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

print("rules", hashlib.sha256((HERE / "rules/12_gap_model.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16], "| mixed up" if MIXED else "")
if MIXED:
    raw = pd.Series(raw).groupby(i).transform(lambda g: np.random.default_rng(int(g.index[0])).permutation(g.to_numpy())).to_numpy()
y = pd.Series(raw).groupby(i).transform(lambda g: (rankdata(g) - 0.5) / len(g) - 0.5).to_numpy()
year = days.year.to_numpy()[i]

out = {k: np.full(len(y), np.nan) for k in ("trees", "ridge", "table")}
weights = []
for test in range(2019, 2027):
    begins = np.flatnonzero(days.year == test)[0]
    train, now = i + AHEAD < begins, year == test
    trees = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(X[train], y[train])
    ridge = make_pipeline(QuantileTransformer(n_quantiles=200), Ridge(1.0)).fit(X[train].fillna(X[train].median()), y[train])
    out["trees"][now], out["ridge"][now] = trees.predict(X[now]), ridge.predict(X[now].fillna(X[train].median()))
    means = pd.Series(y[train]).groupby(group[train].to_numpy()).mean()
    out["table"][now] = group[now].map(means).fillna(0).to_numpy()
    if not MIXED and test >= 2024:
        weights.append(permutation_importance(trees, X[now], y[now], n_repeats=3, random_state=0).importances_mean)

tested = year >= 2019
frame = pd.DataFrame({"day": i, "year": year, "y": y, "raw": raw, "price": O[i, j], **out})[tested]
frame = frame[frame.groupby("day").y.transform("size") >= 10]


def daily(name, data=frame):
    """The rank correlation of each day. A forecast that is the same for all says nothing: 0."""
    def one(g):
        a, b = rankdata(g[name]), rankdata(g.y)
        return 0.0 if a.std() == 0 else float(np.corrcoef(a, b)[0, 1])
    return data.groupby("day")[[name, "y"]].apply(one)


def mean(values):
    v = values.to_numpy(); drawn = ranges.redraw(len(v), 2000, AHEAD)
    return float(v.mean()), *ranges.spread(float(v.mean()), drawn @ v / drawn.sum(1), len(v) / AHEAD)


show = lambda r, n=3: f"{r[0]:+.{n}f} [{r[1]:+.{n}f}, {r[2]:+.{n}f}]"
each = {k: daily(k) for k in out}
better = each["trees"] - each["table"]
of_year = frame.groupby("day").year.first()
t, d, years = mean(each["trees"]), mean(better), better.groupby(of_year).mean()
print(f"{len(frame)} movers on {frame.day.nunique()} days from 2019 on\nranks, 95% ranges: trees {show(t)} | table {show(mean(each['table']))} | ridge {show(mean(each['ridge']))}\ntrees minus table  {show(d)}, better in {(years > 0).sum()} of {len(years)} years")
marks = [t[1] > 0, d[0] >= 0.02 and d[1] > 0, (years > 0).sum() >= 6]
print("marks:", ["yes" if m else "NO" for m in marks], "->", "CANDIDATE" if all(marks) else "NOT PASSED")
if not MIXED:
    print("\nfor understanding only\nby year, trees and table:", {int(k): (round(each["trees"][of_year == k].mean(), 3), round(each["table"][of_year == k].mean(), 3)) for k in sorted(set(of_year))})
    for name in ("trees", "table"):
        place = frame.groupby("day")[name].rank(pct=True, method="first")
        for label, data in (("all", frame), ("under $5", frame[frame.price < 5])):
            p = place[data.index]
            print(f"  {name}, {label}: worst fifth {data.raw[p <= 0.2].clip(-100, 100).mean():+.1f} points against similar stocks, best fifth {data.raw[p > 0.8].clip(-100, 100).mean():+.1f}")
    w = pd.Series(np.mean(weights, axis=0), X.columns).sort_values(ascending=False)
    print("inputs that matter most in 2024 to 2026:", {k: round(float(v), 4) for k, v in w.head(6).items()})
