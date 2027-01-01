"""The one check of the frozen gap model on other days. The rules are in rules/13_gap_model_older_years.md.

python research/gap_model_confirm.py freeze          learns from 2016 to October 2026 and saves research/gap_model.npz, once
GAPS_PERIOD=older python research/gaps_ten_years.py download
python research/gap_model_confirm.py older check     counts, and the outcomes of each day mixed up. Shows no answer
python research/gap_model_confirm.py older           the answer
The same with new instead of older after the close of 9 March 2027, and not before.
"""

import datetime, hashlib, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
FROZEN = HERE / "gap_model.npz"
asked, sys.argv = sys.argv[1:], sys.argv[:1]
if "new" in asked and datetime.datetime.now(datetime.timezone.utc) < datetime.datetime(2027, 3, 9, 22, tzinfo=datetime.timezone.utc):
    sys.exit("Too early. The rules allow one look, after the close of 9 March 2027.")
if "freeze" not in asked:
    os.environ["GAPS_PERIOD"] = "new" if "new" in asked else "older"
from gap_inputs import AHEAD, C, O, X, days, found, group, i, np, pd, ranges, raw, shift
from scipy.stats import rankdata

ranked = lambda v: pd.Series(v).groupby(i).transform(lambda g: (rankdata(g) - 0.5) / len(g) - 0.5).to_numpy()

if "freeze" in asked:
    from gaps_ten_years import symbols
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import QuantileTransformer

    if FROZEN.exists():
        sys.exit("It is frozen already.")
    y = ranked(raw)
    trees = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(X, y)
    middles, places = X.median(), QuantileTransformer(n_quantiles=200)
    ridge = Ridge(1.0).fit(places.fit_transform(X.fillna(middles)), y)
    means = pd.Series(y).groupby(group.to_numpy()).mean()
    nodes = [tree[0].nodes for tree in trees._predictors]
    np.savez_compressed(
        FROZEN, symbols=symbols, inputs=np.array(X.columns, str), start=np.concatenate([[0], np.cumsum([len(n) for n in nodes])]), base=trees._baseline_prediction.ravel(),
        **{k: np.concatenate([n[k] for n in nodes]) for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf")},
        middles=middles.to_numpy(), places=places.quantiles_, weights=ridge.coef_, constant=ridge.intercept_, groups=means.index.to_numpy(str), means=means.to_numpy())

F = dict(np.load(FROZEN))  # plain numbers, so that it does not depend on the version of a package
assert list(F["inputs"]) == list(X.columns)


def by_trees(x):
    x, total, rows = x.to_numpy(float), np.full(len(x), F["base"][0]), np.arange(len(x))
    for first in F["start"][:-1]:
        at = np.full(len(x), first)
        while (going := ~F["is_leaf"][at].astype(bool)).any():
            value = x[rows, F["feature_idx"][at]]
            left = np.where(np.isnan(value), F["missing_go_to_left"][at].astype(bool), value <= F["num_threshold"][at])
            at = np.where(going, first + np.where(left, F["left"][at], F["right"][at]), at)
        total += F["value"][at]
    return total


def by_ridge(x):
    x, steps = x.fillna(dict(zip(F["inputs"], F["middles"]))).to_numpy(float), np.linspace(0, 1, len(F["places"]))
    both = [0.5 * (np.interp(v, q, steps) - np.interp(-v, -q[::-1], -steps[::-1])) for v, q in zip(x.T, F["places"].T)]
    both = [np.where(v == q[0], 0.0, np.where(v == q[-1], 1.0, b)) for v, q, b in zip(x.T, F["places"].T, both)]  # the package sets the ends itself
    return np.column_stack(both) @ F["weights"] + F["constant"]


forecast = {"trees": by_trees(X), "table": group.map(dict(zip(F["groups"], F["means"]))).fillna(0).to_numpy(), "ridge": by_ridge(X)}
if "freeze" in asked:
    print("frozen", hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16], "| farthest from the package's own forecasts:",
          f"trees {np.abs(forecast['trees'] - trees.predict(X)).max():.1e}, ridge {np.abs(forecast['ridge'] - ridge.predict(places.transform(X.fillna(middles)))).max():.1e}")
    sys.exit()

if "new" in asked:
    import march
    print("changed since the freeze:", ", ".join(march.changed()) or "nothing")
RULES = HERE / "rules/13_gap_model_older_years.md"
MIXED = "check" in asked
print("rules", hashlib.sha256(RULES.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16], "| frozen model", hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16], "| mixed up" if MIXED else "")
year = days.year.to_numpy()[i]
if MIXED:
    raw = pd.Series(raw).groupby(i).transform(lambda g: np.random.default_rng(int(g.index[0])).permutation(g.to_numpy())).to_numpy()
    print("movers with controls a year:", pd.Series(year).value_counts().sort_index().to_dict(), "| groups the table does not know:", int((~group.isin(F["groups"])).sum()))
    print("inputs missing:", {k: f"{v:.1%}" for k, v in X.isna().mean().items() if v})
frame = pd.DataFrame({"day": i, "year": year, "y": ranked(raw), "raw": raw, "price": O[i, [f[1] for f in found]], **forecast})
frame = frame[frame.groupby("day").y.transform("size") >= 10]


def daily(name, against="y"):
    def one(g):
        g = g[g[against].notna()]
        return 0.0 if g[name].nunique() < 2 else float(np.corrcoef(rankdata(g[name]), rankdata(g[against]))[0, 1])
    return frame.groupby("day")[[name, against]].apply(one)


def mean(values):
    v = values.to_numpy(); drawn = ranges.redraw(len(v), 2000, AHEAD)
    return float(v.mean()), *ranges.spread(float(v.mean()), drawn @ v / drawn.sum(1), len(v) / AHEAD)


show = lambda r: f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
each = {k: daily(k) for k in forecast}
better, of_year = each["trees"] - each["table"], frame.groupby("day").year.first()
t, d, years = mean(each["trees"]), mean(better), better.groupby(of_year).mean()
print(f"{len(frame)} movers on {frame.day.nunique()} days\nranks, 95% ranges: trees {show(t)} | table {show(mean(each['table']))} | ridge {show(mean(each['ridge']))}")
print(f"trees minus table  {show(d)}, better in {(years > 0).sum()} of {len(years)} years")
if "new" in asked:
    print("mark:", "yes" if t[1] > 0 else "NO", "->", "CONFIRMED" if t[1] > 0 else "NOT CONFIRMED")
else:
    marks = [t[1] > 0, d[0] >= 0.02 and d[1] > 0, (years > 0).sum() >= 7]
    print("marks:", ["yes" if m else "NO" for m in marks], "->", "CONFIRMED" if all(marks) else "NOT CONFIRMED")
if not MIXED:
    print("\nfor understanding only\nby year, trees and table:", {int(k): (round(float(each["trees"][of_year == k].mean()), 3), round(float(each["table"][of_year == k].mean()), 3)) for k in years.index})
    for name in forecast:
        place = frame.groupby("day")[name].rank(pct=True, method="first")
        for label, some in (("all", frame), ("under $5", frame[frame.price < 5])):
            p, v = place[some.index], some.raw.clip(-100, 100)
            print(f"  {name}, {label}: worst fifth {v[p <= 0.2].mean():+.1f} points against similar stocks, best fifth {v[p > 0.8].mean():+.1f}")
    with np.errstate(all="ignore"):
        later = (shift(C, -AHEAD) / shift(C, -1) - 1) * 100
        frame["later"] = pd.Series([later[a, b] - np.nanmedian(later[a, c]) for a, b, c in found])[frame.index]
    print("outcome from the next day's close on:", {k: show(mean(daily(k, "later"))) for k in forecast})
