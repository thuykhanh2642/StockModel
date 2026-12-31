"""Controls for try 15: clues swapped within a sector, and a planted signal."""

# 3-month test again with each company's clues swapped for those of another company in the same sector: how big can luck get? Plus a planted signal.
import io, contextlib, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor


def run(seed):
    with contextlib.redirect_stdout(io.StringIO()):
        import try15
    rng = np.random.default_rng(seed)
    s = try15.V["ALL SEVEN CLUES"]
    g = try15.sec.values
    ix = np.arange(len(g))
    for q in np.unique(g):
        j = np.flatnonzero(g == q)
        ix[j] = rng.permutation(j)
    t, O = try15.ics(60, {"x": s[:, ix]})
    return O["x"].mean()


def plant(k):
    with contextlib.redirect_stdout(io.StringIO()):
        import try15
    f = (try15.Ac.shift(-60) / try15.Ao.shift(-1) - 1)[try15.M].rank(axis=1, pct=True).sub(0.5).values * np.sqrt(12)
    e = np.random.default_rng(9).standard_normal(f.shape)
    t, O = try15.ics(60, {"x": np.nan_to_num(f) * k + e})
    return k, O["x"].mean()


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        b = ex.submit(plant, 0.05)
        r = np.array(list(ex.map(run, range(24))))
        print("planted 0.05 is read as", round(b.result()[1], 4))
    print(
        "24 swaps within sector: average %+.4f, spread (sd) %.4f, range %+.4f to %+.4f"
        % (r.mean(), r.std(ddof=1), r.min(), r.max())
    )
