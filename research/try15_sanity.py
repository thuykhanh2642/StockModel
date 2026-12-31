"""Try 15: do the clues line up with past moves, and what is the result in percent?"""

import io, contextlib, warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import try15
from try15 import *

T = np.flatnonzero((days >= "2012-01-04") & (np.arange(len(days)) + 60 < len(days)))
pc = lambda f, v: np.nanmean([pd.Series(f[t]).corr(pd.Series(v[t]), method="spearman") for t in T[::20]])
past = {"past year": (Ac / Ac.shift(250) - 1)[M].values, "past 60 sessions": (Ac / Ac.shift(60) - 1)[M].values}
print("link with the past (should be clear for the surprises, and cheap stocks should have fallen)")
for j in range(7):
    print(f"  {CLUES[j]:18s}", {k: round(float(pc(f, a[:, :, j])), 3) for k, f in past.items()})
f = ((Ac.shift(-60) / Ao.shift(-1) - 1)[M] * 100).values
s = V["ALL SEVEN CLUES"]
r = pd.DataFrame(s).rank(axis=1, pct=True).values
ok = np.isfinite(f) & np.isfinite(r)


def m(lo, hi):
    return np.array([f[t][ok[t] & (r[t] > lo) & (r[t] <= hi)].mean() for t in T])


Q = [m(i / 5, (i + 1) / 5) for i in range(5)]
print("average 60-session return by fifth of the score, worst to best:", [round(q.mean(), 2) for q in Q])
d = Q[4] - Q[0]
print(
    "best minus worst fifth %+.2f%%, 95%%" % d.mean(),
    ci(d, 120, [2.5, 97.5]).round(2),
    "| best fifth ahead of worst in",
    f"{(d > 0).mean():.0%} of periods",
)
