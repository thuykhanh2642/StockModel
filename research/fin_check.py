"""The clues and market values of a few known companies, to check by eye."""

import numpy as np, pandas as pd
from finfeats import *

F = filings()
days = P.index[P.index >= "2009-06-01"]
X = daily(F, days)
y = days.year
print(
    "filings used",
    len(F),
    "| forms",
    F.form.value_counts().to_dict(),
    "| days from period end to filing",
    F.filed.sub(F.end).dt.days.describe()[["min", "50%", "max"]].tolist(),
)
a = np.stack([X[s][0] for s in members])
print("share of members with each clue, by year")
print(
    pd.DataFrame(
        {t: np.isfinite(a[:, y == t]).mean((0, 1)).round(2) for t in range(2010, 2025, 2)}, index=CLUES
    ).to_string()
)
print("raw values, all members 2012-24")
b = a[:, y >= 2012].reshape(-1, 7)
print(
    pd.DataFrame(
        np.nanpercentile(b, [0, 1, 25, 50, 75, 99, 100], axis=0).T,
        index=CLUES,
        columns=["min", "1%", "25%", "50%", "75%", "99%", "max"],
    )
    .round(3)
    .to_string()
)
at = lambda s, d: days.searchsorted(pd.Timestamp(d))
for s, d in (
    ("AAPL", "2014-08-01"),
    ("AAPL", "2020-10-15"),
    ("GOOG", "2015-12-15"),
    ("WMT", "2018-06-15"),
    ("JPM", "2019-12-16"),
    ("C", "2012-06-15"),
    ("NVDA", "2024-06-14"),
    ("GE", "2022-06-15"),
    ("AMZN", "2022-07-01"),
    ("DIS", "2019-09-16"),
    ("XOM", "2016-06-15"),
):
    i = at(s, d)
    print(f"{s:5s} {d} market value ${X[s][1][i] / 1e9:7.0f}bn ", dict(zip(CLUES, np.round(X[s][0][i], 3))))
r = F[(F.symbol == "AAPL") & F.filed.between("2014-07-01", "2014-11-01")][
    ["filed", "end", "ni", "ni_prev", "rev", "rev_prev", "ocf", "assets", "shares", "shares_yr"]
]
print(r.to_string())
c = np.stack([X[s][1] for s in members])
j = np.abs(np.diff(np.log(c), axis=1))
i, k = np.where(j > 0.6)
print(
    "market values that jump by more than 80% in a day:",
    len(i),
    [(members[u], str(days[v + 1].date()), round(float(c[u, v + 1] / c[u, v]), 2)) for u, v in list(zip(i, k))[:25]],
)
