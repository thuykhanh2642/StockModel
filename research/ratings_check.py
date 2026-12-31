"""Are the ratings' dates honest, and do they belong to the right company?"""

import pandas as pd, numpy as np, warnings

warnings.filterwarnings("ignore")
U = pd.read_pickle("upg_TUNE.pkl")
raw = pd.read_pickle("px_TUNE.pkl")
utc = U.GradeDate.dt.tz_localize("UTC")
ny = utc.dt.tz_convert("America/New_York")
s = ny.dt.month.isin([4, 5, 6, 7, 8, 9, 10])
pre = lambda h, m: np.average(h[m])
H = utc.dt.hour + utc.dt.minute / 60
N = ny.dt.hour + ny.dt.minute / 60
ok = (N > 4) & (N < 13)
print(
    "median hour, summer vs winter: UTC %.2f %.2f | New York %.2f %.2f"
    % (H[ok & s].median(), H[ok & ~s].median(), N[ok & s].median(), N[ok & ~s].median())
)
C = raw.xs("Close", axis=1, level=1)
C = C[C["SPY"].notna()]
days = C.index
L = np.log(C)
E = L.diff().sub(L["SPY"].diff(), axis=0)
Z = E / E.rolling(60).std().shift(1)
# session whose close is the first one after the stamp
d = ny.dt.tz_localize(None)
pos = days.searchsorted(d.dt.normalize() + pd.to_timedelta((ny.dt.hour >= 16).astype(int), unit="D"))
U["pos"] = pos
U["ny"] = d
print(
    "size of the usual move around a real upgrade or downgrade (1 = a normal day; unsigned, so it says nothing about direction)"
)
W = U[U.Action.isin(["up", "down"]) & (U.pos < len(days) - 4) & (U.pos > 70)]
col = {s: i for i, s in enumerate(Z.columns)}
A = Z.abs().values
n = np.nanmean(A)
for lab, g in W.groupby(pd.cut(W.ny.dt.year, [2010, 2014, 2019, 2024])):
    print(
        lab,
        len(g),
        {
            k: round(float(np.nanmean(A[g.pos.values + k, [col[x] for x in g.symbol]]) / n), 2)
            for k in (-3, -2, -1, 0, 1, 2, 3)
        },
    )
T = U[(U.currentPriceTarget > 0) & (U.pos < len(days))].copy()
T["px"] = C.values[T.pos.values - 1, [C.columns.get_loc(x) for x in T.symbol]]
T["ratio"] = T.currentPriceTarget / T.px
g = T.groupby(["symbol", T.ny.dt.year]).ratio.median().unstack()
bad = g[(g > 1.9).any(axis=1) | (g < 0.7).any(axis=1)]
print("target / adjusted price by year, stocks that look wrong somewhere:", len(bad))
print(bad.round(1).to_string())
r = T.currentPriceTarget / T.priorPriceTarget.where(T.priorPriceTarget > 0)
print(
    "target change quantiles",
    r.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).round(2).to_dict(),
    "beyond x1.6 or /1.6:",
    ((r > 1.6) | (r < 1 / 1.6)).sum(),
)
print(
    T[(r > 3) | (r < 1 / 3)][["symbol", "ny", "Firm", "priorPriceTarget", "currentPriceTarget", "px"]]
    .head(25)
    .to_string()
)
print(
    "Raises/Lowers agree with numbers",
    ((r > 1) == (T.priceTargetAction.str.lower() == "raises"))[r.notna() & (r != 1)].mean().round(4),
)
