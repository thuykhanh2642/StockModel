"""One row per 10-K/10-Q: the figures behind the seven clues, from what had been filed by then."""

import gzip, json, sys, datetime as dt, pickle
from concurrent.futures import ProcessPoolExecutor

NI = ["NetIncomeLoss", "ProfitLoss"]
CF = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
RV = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RegulatedAndUnregulatedOperatingRevenue",
    "ElectricUtilityRevenue",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "HealthCareOrganizationRevenue",
    "RevenuesNetOfInterestExpense",
    "InterestAndDividendIncomeOperating",
]
SH = [
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesOutstandingBasic",
]
D = lambda s: dt.date.fromisoformat(s).toordinal()
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-KT/A"}


def near(K, s, e, t=12):  # the known figure for about this period
    c = [(abs(a - s) + abs(b - e), v) for (a, b), v in K.items() if abs(a - s) <= t and abs(b - e) <= t]
    return min(c)[1] if c else None


def ttm(K, e, exact=6):
    P = [(a, b) for a, b in K if abs(b - e) <= exact]
    y = [p for p in P if 345 <= p[1] - p[0] <= 380]
    if y:
        return K[min(y, key=lambda p: abs(p[1] - e))]
    for a, b in sorted((p for p in P if 60 <= p[1] - p[0] < 345), key=lambda p: p[0]):  # longest first: year to date
        fy = [(abs(d - (a - 1)), v) for (c, d), v in K.items() if 345 <= d - c <= 380 and abs(d - (a - 1)) <= 8]
        pr = near(K, a - 365, b - 365)
        if fy and pr is not None:
            return min(fy)[1] + K[a, b] - pr
    q = [
        near({k: v for k, v in K.items() if 75 <= k[1] - k[0] <= 105}, e - 91 * (i + 1) + 1, e - 91 * i, 15)
        for i in range(4)
    ]
    return sum(q) if all(x is not None for x in q) else None


def company(a):
    sym, paths = a
    F = {}
    for p in paths:
        g = json.loads(gzip.open(p).read())["facts"].get("us-gaap", {})
        for t in ["Assets", *NI, *CF, *RV, *SH]:
            if t not in g:
                continue
            for x in g[t]["units"].get("shares" if t in SH else "USD", []):
                if x["form"] not in FORMS or x["end"] > x["filed"]:
                    continue
                f = F.setdefault((x["filed"], x["accn"]), dict(form=x["form"], f={}))
                e = D(x["end"])
                f["f"].setdefault(t, {})[(D(x["start"]) if "start" in x else e, e)] = x["val"]
    K = {}
    out = []
    ends = []
    for (filed, accn), f in sorted(F.items()):
        for t, v in f["f"].items():
            K.setdefault(t, {}).update(v)
        if "Assets" not in f["f"]:
            continue
        e = max(b for _, b in f["f"]["Assets"])
        A = K["Assets"]
        as_ = A.get((e, e))
        if not as_ or as_ <= 0 or D(filed) - e > 200:
            continue
        if ends and e < max(ends) - 10:
            continue  # a late correction of an older report
        ends.append(e)
        r = dict(
            symbol=sym,
            filed=filed,
            form=f["form"],
            end=dt.date.fromordinal(e).isoformat(),
            assets=as_,
            assets_1y=near(A, e - 365, e - 365, 20),
        )
        pv = [b for _, b in A if 80 <= e - b <= 102]
        p = max(pv) if pv else e - 91
        for n, T in (("ni", NI), ("ocf", CF), ("rev", RV)):
            M = {}
            [M.update(K.get(t, {})) for t in reversed(T)]
            best = None
            for k in [K.get(t, {}) for t in T] + [M]:
                x = ttm(k, e)
                y = ttm(k, p, 12) if x is not None else None
                if x is None or (n == "rev" and x <= 0):
                    continue
                if best is None or (best[1] is None and y is not None):
                    best = (x, y)
                if best[1] is not None:
                    break
            r[n], r[n + "_prev"] = best or (None, None)
        for t in SH:  # now against a year before, both from this one filing
            S = f["f"].get(t, {})
            c = sorted((k for k in S if abs(k[1] - e) <= 6), key=lambda k: k[1] - k[0])
            if not c:
                continue
            r["shares"] = S[c[0]]
            y = [(S[k], near(S, k[0] - 365, k[1] - 365, 15)) for k in c]
            y = [z for z in y if z[1]]
            r["shares_yr"] = y[0] if y else None
            break
        out.append(r)
    return out


if __name__ == "__main__":
    U = json.load(open(sys.argv[2]))
    with ProcessPoolExecutor(8) as ex:
        R = [
            r
            for c in ex.map(
                company, [(s, [f"{sys.argv[1]}/{c}.json.gz" for c in v]) for s, v in U.items()], chunksize=6
            )
            for r in c
        ]
    pickle.dump(R, open(sys.argv[3], "wb"))
    print("filings", len(R), "companies", len({r["symbol"] for r in R}))
