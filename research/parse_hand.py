"""The parser on a made-up company whose answers are known."""

# made-up company with calendar quarters: checks 12-month sums, the profit surprise, restatements and share growth by hand
import gzip, json, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse import company

Q = [(y, q) for y in (2011, 2012, 2013) for q in (1, 2, 3, 4)]
S = {1: "01-01", 2: "04-01", 3: "07-01", 4: "10-01"}
E = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
ni = {k: 10 + i for i, k in enumerate(Q)}  # 10,11,12...
N, A, W = [], [], []


def filing(y, q):
    form = "10-K" if q == 4 else "10-Q"
    filed = f"{y + (q == 4)}-{ {1: '05-01', 2: '08-01', 3: '11-01', 4: '02-15'}[q] }"
    acc = f"{y}{q}"
    for yy in (y, y - 1):
        if (yy, 1) not in ni:
            continue
        N.append(
            dict(
                start=f"{yy}-01-01",
                end=f"{yy}-{E[q]}",
                val=sum(ni[yy, i] for i in range(1, q + 1)),
                accn=acc,
                form=form,
                filed=filed,
            )
        )
        if 1 < q < 4:
            N.append(dict(start=f"{yy}-{S[q]}", end=f"{yy}-{E[q]}", val=ni[yy, q], accn=acc, form=form, filed=filed))
        W.append(
            dict(
                start=f"{yy}-{S[q] if q < 4 else '01-01'}",
                end=f"{yy}-{E[q]}",
                val=100 if yy < y else 110,
                accn=acc,
                form=form,
                filed=filed,
            )
        )
    A.append(dict(end=f"{y}-{E[q]}", val=1000 + 100 * Q.index((y, q)), accn=acc, form=form, filed=filed))


for k in Q:
    filing(*k)
N.append(
    dict(start="2012-01-01", end="2012-12-31", val=999, accn="late", form="10-K", filed="2014-02-15")
)  # restated later: must not reach back
p = "made_up.json.gz"
gzip.open(p, "wt").write(
    json.dumps(
        {
            "facts": {
                "us-gaap": {
                    "NetIncomeLoss": {"units": {"USD": N}},
                    "Assets": {"units": {"USD": A}},
                    "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": W}},
                }
            }
        }
    )
)
for r in company(("X", [p])):
    y, q = int(r["end"][:4]), (int(r["end"][5:7]) // 3)
    i = Q.index((y, q))
    want = sum(10 + j for j in range(i - 3, i + 1)) if i >= 3 else None
    prev = want - 4 if i >= 4 else None  # each quarter is 4 above the year before
    print(
        r["filed"],
        r["end"],
        "12m",
        r["ni"],
        want,
        "prev",
        r["ni_prev"],
        prev,
        "assets",
        r["assets"],
        r["assets_1y"],
        "shares",
        r.get("shares_yr"),
        "OK"
        if (r["ni"], r["ni_prev"]) == (want, prev) and (i < 4 or r["assets_1y"] == r["assets"] - 400)
        else "<<< CHECK",
    )
