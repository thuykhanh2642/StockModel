"""Follow each 2012 member from its old ticker to today's."""

import pandas as pd, re, difflib
from lists import TUNE, FINAL

a = pd.read_pickle("cik_raw.pkl")
a = a[(a.sym != "") & ~a.sym.isin(["NONE", "N-A", "NA"]) & ~a.cik.isin(["1387156", "1201135", "712537"])]
w = pd.read_pickle("wiki2012.pkl")
w["sym"] = w["Ticker symbol"].str.replace(".", "-", regex=False).str.strip()
span = a.groupby("cik").year.agg(["min", "max"])
nm = a.sort_values("q").groupby("cik").name.last()
clean = lambda s: re.sub(
    r"\b(INC|CORP|CO|COMPANY|LTD|PLC|THE|GROUP|HOLDINGS?|NEW|DE|LLC|CORPORATION|INCORPORATED|LIMITED|LP|COS|COMPANIES)\b|[^A-Z0-9 ]",
    "",
    str(s).upper(),
).strip()


def mode(sym, lo, hi):
    x = a[(a.sym == sym) & a.year.between(lo, hi)].groupby("cik").n.sum()
    return x.idxmax() if len(x) else None


late = (
    a[a.year >= 2023]
    .groupby(["cik", "sym"])
    .n.sum()
    .reset_index()
    .sort_values("n")
    .drop_duplicates("cik", keep="last")
    .set_index("cik")
    .sym
)


def after(cik, sym):
    if cik in late.index:
        return late[cik], [cik]
    x = a[(a.sym == sym) & (a.year >= 2023)].groupby("cik").n.sum()
    if len(x):
        c = x.idxmax()
        near = span.loc[c, "min"] - span.loc[cik, "max"]
        same = difflib.SequenceMatcher(None, clean(nm[c]), clean(nm[cik])).ratio()
        if near <= 1 and same > 0.6:
            return sym, [cik, c]
    return None, [cik]


R = []
for s, n in zip(w.sym, w.Company):
    c = mode(s, 2011, 2012) or mode(s, 2008, 2013)
    R.append((s, n, c, *(after(c, s) if c else (None, []))))
R = pd.DataFrame(R, columns=["old", "company", "cik", "now", "ciks"])
R["last"] = R.cik.map(span["max"])
print("2012 members", len(R), "| no number found", R[R.cik.isna()].old.tolist())
k = R[R.now.notna()]
print("still filing in 2023-24:", len(k))
print("renamed:", [(x.old, x.now, nm[x.ciks[-1]][:22]) for x in k[k.old != k.now].itertuples()])
print(
    "new number, same company:",
    [(x.old, nm[x.ciks[0]][:18], nm[x.ciks[1]][:18]) for x in k[k.ciks.str.len() > 1].itertuples()],
)
print(
    "same symbol but judged another company:",
    [(x.old, x.company) for x in R[R.now.isna() & R.old.isin(set(a[a.year >= 2023].sym))].itertuples()],
)
T = [(s, mode(s, 2022, 2024)) for s in TUNE]
print("our 110 without a number:", [s for s, c in T if c is None])
pre = {
    s: [
        c
        for c in a[(a.sym == s) & (a.year.between(2007, 2018))].groupby("cik").n.sum()[lambda x: x > 20].index
        if c != k0
    ]
    for s, k0 in T
}
print(
    "earlier numbers for our 110:",
    {s: [(c, nm[c], int(span.loc[c, "min"]), int(span.loc[c, "max"])) for c in v] for s, v in pre.items() if v},
)
new = k[~k.now.isin(TUNE) & ~k.now.isin(FINAL)]
print("reserved ones left out:", k.now.isin(FINAL).sum(), "| already ours:", k.now.isin(TUNE).sum(), "| new:", len(new))
pd.to_pickle((R, k, T, pre, new), "link.pkl")
