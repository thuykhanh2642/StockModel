"""Prices for the 2012 members, without the reserved stocks, and the list of SEC files to download."""

import pandas as pd, yfinance as yf, time, warnings, logging

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
from lists import TUNE, FINAL

R, k, T, pre, new = pd.read_pickle("link.pkl")
drop = {"SUN", "DD", "DNB"}  # today's ticker is another company, or its prices are
fix = {"FI": "FISV", "MMC": "MRSH", "GPS": "GAP", "-": "HON", "BRK-A": "BRK-B", "PEAK": "DOC"}
U = {}
for x in k.itertuples():
    if x.old in drop or x.old == "CB":
        continue
    s = fix.get(x.now, x.now)
    s = {"BF-A": "BF-B"}.get(s, s)
    if s in FINAL:
        continue
    U[s] = dict(old=x.old, company=x.company, ciks=list(dict.fromkeys(map(str, x.ciks))), member=True)
for s, c in T:
    e = [] if s in ("CB", "GM", "BK", "MRK") else pre[s]
    q = U.setdefault(s, dict(old=None, company=s, ciks=[], member=False))
    q["ciks"] = list(dict.fromkeys([*q["ciks"], *map(str, e), str(c)]))
U["GOOG"]["member"] = True
assert not set(U) & set(FINAL)
t = time.time()
names = sorted(U)
P = yf.download(names + ["SPY"], start="2006-01-01", auto_adjust=False, actions=True, progress=False, threads=8)
print("asked", len(names), "seconds", round(time.time() - t))
S = P["Stock Splits"].fillna(0)
keep = P.loc[:"2024-12-31"]
C = keep["Close"]
alive = C.apply(lambda c: (c.first_valid_index(), c.last_valid_index(), c.notna().sum()))
ok = [
    s
    for s in names
    if C[s].notna().any()
    and C[s].first_valid_index() <= pd.Timestamp("2010-12-31")
    and C[s].last_valid_index() >= pd.Timestamp("2024-12-20")
]
bad = {
    s: ("no prices" if not C[s].notna().any() else f"{C[s].first_valid_index():%Y-%m}..{C[s].last_valid_index():%Y-%m}")
    for s in names
    if s not in ok
}
print("full history", len(ok), "| not:", bad)
us = [s for s in ok if U[s]["member"]]
print("2012 members usable for the months-ahead test:", len(us), "of 500 (59 more are the reserved ones)")
dl = sorted(set(us) | set(TUNE))
print("companies to download:", len(dl), "numbers:", sum(len(U[s]["ciks"]) for s in dl))
print("with several numbers:", {s: U[s]["ciks"] for s in dl if len(U[s]["ciks"]) > 1})
pd.to_pickle((U, us, dl, keep[["Open", "Close", "Adj Close", "Volume"]], S), "px_FIN.pkl")
import json

json.dump({s: U[s]["ciks"] for s in dl}, open("u.json", "w"))
open("fin_ciks.txt", "w").write("\n".join(dict.fromkeys(x for s in ["MSFT", *dl] for x in U[s]["ciks"])))
