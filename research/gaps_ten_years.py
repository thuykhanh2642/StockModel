"""Cheap gappers over ten years. The rules are in rules/11_gaps_ten_years.md, written before the prices were downloaded.

python research/gaps_ten_years.py download      saves the prices to research/data/ten_years.npz (some minutes)
python research/gaps_ten_years.py checks        counts, pretend movers, and whether the future had a part in the choice. Shows no answer
python research/gaps_ten_years.py               the answer

GAPS_PERIOD=older or new picks the other years, for gap_model_confirm.py.
"""

import hashlib, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "screener")]
import numpy as np, pandas as pd
import march, ranges, rebuild, retrivingStock

PERIODS = {  # first and last day of the prices, first and last day of the movers
    "ten_years": ("2016-01-04", "2026-11-02", "2016-02-01", "2026-10-23"),
    "older": ("2006-10-02", "2015-11-09", "2007-02-01", "2015-10-30"),
    "new": ("2026-09-01", "2027-03-09", "2027-01-04", "2027-03-02")}
PERIOD = os.environ.get("GAPS_PERIOD", "ten_years")
FILE, AHEAD, DRAWS = HERE / f"data/{PERIOD}.npz", 5, 1000  # with 2,700 days more draws change nothing
START, END, FIRST, LAST = PERIODS[PERIOD]

if "download" in sys.argv:
    # The later periods use the stocks of the first, so that all of them ask about the same ones.
    symbols = sorted(rebuild.shares()) if PERIOD == "ten_years" else np.load(HERE / "gap_model.npz")["symbols"].tolist()
    days = retrivingStock.sessions(START, END)
    keep = {k: np.full((len(days), len(symbols)), np.nan, np.float32) for k in ("open", "close", "volume")}
    split = np.zeros((len(days), len(symbols)), bool)
    for start in range(0, len(symbols), 200):
        found, failed = retrivingStock.download_many(symbols[start : start + 200], start=START, end=max("2026-12-31", str(pd.Timestamp(END).date() + pd.Timedelta(days=1))), actions=True)  # to the end, for the later splits
        if failed:
            sys.exit(f"Yahoo did not answer for {len(failed)} stocks, starting with {failed[0]}")
        found, strange = march.only_sessions({s: d for s, d in found.items() if len(d)})
        if strange:
            print("rows left out because the day was no trading day:", strange)
        for symbol, df in found.items():
            df, _ = retrivingStock.possible(df)
            df = df[df["Close"].notna() & (df["Volume"] > 0)]
            actions = found[symbol]["Stock Splits"]
            actions = actions[actions > 0]
            factor = rebuild.later_splits(found[symbol]).reindex(df.index)
            row = days.get_indexer(df.index); ok = row >= 0
            j = symbols.index(symbol)
            keep["open"][row[ok], j] = (df["Open"] * factor)[ok]
            keep["close"][row[ok], j] = (df["Close"] * factor)[ok]
            keep["volume"][row[ok], j] = (df["Volume"] / factor)[ok]
            at = days.get_indexer(actions.index); split[at[at >= 0], j] = True
        print(f"{min(start + 200, len(symbols))} of {len(symbols)}", flush=True)
    traded = (~np.isnan(keep["close"])).sum(1) >= 100  # not a day on which the exchange was closed after all, as after the hurricane of 2012
    print("days without trading left out:", list(days[~traded].strftime("%Y-%m-%d")))
    days, split, keep = days[traded], split[traded], {k: v[traded] for k, v in keep.items()}
    np.savez_compressed(FILE, days=days.strftime("%Y-%m-%d").to_numpy(str), symbols=np.array(symbols), split=split, **keep)
    sys.exit()

print("rules", hashlib.sha256((HERE / "rules/11_gaps_ten_years.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16])
Z = np.load(FILE)
days, symbols = pd.DatetimeIndex(Z["days"]), Z["symbols"]
O, C, V, S = Z["open"].astype(float), Z["close"].astype(float), Z["volume"].astype(float), Z["split"]
if PERIOD == "new":
    if missing := march.holes(days, C, START, END):
        sys.exit(f"The rows of the prices are not the trading days: {', '.join(missing)}. Download them again. Nothing was calculated.")


def shift(a, n):
    out = np.full_like(a, np.nan)
    if n > 0: out[n:] = a[:-n]
    elif n < 0: out[:n] = a[-n:]
    else: out[:] = a
    return out


def at_the_open(O, C, V, S):
    """The last close, gap, usual volume and usual swing of every stock and day, from nothing later than that day's open."""
    logs = np.diff(np.log(C), axis=0, prepend=np.nan)
    logs[S] = np.nan  # prices as they were jump at a split
    swing = pd.DataFrame(logs).rolling(20, min_periods=15).std().shift(1).to_numpy()
    moved = pd.DataFrame(np.where(S, 1.0, 0.0)).rolling(20, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0
    usual = pd.DataFrame(V).rolling(20, min_periods=15).mean().shift(1).to_numpy().copy()
    usual[moved] = np.nan  # shares of before and after a split cannot be averaged
    last = shift(C, 1)
    gap = O / last - 1
    gap[S] = np.nan  # a split of this very day is in one of the two prices only. Later ones were not known yet
    return last, gap, usual, swing


def largest(opened, gap, usual):
    """The 20 largest gaps of one day."""
    can = (np.abs(gap) >= 0.05 - 1e-9) & (opened >= 1) & (usual >= 100_000)
    return np.flatnonzero(can)[np.argsort(-np.abs(gap)[can], kind="stable")[:20]]


near = np.zeros_like(S)  # a split from the day before until the end: the outcome cannot be worked out. Only looked at after the choice
for k in range(-1, AHEAD + 1):
    near |= np.nan_to_num(shift(S.astype(float), -k)).astype(bool)
last, gap, usual, swing = at_the_open(O, C, V, S)
ahead = (shift(C, -AHEAD) / C - 1) * 100
size = np.abs(gap)
start, end = days.get_indexer([pd.Timestamp(FIRST)])[0], days.get_indexer([pd.Timestamp(LAST)])[0]

found = []  # one line per mover: day, stock, controls
for i in range(start, end + 1):
    top = largest(O[i], gap[i], usual[i])
    calm = (size[i] < 0.05) & (usual[i] >= 100_000) & ~near[i] & ~np.isnan(ahead[i]) & ~np.isnan(swing[i])
    calm[top] = False
    calm = np.flatnonzero(calm)
    for j in top:
        if np.isnan(ahead[i, j]) or np.isnan(swing[i, j]) or near[i, j]:
            continue
        r, w = last[i, calm] / last[i, j], swing[i, calm] / swing[i, j]
        controls = calm[(r >= 2 / 3) & (r <= 1.5) & (w >= 0.8) & (w <= 1.25)]
        if len(controls) >= 10:
            found.append((i, j, controls))
cheap = [(i, j, c) for i, j, c in found if O[i, j] < 5]
year = lambda i: days[i].year
print(f"{len(found)} movers with controls on {len({i for i, _, _ in found})} days, {len(cheap)} of them under $5 on {len({i for i, _, _ in cheap})} days, middle number of controls {int(np.median([len(c) for *_, c in cheap]))}")
print("cheap movers a year:", pd.Series([year(i) for i, *_ in cheap]).value_counts().sort_index().to_dict())
print("stocks with prices, first day of each year:", {int(y): int((~np.isnan(C[np.flatnonzero(days.year == y)[0]])).sum()) for y in sorted(set(days.year))})


def score(chosen, table=ahead):
    return np.array([table[i, j] - np.nanmedian(table[i, c]) for i, j, c in chosen])


def middle(chosen, values, draws=DRAWS):
    return ranges.middle(values, [i for i, *_ in chosen], draws=draws, block=AHEAD)


def average(chosen, values):
    values = np.clip(values, *np.quantile(values, [0.02, 0.98]))
    names, which = np.unique([i for i, *_ in chosen], return_inverse=True)
    total, count = np.bincount(which, values), np.bincount(which)
    drawn = ranges.redraw(len(names), DRAWS, AHEAD)
    return float(values.mean()), *ranges.spread(float(values.mean()), (drawn @ total) / (drawn @ count), len(names) / AHEAD)


show = lambda r: f"{r[0]:+.1f} [too few days]" if r[1] is None else f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]"
if "checks" in sys.argv:
    rng, hits, seen = np.random.default_rng(3), 0, []
    for _ in range(40):
        picked = [(i, c, rng.integers(len(c))) for i, _, c in cheap]
        fake = score([(i, c[k], np.delete(c, k)) for i, c, k in picked])  # against the others, not against a group with itself in it
        m = middle(cheap, fake, 300); seen.append(m[0]); hits += m[0] <= -2 and m[2] < 0
    tried, other = range(start, end + 1, 3), 0
    for i in tried:  # everything after the open of the day erased: the same 20 must come out
        some = np.flatnonzero(np.abs(O[i] / C[i - 1] - 1) > 0.04)  # the others cannot be among them
        o, c, v, s = (a[max(0, i - 40) : i + 1, some] for a in (O, C, V, S))
        c[-1] = v[-1] = np.nan
        _, g, u, _ = at_the_open(o, c, v, s)
        other += list(some[largest(o[-1], g[-1], u[-1])]) != list(largest(O[i], gap[i], usual[i]))
    print(f"days on which the choice needed the future: {other} of {len(tried)}")
    print(f"pretend movers, 40 times: {hits} passed, their middle between {min(seen):+.2f} and {max(seen):+.2f}")
    sys.exit()

values = score(cheap)
m, a = middle(cheap, values), average(cheap, values)
years = pd.Series(values).groupby([year(i) for i, *_ in cheap]).median()
marks = [m[0] <= -2 and m[2] < 0, (years < 0).sum() >= 9, a[2] < 0]
print(f"\nANSWER, 95% ranges\nmiddle  {show(m)}\naverage {show(a)}, the outer 2% cut off\nyears below 0: {(years < 0).sum()} of {len(years)}")
print("marks:", ["yes" if k else "NO" for k in marks], "->", "CONFIRMED" if all(marks) else "NOT CONFIRMED")
print("\nfor understanding only")
print("by year:", years.round(1).to_dict())
part = lambda keep: (x := [f for f in found if keep(*f[:2])]) and f"{show(middle(x, score(x)))} ({len(x)})"
for name, keep in (
    ("$1 to $2", lambda i, j: O[i, j] < 2), ("$2 to $5", lambda i, j: 2 <= O[i, j] < 5), ("$5 to $10", lambda i, j: 5 <= O[i, j] < 10), ("$10 and more", lambda i, j: O[i, j] >= 10),
    ("cheap, gap up", lambda i, j: O[i, j] < 5 and gap[i, j] > 0), ("cheap, gap down", lambda i, j: O[i, j] < 5 and gap[i, j] < 0),
    ("cheap, gap under 20%", lambda i, j: O[i, j] < 5 and size[i, j] < 0.2), ("cheap, gap 20% to 50%", lambda i, j: O[i, j] < 5 and 0.2 <= size[i, j] < 0.5), ("cheap, gap 50% and more", lambda i, j: O[i, j] < 5 and size[i, j] >= 0.5)):
    print(f"  {name}: {part(keep)}")
print("by days after the close:", {k: round(float(np.nanmedian(score(cheap, (shift(C, -k) / C - 1) * 100))), 1) for k in (1, 2, 3, 5)})
print("cheap movers themselves:", round(float(np.median([ahead[i, j] for i, j, _ in cheap])), 1), "| their controls:", round(float(np.median([np.median(ahead[i, c]) for i, _, c in cheap])), 1))
