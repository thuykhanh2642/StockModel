"""Four questions about premarket movers. The rules are in rules/10_movers.md, written before anything was calculated.

python research/mover_questions.py DAILY.pkl checks      counts, and pretend movers. Shows no answer
python research/mover_questions.py DAILY.pkl             the answers. DAILY.pkl of 31 December 2026 is research/data/november/daily.pkl
DAILY.pkl holds daily prices of all stocks, as downloaded by rebuild.daily_prices

At any time, to see whether the days of the check are all saved, without any result:
python research/march.py

Once, after the close of 9 March 2027, and not before. It refuses if a day is missing that can still be repaired:
python research/mover_questions.py research/data/movers_2027.pkl confirm download
python research/mover_questions.py research/data/movers_2027.pkl confirm checks
python research/mover_questions.py research/data/movers_2027.pkl confirm
With "try" added, the same on days that are used up already, to see that it runs.
"""

import datetime, hashlib, pickle, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "screener")]
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import intraday, march, outcomes, ranges, rebuild, retrivingStock

CHECKS, LEVEL, DRAWS = "checks" in sys.argv, 1 - 0.05 / 4, 4000
FIRST, LAST, AHEAD = "2026-11-03", "2026-12-31", 5
CONFIRM, TRY = "confirm" in sys.argv, "try" in sys.argv
if CONFIRM:  # questions 1 and 2 only, on 40 days. The prices run 5 days longer, so no mover has to be cut off at the end
    LEVEL, WANTED = 1 - 0.05 / 2, 36 if TRY else march.DAYS
    if not TRY and datetime.datetime.now(datetime.timezone.utc) < datetime.datetime(2027, 3, 9, 22, tzinfo=datetime.timezone.utc):
        sys.exit("Too early. The rules allow one look, after the close of 9 March 2027.")
    print("changed since the freeze:", ", ".join(march.changed()) or "nothing")
    chosen, fix, lost, wrong, latest = march.saved(FIRST if TRY else march.FIRST, WANTED)
    march.report(chosen, fix, lost, wrong, WANTED)
    if fix:
        sys.exit("Repair these days first. Nothing was calculated.")
    if not march.over(chosen, latest, WANTED):
        sys.exit("Too early. The 40 days and the 5 after them are not over. Nothing was calculated.")
    FIRST, LAST = chosen[0], chosen[-1]
    if "download" in sys.argv:
        found = rebuild.daily_prices(sorted({*rebuild.shares(), *(m["symbol"] for m in outcomes.seen()), "SPY"}), FIRST, LAST)
        pickle.dump(found, open(sys.argv[1], "wb"))
        sys.exit(f"{len(found)} stocks saved")
print("rules", hashlib.sha256((HERE / "rules/10_movers.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16])
daily, strange = march.only_sessions({s: d for s, d in pickle.load(open(sys.argv[1], "rb")).items() if s != "SPY"})
if strange:
    print("rows left out because the day was no trading day, and how many stocks had one:", strange)
if CONFIRM and march.few(len(daily) - max(strange.values(), default=0), len(daily)):
    sys.exit("That is no slip of a few stocks: the calendar in retrivingStock.py must be wrong. Correct it and write it down in the rules. Nothing was calculated.")
days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in daily.values()))))
table = lambda k: pd.DataFrame({s: d[k] for s, d in daily.items()}).reindex(days)
O, C, V, S = (table(k) for k in ("Open", "Close", "Volume", "Stock Splits"))
O, C = O.where(V > 0), C.where(V > 0)  # no trades, no price
usual = V.rolling(20, min_periods=15).mean().shift(1)
swing = np.log(C).diff().rolling(20, min_periods=15).std().shift(1)
before, run = C.shift(1), C.shift(1) / C.shift(6) - 1
later = pd.DataFrame({s: rebuild.later_splits(d) for s, d in daily.items()}).reindex(days).bfill().ffill()
paid, usual_then = before * later, usual / later  # the last close and the usual volume as they were that morning
split = (S > 0).astype(float)
splits_near = sum(split.shift(-k).fillna(0) for k in range(-1, AHEAD + 1)) > 0  # from the day before until the end
later_split = split[::-1].cumsum()[::-1].shift(-1).fillna(0) > 0
ahead, today = (C.shift(-AHEAD) / O - 1) * 100, (C / O - 1) * 100

movers = pd.DataFrame([m for m in outcomes.seen() if FIRST <= m["day"] <= LAST and (not CONFIRM or m["day"] in chosen)])
movers["at_day"] = pd.to_datetime(movers.day)
all_of = movers.groupby("at_day").symbol.agg(set)
five = intraday.saved()
print(len(movers), "movers on", movers.day.nunique(), "days")
if CONFIRM:
    last_end = retrivingStock.sessions(LAST, pd.Timestamp(LAST) + pd.Timedelta(days=20))[AHEAD]
    if missing := march.holes(days, C, pd.Timestamp(FIRST) - pd.Timedelta(days=45), last_end):  # 45 days: the 20 trading days before, for what is usual
        sys.exit(f"The daily prices lack {', '.join(missing)}. Download them again. If the exchange was closed that day, add it to the calendar in retrivingStock.py and write it down in the rules. Nothing was calculated.")
    priced = np.mean([s in C and pd.notna(C.at[d, s]) for d, s in zip(movers.at_day, movers.symbol)])
    print(f"movers with daily prices: {priced:.1%}")
    if march.few(priced, 1):
        sys.exit("Too few. Something is wrong with the download. Nothing was calculated.")


# ---------- 1. cheap movers and similar stocks ----------

def pool(day, symbol, alike=False):
    """The controls of one mover."""
    b, w = paid.loc[day], swing.loc[day]
    ok = (
        (b / b[symbol]).between(2 / 3, 1.5) & (w / w[symbol]).between(0.8, 1.25) & (usual_then.loc[day] >= 100_000)
        & ((O.loc[day] / before.loc[day] - 1).abs() < 0.05) & ~splits_near.loc[day] & ahead.loc[day].notna())
    if alike:
        ok &= (run.loc[day] - run.at[day, symbol]).abs() < 0.15
    return [s for s in ok.index[ok] if s not in all_of[day]]


reach = pd.Timestamp(LAST) if CONFIRM else days[days.get_indexer([pd.Timestamp(LAST)])[0] - AHEAD]
cheap, left_out = [], []
for m in movers[(movers.price < 5) & (movers.at_day <= reach)].itertuples():
    d, s = m.at_day, m.symbol
    if s not in C or pd.isna(ahead.at[d, s]) or pd.isna(swing.at[d, s]) or splits_near.at[d, s]:
        left_out.append((m.day, s, "split near" if s in C and splits_near.at[d, s] else "no price or history"))
        continue
    controls = pool(d, s)
    if len(controls) < 10:
        left_out.append((m.day, s, "under 10 controls"))
        continue
    cheap.append({"day": m.day, "symbol": s, "gap": m.gap, "controls": controls, "alike": pool(d, s, alike=True)})
print("1. cheap movers", len(cheap), "on", len({c["day"] for c in cheap}), "days, middle number of controls", int(np.median([len(c["controls"]) for c in cheap])),
      "| left out", pd.Series([x[2] for x in left_out]).value_counts().to_dict())
against = lambda table, day, s, controls: table.at[pd.Timestamp(day), s] - np.median(table.loc[pd.Timestamp(day), controls])


# ---------- 2 to 4: from the saved 5-minute prices, 2 from the daily ones as well ----------

rows = []
for m in movers.itertuples():
    bars = five.get((m.day, m.symbol))
    if not intraday.entire(m.day, bars) or m.symbol not in V:  # without the open or the close there is no move between them
        continue
    way = 1 if m.gap > 0 else -1
    price = {b[0]: b for b in bars}
    until = lambda minute: next((b[4] for b in reversed(bars) if b[0] + 5 <= minute), None)
    first = bars[0][1] if bars[0][0] == 0 else None
    at_945, at_950, close = until(15), until(20), bars[-1][4]
    usually = usual.at[m.at_day, m.symbol]
    rows.append({
        "day": m.day, "symbol": m.symbol, "gap": m.gap, "way": way,
        "back": way * (close / first - 1) * 100 if first else np.nan, "back_daily": way * today.at[m.at_day, m.symbol],
        "start": (at_945 / first - 1) * 100 if first and at_945 else np.nan,
        "rest": (close / at_950 - 1) * 100 if at_950 else np.nan,
        "volume": np.nan if later_split.at[m.at_day, m.symbol] or not usually > 0 else sum(b[5] for b in bars if b[0] < 15) / usually})
R = pd.DataFrame(rows)
R["rest_way"] = R["rest"] * R["way"]
groups = lambda data, move="back": (data[(data.gap.abs() >= 50) & data[move].notna()], data[data.gap.abs().between(10, 50, inclusive="left") & data[move].notna()])
big, usual_gap = groups(R)
print("2. extreme gaps", len(big), "on", big.day.nunique(), "days, others", len(usual_gap), "on", usual_gap.day.nunique())
for n, x, y in ((3, "volume", "rest_way"), (4, "start", "rest")):
    k = R.dropna(subset=[x, y]).groupby("day").size()
    print(f"{n}. movers {k.sum()}, days with 10 or more {(k >= 10).sum()}")


def apart(data, move="back"):
    """The middle of the extreme gaps minus the middle of the others, with its range."""
    a, b = groups(data, move)
    names = sorted({*a.day, *b.day}); place = {d: i for i, d in enumerate(names)}
    drawn = ranges.redraw(len(names), DRAWS, 1)
    drawn = drawn[(drawn[:, [place[d] for d in set(a.day)]].sum(1) > 0)]
    found = float(a[move].median() - b[move].median())
    return found, *ranges.spread(found, ranges.middles(a[move], a.day.map(place), drawn) - ranges.middles(b[move], b.day.map(place), drawn), len(names), LEVEL)


def together(data, x, y):
    """The rank correlation within each day, averaged, with its range."""
    each = np.array([spearmanr(g[x], g[y]).statistic for _, g in data.dropna(subset=[x, y]).groupby("day") if len(g) >= 10])
    each = each[~np.isnan(each)]
    drawn = ranges.redraw(len(each), DRAWS, 1)
    return float(each.mean()), *ranges.spread(float(each.mean()), drawn @ each / drawn.sum(1), len(each), LEVEL), len(each)


def score_1(chosen):
    return ranges.middle([v for v, _ in chosen], [d for _, d in chosen], draws=DRAWS, block=AHEAD, level=LEVEL)


pass_12 = lambda r: r[0] <= -2 and r[2] < 0
pass_34 = lambda r: abs(r[0]) >= 0.05 and (r[1] > 0 or r[2] < 0)

if CHECKS:
    rng, DRAWS, hits, seen = np.random.default_rng(7), 400, np.zeros(4, int), []
    for _ in range(200):
        fake = [(against(ahead, c["day"], s := c["controls"][rng.integers(len(c["controls"]))], [x for x in c["controls"] if x != s]), c["day"]) for c in cheap]
        one = score_1(fake); seen.append(one[0])
        mixed = R.copy()
        mixed["rest_way"], mixed["rest"] = (mixed.groupby("day")[k].transform(lambda g: rng.permutation(g.to_numpy())) for k in ("rest_way", "rest"))
        other = np.concatenate([rng.permutation(g) for g in mixed.groupby("day").indices.values()]); home = np.concatenate(list(mixed.groupby("day").indices.values()))
        for k in ("back", "back_daily"):  # both moves of a mover stay together
            mixed.loc[home, k] = R[k].to_numpy()[other]
        hits += [pass_12(one), pass_12(apart(mixed)) and pass_12(apart(mixed, "back_daily")), pass_34(together(mixed, "volume", "rest_way")), pass_34(together(mixed, "start", "rest"))]
    print("pretend movers, 200 times: passed", hits.tolist(), "| question 1 middle of the scores", round(float(np.median(seen)), 2))
    sys.exit()

show = lambda r, n=1: f"{r[0]:+.{n}f} [{r[1]:+.{n}f}, {r[2]:+.{n}f}]"
scored = [(against(ahead, c["day"], c["symbol"], c["controls"]), c["day"]) for c in cheap]
results = {1: (score_1(scored), pass_12, 1), 2: (apart(R), pass_12, 1), 3: (together(R, "volume", "rest_way"), pass_34, 3), 4: (together(R, "start", "rest"), pass_34, 3)}
by_day = apart(R, "back_daily")
if CONFIRM:
    print("\nA TRY on days that are used up. It confirms nothing" if TRY else "\nANSWERS, 97.5% ranges")
    for n in (1, 2):
        r, ok, digits = results[n]
        both = "" if n == 1 else f" and by the daily prices {show(by_day)}"  # question 2 has to hold in both
        print(f"{n}. {show(r, digits)}{both}  {'CONFIRMED' if ok(r) and (n == 1 or ok(by_day)) else 'NOT CONFIRMED'}")
    sys.exit()
print("\nANSWERS, 98.75% ranges")
for n, (r, ok, digits) in results.items():
    print(f"{n}. {show(r, digits)}  {'CANDIDATE' if ok(r) else 'NOT PASSED'}")

print(f"2 by the daily prices: {show(by_day)}  {'holds too' if pass_12(by_day) else 'DOES NOT HOLD'}")
print("\nfor understanding only")
own = [ahead.at[pd.Timestamp(c["day"]), c["symbol"]] for c in cheap]
theirs = [np.median(ahead.loc[pd.Timestamp(c["day"]), c["controls"]]) for c in cheap]
print(f"1. movers {np.median(own):+.1f}%, their controls {np.median(theirs):+.1f}%, movers below their controls {np.mean([v < 0 for v, _ in scored]):.0%}")
for name, keep in (("gapped up", lambda c: c["gap"] > 0), ("gapped down", lambda c: c["gap"] < 0), ("November", lambda c: c["day"] < "2026-12"), ("December", lambda c: c["day"] >= "2026-12")):
    x = [v for v, c in zip(scored, cheap) if keep(c)]
    print(f"   {name}: {np.median([v for v, _ in x]):+.1f} ({len(x)})")
after = (C.shift(-AHEAD) / C - 1) * 100
print("   from the close of the day, so without the day's own move:", show(score_1([(against(after, c["day"], c["symbol"], c["controls"]), c["day"]) for c in cheap])))
alike = [c for c in cheap if len(c["alike"]) >= 10]
print("   controls that ran alike before:", show(score_1([(against(ahead, c["day"], c["symbol"], c["alike"]), c["day"]) for c in alike])), len(alike), "movers")
lost = [d for d, s, why in left_out if why == "no price or history"]
print("   if all", len(lost), "left out without a price had done 100 points better:", show(score_1(scored + [(100.0, d) for d in lost])))
print(f"2. extreme {big.back.median():+.1f}%, others {usual_gap.back.median():+.1f}% in the direction of the gap |", {n: (round(float(g.back.median()), 1), len(g)) for n, g in (("extreme up", big[big.way > 0]), ("extreme down", big[big.way < 0]))})
for n, x, y in ((3, "volume", "rest_way"), (4, "start", "rest")):
    print(f"{n}. up gaps {together(R[R.way > 0], x, y)[0]:+.3f}, down gaps {together(R[R.way < 0], x, y)[0]:+.3f}" )
