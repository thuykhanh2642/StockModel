"""What followed gaps of each kind since 2016, for the Movers page: DATA/gap_history.json.

python research/gap_history_table.py                       needs research/data/ten_years.npz, see gaps_ten_years.py
GAPS_PERIOD=older python research/gap_history_table.py     adds how it was in 2007 to 2015, from research/data/older.npz

For each price, size and direction of the opening gap, among the 20 largest gaps of a day: how the stocks went from the close
of that day to the close 5 trading days later, and how similar stocks without a gap went (rules/11_gaps_ten_years.md).
"""

import contextlib, io, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
with contextlib.redirect_stdout(io.StringIO()):
    from gaps_ten_years import AHEAD, FIRST, LAST, O, ahead, found, gap, np, ranges
import gap_history

FILE = HERE.parent / "DATA/gap_history.json"
groups = {}
for i, j, controls in found:
    key = gap_history.price_group(O[i, j]), gap_history.size_group(abs(gap[i, j]) * 100), "up" if gap[i, j] > 0 else "down"
    groups.setdefault(key, []).append((i, ahead[i, j], np.median(ahead[i, controls])))
if os.environ.get("GAPS_PERIOD") == "older":
    known = json.loads(FILE.read_text("utf-8"))
    for g in known["groups"]:
        rows = groups.get((g["price"], g["size"], g["way"]), [])
        own, similar = [r[1] for r in rows], [r[2] for r in rows]
        g["before"] = {"first": FIRST, "last": LAST, "movers": len(rows), "middle": round(float(np.median(own)), 1), "similar": round(float(np.median(similar)), 1)} \
            if len(rows) >= gap_history.FEWEST else None
        print(f"{g['price']:12} {g['size']:12} {g['way']:5} {g['middle']:+.1f} against {g['similar']:+.1f}, before: {g['before'] and (g['before']['middle'], g['before']['similar'], g['before']['movers'])}")
    FILE.write_text(json.dumps(known, indent=1), "utf-8")
    sys.exit()
table = []
for (price, size, way), rows in sorted(groups.items()):
    day, own, similar = map(np.array, zip(*rows))
    middle, low, high = ranges.middle(own, day, draws=1000, block=AHEAD)
    table.append({
        "price": price, "size": size, "way": way, "movers": len(rows), "days": len(set(day)), "rose": round(float((own > 0).mean()), 3),
        "middle": round(middle, 1), "low": low and round(low, 1), "high": high and round(high, 1), "similar": round(float(np.median(similar)), 1),
        "worse": round(float((own < similar).mean()), 3), "before": None})
FILE.write_text(json.dumps({"first": FIRST, "last": LAST, "groups": table}, indent=1), "utf-8")
for r in table:
    print(f"{r['price']:12} {r['size']:12} {r['way']:5} {r['movers']:6} rose {r['rose']:.0%}  middle {r['middle']:+.1f} [{r['low']}, {r['high']}]  similar {r['similar']:+.1f}  worse than similar {r['worse']:.0%}")
