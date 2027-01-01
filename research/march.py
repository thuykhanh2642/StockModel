"""Whether everything is there for the check of March 2027 (rules/10_movers.md). It counts days and never looks at a result.

python research/march.py             which of the 40 days are complete so far, and what to repair. May be run at any time
python research/march.py freeze      remembers how the files of the check look now, so that a later change is named
"""

import ast, hashlib, json, sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "screener")]
import numpy as np, pandas as pd
import retrivingStock

FIRST, DAYS, AHEAD = "2027-01-04", 40, 5
ENOUGH = 0.9  # share of a day's movers, of a scan, or of all stocks. The lowest of the 41 days of 2026 was 95%
FILTERS = {"minimum_gap": 5.0, "maximum_candidates": 20.0, "minimum_price": 1.0, "minimum_average_volume": 100_000.0, "freshness_minutes": 5.0}  # of every scan of 2026
FROZEN = HERE / "frozen.json"


def few(part, whole) -> bool:
    """Less than nine tenths. A computer's 0.9 is not exactly 0.9, so nine tenths exactly must not fail by a hair."""
    return part < ENOUGH * whole - 1e-9


def faults(sessions, movers, five, scans=None, rebuilt=None) -> dict[str, tuple[str, str | None]]:
    """What each day lacks, if anything, and the command that may repair it. five: the (day, symbol) with 5-minute prices of
    the whole day. scans: the summary of each scan by its number. rebuilt: the filters of each rebuilt morning."""
    wrong, scans, rebuilt = {}, scans or {}, rebuilt or {}
    for day in sessions:
        there = [m for m in movers if m["day"] == day]
        known = sum((day, m["symbol"]) in five for m in there)
        of = [scans[i] for i in sorted({m["scan_id"] for m in there if m.get("scan_id") in scans})]
        broken = next((s for s in of if few((s.get("batches") or 0) - (s.get("failed_batches") or 0), s.get("batches") or 0)), None)
        filters = [("its scan had", s.get("filters")) for s in of] + [("it was rebuilt with", rebuilt.get(day))] * any(m.get("rebuilt") for m in there)
        other = next((how for how, used in filters if used and used != FILTERS), None)
        if not there:
            wrong[day] = "no movers saved", "python rebuild.py"
        elif broken:
            wrong[day] = f"{broken['failed_batches']} of {broken['batches']} parts of its scan failed", None
        elif other:
            wrong[day] = f"{other} other filters", None
        elif day >= FIRST and any(not used for _, used in filters):  # the days of 2026 did not all keep them
            wrong[day] = "nobody knows its filters", None
        elif few(known, len(there)):
            wrong[day] = f"5-minute prices of the whole day for {known} of {len(there)} movers", "python intraday.py"
    return wrong


def pick(sessions, wrong, wanted, repairable) -> tuple[list[str], list[str], list[str]]:
    """The days of the check: the first complete ones. Also the days that must be repaired before, and those that are lost,
    for which the check runs on by as many days. What is lost depends on what was saved, never on a result."""
    chosen, fix, lost = [], [], []
    for day in sessions:
        if len(chosen) + len(fix) == wanted:
            break
        (chosen if day not in wrong else fix if day in repairable else lost).append(day)
    return chosen, fix, lost


def over(chosen, latest, wanted=DAYS) -> bool:
    """Whether all days are there and the 5 trading days after the last one are finished."""
    return len(chosen) == wanted and len(retrivingStock.sessions(chosen[-1], latest)) > AHEAD


def holes(days, closes, first, last) -> list[str]:
    """Trading days that the prices lack, for all stocks or for many, and rows on other days. Moves are counted in rows, so one
    row too few or too many moves every end."""
    expected, days = retrivingStock.sessions(first, last), pd.DatetimeIndex(days)
    count = pd.Series((~np.isnan(np.asarray(closes, float))).sum(1), days).reindex(expected, fill_value=0)
    odd = days[(days >= expected[0]) & (days <= expected[-1])].difference(expected)
    usual = count.max()  # the best day and not the middle one, which is empty itself if most days are missing
    return [f"{d:%Y-%m-%d}" for d, n in count.items() if n == 0 or few(n, usual)] + [f"{d:%Y-%m-%d} (not a trading day)" for d in odd]


def only_sessions(daily: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """The daily prices without rows on days that were no trading days, and how many stocks had each such row. A split on one
    of them counts from the next row on."""
    found, strange = {}, {}
    real = retrivingStock.sessions(min(d.index[0] for d in daily.values()), max(d.index[-1] for d in daily.values()))
    for symbol, df in daily.items():
        odd = ~df.index.isin(real)
        if odd.any():
            splits = df["Stock Splits"].astype(float).copy()
            for date in df.index[odd]:
                strange[f"{date:%Y-%m-%d}"] = strange.get(f"{date:%Y-%m-%d}", 0) + 1
                later = df.index[(df.index > date) & ~odd]
                if splits[date] > 0 and len(later):
                    splits[later[0]] = (splits[later[0]] or 1.0) * splits[date]
            df = df.assign(**{"Stock Splits": splits})[~odd]
        found[symbol] = df
    return found, strange


def saved(first=FIRST, wanted=DAYS):
    """The days as they are on this computer now: chosen, to repair, lost, and what is wrong with each."""
    import intraday, outcomes, rebuild
    from market_screener import storage

    latest = retrivingStock.latest_session()
    sessions = [f"{d:%Y-%m-%d}" for d in retrivingStock.sessions(first, latest)]
    movers = outcomes.seen()
    scans = {i: storage.scan_summary(i) or {} for i in {m.get("scan_id") for m in movers if m["day"] >= first} - {None}}
    # The same idea of a whole day as in intraday.py, so that its command asks for exactly what is named here.
    wrong = faults(sessions, movers, {k for k, bars in intraday.saved().items() if intraday.entire(k[0], bars)}, scans, outcomes.rebuilt_filters())
    # As long as Yahoo keeps the prices a day is not lost, whatever it answered today: tomorrow it may have them.
    gaps, kept = rebuild.gaps(), lambda d: (rebuild.today() - pd.Timestamp(d)).days <= rebuild.KEPT_DAYS
    repairable = {d for d, (_, command) in wrong.items() if command and kept(d) and (d in gaps or "rebuild" not in command)}
    return *pick(sessions, wrong, wanted, repairable), wrong, latest


def report(chosen, fix, lost, wrong, wanted=DAYS) -> None:
    import rebuild

    print(f"{len(chosen)} of {wanted} days complete" + (f", {chosen[0]} to {chosen[-1]}" if chosen else ""))
    for day in fix:
        print(f"  REPAIR {day}: {wrong[day][0]}. Run: {wrong[day][1]}   (possible until {pd.Timestamp(day) + pd.Timedelta(days=rebuild.KEPT_DAYS):%Y-%m-%d}, then the day is lost)")
    for day in lost:
        print(f"  lost   {day}: {wrong[day][0]}. It cannot be repaired, so the check runs on by one day")


# ---------- the freeze ----------

def reach(names) -> list[str]:
    """These files of the project and all others they import, directly or not."""
    todo, done = [ROOT / n for n in names], set()
    while todo:
        path = todo.pop()
        if path in done:
            continue
        done.add(path)
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                wanted = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                above = path.relative_to(ROOT / "screener").parts[: -node.level] if node.level else ()
                base = ".".join([*above, *([node.module] if node.module else [])])
                wanted = [base, *(f"{base}.{a.name}" for a in node.names)]
            else:
                continue
            for name in wanted:
                place = name.replace(".", "/")
                todo += [f for home in (HERE, ROOT, ROOT / "screener") for f in (home / f"{place}.py", home / place / "__init__.py") if f.exists()]
    return sorted(p.relative_to(ROOT).as_posix() for p in done)


def files() -> list[str]:
    return [
        *reach(["research/mover_questions.py", "research/gap_model_confirm.py"]), "research/gap_model.npz",
        "research/rules/10_movers.md", "research/rules/13_gap_model_older_years.md"]


def _sums(folder, names) -> dict:
    return {n: hashlib.sha256((folder / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() if (folder / n).exists() else None for n in names}


def _packages() -> dict:
    return {n: version(n) for n in ("numpy", "pandas", "scipy", "yfinance")}


def frozen() -> dict:
    return json.loads(FROZEN.read_text("utf-8"))["files"]


def freeze(folder=ROOT, names=None) -> None:
    FROZEN.write_text(json.dumps({"files": _sums(folder, names or files()), "packages": _packages()}, indent=1) + "\n", "utf-8", newline="\n")


def changed(folder=ROOT) -> list[str]:
    """Files of the check that are not as they were when it was frozen, and packages with another version."""
    then = json.loads(FROZEN.read_text("utf-8"))
    now, packages = _sums(folder, then["files"]), _packages()
    return sorted(n for n, s in now.items() if s != then["files"][n]) + [f"{n} {v}, now {packages[n]}" for n, v in then["packages"].items() if packages[n] != v]


if __name__ == "__main__":
    if "freeze" in sys.argv:
        freeze(); sys.exit(f"Frozen: {len(frozen())} files.")
    chosen, fix, lost, wrong, _ = saved()
    report(chosen, fix, lost, wrong)
    print("changed since the freeze:", ", ".join(changed()) or "nothing")
