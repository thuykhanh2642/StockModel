"""Analysts' estimates, saved once a day because their history cannot be downloaded later.

    python estimates.py      saves today's, for stocks not saved yet today

Yahoo gives the estimates of today and of 7, 30, 60 and 90 days ago, and nothing older. No model uses these files
yet. They are for testing whether rising or falling estimates say anything about a stock's next days, which needs
about a year of them.

Estimates/2026-12.csv holds December 2026, one row per stock, day and period:
- period: 0q and +1q are the current and next quarter, 0y and +1y the current and next year
- ends: the day that period ends. Once a company has reported, 0q becomes the next quarter, so compare estimates
  only where "ends" is the same
- made_at: New York time. A row says what was known then, not before
- eps is the average estimate of profit per share, eps_7d what it was 7 days earlier, up_7d and down_7d how many
  analysts raised or cut theirs in the last 7 days

The folder is not in the app's public repository. To back it up, make it a private repository of its own with a
remote to push to: the scheduled recorder then commits and pushes after each run.
"""

import csv
import os
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import beat_market
from retrivingStock import details, new_key

FOLDER = Path(__file__).resolve().parent / "Estimates"
PAUSE = 0.2  # seconds between stocks
GIVE_UP = 10  # stocks in a row without an answer: Yahoo is refusing, so leave it alone for a while
REFUSED = 180  # seconds until the one other try of a run

# Kept unseen for one final test of a direction model. Collect their estimates, but do not study them before that.
RESERVED = """ADI ADSK ALL AON APA AVY AZO BAX BBY BLK CAH CAG CTSH DOV DRI DTE EIX EOG EQR ES FAST GPC GWW HAS HBAN HRL
INTU ISRG ITW JCI KEY KLAC KMB KR LEN LRCX LUV MAR MAS MCK MCO MDT MET MU NEM NOC NSC NTAP NUE OKE ORLY OXY PAYX PCAR PH
PLD PNC PPG PRU PSA""".split()

NUMBERS = {  # our column: where Yahoo keeps it
    "eps": ("earningsEstimate", "avg"), "eps_low": ("earningsEstimate", "low"), "eps_high": ("earningsEstimate", "high"),
    "eps_analysts": ("earningsEstimate", "numberOfAnalysts"), "eps_year_ago": ("earningsEstimate", "yearAgoEps"),
    "eps_7d": ("epsTrend", "7daysAgo"), "eps_30d": ("epsTrend", "30daysAgo"), "eps_60d": ("epsTrend", "60daysAgo"),
    "eps_90d": ("epsTrend", "90daysAgo"), "up_7d": ("epsRevisions", "upLast7days"), "up_30d": ("epsRevisions", "upLast30days"),
    "down_7d": ("epsRevisions", "downLast7Days"), "down_30d": ("epsRevisions", "downLast30days"),
    "revenue": ("revenueEstimate", "avg"), "revenue_low": ("revenueEstimate", "low"), "revenue_high": ("revenueEstimate", "high"),
    "revenue_analysts": ("revenueEstimate", "numberOfAnalysts"), "revenue_year_ago": ("revenueEstimate", "yearAgoRevenue"),
}
COLUMNS = ["made_at", "date", "symbol", "period", "ends", *NUMBERS, "eps_currency", "revenue_currency", "basis"]


def fetch(symbol: str) -> dict:
    """Yahoo's answer for one stock, or {} when it has no estimates. A refused or failed request raises."""
    # The library's public tables leave out the day each period ends, so this reads the answer behind them.
    return details(symbol, "earningsTrend")


def rows(symbol: str, answer: dict, now: datetime) -> list[dict]:
    found = []
    for period in answer.get("trend", []):
        numbers = {column: period.get(part, {}).get(name, {}).get("raw") for column, (part, name) in NUMBERS.items()}
        if numbers["eps"] is None and numbers["revenue"] is None:
            continue
        found.append({
            "made_at": now.isoformat(timespec="seconds"), "date": f"{now:%Y-%m-%d}", "symbol": symbol,
            "period": period["period"], "ends": period.get("endDate"), **numbers,
            "eps_currency": period.get("earningsEstimate", {}).get("earningsCurrency"),
            "revenue_currency": period.get("revenueEstimate", {}).get("revenueCurrency"),
            "basis": answer.get("defaultMethodology"),
        })
    return found


def everyone(own: list[str]) -> list[str]:
    """The stocks to save: those the 5-day model learned from, the reserved ones and the user's own."""
    return list(dict.fromkeys([*beat_market.COMPANIES, *RESERVED, *own]))


def _file(now: datetime) -> Path:
    return FOLDER / f"{now:%Y-%m}.csv"


def record(symbols: list[str], clock: Callable[[], datetime], note=lambda text: None) -> int:
    """Save today's estimates for every stock that has none yet today. Returns how many were saved.

    clock() gives New York time, read as each answer comes in. note(text) is told about every stock that gave none,
    and why. Stocks without an answer are asked for once more.
    """
    now = clock()
    path, day = _file(now), f"{now:%Y-%m-%d}"
    done = set()
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            done = {row["symbol"] for row in csv.DictReader(handle) if row["date"] == day}
    waiting = [s for s in symbols if s not in done]
    FOLDER.mkdir(exist_ok=True)
    count = 0
    for again in (False, True):
        failed, refused, why = [], 0, ""
        for i, symbol in enumerate(waiting):
            if refused == GIVE_UP:
                failed += waiting[i:]
                break
            try:
                answer, now = fetch(symbol), clock()
                fresh, refused = rows(symbol, answer, now), 0
            except Exception as exc:  # one stock must not stop the others
                failed, refused, why, fresh = [*failed, symbol], refused + 1, type(exc).__name__, None
            if fresh:
                path = _file(now)  # a run can cross midnight into the next month
                new = not path.exists()
                with path.open("a", encoding="utf-8", newline="") as handle:  # stock by stock, so a stopped run keeps its work
                    writer = csv.DictWriter(handle, COLUMNS)
                    if new:
                        writer.writeheader()
                    writer.writerows(fresh)
                count += 1
            elif fresh is not None:
                note(f"{symbol}: no analysts' estimates, Yahoo has none")
            time.sleep(PAUSE)
        if not failed:
            break
        if again:
            named = ", ".join(failed[:GIVE_UP]) + (f" and {len(failed) - GIVE_UP} more" if len(failed) > GIVE_UP else "")
            note(f"Yahoo gave no answer about the estimates of {len(failed)} stocks ({why}), so they wait for the next run: {named}")
        else:
            if refused == GIVE_UP:
                note(f"Yahoo refused {GIVE_UP} times in a row ({why}). Trying again in {REFUSED // 60} minutes")
                time.sleep(REFUSED)
            new_key()
            waiting = failed
    return count


def _git(*words: str) -> str:
    quiet = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}  # nobody is there to answer
    return subprocess.run(
        ["git", "-C", str(FOLDER), *words], capture_output=True, text=True, check=True, timeout=120, env=quiet,
        stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout.strip()


def back_up() -> str | None:
    """Commit and push the saved files, if Estimates/ is a repository of its own. Returns how it went.

    A failed push is not lost: the next run pushes everything that is still missing.
    """
    if not (FOLDER / ".git").exists():  # git would look further up and find the app's own, public, repository
        return None
    try:
        _git("add", "--all")
        if _git("status", "--porcelain"):
            _git("commit", "--quiet", "--message", "Save estimates")
        _git("push", "--quiet")
    except (OSError, subprocess.SubprocessError) as exc:
        said = (getattr(exc, "stderr", None) or "").strip().splitlines()
        return f"Estimates could not be backed up: {said[-1] if said else type(exc).__name__}"
    return "Estimates backed up"


if __name__ == "__main__":
    import morning
    import server

    print(f"Estimates saved for {record(everyone(server.local_symbols()), morning.now_in_new_york, print)} more stocks")
    print(back_up() or "The estimates have no backup: see the top of this file")
