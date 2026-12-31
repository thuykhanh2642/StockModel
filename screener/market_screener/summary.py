"""What a saved scan means, in words, for any page that shows it. No page code here."""

from __future__ import annotations

import json
from datetime import datetime
from datetime import time as clock
from functools import lru_cache
from pathlib import Path

from market_screener.diagnostics import NEW_YORK
from market_screener.scan import reaches
from market_screener.storage import scan_json_path

SHORT_OUTCOMES = {
    "Documented event": "Documented",
    "No verified catalyst found": "No catalyst found",
    "Conflicting evidence": "Conflicting",
    "Research incomplete": "Incomplete",
}
# Shorter names for the narrow Research column; write-ups show the full category.
TABLE_CATEGORIES = {
    "management_change": "management",
    "merger_acquisition": "M&A",
    "offering_financing": "financing",
    "contract_partnership": "contract",
    "analyst_action": "analyst",
    "sector_macro": "sector",
}
WATCH_STATUS = {
    "Stale": "Stale price",
    "No premarket price today": "No premarket trading yet",
    "No previous close": "No previous close",
    "Previous close in doubt": "Previous close in doubt",
    "Not a stock": "Not a stock or ETF",
    "No quote returned": "Not found on Yahoo Finance",
    "Retrieval failed": "Could not fetch",
}
SCREEN_FILTERS = (
    "minimum_gap",
    "maximum_candidates",
    "minimum_price",
    "minimum_average_volume",
    "freshness_minutes",
)
SCAN_SETTINGS = (*SCREEN_FILTERS, "write_ups", "news_lookback_hours", "web_search_max_credits")
GOOD_COVERAGE, PARTIAL_COVERAGE = 0.4, 0.15
WEB_SEARCH_WORDS = {
    "searched": "web search ran",
    "not set up": "no web search (no Firecrawl key)",
    "skipped: credit cap reached": "web search skipped: this scan's credit cap was used up",
    "off": "web search off (Firecrawl credits per scan is 0)",
    "skipped: too long after the scan": "web search skipped: too long after the scan",
}


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def eastern(value: str | None) -> str:
    if not value:
        return "—"
    return datetime.fromisoformat(value).astimezone(NEW_YORK).strftime("%b %d, %Y %H:%M")


def premarket_open(now: datetime | None = None) -> bool:
    """Weekday 04:00-09:30 New York time. Market holidays are not checked."""
    local = (now or datetime.now(NEW_YORK)).astimezone(NEW_YORK)
    return local.weekday() < 5 and clock(4) <= local.time() < clock(9, 30)


def watch_status(quote: dict, movers: dict[str, int], minimum_gap: float) -> str:
    """Where a watchlist stock stood in a scan, in a few words."""
    if rank := movers.get(quote["symbol"]):
        return f"Mover #{rank}{', split today' if quote.get('split') else ''}"
    if quote["status"] == "Fresh":
        gap = quote.get("gap_pct")
        if gap is not None and reaches(gap, minimum_gap) and not quote.get("watchlist"):
            return "Not a mover: added after this scan"
        return f"Under the {minimum_gap:g}% gap{', split today' if quote.get('split') else ''}"
    return WATCH_STATUS.get(quote["status"], quote["status"])


@lru_cache(maxsize=4)
def scan_file_rows(path: str, modified: float) -> dict[str, dict]:
    """Every stock's row in a saved scan file, by symbol (`modified` keys the cache)."""
    data = json.loads(Path(path).read_text("utf-8"))
    return {row["symbol"]: row for row in data.get("rows") or []}


def watch_rows(summary: dict | None, symbols: list[str]) -> dict[str, dict]:
    """The shown scan's row for each watchlist stock, including ones added after it.

    The scan summary keeps the stocks that were on the watchlist then; the scan's file
    keeps every stock, so a stock added later still shows the price that scan saw.
    """
    rows = {quote["symbol"]: quote for quote in (summary or {}).get("watchlist") or []}
    missing = [symbol for symbol in symbols if symbol not in rows]
    if summary and missing:
        path = scan_json_path(datetime.fromisoformat(summary["started_at"]))
        try:
            saved = scan_file_rows(str(path), path.stat().st_mtime)
        except (OSError, ValueError, KeyError):
            saved = {}
        rows.update({symbol: saved[symbol] for symbol in missing if symbol in saved})
    return rows


def previous_with_movers(scans: list[dict], scan_id: int) -> int | None:
    """The latest earlier scan from the same New York day that found movers, if any.

    Scans with no movers (for example overnight runs) would make every mover look new.
    """
    ids = [scan["id"] for scan in scans]  # newest first
    day = eastern(scans[ids.index(scan_id)]["started_at"])[:12]
    for scan in scans[ids.index(scan_id) + 1 :]:
        if eastern(scan["started_at"])[:12] != day:
            return None
        if scan["candidates"]:
            return scan["id"]
    return None


def coverage_verdict(fresh: int, stale: int, started_at: str) -> str:
    """One line on how far to trust this scan, judged at the time it ran.

    Coverage is the share of stocks with a premarket price today whose price is fresh;
    most listed stocks never trade before the open, so they do not count against it.
    Thresholds: first live scan (05:23 ET, Dec 2 2026) was 17.5%. Retune with more scans.
    """
    if not premarket_open(datetime.fromisoformat(started_at)):
        if not fresh:
            return "No coverage: scanned outside premarket hours"
        return f"Low coverage: scanned outside premarket hours, {fresh:,} fresh prices"
    priced = fresh + stale
    if not priced:
        return "No coverage: no stock had a premarket price yet"
    share = fresh / priced
    figures = f"{fresh:,} of {priced:,} premarket prices are fresh ({share:.0%})"
    if share >= GOOD_COVERAGE:
        return f"Good coverage: {figures}"
    if share >= PARTIAL_COVERAGE:
        return f"Partial coverage: {figures}"
    return f"Low coverage: {figures}"


def filters_line(filters: dict) -> str:
    return (
        f"Filters: gap at least {filters['minimum_gap']:g}% · top "
        f"{filters['maximum_candidates']:g} · price at least ${filters['minimum_price']:g} · "
        f"average volume at least {filters['minimum_average_volume']:,.0f} · fresh means at "
        f"most {filters['freshness_minutes']:g} minutes old"
    )


def research_label(analysis: dict | None) -> str:
    if analysis is None:
        return "Not researched"
    label = SHORT_OUTCOMES.get(analysis["outcome"], analysis["outcome"])
    category = analysis.get("category")
    if category and category != "none":
        label += f" · {TABLE_CATEGORIES.get(category, category.replace('_', ' '))}"
    return label


def rank_changes(rows: list[dict], previous: list[dict] | None) -> list[str]:
    """How each mover's rank moved since the previous scan that day."""
    if previous is None:
        return [""] * len(rows)
    before = {item["quote"]["symbol"]: item["rank"] for item in previous}
    changes = []
    for item in rows:
        old = before.get(item["quote"]["symbol"])
        if old is None:
            changes.append("New")
        elif old > item["rank"]:
            changes.append(f"▲ {old - item['rank']}")
        elif old < item["rank"]:
            changes.append(f"▼ {item['rank'] - old}")
        else:
            changes.append("")
    return changes


def not_researched_reason(status: str | None, running: bool) -> str:
    """Why a mover has no write-up, from the scan's recorded research status."""
    if running:
        return "Being written up now. It appears here when it is done."
    if status == "off":
        return "Write-ups were off for this scan."
    if status and status.startswith("skipped:"):
        return f"Write-ups were skipped: {status.removeprefix('skipped:').strip()}"
    return "Not written up: the write-ups stopped before this mover. Use Research remaining."
