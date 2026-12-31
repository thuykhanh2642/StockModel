"""Firecrawl news search, used only when Yahoo Finance has no news for a candidate.

Each user supplies their own Firecrawl key. Searches are cached for a short time and
capped per scan so a scan cannot drain the monthly allowance. Failures are reported
as a status, never as "no news", and error bodies are never shown (they can echo
request details).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from enum import StrEnum
from pathlib import Path

import httpx

from market_screener.diagnostics import NEW_YORK
from market_screener.settings import data_directory
from market_screener.sources import link_host

SEARCH_URL = "https://api.firecrawl.dev/v2/search"
CREDITS_URL = "https://api.firecrawl.dev/v2/team/credit-usage"
CREDITS_PER_SEARCH = 2  # 2 credits per 10 results, rounded up; we ask for at most 10
CACHE_SECONDS = 30 * 60
AGO = re.compile(
    r"(\d{1,4}|an?) (sec|second|min|minute|hr|hour|day|week|month|year)s? ago", re.IGNORECASE
)
AGO_UNITS = {
    "sec": timedelta(seconds=1),
    "second": timedelta(seconds=1),
    "min": timedelta(minutes=1),
    "minute": timedelta(minutes=1),
    "hr": timedelta(hours=1),
    "hour": timedelta(hours=1),
    "day": timedelta(days=1),
    "week": timedelta(weeks=1),
    "month": timedelta(days=28),
    "year": timedelta(days=365),
}
AS_NEW_AS_THE_SEARCH = {"just now", "now", "moments ago", "today"}
DATE_FORMATS = ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?=T)")  # the date in "2026-12-01T15:00:00Z"
NAME_NOISE = re.compile(
    r"\s+(-\s+.*|common stock.*|class [a-z]\b.*|ordinary shares?.*|subordinate voting.*"
    r"|american depositary.*|units?\b.*|shares of beneficial.*)$",
    re.IGNORECASE,
)


class SearchStatus(StrEnum):
    SEARCHED = "searched"
    NOT_SET_UP = "not set up"
    OFF = "off"  # the credit cap is 0, so web search is turned off
    CAPPED = "skipped: credit cap reached"
    OUT_OF_CREDITS = "out of credits"
    KEY_REJECTED = "key rejected"
    RATE_LIMITED = "rate limited"
    FAILED = "failed"
    # No list of news, or one nobody can read. Firecrawl also answers without a list after an
    # error of its own, so this cannot count as "nothing found".
    UNCLEAR = "gave no clear answer"
    # Firecrawl only searches back from now, so long after a scan it would mix in news
    # published after the move; research is left incomplete instead.
    LATE = "skipped: too long after the scan"


SEARCH_FAILURES = {
    SearchStatus.CAPPED,
    SearchStatus.OUT_OF_CREDITS,
    SearchStatus.KEY_REJECTED,
    SearchStatus.RATE_LIMITED,
    SearchStatus.FAILED,
    SearchStatus.UNCLEAR,
    SearchStatus.LATE,
}


class SearchError(Exception):
    def __init__(self, status: SearchStatus) -> None:
        super().__init__(status.value)
        self.status = status


def company_name(symbol: str, name: str) -> str:
    """'Glass House Brands Inc. Subordinate Voting Shares' -> 'Glass House Brands Inc.'"""
    return NAME_NOISE.sub("", name).strip(" ,-") or symbol


def company_query(symbol: str, name: str) -> str:
    return f'"{company_name(symbol, name)}" {symbol} stock'


def time_filter(lookback_hours: int) -> str:
    if lookback_hours <= 1:
        return "qdr:h"
    return "qdr:d" if lookback_hours <= 24 else "qdr:w"


class FirecrawlSearch:
    def __init__(
        self,
        api_key: str,
        max_credits: int,
        cache_dir: Path | None = None,
        post=None,
    ) -> None:
        self._key = api_key
        self.max_credits = max_credits
        self.credits_used = 0
        self.age = timedelta()  # how long ago Firecrawl gave the last answer: more than 0 if cached
        self.cache_dir = cache_dir or data_directory() / "websearch-cache"
        self._post = post or self._http_post

    def _http_post(self, url: str, body: dict) -> tuple[int, dict]:
        headers = {"Authorization": f"Bearer {self._key}"}
        with httpx.Client(timeout=30) as client:
            response = client.post(url, json=body, headers=headers)
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        return response.status_code, payload if isinstance(payload, dict) else {}

    def _cache_path(self, body: dict) -> Path:
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def search(self, symbol: str, name: str, lookback_hours: int) -> list[dict]:
        """Raw news items, newest relevant first. Raises SearchError on any failure."""
        body = {
            "query": company_query(symbol, name),
            "sources": ["news"],
            "tbs": time_filter(lookback_hours),
            "limit": 10,
            "country": "US",
            "timeout": 25000,
        }
        self.age = timedelta()
        cached = self._cache_path(body)
        seconds = time.time() - cached.stat().st_mtime if cached.exists() else CACHE_SECONDS
        if seconds < CACHE_SECONDS:
            try:
                items = json.loads(cached.read_text("utf-8"))
                self.age = timedelta(seconds=max(0, seconds))
                return items
            except ValueError:
                cached.unlink(missing_ok=True)
        if self.max_credits == 0:
            raise SearchError(SearchStatus.OFF)
        if self.credits_used + CREDITS_PER_SEARCH > self.max_credits:
            raise SearchError(SearchStatus.CAPPED)
        try:
            status, payload = self._post(SEARCH_URL, body)
        except httpx.HTTPError as exc:
            raise SearchError(SearchStatus.FAILED) from exc
        if status in (401, 403):
            raise SearchError(SearchStatus.KEY_REJECTED)
        if status == 402:
            raise SearchError(SearchStatus.OUT_OF_CREDITS)
        if status == 429:
            raise SearchError(SearchStatus.RATE_LIMITED)
        if status != 200 or payload.get("success") is not True:
            raise SearchError(SearchStatus.FAILED)
        used = payload.get("creditsUsed")
        self.credits_used += used if isinstance(used, int) and used >= 0 else CREDITS_PER_SEARCH
        data = payload.get("data")
        found = data.get("news") if isinstance(data, dict) else None
        if not isinstance(found, list):
            raise SearchError(SearchStatus.UNCLEAR)
        items = [item for item in found if isinstance(item, dict)]
        if found and not any(item["date_text"] for item in parse_search_items(items)):
            raise SearchError(SearchStatus.UNCLEAR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(items), "utf-8")
        return items

    def remaining_credits(self) -> int | None:
        """Credits left this billing period, or None if Firecrawl does not say."""
        try:
            headers = {"Authorization": f"Bearer {self._key}"}
            with httpx.Client(timeout=15) as client:
                response = client.get(CREDITS_URL, headers=headers)
            value = response.json().get("data", {}).get("remainingCredits")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return int(value) if isinstance(value, int | float) else None


def _calendar_day(text: str, searched_at: datetime) -> date | None:
    """The day named by "Yesterday", "Dec 1, 2026", "2026-12-01" or a full ISO time."""
    if text.lower() == "yesterday":
        return searched_at.astimezone(NEW_YORK).date() - timedelta(days=1)
    iso = ISO_DATE.match(text)
    for form in DATE_FORMATS:
        try:
            return datetime.strptime(iso[0] if iso else text, form).date()
        except ValueError:
            continue
    return None


def newest(item: dict, searched_at: datetime) -> datetime | None:
    """The latest moment a web result can have been published, or None when it does not say.

    Results give only words such as "3 hours ago", or a day, which counts to its last moment.
    """
    text = item["date_text"]
    if text.lower() in AS_NEW_AS_THE_SEARCH:
        return searched_at
    try:
        if ago := AGO.match(text):
            count = 1 if ago[1].lower() in ("a", "an") else int(ago[1])
            return searched_at - count * AGO_UNITS[ago[2].lower()]
        day = _calendar_day(text, searched_at)
        # A day still to come is no date at all, though it can be tomorrow already in Asia.
        if day is None or day > searched_at.astimezone(NEW_YORK).date() + timedelta(days=1):
            return None
        midnight = datetime.combine(day + timedelta(days=1), clock(0), tzinfo=NEW_YORK)
        return min(midnight.astimezone(UTC), searched_at)
    except OverflowError:  # "9999 years ago"
        return datetime.min.replace(tzinfo=UTC)


def out_by(item: dict, moment: datetime, searched_at: datetime) -> bool:
    """Whether a web result was surely published by `moment`; never when its age is unknown."""
    latest = newest(item, searched_at)
    return latest is not None and latest <= moment


def too_old(item: dict, start: datetime, searched_at: datetime) -> bool:
    """Whether a web result was surely published before `start`.

    Firecrawl can search the last hour, day or week, but not 48 hours. "2 days ago" can mean
    anything from 48 to 72 hours, so it passes a limit of 48.
    """
    latest = newest(item, searched_at)
    return latest is not None and latest < start


def parse_search_items(raw: list[dict]) -> list[dict]:
    """Normalise Firecrawl news items for Evidence; dates are often relative or missing."""
    items = []
    for item in raw:
        url = str(item.get("url") or "").strip()
        title = " ".join(str(item.get("title") or "").split())[:300]
        host = link_host(url)
        if not title or not url.startswith("https://") or not host:
            continue
        items.append(
            {
                "title": title,
                "summary": " ".join(str(item.get("snippet") or "").split())[:600],
                "publisher": host,
                "url": url,
                "published_at": None,
                "date_text": " ".join(str(item.get("date") or "").split())[:40],
                "source": "Web search",
            }
        )
    return items
