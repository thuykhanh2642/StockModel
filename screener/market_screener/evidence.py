"""News evidence for one stock, normalised so the model only ever sees numbered items."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel

from market_screener.sources import link_host

NewsFetcher = Callable[[str, int], list[dict]]

# News gathered more than this long after the scan's prices may be missing items that
# were listed that morning, or need a web search that can no longer be held to the scan.
LATE_AFTER = timedelta(hours=1)


class Evidence(BaseModel):
    id: str  # E1, E2, ... — the only thing the model may cite
    title: str
    summary: str = ""
    publisher: str = ""
    url: str
    published_at: datetime | None = None  # web search often gives only relative dates
    date_text: str = ""  # e.g. "3 hours ago" when no exact time is known
    source: str = "Yahoo Finance"
    tickers: list[str] = []


class EvidenceSet(BaseModel):
    symbol: str
    retrieved_at: datetime
    complete: bool  # False when retrieval failed; never treat that as "no news"
    items: list[Evidence] = []
    web_search: str | None = None  # SearchStatus value when a web search was considered
    web_credits: int = 0
    web_searched_at: datetime | None = None  # what "3 hours ago" in a web result counts from
    as_of: datetime | None = None  # the scan's price time; only news up to it is kept
    lookback_hours: int | None = None  # how far back news was accepted; older records lack it

    @property
    def late(self) -> bool:
        """Gathered long after the scan, so the morning's news may no longer be listed."""
        return self.as_of is not None and self.retrieved_at - self.as_of > LATE_AFTER


def add_web_results(evidence: EvidenceSet, items: list[dict], status: str) -> EvidenceSet:
    """Append web search results after any Yahoo items, continuing the E-numbering."""
    known = {item.url for item in evidence.items}
    added = []
    for item in items:
        if item["url"] not in known and len(added) < 10:
            known.add(item["url"])
            added.append(item)
    start = len(evidence.items) + 1
    new_items = [Evidence(id=f"E{start + i}", **item) for i, item in enumerate(added)]
    searched = status == "searched"
    return evidence.model_copy(
        update={
            "items": evidence.items + new_items,
            "web_search": status,
            # What a web search finds completes research even if Yahoo failed. Finding nothing
            # does not: Yahoo's news is still unknown.
            "complete": evidence.complete or (searched and bool(new_items)),
        }
    )


class _Watched:
    """Yahoo's connection, noting whether every answer really said that there is no news.

    yfinance turns an error or a broken answer into an empty list, which reads the same.
    """

    def __init__(self, data) -> None:
        self._data, self.none = data, True

    def __getattr__(self, name: str):
        return getattr(self._data, name)

    def post(self, *args, **kwargs):
        response = self._data.post(*args, **kwargs)
        self.none = self.none and _says_no_news(response)
        return response


# Where the list sits in the answers to yfinance's request: today's, and that of older versions.
NEWS_LISTS = (("data", "lightyearList", "main", "edges"), ("data", "tickerStream", "stream"))


def _says_no_news(response) -> bool:
    """A stock without news still gets a full answer, with an empty list deep inside."""
    try:
        answer = response.json()
    except ValueError:
        return False
    if response.status_code != 200 or not isinstance(answer, dict) or answer.get("errors"):
        return False
    for path in NEWS_LISTS:
        part = answer
        for key in path:
            part = part.get(key) if isinstance(part, dict) else None
        if part == []:
            return True
    return False


def fetch_yahoo_news(symbol: str, count: int) -> list[dict]:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    ticker._data = watched = _Watched(ticker._data)
    news = ticker.get_news(count=count) or []
    if not news and not watched.none:
        raise ConnectionError("Yahoo's answer had no news, and did not say that there is none")
    return news


def _text(value, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _part(value) -> dict:
    """A nested part of a report, or an empty one when it is missing or wrongly shaped."""
    return value if isinstance(value, dict) else {}


def _parse(raw) -> dict | None:
    """One report, or None for an ad. ValueError or OverflowError when its date cannot be read.

    The title or url is empty when it is missing or not safe to link to. Other details that are
    wrongly shaped are left out, as the report is still usable without them.
    """
    if not isinstance(raw, dict):
        raise ValueError("not a report")
    content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
    if content.get("contentType") not in (None, "STORY", "VIDEO"):
        return None
    title = _text(content.get("title"), 300)
    url = _part(content.get("canonicalUrl")).get("url")
    url = url.strip() if isinstance(url, str) else ""
    published = datetime.fromisoformat(str(content.get("pubDate")).replace("Z", "+00:00"))
    if published.tzinfo is None:
        raise ValueError("no time zone")
    listed = _part(content.get("finance")).get("stockTickers")
    tickers = [
        item["symbol"]
        for item in (listed if isinstance(listed, list) else [])
        if isinstance(item, dict) and isinstance(item.get("symbol"), str)
    ]
    return {
        "title": title,
        "summary": _text(content.get("summary") or content.get("description"), 600),
        "publisher": _text(_part(content.get("provider")).get("displayName"), 100),
        "url": url if url.startswith("https://") and link_host(url) else "",
        "published_at": published.astimezone(UTC),
        "tickers": tickers,
    }


def gather_evidence(
    symbol: str,
    lookback_hours: int,
    fetch: NewsFetcher = fetch_yahoo_news,
    now: datetime | None = None,
    limit: int = 10,
    as_of: datetime | None = None,
) -> EvidenceSet:
    """News published within the lookback window, newest first, de-duplicated by URL.

    The window ends at `as_of` (the scan's price time) when given, so news fetched
    later still shows only what was published by the time of the scan.
    """
    now = now or datetime.now(UTC)
    end = as_of or now
    result = EvidenceSet(
        symbol=symbol, retrieved_at=now, complete=False, as_of=as_of, lookback_hours=lookback_hours
    )
    try:
        raw_items = fetch(symbol, 20)
    except Exception:
        # Provider errors can include request details; record only the failure.
        return result
    if not isinstance(raw_items, list):
        return result
    cutoff = end - timedelta(hours=lookback_hours)
    seen: set[str] = set()
    parsed, unread = [], False  # unread: a report that may be from the window, but is unusable
    for raw in raw_items:
        try:
            item = _parse(raw)
        except (ValueError, OverflowError):
            unread = True
            continue
        if item and cutoff <= item["published_at"] <= end:
            if not item["title"] or not item["url"]:
                unread = True
            elif item["url"] not in seen:
                seen.add(item["url"])
                parsed.append(item)
    parsed.sort(key=lambda item: item["published_at"], reverse=True)
    items = [Evidence(id=f"E{i}", **item) for i, item in enumerate(parsed[:limit], 1)]
    return result.model_copy(update={"complete": bool(items) or not unread, "items": items})
