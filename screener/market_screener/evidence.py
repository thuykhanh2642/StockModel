"""News evidence for one stock, normalised so the model only ever sees numbered items."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel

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
    """Yahoo's connection, noting whether every news answer was a real one.

    yfinance turns an error or a broken answer into an empty list, which reads as "no news".
    """

    def __init__(self, data) -> None:
        self._data, self.sound = data, True

    def __getattr__(self, name: str):
        return getattr(self._data, name)

    def post(self, *args, **kwargs):
        response = self._data.post(*args, **kwargs)
        self.sound = self.sound and _is_news(response)
        return response


def _is_news(response) -> bool:
    """A stock without news still gets a full answer, with an empty list deep inside."""
    try:
        answer = response.json()
    except ValueError:
        return False
    if response.status_code != 200 or not isinstance(answer, dict) or answer.get("errors"):
        return False
    data = answer.get("data")
    return isinstance(data, dict) and bool(data) and all(data.values())


def fetch_yahoo_news(symbol: str, count: int) -> list[dict]:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    ticker._data = watched = _Watched(ticker._data)
    news = ticker.get_news(count=count) or []
    if not news and not watched.sound:
        raise ConnectionError("Yahoo did not answer with news")
    return news


def _text(value, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _parse(raw: dict) -> dict | None:
    content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
    if content.get("contentType") not in (None, "STORY", "VIDEO"):
        return None
    title = _text(content.get("title"), 300)
    url = ((content.get("canonicalUrl") or {}).get("url") or "").strip()
    try:
        published = datetime.fromisoformat(str(content.get("pubDate")).replace("Z", "+00:00"))
    except ValueError:
        return None
    if not title or not url.startswith("https://") or published.tzinfo is None:
        return None
    tickers = [
        item["symbol"]
        for item in ((content.get("finance") or {}).get("stockTickers") or [])
        if isinstance(item, dict) and isinstance(item.get("symbol"), str)
    ]
    return {
        "title": title,
        "summary": _text(content.get("summary") or content.get("description"), 600),
        "publisher": _text((content.get("provider") or {}).get("displayName"), 100),
        "url": url,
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
    parsed = []
    for raw in raw_items:
        item = _parse(raw) if isinstance(raw, dict) else None
        if item and cutoff <= item["published_at"] <= end:
            if item["url"] not in seen:
                seen.add(item["url"])
                parsed.append(item)
    parsed.sort(key=lambda item: item["published_at"], reverse=True)
    items = [Evidence(id=f"E{i}", **item) for i, item in enumerate(parsed[:limit], 1)]
    return result.model_copy(update={"complete": True, "items": items})
