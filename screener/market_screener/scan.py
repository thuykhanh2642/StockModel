"""Fast premarket scan of the whole universe using batched Yahoo Finance quotes.

Yahoo's quote endpoint is unofficial and can change or rate-limit without notice;
everything that touches it lives in `fetch_yahoo_quotes`, so it can be replaced.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from datetime import time as clock
from enum import StrEnum

from pydantic import BaseModel

from market_screener.diagnostics import NEW_YORK
from market_screener.settings import Settings
from market_screener.universe import Listing

QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
QuoteFetcher = Callable[[list[str]], list[dict]]
# How far our previous close may sit from the one behind Yahoo's own percentage (log scale,
# about 22%). In 19,054 saved gaps, every larger difference but one was a split.
CLOSE_TOLERANCE = 0.2


class Status(StrEnum):
    FRESH = "Fresh"
    STALE = "Stale"
    NO_PREMARKET = "No premarket price today"
    NO_PREVIOUS_CLOSE = "No previous close"
    DOUBTFUL_CLOSE = "Previous close in doubt"
    NOT_STOCK = "Not a stock"
    NO_QUOTE = "No quote returned"
    FAILED = "Retrieval failed"


class QuoteRow(BaseModel):
    symbol: str
    name: str
    exchange: str
    status: Status
    quote_type: str | None = None
    market_state: str | None = None
    previous_close: float | None = None  # on the same share basis as the premarket price
    split: str | None = None  # "1-for-20 reverse split" when one takes effect today
    premarket_price: float | None = None
    premarket_time: datetime | None = None
    gap_pct: float | None = None
    yahoo_change_pct: float | None = None  # Yahoo's own figure, kept for cross-checking
    average_volume: int | None = None
    earnings_time: datetime | None = None
    watchlist: bool = False  # on the watchlist when the scan ran


class ScanResult(BaseModel):
    started_at: datetime
    finished_at: datetime
    seconds: float
    universe_size: int
    batch_size: int
    batches: int
    failed_batches: int
    batch_seconds_max: float
    market_states: dict[str, int]
    status_counts: dict[str, int]
    filtered_out: dict[str, int]
    filters: dict[str, float] = {}  # the screening settings this scan used
    candidates: list[QuoteRow]
    rows: list[QuoteRow]
    watchlist: list[QuoteRow] = []  # every watchlist stock, in watchlist order
    market: dict | None = None  # the morning market check (market.MarketCheck), when it ran


def fetch_yahoo_quotes(symbols: list[str]) -> list[dict]:
    from yfinance.data import YfData

    payload = YfData().get_raw_json(
        QUOTE_URL, params={"symbols": ",".join(symbols), "formatted": "false"}, timeout=15
    )
    return (payload.get("quoteResponse") or {}).get("result") or []


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def _timestamp(value) -> datetime | None:
    seconds = _number(value)
    return datetime.fromtimestamp(seconds, UTC) if seconds else None


def previous_close(quote: dict, today) -> float | None:
    """The last regular-session close before today's session.

    Before the open, `regularMarketPrice` is still the last session's close, while
    `regularMarketPreviousClose` is the session before that.
    """
    regular_time = _timestamp(quote.get("regularMarketTime"))
    if regular_time and regular_time.astimezone(NEW_YORK).date() < today:
        return _number(quote.get("regularMarketPrice"))
    return _number(quote.get("regularMarketPreviousClose"))


def _split_today(quote: dict, today: date) -> tuple[str, float] | None:
    """A split taking effect since the last session: its name and what it does to the price.

    Yahoo lists splits weeks ahead as "new:old" shares, so 1:20 multiplies the price by 20.
    """
    last = _timestamp(quote.get("regularMarketTime"))
    last_session = last.astimezone(NEW_YORK).date() if last else today
    actions = quote.get("corporateActions")
    for action in actions if isinstance(actions, list) else []:
        meta = action.get("meta") if isinstance(action, dict) else None
        if not isinstance(meta, dict) or meta.get("eventType") != "SPLIT":
            continue
        try:
            new, old = (float(part) for part in str(meta["splitRatio"]).split(":"))
            effective = datetime.fromtimestamp(meta["dateEpochMs"] / 1000, NEW_YORK).date()
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
        if not (math.isfinite(new) and math.isfinite(old) and new > 0 and old > 0):
            continue
        if effective == today or last_session < effective < today:
            return f"{new:g}-for-{old:g} {'reverse ' if old > new else ''}split", old / new
    return None


def _same_basis(
    close: float, price: float, yahoo_change: float | None, split: tuple[str, float] | None
) -> float | None:
    """The previous close on today's share basis, or None when the figures cannot be squared.

    On the morning of a split, Yahoo still gives the close from before it, but works out its own
    percentage from the adjusted close. That percentage shows which basis the close is on.
    """
    options = [close, close * split[1]] if split else [close]
    known = yahoo_change is not None and yahoo_change > -100
    target = price / (1 + yahoo_change / 100) if known else price
    best = min(options, key=lambda option: abs(math.log(option / target)))
    # Without Yahoo's figure, the option nearest the premarket price is the best available guess.
    return best if not known or abs(math.log(best / target)) <= CLOSE_TOLERANCE else None


def classify(
    listing: Listing, quote: dict, now: datetime, freshness_minutes: int, watched: bool = False
) -> QuoteRow:
    """Price, gap and freshness for one stock. Watchlist entries may also be ETFs."""
    today = now.astimezone(NEW_YORK).date()
    earnings = _timestamp(quote.get("earningsTimestamp"))
    volume = _number(quote.get("averageDailyVolume3Month"))
    row = QuoteRow(
        symbol=listing.symbol,
        name=listing.name or quote.get("longName") or quote.get("shortName") or listing.symbol,
        exchange=listing.exchange or quote.get("fullExchangeName") or "",
        status=Status.NO_PREMARKET,
        watchlist=watched,
        quote_type=quote.get("quoteType"),
        market_state=quote.get("marketState"),
        previous_close=previous_close(quote, today),
        average_volume=int(volume) if volume else None,
        earnings_time=earnings,
        yahoo_change_pct=quote.get("preMarketChangePercent")
        if isinstance(quote.get("preMarketChangePercent"), int | float)
        else None,
    )
    if row.quote_type != "EQUITY" and not (watched and row.quote_type == "ETF"):
        row.status = Status.NOT_STOCK
        return row
    price = _number(quote.get("preMarketPrice"))
    stamp = _timestamp(quote.get("preMarketTime"))
    if not price or not stamp:
        return row
    local = stamp.astimezone(NEW_YORK)
    if local.date() != today or not clock(4) <= local.time() < clock(9, 30):
        return row
    row.premarket_price, row.premarket_time = price, stamp
    if not row.previous_close:
        row.status = Status.NO_PREVIOUS_CLOSE
        return row
    split = _split_today(quote, today)
    row.split = split[0] if split else None
    row.previous_close = _same_basis(row.previous_close, price, row.yahoo_change_pct, split)
    if row.previous_close is None:
        row.status = Status.DOUBTFUL_CLOSE
        return row
    row.gap_pct = (price / row.previous_close - 1) * 100
    age = (now - stamp).total_seconds()
    # Once the market opens, the last premarket price is out of date however recent it is.
    opened = now.astimezone(NEW_YORK).time() >= clock(9, 30)
    fresh = not opened and -60 <= age <= freshness_minutes * 60
    row.status = Status.FRESH if fresh else Status.STALE
    return row


def reaches(gap_pct: float, minimum: float) -> bool:
    """Whether a move is at least the minimum, up or down.

    1.60 to 1.68 is exactly 5%, but comes out as 4.999999999999982. The allowance covers only that:
    even a $100,000 stock priced to a hundredth of a cent moves in larger steps.
    """
    return abs(gap_pct) >= minimum - 1e-9


def rank(rows: list[QuoteRow], settings: Settings) -> tuple[list[QuoteRow], dict[str, int]]:
    """Fresh movers that pass the price and volume floors, largest moves first.

    Watchlist stocks that gap at least the minimum always count, beyond the price and
    volume floors and the cap on movers.
    """
    filtered = Counter()
    passing, watched = [], []
    for row in rows:
        if row.status != Status.FRESH or row.gap_pct is None:
            continue
        if not reaches(row.gap_pct, settings.minimum_gap):
            filtered["Below minimum gap"] += 1
        elif row.watchlist:
            watched.append(row)
        elif row.premarket_price < settings.minimum_price:
            filtered["Below minimum price"] += 1
        elif (row.average_volume or 0) < settings.minimum_average_volume:
            filtered["Below minimum average volume"] += 1
        else:
            passing.append(row)
    passing.sort(key=lambda row: abs(row.gap_pct), reverse=True)
    if len(passing) > settings.maximum_candidates:
        filtered["Beyond maximum candidates"] = len(passing) - settings.maximum_candidates
    movers = passing[: settings.maximum_candidates] + watched
    movers.sort(key=lambda row: abs(row.gap_pct), reverse=True)
    return movers, dict(filtered)


def run_scan(
    listings: list[Listing],
    settings: Settings,
    fetch: QuoteFetcher = fetch_yahoo_quotes,
    batch_size: int = 150,
    workers: int = 4,
    on_progress: Callable[[int, int], None] | None = None,
) -> ScanResult:
    if not listings:
        raise ValueError("The stock list is empty")
    started = datetime.now(UTC)
    clock_start = time.monotonic()
    # Watchlist stocks are always fetched, even ETFs or stocks outside the symbol files.
    watched = set(settings.watchlist)
    known = {item.symbol for item in listings}
    listings = listings + [
        Listing(symbol=symbol, name="", exchange="")
        for symbol in settings.watchlist
        if symbol not in known
    ]
    batches = [listings[i : i + batch_size] for i in range(0, len(listings), batch_size)]
    quotes: dict[str, dict] = {}
    failed: set[str] = set()
    durations: list[float] = []

    def fetch_batch(batch: list[Listing]) -> tuple[list[Listing], list[dict] | None, float]:
        began = time.monotonic()
        try:
            return batch, fetch([item.symbol for item in batch]), time.monotonic() - began
        except Exception:
            # Provider errors can include request details; record only the failure.
            return batch, None, time.monotonic() - began

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done, (batch, result, seconds) in enumerate(pool.map(fetch_batch, batches), 1):
            durations.append(seconds)
            if result is None:
                failed.update(item.symbol for item in batch)
            else:
                for quote in result:
                    if isinstance(quote, dict) and isinstance(quote.get("symbol"), str):
                        quotes[quote["symbol"]] = quote
            if on_progress:
                on_progress(done, len(batches))

    now = datetime.now(UTC)
    rows = []
    for listing in listings:
        if listing.symbol in failed:
            rows.append(QuoteRow(**listing.model_dump(), status=Status.FAILED))
        elif listing.symbol not in quotes:
            rows.append(QuoteRow(**listing.model_dump(), status=Status.NO_QUOTE))
        else:
            rows.append(
                classify(
                    listing,
                    quotes[listing.symbol],
                    now,
                    settings.freshness_minutes,
                    listing.symbol in watched,
                )
            )
    for row in rows:
        row.watchlist = row.symbol in watched
        row.name = row.name or row.symbol
    candidates, filtered = rank(rows, settings)
    return ScanResult(
        started_at=started,
        finished_at=now,
        seconds=round(time.monotonic() - clock_start, 2),
        universe_size=len(listings),
        batch_size=batch_size,
        batches=len(batches),
        failed_batches=sum(1 for batch in batches if batch[0].symbol in failed),
        batch_seconds_max=round(max(durations), 2),
        market_states=dict(Counter(row.market_state or "Unknown" for row in rows)),
        status_counts=dict(Counter(row.status.value for row in rows)),
        filtered_out=filtered,
        filters=settings.model_dump(
            include={
                "minimum_gap",
                "maximum_candidates",
                "minimum_price",
                "minimum_average_volume",
                "freshness_minutes",
            }
        ),
        candidates=candidates,
        rows=rows,
        watchlist=[row for symbol in settings.watchlist for row in rows if row.symbol == symbol],
    )
