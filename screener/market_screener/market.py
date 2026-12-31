"""A morning warning for days when the whole market is moving, not just single stocks.

It compares 30 large companies' premarket gaps with each one's normal range: how far its
closes usually land from the close before, four days in five, given how much it has been
moving lately. The warning is on when the typical company has already used up three quarters
of that range before the open.

The rule was chosen on 2019-2024 and tried on 2025-2026, using opening gaps because old
premarket prices are not freely available:
- 2019-2024: on for 39 of 1,510 mornings. 42% of these companies then closed within their
  normal range, against 81% on other days.
- 2025-2026: on for 9 of 499 mornings, with 46% against 80%. It caught 5 of the 15 days when
  at least half of them broke out, including 3 and 4 April 2025, and was wrong on 4 mornings.
Many bad days only start after the open, so no warning does not mean a calm day.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta
from datetime import time as clock

import numpy as np
import pandas as pd
from pydantic import BaseModel

from market_screener.diagnostics import NEW_YORK
from market_screener.evidence import Evidence, NewsFetcher, fetch_yahoo_news, gather_evidence
from market_screener.scan import QuoteRow, ScanResult, Status
from market_screener.sources import SourceKind, label

# Fixed, so the warning means the same whatever is on the watchlist or moving today.
COMPANIES = (
    "A AAPL AMD BABA CME GME GOGO GOOG HON NVDA MSFT AMZN META TSLA JPM "
    "BAC XOM CVX JNJ PFE UNH WMT KO PG DIS NFLX INTC BA CAT NKE"
).split()
WARNING_SHARE = 0.75
ENOUGH = 20  # companies needed for "typical" to mean anything
HISTORY_FROM = "2017-01-01"
MINIMUM_DAYS = 400
SPANS = (1, 5, 20, 60)
COVERAGE = 0.8

INDEX_NEWS = "^GSPC"
MARKET_WORDS = re.compile(
    r"\b(futures|wall street|stock market|stocks|equities|s&p 500|nasdaq|dow|markets?)\b", re.I
)

# yfinance collects downloads in shared variables. StockModel replaces this with its own lock.
YAHOO = threading.Lock()
HistoryFetcher = Callable[[list[str], date], dict[str, pd.DataFrame]]


class MarketCheck(BaseModel):
    checked: bool
    problem: str = ""  # why it could not be checked
    warning: bool = False
    companies: int = 0  # how many of the 30 had a premarket price
    rising: int = 0
    falling: int = 0
    typical_gap: float | None = None  # percent, ignoring direction
    range_used: float | None = None  # 0.75 means three quarters of a normal day's range
    headlines: list[Evidence] = []
    headlines_complete: bool = True  # False when they could not be fetched


def fetch_history(symbols: list[str], today: date) -> dict[str, pd.DataFrame]:
    """Daily prices up to the session before today."""
    import yfinance as yf

    with YAHOO:
        table = yf.download(
            symbols, start=HISTORY_FROM, end=today.isoformat(), auto_adjust=False, progress=False
        )
    frames = {}
    for symbol in symbols:
        try:
            frame = table.xs(symbol, axis=1, level=1)[["High", "Low", "Close"]].dropna()
        except KeyError:
            continue  # Yahoo left this one out
        frames[symbol] = frame[frame.index.date < today]
    return frames


def normal_range(history: pd.DataFrame) -> float | None:
    """How far the next close should land from the last one, at most, four days in five.

    A regression predicts the next day's trading range from the last 1, 5, 20 and 60 days.
    Past days then show what multiple of it held 80% of the moves that followed.
    """
    close, previous = history["Close"], history["Close"].shift()
    day = (np.maximum(history["High"], previous) - np.minimum(history["Low"], previous)) / previous
    inputs = np.log(pd.concat([day.rolling(n).mean() for n in SPANS], axis=1).clip(lower=1e-4))
    usable = inputs.notna().all(axis=1).to_numpy()
    if len(history) == 0 or not usable[-1] or usable.sum() <= MINIMUM_DAYS:
        return None
    matrix = np.column_stack([np.ones(len(inputs)), inputs.to_numpy()])
    past = usable.copy()
    past[-1] = False  # what followed the last day is what we are asking
    following = np.log(day.clip(lower=1e-4)).shift(-1).to_numpy()
    moves = close.pct_change().abs().shift(-1).to_numpy()
    weights = np.linalg.lstsq(matrix[past], following[past], rcond=None)[0]
    multiple = np.quantile(moves[past] / np.exp(matrix[past] @ weights), COVERAGE)
    return float(np.exp(matrix[-1] @ weights) * multiple)


def market_headlines(now: datetime, news: NewsFetcher = fetch_yahoo_news) -> tuple[list, bool]:
    """Up to three reports about the whole market since the last close, and whether we could look.

    They may explain a warning. They never cause one: there is an alarming headline every day.
    """
    evidence = gather_evidence(INDEX_NEWS, 96, fetch=news, now=now, limit=50)
    local = now.astimezone(NEW_YORK)
    closed = local.date() - timedelta(days={0: 3, 6: 2}.get(local.weekday(), 1))
    since = datetime.combine(closed, clock(16), tzinfo=NEW_YORK)
    kept = [
        item
        for item in evidence.items
        if item.published_at >= since
        and MARKET_WORDS.search(item.title)
        and label(item.model_dump()).kind != SourceKind.COMMENTARY
    ]
    return kept[:3], evidence.complete


def market_line(check: MarketCheck) -> str:
    """The check in a sentence or two, for the page and the command line."""
    if not check.checked:
        return f"Market check: not available, because {check.problem}."
    used = (
        f"{check.range_used:.1f} times"
        if check.range_used >= 1.05
        else f"{check.range_used:.0%} of"
    )
    moved = (
        f"the typical large stock had already moved {check.typical_gap:.1f}%, {used} its normal "
        f"range for a whole day"
    )
    if not check.warning:
        limit = f"a warning starts at {WARNING_SHARE:.0%}"
        return f"Market check: normal. By this scan, {moved} ({limit})."
    side, count = max(("up", check.rising), ("down", check.falling), key=lambda pair: pair[1])
    return f"Unusual market: by this scan, {moved}. {count} of {check.companies} were {side}."


def check_market(
    result: ScanResult,
    history: HistoryFetcher = fetch_history,
    news: NewsFetcher = fetch_yahoo_news,
) -> MarketCheck:
    """Judge the morning from a finished scan. Any failure is reported, never raised."""
    today = result.finished_at.astimezone(NEW_YORK).date()
    wanted = set(COMPANIES)
    rows: dict[str, QuoteRow] = {
        row.symbol: row
        for row in result.rows
        if row.symbol in wanted
        and row.gap_pct is not None
        and row.status in (Status.FRESH, Status.STALE)
    }
    few = "too few of the 30 large companies had a premarket price"
    if len(rows) < ENOUGH:
        return MarketCheck(checked=False, companies=len(rows), problem=few)
    try:
        frames = history(sorted(rows), today)
        newest = max(frame.index[-1] for frame in frames.values() if len(frame))
        ranges = {
            symbol: normal_range(frame)
            for symbol, frame in frames.items()
            if len(frame) and frame.index[-1] == newest
        }
    except Exception:
        # Provider errors can include request details; record only the failure.
        return MarketCheck(checked=False, problem="past prices could not be fetched")
    gaps = {symbol: rows[symbol].gap_pct for symbol, size in ranges.items() if size}
    if len(gaps) < ENOUGH or (today - newest.date()).days > 7:
        return MarketCheck(checked=False, problem="past prices were incomplete")
    used = float(np.median([abs(gap) / 100 / ranges[symbol] for symbol, gap in gaps.items()]))
    check = MarketCheck(
        checked=True,
        warning=used >= WARNING_SHARE,
        companies=len(gaps),
        rising=sum(gap > 0 for gap in gaps.values()),
        falling=sum(gap < 0 for gap in gaps.values()),
        typical_gap=round(float(np.median(np.abs(list(gaps.values())))), 2),
        range_used=round(used, 3),
    )
    if check.warning:
        try:
            check.headlines, check.headlines_complete = market_headlines(result.finished_at, news)
        except Exception:
            # The scan is saved after this check, so no headline may cost the scan.
            check.headlines_complete = False
    return check
