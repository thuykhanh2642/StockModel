"""This morning's price for a stock, for redrawing its expected range before today's close.

Before the open it is the premarket price. From 09:30 it is the opening price and stays that way all day,
because that is what the range was tested with.
"""

import time
from datetime import datetime
from datetime import time as clock

import pandas as pd

import movers  # puts the screener's code within reach
from retrivingStock import close_times, next_session

OPENS, PREMARKET = clock(9, 30), clock(4, 0)
FRESH_MINUTES = 30  # an older premarket price says little about now
AGREE = 0.02  # how far Yahoo's last close may be from the one on file
CACHE_SECONDS = 60
_quotes: dict[str, tuple[float, dict | None]] = {}


def window(last: pd.Timestamp, now: datetime) -> str | None:
    """Whether today is the session after the last saved close, and which part of it this is."""
    today = pd.Timestamp(now.date())
    if today != next_session(last) or not PREMARKET <= now.time() < close_times([today])[0].time():
        return None
    return "premarket" if now.time() < OPENS else "open"


def fetch(symbols: list[str]) -> dict[str, dict | None]:
    """Yahoo's quotes, at most once a minute per stock."""
    from market_screener.scan import fetch_yahoo_quotes

    stamp = time.time()
    wanted = [s for s in symbols if stamp - _quotes.get(s, (0, None))[0] > CACHE_SECONDS]
    if wanted:
        found = {q.get("symbol"): q for q in fetch_yahoo_quotes([s.replace(".", "-") for s in wanted])}
        for symbol in wanted:
            _quotes[symbol] = (stamp, found.get(symbol.replace(".", "-")))
    return {s: _quotes[s][1] for s in symbols}


def read(symbol: str, df: pd.DataFrame, quote: dict | None, now: datetime) -> dict:
    """The price to use and its move since the last close, or why there is none."""
    from market_screener.diagnostics import NEW_YORK
    from market_screener.scan import Status, _number, _split_today, _timestamp, classify
    from market_screener.universe import Listing

    part = window(df["Date"].iloc[-1], now)
    if part is None:
        return {"available": False, "reason": "closed"}
    if not quote:
        return {"available": False, "reason": "Yahoo has no quote for it."}
    split = _split_today(quote, now.date())
    if part == "premarket":
        row = classify(Listing(symbol=symbol, name=symbol, exchange=""), quote, now, FRESH_MINUTES, watched=True)
        if row.status != Status.FRESH:
            reason = f"no usable premarket price ({row.status.value})"
            if row.status == Status.STALE:
                at = row.premarket_time.astimezone(NEW_YORK)
                reason = f"its last premarket price was from {at:%H:%M} New York, over {FRESH_MINUTES} minutes old"
            return {"available": False, "reason": reason}
        price, close, at = row.premarket_price, row.previous_close, row.premarket_time
    else:
        traded = _timestamp(quote.get("regularMarketTime"))
        price, close = _number(quote.get("regularMarketOpen")), _number(quote.get("regularMarketPreviousClose"))
        if not traded or traded.astimezone(NEW_YORK).date() != now.date() or not price or not close:
            return {"available": False, "reason": "it has not opened yet"}
        at = datetime.combine(now.date(), OPENS, tzinfo=NEW_YORK)
    # The two sources must agree on the last close, or the move would be wrong. A split changes the file's side.
    saved = float(df["Close"].iloc[-1]) * (split[1] if split else 1)
    if abs(close / saved - 1) > AGREE and abs(close / float(df["Close"].iloc[-1]) - 1) > AGREE:
        return {"available": False, "reason": "Yahoo's last close does not match the saved one."}
    return {
        "available": True, "kind": part, "price": price, "gap": price / close - 1,
        "time": at.isoformat(), "split": split[0] if split else None,
    }


def available() -> bool:
    return movers.PROBLEM is None


def now_in_new_york() -> datetime:
    from market_screener.diagnostics import NEW_YORK

    return datetime.now(NEW_YORK)
