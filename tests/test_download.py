"""Many stocks at once: a request that failed must never pass for a stock without prices. Never goes online."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import retrivingStock  # noqa: E402

DAYS = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
ONE = pd.DataFrame({"Close": [1.0, 2.0]}, index=DAYS)
ASKED = {"start": "2026-12-21", "end": "2026-12-23", "interval": "1d"}


def chart(symbol="AAA", closes=(1.0, 2.0), error=None):
    """Yahoo's answer about one stock, as it looked on 31 December 2026."""
    if error:
        return {"chart": {"result": None, "error": error}}
    result = {
        "meta": {"symbol": symbol, "exchangeTimezoneName": "America/New_York", "currency": "USD", "instrumentType": "EQUITY",
                 "validRanges": ["1d", "max"], "dataGranularity": "1d"},
        "indicators": {"quote": [{}], "adjclose": [{}]}}
    if closes:
        result["timestamp"] = [int(d.tz_localize("America/New_York").timestamp()) + 34_200 for d in DAYS]
        result["indicators"] = {
            "quote": [{**{k: list(closes) for k in ("open", "high", "low", "close")}, "volume": [100, 100]}],
            "adjclose": [{"adjclose": list(closes)}]}
    return {"chart": {"result": [result], "error": None}}


UNKNOWN = chart(error={"code": "Not Found", "description": "No data found, symbol may be delisted"})
OUTSIDE = chart(error={"code": "Bad Request", "description": "Data doesn't exist for startDate = 157870800, endDate = 158562000"})


INSIDE = tuple(int(d.tz_localize("America/New_York").timestamp()) + 34_200 for d in DAYS)
LATER = int(pd.Timestamp("2026-12-31 09:30:03", tz="America/New_York").timestamp())


def bars(times=INSIDE, **quote):
    """An answer without an error, with these times and prices."""
    result = {"meta": {"symbol": "AAA"}, "indicators": {"quote": [quote]}, **({"timestamp": list(times)} if times else {})}
    return {"chart": {"result": [result], "error": None}}


NULLS = {k: [None, None] for k in ("open", "high", "low", "close")}
BROKEN = chart(error={"code": "Internal Server Error", "description": "Internal Server Error"})


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.text = body, status, str(body)

    def json(self):
        if isinstance(self.body, str):
            raise ValueError("not JSON")
        return self.body


@pytest.fixture
def yahoo(monkeypatch):
    """has: stocks with prices. busy: how many more requests for a stock will fail. replies: what Yahoo says about a stock."""

    class Yahoo:
        def __init__(self):
            self.has, self.busy, self.replies, self.bulk, self.single, self.waits = set(), {}, {}, [], [], []

        def fails(self, symbol):
            left = self.busy.get(symbol, 0)
            self.busy[symbol] = left - 1
            return left > 0

        def download(self, symbols, **options):
            self.bulk.append(list(symbols))
            assert options["auto_adjust"] is False and options["interval"] == "1d"
            # As yfinance does it: both kinds of missing stock are only empty cells.
            parts = {s: ONE if s in self.has and not self.fails(s) else ONE * float("nan") for s in symbols}
            return pd.concat(parts, axis=1)

        def get(self, url, params=None, timeout=None):
            symbol = url.rsplit("/", 1)[1]
            self.single.append(symbol)
            assert params["interval"] == "1d" and params["period2"] - params["period1"] == 2 * 86_400
            if symbol in self.replies:
                return Reply(self.replies[symbol])
            if self.fails(symbol):
                raise YFRateLimitError()
            return Reply(chart(symbol) if symbol in self.has else UNKNOWN)

    fake = Yahoo()
    monkeypatch.setattr(retrivingStock.yf, "download", fake.download)
    monkeypatch.setattr(retrivingStock.YfData, "get", lambda self, *a, **k: fake.get(*a, **k))
    monkeypatch.setattr(retrivingStock.time, "sleep", fake.waits.append)
    return fake


def alike(*prices):
    return {k: list(prices) for k in ("open", "high", "low", "close")}


@pytest.mark.parametrize("reply", [
    bars(times=(LATER,), **alike(5.0)),  # what Yahoo really says about a quiet stock: only today's price
    bars(times=(*INSIDE, LATER), **alike(None, None, 5.0)),
    UNKNOWN, OUTSIDE, chart("GONE", closes=()), chart("GONE", closes=(None, None)), chart("NEWNAME", closes=())])
def test_a_stock_without_prices_is_not_a_failure(yahoo, reply):
    yahoo.has, yahoo.replies = {"AAA"}, {"GONE": reply}
    found, failed = retrivingStock.download_many(["AAA", "GONE"], **ASKED)
    assert list(found) == ["AAA"] and len(found["AAA"]) == 2 and failed == []
    assert yahoo.bulk == [["AAA", "GONE"]] and yahoo.single == ["GONE"]  # it is not asked for again


@pytest.mark.parametrize("reply", [
    BROKEN,
    chart(error={"code": "Service Unavailable", "description": None}),
    {"finance": {"result": None, "error": {"code": "Unauthorized", "description": "Invalid Crumb"}}},
    {"status_code": 500},
    {"chart": {"result": None, "error": None}},
    {"chart": {"result": [{"meta": {}, "indicators": {"quote": [{}]}}], "error": None}},
    bars(open=[1.0, 2.0]),  # opening prices, but no closing ones
    bars(**{**NULLS, "open": [1.0, 2.0]}),
    bars(**{**NULLS, "close": [None]}),
    bars(volume=[100, 100]),
    bars(times=(INSIDE[0], LATER), **alike(1.0, 5.0)),  # it has a price for the period, so the table lacks it
    bars(times=(LATER,), open=[5.0]),
    bars(),
    bars(times=(), close=[1.0, 2.0]),
    {},
    None,
    "<html>Will be right back</html>",
])
def test_any_other_answer_is_a_failure(yahoo, reply):
    """Only Yahoo's own words for it mean that there are no prices."""
    yahoo.replies = {"AAA": reply}
    assert retrivingStock.download_many(["AAA"], **ASKED) == ({}, ["AAA"])
    assert len(yahoo.bulk) == len(retrivingStock.WAITS)


def test_impossible_prices_are_found():
    row = {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 1.0}
    broken = [{"Open": 0.0}, {"High": float("inf")}, {"Low": -1.0}, {"Close": 11.5}, {"High": 8.0}, {"Close": 8.5}, {"Close": float("nan")}, {}]
    df = pd.DataFrame([{**row, **b} for b in broken], index=pd.bdate_range("2026-12-01", periods=8))
    sound, days = retrivingStock.possible(df)
    assert list(days) == list(df.index[:6])
    assert sound["Close"].notna().tolist() == [True, True, True, False, False, False, False, True] and pd.isna(sound["Open"].iloc[0])
    assert not np.isinf(sound[retrivingStock.PRICES]).any(axis=None)


def test_a_connection_error_is_retried(yahoo, monkeypatch):
    yahoo.has, tries, works = {"AAA"}, [], yahoo.download

    def download(*args, **options):
        tries.append(1)
        if len(tries) == 1:
            raise TimeoutError("timed out")
        return works(*args, **options)

    monkeypatch.setattr(retrivingStock.yf, "download", download)
    found, failed = retrivingStock.download_many(["AAA"], **ASKED)
    assert list(found) == ["AAA"] and failed == [] and yahoo.single == []  # nobody was asked why

    def broken(*args, **options):
        raise YFRateLimitError()

    monkeypatch.setattr(retrivingStock.yf, "download", broken)
    assert retrivingStock.download_many(["AAA"], **ASKED) == ({}, ["AAA"])


@pytest.mark.parametrize("index", [["2026-12-23", "2026-12-24"], ["2026-12-21", "2026-12-21"], ["2026-12-18", "2026-12-23"]])
def test_only_single_rows_of_the_period_count(yahoo, monkeypatch, index):
    """The end day is not in it. Two rows of one day are both dropped, and nothing is left."""
    answer = pd.concat({"AAA": ONE.set_axis(pd.DatetimeIndex(index))}, axis=1)
    monkeypatch.setattr(retrivingStock.yf, "download", lambda *a, **k: answer)
    assert retrivingStock.download_many(["AAA"], **ASKED) == ({}, [])  # and Yahoo says that it knows no such stock


def test_a_failed_request_is_repeated(yahoo):
    yahoo.has, yahoo.busy = {"AAA", "BBB"}, {"BBB": 2}
    found, failed = retrivingStock.download_many(["AAA", "BBB", "GONE"], **ASKED)
    assert set(found) == {"AAA", "BBB"} and failed == []
    assert yahoo.bulk == [["AAA", "BBB", "GONE"], ["BBB"]]


def test_a_request_that_keeps_failing_is_reported_and_ends_the_download(yahoo, monkeypatch):
    monkeypatch.setattr(retrivingStock, "CHUNK", 2)
    yahoo.has, yahoo.busy = {"AAA", "BBB", "CCC"}, {"BBB": 99}
    found, failed = retrivingStock.download_many(["AAA", "BBB", "CCC"], **ASKED)
    assert list(found) == ["AAA"] and failed == ["BBB", "CCC"]  # the rest is not asked for while Yahoo refuses
    assert not any("CCC" in part for part in yahoo.bulk) and sum(yahoo.waits) > 0


def test_an_empty_table_is_not_taken_for_no_prices(yahoo, monkeypatch):
    yahoo.has = {"AAA"}
    monkeypatch.setattr(retrivingStock.yf, "download", lambda *a, **k: None)
    assert retrivingStock.download_many(["AAA"], **ASKED) == ({}, ["AAA"])


def test_a_day_without_trades_keeps_its_row_and_its_split(monkeypatch):
    """With the real yfinance. Six stocks split on a day without trades in October and November 2026: Yahoo sends that day
    without prices, and the split must not go with them. Days that only other stocks have are left out."""
    from yfinance.base import TickerBase

    third = int(pd.Timestamp("2026-12-23 09:30", tz="America/New_York").timestamp())
    quiet, busy = chart("QUIET"), chart("BUSY")
    for answer, prices in ((quiet, None), (busy, 3.0)):
        result = answer["chart"]["result"][0]
        result["timestamp"].insert(1, third - 86_400)
        result["timestamp"][2] = third
        for k in ("open", "high", "low", "close", "volume"):
            result["indicators"]["quote"][0][k].insert(1, prices)
        result["indicators"]["adjclose"][0]["adjclose"].insert(1, prices)
    quiet["chart"]["result"][0]["events"] = {"splits": {"1": {"date": third - 86_400, "numerator": 1.0, "denominator": 25.0, "splitRatio": "1:25"}}}
    late = chart("LATE")
    del late["chart"]["result"][0]["timestamp"][0]
    for k in ("open", "high", "low", "close", "volume"):
        late["chart"]["result"][0]["indicators"]["quote"][0][k].pop()
    late["chart"]["result"][0]["indicators"]["adjclose"][0]["adjclose"].pop()
    paused = copy.deepcopy(quiet)
    del paused["chart"]["result"][0]["events"]
    replies = {"QUIET": quiet, "BUSY": busy, "LATE": late, "PAUSED": paused, "NEVER": bars(**alike(None, None), volume=[None, None])}
    replies["NEVER"]["chart"]["result"][0]["meta"] = chart("NEVER")["chart"]["result"][0]["meta"]
    monkeypatch.setattr(retrivingStock.YfData, "get", lambda self, url, params=None, timeout=None: Reply(replies[url.rsplit("/", 1)[1]]))
    monkeypatch.setattr(TickerBase, "_get_ticker_tz", lambda self, *a, **k: "America/New_York")
    retrivingStock.YfData.cache_get.cache_clear()
    try:
        found, failed = retrivingStock.download_many(list(replies), start="2026-12-21", end="2026-12-24", actions=True)
    finally:
        retrivingStock.YfData.cache_get.cache_clear()
    assert failed == [] and [f"{d:%d}" for d in found["QUIET"].index] == ["21", "22", "23"] and [f"{d:%d}" for d in found["LATE"].index] == ["22"]
    assert len(found["PAUSED"]) == 3 and "NEVER" not in found  # no split either, and no price on any day
    assert found["QUIET"].at[pd.Timestamp("2026-12-22"), "Stock Splits"] == 0.04 and pd.isna(found["QUIET"].at[pd.Timestamp("2026-12-22"), "Close"])


def test_a_retry_asks_yahoo_again(monkeypatch):
    """With the real yfinance: it remembers every answer about past days, a server error included."""
    from yfinance.base import TickerBase

    left, asked = {"BBB": 2}, []

    def get(self, url, params=None, timeout=None):
        symbol = url.rsplit("/", 1)[1]
        asked.append(symbol)
        left[symbol] = left.get(symbol, 0) - 1
        return Reply(BROKEN, 500) if left[symbol] >= 0 else Reply(chart(symbol))

    monkeypatch.setattr(retrivingStock.YfData, "get", get)
    monkeypatch.setattr(TickerBase, "_get_ticker_tz", lambda self, *a, **k: "America/New_York")
    monkeypatch.setattr(retrivingStock.time, "sleep", lambda seconds: None)
    retrivingStock.YfData.cache_get.cache_clear()
    try:
        found, failed = retrivingStock.download_many(["AAA", "BBB"], actions=True, **ASKED)
    finally:
        retrivingStock.YfData.cache_get.cache_clear()
    assert failed == [] and list(found["BBB"]["Close"]) == [1.0, 2.0] and set(found) == {"AAA", "BBB"}
    assert asked.count("AAA") == 1 and asked.count("BBB") == 3  # the table, the question why, and the table again


# ---------- what Yahoo knows besides prices ----------

class Refusal(Exception):
    def __init__(self, status):
        self.response = type("Response", (), {"status_code": status})()


@pytest.mark.parametrize("reply, expected", [
    ({"quoteSummary": {"result": [{"earningsTrend": {"trend": [1]}}], "error": None}}, {"trend": [1]}),
    ({"quoteSummary": {"result": [{}], "error": None}}, {}),
    ({"quoteSummary": {"result": [], "error": None}}, {}),
    ({"quoteSummary": {"result": None, "error": None}}, {}),
    (Refusal(404), {}),  # Yahoo does not know the stock
    (Refusal(401), Refusal), (Refusal(429), Refusal), (ConnectionError("down"), ConnectionError),
    ({"quoteSummary": {"result": None, "error": {"code": "Unauthorized"}}}, ValueError), ({}, KeyError),
])
def test_only_an_answer_counts_as_nothing_known(monkeypatch, reply, expected):
    asked = []

    def get_raw_json(self, url, params):
        asked.append((url, params["modules"]))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(retrivingStock.YfData, "get_raw_json", get_raw_json)
    if isinstance(expected, dict):
        assert retrivingStock.details("BRK.B", "earningsTrend") == expected
    else:
        with pytest.raises(expected):
            retrivingStock.details("BRK.B", "earningsTrend")
    assert asked == [("https://query2.finance.yahoo.com/v10/finance/quoteSummary/BRK-B", "earningsTrend")]


def test_a_new_key_is_asked_for():
    """The library keeps what it was given last, refusals too."""
    data = retrivingStock.YfData()
    kept = data._crumb, data._cookie
    try:
        data._crumb, data._cookie = "Too Many Requests", "old"
        retrivingStock.new_key()
        assert data._crumb is None and data._cookie is None
    finally:
        data._crumb, data._cookie = kept
