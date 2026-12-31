"""Many stocks at once: a request that failed must never pass for a stock without prices. Never goes online."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import retrivingStock  # noqa: E402

ONE = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2026-12-21", "2026-12-22"]))


@pytest.fixture
def yahoo(monkeypatch):
    """has: stocks with prices. busy: how many more requests for a stock will fail."""

    class Yahoo:
        def __init__(self):
            self.has, self.busy, self.bulk, self.single, self.waits, self.answer = set(), {}, [], [], [], None

        def fails(self, symbol):
            left = self.busy.get(symbol, 0)
            self.busy[symbol] = left - 1
            return left > 0

        def download(self, symbols, **options):
            self.bulk.append(list(symbols))
            assert options["auto_adjust"] is False and options["interval"] == "5m"
            # As yfinance does it: both kinds of missing stock are only empty cells.
            parts = {s: ONE if s in self.has and not self.fails(s) else ONE * float("nan") for s in symbols}
            return pd.concat(parts, axis=1)

        def Ticker(self, symbol):
            fake = self

            class Ticker:
                def history(self, **options):
                    assert options["interval"] == "5m" and retrivingStock.yf.config.debug.hide_exceptions is False
                    fake.single.append(symbol)
                    if fake.fails(symbol):
                        raise fake.answer or YFRateLimitError()
                    if symbol not in fake.has:
                        raise YFPricesMissingError(symbol, "(5m)")
                    return ONE

            return Ticker()

    fake = Yahoo()
    monkeypatch.setattr(retrivingStock.yf, "download", fake.download)
    monkeypatch.setattr(retrivingStock.yf, "Ticker", fake.Ticker)
    monkeypatch.setattr(retrivingStock.time, "sleep", fake.waits.append)
    return fake


def test_a_stock_without_prices_is_not_a_failure(yahoo):
    yahoo.has = {"AAA"}
    found, failed = retrivingStock.download_many(["AAA", "GONE"], interval="5m")
    assert list(found) == ["AAA"] and len(found["AAA"]) == 2 and failed == []
    assert yahoo.bulk == [["AAA", "GONE"]] and yahoo.single == ["GONE"]  # it is not asked for again
    assert retrivingStock.yf.config.debug.hide_exceptions is True  # as it was


def test_a_failed_request_is_repeated(yahoo):
    yahoo.has, yahoo.busy = {"AAA", "BBB"}, {"BBB": 2}
    found, failed = retrivingStock.download_many(["AAA", "BBB", "GONE"], interval="5m")
    assert set(found) == {"AAA", "BBB"} and failed == []
    assert yahoo.bulk == [["AAA", "BBB", "GONE"], ["BBB"]]


def test_a_request_that_keeps_failing_is_reported_and_ends_the_download(yahoo, monkeypatch):
    monkeypatch.setattr(retrivingStock, "CHUNK", 2)
    yahoo.has, yahoo.busy = {"AAA", "BBB", "CCC"}, {"BBB": 99}
    found, failed = retrivingStock.download_many(["AAA", "BBB", "CCC"], interval="5m")
    assert list(found) == ["AAA"] and failed == ["BBB", "CCC"]  # the rest is not asked for while Yahoo refuses
    assert not any("CCC" in part for part in yahoo.bulk) and sum(yahoo.waits) > 0


def test_a_broken_answer_is_not_taken_for_no_prices(yahoo):
    yahoo.has, yahoo.busy = {"AAA"}, {"AAA": 99}
    yahoo.answer = YFPricesMissingError("AAA", "(5m) (Yahoo status_code = 500)")
    assert retrivingStock.download_many(["AAA"], interval="5m") == ({}, ["AAA"])


def test_an_empty_table_is_not_taken_for_no_prices(yahoo, monkeypatch):
    yahoo.has, yahoo.busy = {"AAA"}, {}
    monkeypatch.setattr(retrivingStock.yf, "download", lambda *a, **k: None)
    assert retrivingStock.download_many(["AAA"], interval="5m") == ({}, ["AAA"])
