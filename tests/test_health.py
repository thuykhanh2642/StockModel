"""What is missing or odd in the movers' record. Works on a temporary data folder and never goes online."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import health  # noqa: E402
import intraday  # noqa: E402
import outcomes  # noqa: E402
from test_movers import client  # noqa: E402, F401
from test_outcomes import DAY, bars, mover, morning, rebuilt, scan, yahoo  # noqa: E402, F401


def test_nothing_saved_is_nothing_wrong(client):  # noqa: F811
    assert client.get("/api/health").json() == {
        "fine": True, "mornings": {"of": 0, "scanned": 0, "rebuilt": 0, "missing": []},
        "outcomes": {"movers": 0, "complete": 0, "waiting": 0, "missing": []},
        "intraday": {"movers": 0, "saved": 0, "missing": []}, "gaps": []}


def test_a_missing_morning_says_whether_it_can_still_be_rebuilt(yahoo, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2027-02-19", 12))
    monkeypatch.setattr(movers, "missed_days", lambda scans, now=None: ["2026-12-21", "2026-12-22"])
    outcomes.save_rebuilt("2026-12-18", [rebuilt("AAA", 12.0, "2026-12-18")])
    found = health.page()["mornings"]
    assert [(m["day"], m["can"]) for m in found["missing"]] == [("2026-12-21", False), ("2026-12-22", True)]  # 60 and 59 days ago
    assert (found["of"], found["scanned"], found["rebuilt"]) == (3, 0, 1)


def test_missing_prices_are_named_and_pending_ones_are_not(yahoo):  # noqa: F811
    scan(mover("FINE", 10.0), mover("HOLE", 12.0), mover("GONE", 14.0), mover("WRONG", 16.0))
    yahoo.prices.update(FINE=bars([10, 11, 11]), HOLE=bars([10, 11]), WRONG=bars([30, 11, 11]))
    yahoo.until("2026-12-22")
    outcomes.record()
    found = health.page()["outcomes"]
    assert (found["movers"], found["complete"], found["waiting"]) == (4, 0, 1)  # FINE only waits for its fifth day
    assert [(m["symbol"], m["fields"], m["why"], m["over"]) for m in found["missing"]] == [
        ("GONE", ["close", "next"], "No trades, or no prices on Yahoo", False), ("HOLE", ["next"], "No trades, or no prices on Yahoo", False),
        ("WRONG", ["close", "next"], "Prices do not match", False)]
    yahoo.until("2027-02-01")
    assert all(m["over"] for m in health.page()["outcomes"]["missing"] if m["symbol"] != "FINE")


def test_a_complete_mover_is_complete(yahoo):  # noqa: F811
    scan(mover("FINE", 10.0))
    yahoo.prices["FINE"] = bars([10, 11, 11, 11, 11, 11, 11])
    outcomes.record()
    found = health.page()["outcomes"]
    assert (found["complete"], found["waiting"], found["missing"]) == (1, 0, [])


def test_missing_days_of_5_minute_prices_say_how_long_yahoo_keeps_them(yahoo, monkeypatch):  # noqa: F811
    scan(mover("AAA", 10.0), mover("BBB", 12.0))
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2026-12-30", 17))
    monkeypatch.setattr(intraday, "saved", lambda: {(DAY, "AAA"): [[0, 11, 11, 11, 11, 1]]})
    found = health.page()["intraday"]
    assert (found["movers"], found["saved"]) == (2, 1)
    assert found["missing"] == [{"day": DAY, "symbol": "BBB", "until": "2027-02-18"}]


def test_a_day_that_is_not_over_is_not_missing_yet(yahoo):  # noqa: F811
    scan(mover("AAA", 10.0))
    yahoo.until("2026-12-18")
    page = health.page()
    assert page["intraday"]["missing"] == [] and page["outcomes"]["missing"] == [] and page["outcomes"]["waiting"] == 1


@pytest.mark.parametrize("gap, closes, day, why", [
    (151.0, [10, 4.5, 4.5], {"open": 10.3, "high": 12}, "gone at the open"),  # CABO, 28 December 2026
    (-40.0, [10, 9.8, 9.9], {"open": 9.7}, "gone at the open"),
    (97.0, [10, 19.8, 19.5], {}, "like a split"),  # XIFR, 24 December 2026
    (-75.0, [10, 2.6, 2.7], {}, "like a split"),  # CAPR, 23 November 2026
    (15.0, [10, 10.1, 10.1], {}, None),  # small gaps close all the time
    (50.0, [10, 15.2, 15.1], {}, None),  # 3 for 2 is too close to an ordinary move
    (100.0, [10, 14.0, 13.0], {"open": 19.0, "high": 20}, None),  # it did not stay
    (100.0, [10, 20.0, 15.0], {"open": 19.0, "high": 20}, None),  # it stayed for one day only
])
def test_odd_gaps(yahoo, gap, closes, day, why):  # noqa: F811
    scan(mover("AAA", gap))
    yahoo.prices["AAA"] = bars(closes, **day)
    yahoo.until("2026-12-22")
    outcomes.record()
    found = health.page()["gaps"]
    assert (why in found[0]["why"] if why else found == []) and len(found) <= 1


def test_the_page_is_fine_only_when_nothing_is_missing(yahoo, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "missed_days", lambda scans, now=None: [])
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    outcomes.record()
    assert health.page()["fine"] is False  # no 5-minute prices yet
    monkeypatch.setattr(intraday, "saved", lambda: {(DAY, "AAA"): [[0, 11, 11, 11, 11, 1]]})
    assert health.page()["fine"] is True
