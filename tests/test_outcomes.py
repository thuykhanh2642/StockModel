"""What each mover did next. Works on a temporary data folder and never goes online."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import intraday  # noqa: E402
import outcomes  # noqa: E402
import rebuild  # noqa: E402
import record_forecasts  # noqa: E402
import retrivingStock  # noqa: E402
from test_movers import LOCAL, client, result, row  # noqa: E402, F401

from market_screener import storage  # noqa: E402
from market_screener.analysis import Analysis, Citation  # noqa: E402
from market_screener.diagnostics import NEW_YORK  # noqa: E402
from market_screener.evidence import Evidence, EvidenceSet  # noqa: E402

DAY = "2026-12-21"  # a Monday. The sessions after it: 22, 23, 24, 28, 29, 30 and 31 December.


def morning(day=DAY, hour=8, minute=30):
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=NEW_YORK)


def mover(symbol, gap, at=None, **extra):
    return row(symbol, gap, premarket_price=10 * (1 + gap / 100), premarket_time=at or morning(), **extra)


def scan(*rows, at=None, **extra):
    return storage.save_scan(result(*rows, at=at or morning(), **extra))


def bars(closes, start="2026-12-18", splits=None, **first):
    """Daily prices from the session before DAY on. first: DAY's own open, high and low, else its close."""
    days = retrivingStock.sessions(start, "2027-06-30")[: len(closes)]
    df = pd.DataFrame({k: list(map(float, closes)) for k in ("Open", "High", "Low", "Close")}, index=days)
    df["Stock Splits"] = 0.0
    for day, ratio in (splits or {}).items():
        df.loc[day, "Stock Splits"] = ratio
    for name, value in first.items():
        df.loc[DAY, name.capitalize()] = value
    return df


@pytest.fixture
def yahoo(client, monkeypatch):  # noqa: F811
    """A pretend Yahoo: prices by symbol, the last finished session, and what was asked for."""

    class Yahoo:
        prices, asked, failing = {}, [], set()

        def until(self, day):
            monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp(day))

    fake = Yahoo()
    fake.prices, fake.asked, fake.failing = {"SPY": bars([600] * 30)}, [], set()

    def fetch(symbols, start, end):
        assert "SPY" in symbols  # tells "Yahoo is down" from "Yahoo does not know this stock"
        fake.asked.append(sorted(set(symbols) - {"SPY"}))
        answered = set(symbols) - fake.failing
        return {s: fake.prices[s].loc[start:end] for s in answered if s in fake.prices}, sorted(fake.failing & set(symbols))

    monkeypatch.setattr(outcomes, "fetch", fetch)
    fake.until("2026-12-31")
    return fake


def only():
    (found,) = outcomes.rows()
    return found


def test_moves_are_measured_from_the_price_in_the_scan(yahoo):
    scan(mover("AAA", 10.0))  # 11.00 before the open, after a close of 10.00
    yahoo.prices["AAA"] = bars([10, 12.1, 9.9, 11, 11, 11, 13.2], open=11.55, high=13.2, low=8.8)
    assert outcomes.record() == 1
    found = only()
    assert (found["day"], found["symbol"], found["gap"]) == (DAY, "AAA", 10.0)
    moves = {k: round(found[k], 2) for k in ("open", "high", "low", "close", "next", "week")}
    assert moves == {"open": 5.0, "high": 20.0, "low": -20.0, "close": 10.0, "next": -10.0, "week": 20.0}


def test_a_stock_counts_once_a_day_at_its_last_price_before_the_open(yahoo):
    scan(mover("AAA", 10.0), mover("BBB", 6.0))
    late = morning(minute=59)
    scan(mover("AAA", 20.0, at=late), at=late)
    found = {r["symbol"]: r["gap"] for r in outcomes.rows()}
    assert found == {"AAA": 20.0, "BBB": 6.0}


def test_prices_from_after_the_open_and_doubtful_gaps_are_left_out(yahoo):
    after = morning(hour=9, minute=30)
    scan(mover("LATE", 10.0, at=after), mover("SPLIT", 900.0, yahoo_change_pct=0.5), mover("GOOD", 7.0), at=after)
    assert [r["symbol"] for r in outcomes.rows()] == ["GOOD"]


def test_a_day_is_recorded_only_once_it_is_over(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 12.1, 9.9, 11, 11, 11, 13.2])
    yahoo.until("2026-12-18")  # DAY is still trading
    assert outcomes.record() == 0 and yahoo.asked == [] and only()["close"] is None
    yahoo.until(DAY)
    assert outcomes.record() == 1
    assert round(only()["close"], 2) == 10.0 and only()["next"] is None
    yahoo.until("2026-12-22")
    outcomes.record()
    assert round(only()["next"], 2) == -10.0 and only()["week"] is None


def test_a_recorded_price_is_never_changed(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.until(DAY)
    yahoo.prices["AAA"] = bars([10, 12.1])
    outcomes.record()
    yahoo.until("2026-12-22")
    yahoo.prices["AAA"] = bars([10, 99, 11])
    outcomes.record()
    assert round(only()["close"], 2) == 10.0 and round(only()["next"], 2) == 0.0


def test_nothing_is_asked_again_once_complete(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    outcomes.record()
    assert outcomes.record() == 0 and yahoo.asked == [["AAA"]]


def test_a_later_split_does_not_look_like_a_fall(yahoo):
    scan(mover("AAA", 10.0))
    # Two for one on 23 December: Yahoo has halved every earlier price.
    yahoo.prices["AAA"] = bars([5, 6.05, 5.5, 5.5, 5.5, 5.5, 5.5], splits={"2026-12-23": 2.0})
    outcomes.record()
    assert round(only()["close"], 2) == 10.0 and round(only()["week"], 2) == 0.0


def test_a_split_that_morning_is_already_in_the_scan(yahoo):
    # Two for one on DAY itself: the scan has halved its last close, and so has Yahoo.
    scan(row("AAA", 10.0, previous_close=5.0, premarket_price=5.5, premarket_time=morning(), split="2-for-1 split"))
    yahoo.prices["AAA"] = bars([5, 6.05, 5.5], splits={DAY: 2.0})
    outcomes.record()
    assert only()["problem"] is None and round(only()["close"], 2) == 10.0


def test_prices_of_another_company_are_refused(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([44, 45, 45, 45, 45, 45, 45])  # the scan saw a last close of 10
    outcomes.record()
    assert only()["close"] is None and only()["problem"] == "Prices do not match"
    assert outcomes.record() == 0 and len(yahoo.asked) == 1


def test_a_missing_day_before_is_not_replaced_by_an_older_one(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 10, 12], start="2026-12-17").drop(pd.Timestamp("2026-12-18"))
    outcomes.record()
    assert only()["close"] is None


def test_a_missing_later_day_stays_empty(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 50, 11, 11, 11, 11]).drop(pd.Timestamp("2026-12-22"))
    outcomes.record()
    assert only()["next"] is None and round(only()["week"], 2) == 0.0


def test_a_failed_download_is_tried_again(yahoo, monkeypatch):
    scan(mover("AAA", 10.0))
    works = outcomes.fetch

    def broken(symbols, start, end):
        raise ConnectionError("offline")

    monkeypatch.setattr(outcomes, "fetch", broken)
    with pytest.raises(ConnectionError):
        outcomes.record()
    monkeypatch.setattr(outcomes, "fetch", works)
    market = yahoo.prices.pop("SPY")
    with pytest.raises(ConnectionError):  # an answer without even SPY is a failure too
        outcomes.record()
    yahoo.prices.update(SPY=market, AAA=bars([10, 11, 11]))
    assert outcomes.record() == 1


def test_a_stock_yahoo_lacks_is_tried_once_a_day_and_then_given_up(yahoo):
    scan(mover("AAA", 10.0), mover("GONE", 8.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    outcomes.record()
    outcomes.record()
    assert yahoo.asked == [["AAA", "GONE"]]
    yahoo.until("2027-01-04")
    outcomes.record()
    assert yahoo.asked[1:] == [["GONE"]]
    yahoo.until("2027-02-01")
    outcomes.record()
    assert len(yahoo.asked) == 2
    gone = next(r for r in outcomes.rows() if r["symbol"] == "GONE")
    assert gone["problem"] == "No prices on Yahoo"


def test_a_failed_request_is_not_taken_for_missing_prices(yahoo):
    """An old morning is asked about once. A failed request must not use that up."""
    scan(mover("AAA", 10.0), mover("BUSY", 8.0))
    yahoo.prices.update(AAA=bars([10, 11, 11, 11, 11, 11, 11]), BUSY=bars([10, 12, 12, 12, 12, 12, 12]))
    yahoo.failing = {"BUSY"}
    yahoo.until("2027-03-01")
    assert outcomes.record() == 1
    assert ("2026-12-21", "BUSY") not in outcomes.recorded()
    yahoo.failing = set()
    assert outcomes.record() == 1
    assert yahoo.asked == [["AAA", "BUSY"], ["BUSY"]]
    assert next(r for r in outcomes.rows() if r["symbol"] == "BUSY")["close"] is not None


def test_a_missing_day_is_retried_even_when_a_later_one_is_known(yahoo):
    scan(mover("AAA", 10.0))
    whole = bars([10, 11, 12, 13, 14, 15, 16, 17])
    yahoo.prices["AAA"] = whole.drop(pd.Timestamp("2026-12-22"))
    yahoo.until("2026-12-29")
    outcomes.record()
    assert (outcomes.recorded()[DAY, "AAA"]["next"], outcomes.recorded()[DAY, "AAA"]["week"]) == (None, pytest.approx(0.6))
    yahoo.prices["AAA"] = whole
    yahoo.until("2026-12-30")
    assert outcomes.record() == 1
    assert outcomes.recorded()[DAY, "AAA"]["next"] == pytest.approx(0.2)
    yahoo.until("2026-12-31")
    assert outcomes.record() == 0 and len(yahoo.asked) == 2  # complete now


def test_an_old_morning_gets_as_many_days_of_retries_as_a_new_one(yahoo):
    """A rebuilt morning is often weeks old when it is first followed up."""
    scan(mover("AAA", 10.0))
    whole = bars([10, 11, 11, 11, 11, 11, 11, 11])
    yahoo.prices["AAA"] = whole.drop(pd.Timestamp(DAY))
    yahoo.until("2027-02-01")
    assert outcomes.record() == 0 and outcomes.record() == 0 and len(yahoo.asked) == 1  # once a day
    yahoo.until("2027-02-02")
    assert outcomes.record() == 0 and len(yahoo.asked) == 2
    yahoo.prices["AAA"] = whole
    yahoo.until("2027-02-19")
    assert outcomes.record() == 1


def test_retries_of_an_old_morning_end_too(yahoo):
    scan(mover("GONE", 10.0))
    for day, asked, says in (("2027-02-01", 1, None), ("2027-02-23", 2, None), ("2027-02-24", 2, "No prices on Yahoo")):
        yahoo.until(day)  # 0, 15 and 16 trading days after the first try
        outcomes.record()
        assert (len(yahoo.asked), only()["problem"]) == (asked, says), day


def test_a_record_from_before_the_first_try_was_noted_still_works(yahoo, tmp_path):
    import sqlite3

    from market_screener.settings import data_directory

    data_directory().mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(data_directory() / "outcomes.sqlite3")
    old.execute(
        "CREATE TABLE outcomes (day TEXT, symbol TEXT, checked TEXT NOT NULL, problem TEXT, "
        "open REAL, high REAL, low REAL, close REAL, next REAL, week REAL, PRIMARY KEY (day, symbol))")
    old.execute("INSERT INTO outcomes VALUES (?, 'AAA', '2026-12-21', NULL, 0.1, 0.1, 0.1, 0.1, NULL, NULL)", (DAY,))
    old.commit()
    old.close()
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 12, 12, 12, 12, 12, 12])
    assert outcomes.record() == 1
    row = outcomes.recorded()[DAY, "AAA"]
    assert row["close"] == 0.1 and row["next"] == pytest.approx(0.2)


@pytest.mark.parametrize("day", ["2026-12-22", "2026-12-23"])
def test_a_split_on_a_day_without_trades_is_not_lost(yahoo, day):
    scan(mover("AAA", 10.0))
    split = bars([5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5], splits={day: 2.0})
    split.loc[day, ["Open", "High", "Low", "Close"]] = float("nan")
    yahoo.prices["AAA"] = split
    outcomes.record()
    row = outcomes.recorded()[DAY, "AAA"]
    assert row["problem"] is None and row["close"] == pytest.approx(0.1)
    assert (row["next"] is None) == (day == "2026-12-22")


@pytest.mark.parametrize("hole", ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-29"])
@pytest.mark.parametrize("empty", [False, True])
def test_a_day_missing_for_the_whole_market_is_not_recorded_as_missing(yahoo, hole, empty):
    """The day before, the day itself, one day later and five days later. SPY trades on every one of them."""
    scan(mover("AAA", 10.0))
    whole = {"SPY": yahoo.prices["SPY"], "AAA": bars([10, 11, 11, 11, 11, 11, 11, 11])}
    rows = {s: df.copy() for s, df in whole.items()}
    for df in rows.values():
        df.loc[hole, ["Open", "High", "Low", "Close"]] = float("nan")
    yahoo.prices.update(rows if empty else {s: df.drop(pd.Timestamp(hole)) for s, df in whole.items()})
    yahoo.until("2027-03-01")
    assert outcomes.record() == 0 and outcomes.recorded() == {}
    yahoo.prices.update(whole)
    assert outcomes.record() == 1
    assert None not in [outcomes.recorded()[DAY, "AAA"][f] for f in outcomes.FIELDS]


def test_a_stock_with_closing_prices_only_is_a_failed_request(monkeypatch):
    days = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
    half = pd.DataFrame({"Open": float("nan"), "High": float("nan"), "Low": float("nan"), "Close": 1.0}, index=days)
    split = half.fillna(1.0).assign(**{"Stock Splits": [0.0, 0.04]})
    split.loc[days[1], outcomes.PRICES] = float("nan")
    monkeypatch.setattr(retrivingStock, "download_many", lambda symbols, **options: ({"AAA": half, "BBB": split}, ["CCC"]))
    found, failed = outcomes.fetch(["AAA", "BBB", "CCC"], *days)
    assert list(found) == ["BBB"] and sorted(failed) == ["AAA", "CCC"]
    assert found["BBB"].at[days[1], "Stock Splits"] == 0.04  # a day without trades stays, for its split


def test_a_failed_request_keeps_what_was_known(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    yahoo.until("2026-12-21")
    outcomes.record()
    before = outcomes.recorded()
    yahoo.failing = {"AAA"}
    yahoo.until("2026-12-22")
    assert outcomes.record() == 0
    assert outcomes.recorded() == before
    yahoo.failing = set()
    assert outcomes.record() == 1  # the same day, not only after the next close


def test_an_old_scan_is_still_followed_up_the_first_time(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    yahoo.until("2027-03-01")
    assert outcomes.record() == 1


def write_up(scan_id, symbol, outcome):
    item = Evidence(id="E1", title="News", publisher="Reuters", url="https://news.example/a", published_at=morning())
    storage.save_research(
        scan_id, EvidenceSet(symbol=symbol, retrieved_at=morning(), complete=True, items=[item], as_of=morning()),
        Analysis(symbol=symbol, outcome=outcome, category="earnings" if outcome == "Documented event" else "none",
                 summary="x", analyzed_at=morning(),
                 citations=[Citation(id="E1", title="News", url="https://news.example/a")] if outcome == "Documented event" else []))


def test_news_comes_from_any_write_up_of_that_morning(yahoo):
    first = scan(mover("AAA", 10.0), mover("BBB", 6.0), mover("CCC", 6.0))
    write_up(first, "AAA", "Documented event")
    write_up(first, "BBB", "No verified catalyst found")
    write_up(first, "CCC", "Research incomplete")
    late = morning(minute=59)
    scan(mover("AAA", 12.0, at=late), at=late)
    assert {r["symbol"]: r["news"] for r in outcomes.rows()} == {"AAA": "event", "BBB": "none", "CCC": "unknown"}


@pytest.mark.parametrize("gap, close, ended", [
    (10, 11.5, "further"), (10, 11, "further"), (10, 10.5, "partly"), (10, 9.9, "reversed"),
    (-10, 8.5, "further"), (-10, 9.5, "partly"), (-10, 10.1, "reversed"),
])
def test_how_a_gap_ended_the_day(yahoo, gap, close, ended):
    scan(mover("AAA", gap))
    yahoo.prices["AAA"] = bars([10, close, 10, 10, 10, 10, 10])
    outcomes.record()
    assert only()["ended"] == ended


def test_groups_count_days_and_show_moves_as_they_were(yahoo):
    first = scan(mover("UP", 10.0), mover("DOWN", -10.0), mover("WAIT", 5.0))
    write_up(first, "DOWN", "Documented event")
    yahoo.prices["UP"] = bars([10, 12.1, 11, 11, 11, 11, 11])
    yahoo.prices["DOWN"] = bars([10, 8.1, 9, 9, 9, 9, 9])  # fell a further 10%: further, and still a fall
    outcomes.record()
    groups = {g["name"]: g for g in outcomes.groups(outcomes.rows())}
    everyone = groups["All movers"]
    assert (everyone["movers"], everyone["days"], everyone["further"], everyone["reversed"]) == (2, 1, 2, 0)
    assert [round(groups[g]["close"], 2) for g in ("All movers", "Gapped up", "Gapped down")] == [0.0, 10.0, -10.0]
    assert groups["Gapped down"]["movers"] == 1 and groups["With a documented event"]["movers"] == 1
    assert groups["Not written up"]["movers"] == 1


def test_days_without_a_premarket_scan_are_missed(yahoo):
    scan(mover("AAA", 10.0), at=morning("2026-12-21"))
    scan(at=morning("2026-12-22", hour=15), status_counts={"Fresh": 5})  # after the open
    scan(at=morning("2026-12-23"), status_counts={"Fresh": 0})  # nothing fresh
    scan(mover("AAA", 10.0), at=morning("2026-12-28"))
    scans = storage.recent_scans()
    before_open, after_open = morning("2026-12-30", 9, 29), morning("2026-12-30", 9, 30)
    assert movers.missed_days(scans, before_open) == ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-29"]
    assert movers.missed_days(scans, after_open)[-1] == "2026-12-30"
    assert movers.missed_days([], after_open) == []


def test_the_page_warns_only_when_the_latest_scan_was_missed(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2026-12-23", 12))
    scan(mover("AAA", 10.0), at=morning("2026-12-21"))
    assert client.get("/api/movers").json()["missed"] == "2026-12-23"
    scan(mover("AAA", 10.0), at=morning("2026-12-23"))
    assert client.get("/api/movers").json()["missed"] is None


def test_the_page_can_read_and_update_outcomes(yahoo, client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2026-12-23", 12))
    empty = client.get("/api/outcomes").json()
    assert empty["rows"] == [] and empty["due"] is False and empty["scanned"] == {"days": 0, "of": 0, "missed": [], "rebuilt": []}
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 12.1, 9.9])
    assert client.get("/api/outcomes").json()["due"] is True and yahoo.asked == []
    assert client.post("/api/outcomes").status_code == 403
    page = client.post("/api/outcomes", headers=LOCAL).json()
    assert page["due"] is False and page["everything"]["days"] == 1 and round(page["rows"][0]["close"], 2) == 10.0
    assert page["scanned"] == {"days": 1, "of": 3, "missed": ["2026-12-22", "2026-12-23"], "rebuilt": []}
    assert page["everything"]["groups"][0]["name"] == "All movers" and page["enough"] == outcomes.ENOUGH


def test_a_failed_update_is_explained(yahoo, client, monkeypatch):  # noqa: F811
    scan(mover("AAA", 10.0))

    def broken(symbols, start, end):
        raise ConnectionError("offline")

    monkeypatch.setattr(outcomes, "fetch", broken)
    reply = client.post("/api/outcomes", headers=LOCAL)
    assert reply.status_code == 502 and "Yahoo" in reply.json()["detail"]


def test_missing_packages_are_explained(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "PROBLEM", "The movers page needs the package httpx.")
    assert client.get("/api/outcomes").status_code == 503


def test_the_scheduled_run_records_outcomes_and_survives_their_failure(monkeypatch, capsys):
    import beat_market
    import estimates
    import market
    import server

    monkeypatch.setattr(server, "local_symbols", lambda: [])
    monkeypatch.setattr(market, "state", lambda: None)
    monkeypatch.setattr(beat_market, "about", lambda: None)
    monkeypatch.setattr(server, "record_forecasts", lambda note: 0)
    monkeypatch.setattr(estimates, "everyone", lambda symbols: [])
    monkeypatch.setattr(estimates, "record", lambda *a, **k: 0)
    monkeypatch.setattr(estimates, "back_up", lambda: "Estimates backed up")
    monkeypatch.setattr(outcomes, "record", lambda: 3)
    order = []
    monkeypatch.setattr(outcomes, "record", lambda: order.append("outcomes") or 3)
    monkeypatch.setattr(intraday, "record", lambda: order.append("days") or 4)
    monkeypatch.setattr(estimates, "back_up", lambda: order.append("backup") or "Estimates backed up")
    monkeypatch.setattr(rebuild, "catch_up", lambda: order.append("rebuild") or {"2026-12-22": 20})
    record_forecasts.main()
    said = capsys.readouterr().out
    assert order == ["outcomes", "days", "backup", "rebuild", "outcomes", "days"]  # it takes minutes, so nothing may wait for it
    assert "The missed morning of 2026-12-22 was rebuilt: 20 movers" in said
    order.clear()
    monkeypatch.setattr(rebuild, "catch_up", lambda: {})
    record_forecasts.main()
    said = capsys.readouterr().out
    assert order == ["outcomes", "days", "backup"]
    assert "3 movers followed up" in said and "5-minute prices of 4 movers saved" in said

    def broken():
        raise ConnectionError("offline")

    monkeypatch.setattr(outcomes, "record", broken)
    monkeypatch.setattr(intraday, "record", broken)
    monkeypatch.setattr(rebuild, "catch_up", broken)
    record_forecasts.main()
    said = capsys.readouterr().out
    assert "could not be followed up: ConnectionError" in said and "Estimates backed up" in said
    assert "5-minute prices could not be saved: ConnectionError" in said
    assert "Missed mornings could not be rebuilt: ConnectionError" in said


def test_fetch_reads_one_and_many_stocks_the_same_way(monkeypatch):
    """Yahoo's table has one block of columns per stock, and only empty cells for a stock it does not know."""
    days = pd.DatetimeIndex(["2026-12-21", "2026-12-22"], name="Date")
    names = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Stock Splits"]
    table = pd.concat({"AAA": pd.DataFrame(1.0, days, names), "GONE": pd.DataFrame(float("nan"), days, names)}, axis=1)
    calls = []

    def download(symbols, **options):
        calls.append(options)
        return table

    monkeypatch.setattr(retrivingStock.yf, "download", download)
    monkeypatch.setattr(retrivingStock, "says_none", lambda symbol, options: symbol == "GONE")
    found, failed = outcomes.fetch(["AAA", "GONE"], pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22"))
    assert list(found) == ["AAA"] and len(found["AAA"]) == 2 and failed == []
    assert calls[0]["auto_adjust"] is False and calls[0]["actions"] is True
    assert calls[0]["end"] == "2026-12-23"  # Yahoo leaves the end day out


def test_deleted_scans_take_their_outcomes_with_them(yahoo):
    scan_id = scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11])
    outcomes.record()
    storage.delete_scans([scan_id])
    assert outcomes.rows() == []


def test_newest_first(yahoo):
    scan(mover("AAA", 6.0), mover("BBB", -9.0))
    next_day = morning() + timedelta(days=1)
    scan(mover("CCC", 5.0, at=next_day), at=next_day)
    assert [r["symbol"] for r in outcomes.rows()] == ["CCC", "BBB", "AAA"]


def rebuilt(symbol, gap, day):
    return {"symbol": symbol, "name": f"{symbol} Inc.", "at": pd.Timestamp(f"{day} 09:15"), "price": 10 * (1 + gap / 100), "before": 10.0, "gap": gap}


def test_rebuilt_mornings_are_followed_up_and_marked(yahoo):
    scan(mover("AAA", 10.0))
    outcomes.save_rebuilt("2026-12-22", [rebuilt("BBB", -20.0, "2026-12-22")])
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    yahoo.prices["BBB"] = bars([10, 10, 6, 6, 6, 6, 6, 6])
    assert outcomes.record() == 2
    newest, oldest = outcomes.rows()
    assert (newest["symbol"], newest["rebuilt"], newest["news"], newest["scan_id"], newest["time"]) == ("BBB", True, "rebuilt", None, "09:15")
    assert round(newest["close"], 2) == -25.0 and newest["ended"] == "further"
    assert (oldest["symbol"], oldest["rebuilt"], oldest["news"]) == ("AAA", False, "unknown")


def test_a_real_scan_always_wins(yahoo):
    outcomes.save_rebuilt(DAY, [rebuilt("BBB", 9.0, DAY)])
    assert [r["symbol"] for r in outcomes.rows()] == ["BBB"]
    scan(mover("AAA", 10.0))
    assert [r["symbol"] for r in outcomes.rows()] == ["AAA"]


def test_a_real_scan_without_movers_wins_too(yahoo):
    outcomes.save_rebuilt(DAY, [rebuilt("BBB", 9.0, DAY)])
    scan()
    assert outcomes.rows() == []


def test_the_page_counts_rebuilt_days_apart(yahoo, client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2026-12-23", 12))
    scan(mover("AAA", 10.0))
    outcomes.save_rebuilt("2026-12-22", [rebuilt("BBB", 20.0, "2026-12-22")])
    yahoo.prices["AAA"], yahoo.prices["BBB"] = bars([10, 11, 11]), bars([10, 10, 9])
    page = client.post("/api/outcomes", headers=LOCAL).json()
    assert page["scanned"] == {"days": 1, "of": 3, "missed": ["2026-12-23"], "rebuilt": ["2026-12-22"]}
    everything, scans_only = ({g["name"]: g["movers"] for g in page[k]["groups"]} for k in ("everything", "scans_only"))
    assert everything["All movers"] == 2 and scans_only["All movers"] == 1
    assert everything["Not written up"] == 1  # nobody tried to write up a rebuilt morning
    assert (page["everything"]["days"], page["scans_only"]["days"]) == (2, 1)


def test_saving_a_rebuilt_day_again_changes_nothing(yahoo):
    outcomes.save_rebuilt(DAY, [rebuilt("BBB", 9.0, DAY)])
    outcomes.save_rebuilt(DAY, [rebuilt("CCC", 9.0, DAY)])
    assert [r["symbol"] for r in outcomes.rows()] == ["BBB"] and outcomes.rebuilt_days() == {DAY}


def test_a_split_the_daily_prices_lack_does_not_hide_the_outcome(yahoo):
    """IP, listed as 1.118 for 1 on 7 December 2026: its daily prices never got it. What they say after it is not known then."""
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 12, 13, 12, 12, 12, 12, 12], splits={"2026-12-23": 1.118})
    outcomes.record()
    row = only()
    assert row["problem"] is None and row["close"] == pytest.approx((12 / 11 - 1) * 100) and row["next"] == pytest.approx((13 / 11 - 1) * 100)
    assert row["week"] is None


def test_a_later_problem_leaves_the_earlier_prices_on_the_page(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 12])
    yahoo.until("2026-12-21")
    outcomes.record()
    yahoo.prices["AAA"] = bars([30, 12, 13])
    yahoo.until("2026-12-22")
    outcomes.record()
    assert only()["problem"] == "Prices do not match" and only()["close"] == pytest.approx((12 / 11 - 1) * 100)
    page = (Path(outcomes.__file__).parent / "web" / "outcomes.js").read_text("utf-8")
    assert "r.problem && [r.open, r.close, r.next, r.week].every((v) => v == null)" in page


@pytest.mark.parametrize("day, prices, known", [
    ("2026-12-21", [12, 8, 9, 12], ()),  # the high is below the low
    ("2026-12-21", [0, 13, 11, 12], ()),
    ("2026-12-22", [0, 13, 11, 12], ("close", "next")),  # a later day only needs its close
    ("2026-12-22", [1.43, 1.46, 1.35, 11.024], ("close",)),
    ("2026-12-18", [1.43, 1.46, 1.35, 10], ()),
])
def test_impossible_prices_are_not_recorded_and_asked_for_again(yahoo, day, prices, known):
    scan(mover("AAA", 10.0))
    right = bars([10, 12, 12, 12])
    wrong = right.copy()
    wrong.loc[day, outcomes.PRICES] = prices
    yahoo.prices["AAA"] = wrong
    yahoo.until("2026-12-22")
    outcomes.record()
    row = outcomes.recorded()[DAY, "AAA"]
    assert {f for f in ("close", "next") if row[f] is not None} == set(known)
    yahoo.prices["AAA"] = right
    yahoo.until("2026-12-23")
    outcomes.record()
    row = outcomes.recorded()[DAY, "AAA"]
    assert row["close"] == pytest.approx(0.2) and row["next"] == pytest.approx(0.2)


def test_the_page_starts_at_the_first_rebuilt_day(yahoo, monkeypatch):
    """Rebuilt days can come before the first scan. Those between that were not rebuilt count as days without one."""
    monkeypatch.setattr(movers, "new_york_now", lambda: morning("2026-12-23", 12))
    scan(mover("AAA", 10.0))
    for day in ("2026-12-16", "2026-12-18", "2026-12-22"):
        outcomes.save_rebuilt(day, [rebuilt("BBB", 12.0, day)])
    page = outcomes.page()
    assert page["since"] == "2026-12-16"
    assert page["scanned"] == {
        "days": 1, "of": 6, "rebuilt": ["2026-12-16", "2026-12-18", "2026-12-22"], "missed": ["2026-12-17", "2026-12-23"]}


def test_a_split_that_morning_that_the_daily_prices_lack(yahoo):
    """YMT split 1 for 10 on 16 November 2026. The scan compared with the close after the split, ten times the one Yahoo has."""
    scan(mover("AAA", 10.0))  # from 10 to 11
    yahoo.prices["AAA"] = bars([1, 12, 13, 13, 13, 13, 14], splits={DAY: 0.1})
    outcomes.record()
    row = only()
    assert row["problem"] is None
    assert (row["close"], row["next"], row["week"]) == tuple(pytest.approx((x / 11 - 1) * 100) for x in (12, 13, 14))


@pytest.mark.parametrize("quiet, known", [
    ((DAY, "2026-12-22", "2026-12-29"), ()),  # CNEY, 18 December 2026: halted that morning and for good
    (("2026-12-22",), ("close", "week")),
    (("2026-12-18",), ("close", "next", "week")),  # the close before the day is still the last price there was
])
def test_a_day_without_trades_has_no_outcome(yahoo, quiet, known):
    """Yahoo then repeats the last close, with a volume of 0. Nobody could buy or sell at it."""
    scan(mover("AAA", 10.0))
    df = bars([10, 11, 12, 13, 14, 15, 16]).assign(Volume=1e6)
    df.loc[list(quiet), "Volume"] = 0.0
    yahoo.prices["AAA"] = df
    outcomes.record()
    row = outcomes.recorded()[DAY, "AAA"]
    assert {f for f in ("close", "next", "week") if row[f] is not None} == set(known)


def test_an_outcome_is_not_reused_for_another_last_close(yahoo):
    """A morning is rebuilt, and later a real scan of it turns up that compared with another close."""
    outcomes.save_rebuilt(DAY, [rebuilt("AAA", 10.0, DAY)])
    yahoo.prices["AAA"] = bars([10, 12, 13, 13, 13, 13, 13])
    outcomes.record()
    assert only()["close"] == pytest.approx((12 / 11 - 1) * 100)
    scan(row("AAA", 10.0, previous_close=20.0, premarket_price=22.0, premarket_time=morning()))
    assert (only()["rebuilt"], only()["close"]) == (False, None) and outcomes.page()["due"]
    yahoo.prices["AAA"] = bars([20, 24, 24, 24, 24, 24, 24])
    assert outcomes.record() == 1
    assert only()["close"] == pytest.approx((24 / 22 - 1) * 100)


def test_outcomes_from_before_the_last_close_was_noted_still_count(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.prices["AAA"] = bars([10, 11, 11, 11, 11, 11, 11])
    outcomes.record()
    with outcomes._db() as connection, connection:
        connection.execute("UPDATE outcomes SET reference = NULL")
    assert only()["close"] is not None and outcomes.record() == 0
