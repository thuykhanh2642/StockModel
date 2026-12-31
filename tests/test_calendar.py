"""Trading days and closing times: a price or a forecast must never be matched to the wrong day."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import beat_market  # noqa: E402
import forecasts  # noqa: E402
import morning  # noqa: E402
import retrivingStock  # noqa: E402
import server  # noqa: E402
from move_size import _Stock, expected_range, outside_range, reaction_days, report_multiples  # noqa: E402
from retrivingStock import close_times, follows, latest_session, next_session, read_backup, sessions  # noqa: E402

# Every 13:00 close from 2004 to 2028, from the NYSE's announcements and the pandas_market_calendars package.
EARLY = """
2004-11-26 2005-11-25 2006-07-03 2006-11-24 2007-07-03 2007-11-23 2007-12-24 2008-07-03 2008-11-28 2008-12-24 2009-11-27
2009-12-24 2010-11-26 2011-11-25 2012-07-03 2012-11-23 2012-12-24 2013-07-03 2013-11-29 2013-12-24 2014-07-03 2014-11-28
2014-12-24 2015-11-27 2015-12-24 2016-11-25 2017-07-03 2017-11-24 2018-07-03 2018-11-23 2018-12-24 2019-07-03 2019-11-29
2019-12-24 2020-11-27 2020-12-24 2021-11-26 2022-11-25 2023-07-03 2023-11-24 2024-07-03 2024-11-29 2024-12-24 2025-07-03
2025-11-28 2025-12-24 2026-11-27 2026-12-24 2027-11-26 2028-07-03 2028-11-24
""".split()


def at(text):
    return pd.Timestamp(text, tz="America/New_York").to_pydatetime()


def days(*texts):
    return pd.Series(pd.to_datetime(list(texts)))


def history(start="2019-01-02", end="2026-12-29", seed=5):
    dates = sessions(start, end)
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    return pd.DataFrame({"Date": dates, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Adj Close": close, "Volume": 1e6})


def without(df, *texts):
    return df[~df["Date"].isin(pd.to_datetime(list(texts)))].reset_index(drop=True)


# ---------- the next trading day ----------

@pytest.mark.parametrize("first, second, right", [
    ("2026-12-24", "2026-12-28", True),  # over Christmas and a weekend
    ("2026-12-24", "2026-12-24", False),  # the same day twice
    ("2026-12-24", "2026-12-25", False),  # a price on a holiday
    ("2026-12-24", "2026-12-29", False),  # a day is missing
    ("2026-12-25", "2026-12-28", False),  # from a holiday
    ("2026-12-26", "2026-12-28", False),  # from a Saturday
])
def test_only_the_very_next_session_follows(first, second, right):
    assert list(follows(days(first, second))) == [right, False]


def test_five_sessions_ahead_with_and_without_a_missing_day():
    week = days("2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30")
    assert list(follows(week, 5)) == [True, True] + [False] * 5
    assert not follows(week.drop(2), 5).any()


@pytest.mark.parametrize("last, following", [
    ("2004-06-10", "2004-06-14"),  # Ronald Reagan's funeral, then a weekend
    ("2006-12-29", "2007-01-03"),  # New Year, then Gerald Ford's funeral
    ("2012-10-26", "2012-10-31"),  # Hurricane Sandy
    ("2018-12-04", "2018-12-06"),
    ("2025-01-08", "2025-01-10"),
])
def test_one_off_closures_are_known(last, following):
    assert next_session(pd.Timestamp(last)) == pd.Timestamp(following)


# ---------- the same day twice in a price file ----------

def test_a_repeated_row_counts_once_and_a_contradicted_day_not_at_all(tmp_path):
    df = history("2026-12-01")
    same = df[df["Date"] == "2026-12-16"]
    other = df[df["Date"] == "2026-12-21"].assign(Close=1.0)
    pd.concat([df, same, other]).to_csv(tmp_path / "GOOG.csv", index=False)
    # Two prices for the 21st: nobody can say which is right, so it is a missing day.
    pd.testing.assert_frame_equal(read_backup(tmp_path / "GOOG.csv"), without(df, "2026-12-21"))


def test_a_repeated_day_does_not_break_or_change_the_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(forecasts, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(beat_market, "LOG", tmp_path / "beat_market.csv")
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    df = history("2026-12-01")
    pd.DataFrame({"SPY": 100.0}, index=pd.DatetimeIndex(df["Date"], name="Date")).to_csv(tmp_path / "beat_market_funds.csv")
    row = {"symbol": "GOOG", "close": 100.0, "price": 100.0, "kind": "evening", "low": -0.5, "high": 0.5}
    forecasts.add([{**row, "after": day} for day in ("2026-12-15", "2026-12-16", "2026-12-17")], at("2026-12-15 18:00"))
    call = {"made_at": "2026-12-15T18:00:00-05:00", "symbol": "GOOG", "after": "2026-12-15", "close": 100, "chance": 0.6,
            "needed": 0.04, "call": "beat", "simple": "beat", "model_year": 2026, "version": 1}
    pd.DataFrame([call])[beat_market.COLUMNS].to_csv(beat_market.LOG, index=False)
    for rows in (df, pd.concat([df, df[df["Date"] == "2026-12-16"]])):
        rows.to_csv(tmp_path / "GOOG.csv", index=False)
        read = lambda symbol: read_backup(tmp_path / f"{symbol}.csv")  # noqa: E731
        assert len(forecasts.scored(read)) == 3
        assert beat_market.scorecard(read, "GOOG")["record"]["scored"] == 1


# ---------- closing times ----------

def test_the_market_closes_early_on_exactly_the_published_days():
    dates = sessions("2004-01-01", "2028-12-31")
    closes = close_times(dates)
    assert [f"{day:%Y-%m-%d}" for day in dates[closes.hour == 13]] == EARLY
    assert set(closes - dates) == {pd.Timedelta(hours=13), pd.Timedelta(hours=16)}


@pytest.mark.parametrize("before, day, close", [
    ("2026-11-25", "2026-11-27", "13:00"), ("2026-12-23", "2026-12-24", "13:00"), ("2028-06-30", "2028-07-03", "13:00"),
    ("2026-12-28", "2026-12-29", "16:00"),
])
def test_nothing_counts_as_a_forecast_from_the_close_on(before, day, close):
    end = at(f"{day} {close}")
    second = pd.Timedelta(seconds=1)
    assert forecasts.in_time("open", before, end - second)
    assert not forecasts.in_time("open", before, end) and not forecasts.in_time("open", before, end + second)
    assert morning.window(pd.Timestamp(before), end - second) == "open"
    assert morning.window(pd.Timestamp(before), end) is None
    # Fifteen minutes later its closing price is final.
    final = pd.Timestamp(end) + pd.Timedelta(minutes=15)
    assert latest_session(final - second) == pd.Timestamp(before) and latest_session(final) == pd.Timestamp(day)


def test_earnings_checked_after_an_early_close_are_not_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "EARNINGS_DIR", tmp_path)
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-24"))
    path = tmp_path / "GOOG.csv"
    path.write_text("Report\n")
    for time, needed in (("13:14", True), ("13:16", False)):
        os.utime(path, (at(f"2026-12-24 {time}").timestamp(),) * 2)
        assert server.needs_earnings("GOOG") == needed


def test_a_report_after_an_early_close_moves_the_next_session():
    dates = sessions("2026-12-21", "2026-12-30")
    reports = pd.DatetimeIndex(["2026-12-24 12:59", "2026-12-24 13:00", "2026-12-28 15:59", "2026-12-28 16:00"])
    assert [f"{dates[i]:%d}" for i in reaction_days(reports, dates)] == ["24", "28", "28", "29"]
    for report, day in zip(reports, ("24", "28", "28", "29")):
        known = pd.DataFrame({"Surprise": [10.0]}, index=pd.DatetimeIndex([report]))
        seen = beat_market._last_report(dates, known, pd.Series(1.0, index=dates))["near"]
        assert f"{dates[np.flatnonzero(seen)[0]]:%d}" == day


def test_the_page_calls_a_report_after_an_early_close_after_the_close():
    df = history(end="2026-12-22")
    for time, when in (("13:05", "after the close"), ("12:00", "during the day"), ("08:00", "before the open")):
        result = expected_range(df, pd.DatetimeIndex([f"2026-12-24 {time}"]))
        assert result["earnings"]["when"] == when


# ---------- a missing day is never bridged ----------

def test_a_move_over_a_missing_day_is_neither_learned_from_nor_tested():
    df = history()
    gap = "2026-12-16"
    whole, holed = _Stock(df), _Stock(without(df, gap))
    eve, after = pd.Timestamp("2026-12-15"), "2026-12-17"
    assert eve in set(whole.dates[whole.known]) and eve not in set(holed.dates[holed.known])
    assert len(holed.known) == len(whole.known) - 2  # the missing day, and the one whose next close it was
    listed = {row[0] for row in expected_range(without(df, gap))["history"]}
    assert after not in listed and "2026-12-18" in listed
    misses = outside_range(without(df, gap), 5)
    assert pd.Timestamp(after) not in misses.index and len(misses) == 5


def test_a_report_answered_on_a_missing_day_says_nothing_about_report_days():
    df = history()
    reports = pd.DatetimeIndex(df["Date"][800::63]) + pd.Timedelta(hours=16)
    answered = df["Date"].iloc[800 + 63 + 1]
    assert len(report_multiples(without(df, answered), reports)) == len(report_multiples(df, reports)) - 1


def test_the_5_day_model_learns_only_from_moves_of_five_sessions(monkeypatch):
    frame = history("2022-01-03").set_index("Date")[["Close", "Volume"]]
    gap = pd.Timestamp("2026-03-16")
    monkeypatch.setattr(beat_market, "COMPANIES", ["TEST"])
    monkeypatch.setattr(beat_market, "fetch_sector_fund", lambda symbol: "XLK")
    monkeypatch.setattr(beat_market, "fetch_reports", lambda symbol: pd.DataFrame({"Surprise": []}, index=pd.DatetimeIndex([])))
    monkeypatch.setattr(beat_market, "fetch_prices", lambda symbols, start: {
        symbol: frame.drop(gap) if symbol == beat_market.MARKET else frame for symbol in symbols})
    table = beat_market.training_table()
    table = table[table["beat"].notna()]
    ahead = pd.DatetimeIndex(table["known"])
    assert list(ahead) == list(retrivingStock.next_sessions(table.index, 5))
    lost = sessions("2026-03-09", "2026-03-13")  # their five sessions run over the 16th
    assert not set(lost) & set(table.index) and {pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-17")} <= set(table.index)
