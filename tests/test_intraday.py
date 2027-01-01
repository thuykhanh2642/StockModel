"""How each mover's day went. Works on a temporary data folder and never goes online."""

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import intraday  # noqa: E402
import outcomes  # noqa: E402
import retrivingStock  # noqa: E402
from test_movers import LOCAL, client  # noqa: E402, F401
from test_outcomes import DAY, bars, mover, morning, rebuilt, scan  # noqa: E402

NEXT = "2026-12-22"


def five(prices, day=DAY, volume=100.0):
    """5-minute prices by start time. A price is one number, or open, high, low and close."""
    rows = [(p,) * 4 if isinstance(p, (int, float)) else p for p in prices.values()]
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.DatetimeIndex([f"{day} {t}" for t in prices]), dtype=float)
    return df.assign(Volume=volume).tz_localize("America/New_York")


def whole_day(price, day=DAY, until="15:55"):
    return five({f"{t:%H:%M}": price for t in pd.date_range("09:30", until, freq="5min")}, day)


@pytest.fixture
def yahoo(client, monkeypatch):  # noqa: F811
    class Yahoo:
        five, daily, failing, asked = {}, {}, set(), []

        def today(self, day, hour=17):
            monkeypatch.setattr(movers, "new_york_now", lambda: morning(day, hour))
            monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: retrivingStock.sessions("2026-12-01", day)[-1])

    fake = Yahoo()
    fake.five, fake.failing, fake.asked = {"SPY": pd.concat([whole_day(600, d) for d in (DAY, NEXT)])}, set(), []
    fake.daily = {"SPY": bars([600] * 9)}

    def download_many(symbols, **options):
        assert options["interval"] == "5m" and "SPY" in symbols
        fake.asked.append((sorted(set(symbols) - {"SPY"}), options["start"], options["end"]))
        return {s: fake.five[s] for s in symbols if s in fake.five and s not in fake.failing}, sorted(fake.failing & set(symbols))

    monkeypatch.setattr(retrivingStock, "download_many", download_many)
    monkeypatch.setattr(outcomes, "fetch", lambda symbols, start, end: ({s: fake.daily[s] for s in symbols if s in fake.daily}, []))
    fake.today(DAY)
    return fake


def kept():
    """The saved movers, without the market."""
    return {k: v for k, v in intraday.saved().items() if k[1] != "SPY"}


def test_the_prices_of_a_finished_day_are_kept(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.daily["AAA"] = bars([10, 12], open=11.5, high=12.5, low=11)
    yahoo.five["AAA"] = five({"09:30": (11.5, 12.5, 11.0, 12.0), "09:35": (12.0, 12.2, 11.8, 12.1), "15:55": (12.1, 12.1, 11.9, 12.0)})
    assert intraday.record() == 1
    (day,) = kept().values()
    assert day == [[0, 11.5, 12.5, 11.0, 12.0, 100], [5, 12.0, 12.2, 11.8, 12.1, 100], [385, 12.1, 12.1, 11.9, 12.0, 100]]
    assert yahoo.asked == [(["AAA"], DAY, NEXT)]
    assert intraday.record() == 0 and len(yahoo.asked) == 1


def test_a_day_that_is_not_over_is_left_alone(yahoo, monkeypatch):
    scan(mover("AAA", 10.0))
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-18"))
    assert intraday.record() == 0 and yahoo.asked == []


def test_days_yahoo_no_longer_keeps_are_not_asked_for(yahoo, monkeypatch):
    """One request for too old a day is refused as a whole."""
    outcomes.save_rebuilt("2026-10-20", [rebuilt("OLD", 12.0, "2026-10-20")])
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(11), bars([10, 11])
    assert intraday.record() == 1
    assert yahoo.asked == [(["AAA"], DAY, NEXT)]


def test_a_failed_or_empty_answer_is_asked_for_again_the_next_day(yahoo):
    scan(mover("AAA", 10.0), mover("BBB", 12.0), mover("CCC", 14.0))
    yahoo.daily.update(AAA=bars([10, 11]), BBB=bars([10, 11]), CCC=bars([10, 11]))
    yahoo.five.update(AAA=whole_day(11), CCC=whole_day(11, NEXT))
    yahoo.failing = {"BBB"}
    yahoo.five["BBB"] = whole_day(11)
    assert intraday.record() == 1 and {s for _, s in kept()} == {"AAA"}
    yahoo.failing = set()
    assert intraday.record() == 1  # the failed one at once
    assert intraday.record() == 0
    assert [a[0] for a in yahoo.asked] == [["AAA", "BBB", "CCC"], ["BBB"]]  # Yahoo had nothing for CCC: once a day is enough
    yahoo.today(NEXT)
    intraday.record()
    assert yahoo.asked[-1][0] == ["CCC"]


@pytest.mark.parametrize("spoil", [
    lambda df: df.iloc[:40],  # ends early
    lambda df: df.iloc[:75],  # only the last 15 minutes are missing
    lambda df: df.iloc[::2],  # has holes
    lambda df: df.iloc[:0],
])
def test_a_day_the_control_does_not_cover_is_left_for_later(yahoo, spoil):
    scan(mover("AAA", 10.0))
    yahoo.five.update(AAA=whole_day(11), SPY=pd.concat([spoil(whole_day(600)), whole_day(600, NEXT)]))
    yahoo.daily["AAA"] = bars([10, 11])
    assert intraday.record() == 0 and intraday.saved() == {}
    yahoo.five["SPY"] = whole_day(600)
    assert intraday.record() == 1


def test_a_short_day_is_complete(yahoo):
    """Yahoo leaves the last two bars of such a day empty, for every stock."""
    day = "2026-12-24"
    yahoo.today(day)
    scan(mover("AAA", 10.0, at=morning(day)), at=morning(day))
    yahoo.five.update(AAA=whole_day(11, day, "12:55"), SPY=whole_day(600, day, "12:45"))
    yahoo.daily["AAA"] = bars([10] * 4 + [11])
    assert intraday.record() == 1 and len(intraday.saved()[day, "AAA"]) == 42


@pytest.mark.parametrize("ratio, daily_scale, five_scale", [(0.05, 20, 20), (0.05, 20, 1), (1.118, 1, 1 / 1.118), (4.0, 0.25, 0.25)])
def test_prices_are_those_of_that_morning_after_a_split(yahoo, ratio, daily_scale, five_scale):
    """Yahoo changes old prices after a split, in one of its two series or both."""
    scan(mover("AAA", 10.0))
    daily = bars([10 * daily_scale, 12 * daily_scale, 12 * daily_scale], open=11 * daily_scale, low=11 * daily_scale, splits={NEXT: ratio})
    yahoo.daily["AAA"], df = daily, whole_day(12)
    df.iloc[0, 0] = 11
    df[["Open", "High", "Low", "Close"]] *= five_scale
    yahoo.five["AAA"] = df
    yahoo.today(NEXT)
    intraday.record()
    assert intraday.saved()[DAY, "AAA"][0][1:5] == pytest.approx([11, 12, 12, 12])


def test_prices_that_do_not_fit_the_scan_are_not_kept(yahoo):
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(40), bars([10, 11])
    assert intraday.record() == 0 and kept() == {}


def test_a_last_close_that_is_not_the_one_of_the_scan_is_not_kept(yahoo):
    """The day's own prices fit, but the close before is another stock's, or a split that nothing explains."""
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(11), bars([13, 11])
    assert intraday.record() == 0 and kept() == {}


def test_empty_rows_and_impossible_prices_are_dropped(yahoo):
    scan(mover("AAA", 10.0))
    nan = float("nan")
    yahoo.daily["AAA"] = bars([10, 11], high=12, low=10.5)
    yahoo.five["AAA"] = five({"09:30": 11, "09:35": (nan,) * 4, "09:40": 0, "09:45": (11, 90, 10.6, 11.2), "09:50": (11, 11.5, 0.2, 11.1), "09:55": 11})
    intraday.record()
    day = intraday.saved()[DAY, "AAA"]
    assert [b[0] for b in day] == [0, 15, 20, 25]
    assert day[1][1:5] == [11, 11.2, 10.6, 11.2] and day[2][1:5] == [11, 11.5, 11, 11.1]  # beyond the day's own high and low


# ---------- the day, read from the bars ----------

PATH = [[0, 11.0, 11.5, 10.8, 11.2, 9], [10, 11.2, 12.0, 11.0, 11.9, 9], [25, 11.9, 11.9, 10.0, 10.1, 9], [180, 10.1, 10.4, 9.9, 10.3, 9]]


@pytest.mark.parametrize("part", [slice(2, None), slice(None, -7)])  # without the open, and without the last 35 minutes
def test_a_day_that_came_in_part_is_asked_for_again_the_next_day(yahoo, part):
    scan(mover("AAA", 10.0))
    yahoo.daily["AAA"] = bars([10, 11])
    yahoo.five["AAA"] = whole_day(11).iloc[part]
    assert intraday.record() == 1 and len(kept()[(DAY, "AAA")]) < 78
    assert intraday.waiting() == []  # once a day is enough
    yahoo.today(NEXT)
    assert [m["symbol"] for m in intraday.waiting()] == ["AAA"]
    yahoo.five["AAA"] = whole_day(11)
    assert intraday.record() == 1 and len(kept()[(DAY, "AAA")]) == 78
    yahoo.today("2026-12-23")
    assert intraday.waiting() == []


@pytest.mark.parametrize("answer", [None, slice(5, None)])
def test_a_later_answer_never_replaces_a_better_one(yahoo, answer):
    scan(mover("AAA", 10.0))
    yahoo.daily["AAA"] = bars([10, 11])
    yahoo.five["AAA"] = whole_day(11).iloc[2:]
    intraday.record()
    yahoo.today(NEXT)
    yahoo.five.pop("AAA")
    if answer:
        yahoo.five["AAA"] = whole_day(11).iloc[answer]
    assert intraday.record() == 0 and len(kept()[(DAY, "AAA")]) == 76
    assert intraday.waiting() == []


def test_a_short_answer_with_the_open_and_the_close_is_added_and_replaces_nothing(yahoo):
    """Two bars once took the place of 76, because they had both ends of the day."""
    scan(mover("AAA", 10.0))
    yahoo.daily["AAA"] = bars([10, 11])
    yahoo.five["AAA"] = whole_day(11).iloc[2:]
    intraday.record()
    yahoo.today(NEXT)
    yahoo.five["AAA"] = whole_day(11).iloc[[0, -1]]
    assert intraday.record() == 1
    assert [b[0] for b in kept()[(DAY, "AAA")]] == [0, *range(10, 390, 5)]


def minute_bars(minutes, price=10.0, volume=100):
    return [[m, price, price, price, price, volume] for m in minutes]


def test_two_answers_together_have_every_minute_of_both():
    rng = random.Random(1)
    for _ in range(200):
        a, b = (minute_bars(sorted(rng.sample(range(0, 390, 5), rng.randint(1, 78)))) for _ in range(2))
        both = intraday.merge(a, b)
        assert [x[0] for x in both] == sorted({x[0] for x in a} | {x[0] for x in b})
        assert intraday.merge(a, a) == a and intraday.merge(a, None) == a == intraday.merge(None, a)


def test_of_the_same_minute_the_bar_with_more_trades_is_kept():
    assert intraday.merge(minute_bars([0, 5], 10.0, 100), minute_bars([5, 10], 10.05, 300)) == [
        *minute_bars([0], 10.0, 100), *minute_bars([5, 10], 10.05, 300)]
    assert intraday.merge(minute_bars([0, 5], 10.0, 300), minute_bars([5], 10.05, 100)) == minute_bars([0, 5], 10.0, 300)


def test_answers_on_different_scales_are_never_mixed():
    """As after a split that only one of them knows."""
    long, short = minute_bars(range(10, 390, 5), 10.0), minute_bars([0, 10, 385], 5.0)
    assert intraday.merge(long, short) == long == intraday.merge(short, long)
    odd = minute_bars(range(10, 390, 5), 10.0)
    odd[3] = [25, 14.0, 14.0, 14.0, 14.0, 50]  # one corrected bar is no other scale
    assert len(intraday.merge(odd, minute_bars(range(0, 390, 5), 10.0))) == 78


def test_the_price_at_a_time_is_the_last_one_until_then():
    seen = intraday.path(PATH, 11.0)
    assert seen["at"] == pytest.approx({
        "09:30": 0.0, "09:45": (11.9 / 11 - 1) * 100, "10:00": (10.1 / 11 - 1) * 100, "11:00": (10.1 / 11 - 1) * 100, "12:00": (10.1 / 11 - 1) * 100})
    assert (seen["high"], seen["high_at"], seen["low"], seen["low_at"]) == (pytest.approx((12 / 11 - 1) * 100), 10, pytest.approx(-10.0), 180)


def test_a_late_first_trade_leaves_the_earlier_times_empty():
    seen = intraday.path([[40, 11.0, 11.5, 10.8, 11.2, 9]], 11.0)
    assert seen["at"] == {"09:30": None, "09:45": None, "10:00": None, "11:00": pytest.approx((11.2 / 11 - 1) * 100), "12:00": pytest.approx((11.2 / 11 - 1) * 100)}


def test_the_timeline_follows_up_and_down_gaps_apart(yahoo, client):  # noqa: F811
    scan(mover("UP", 10.0), mover("DOWN", -10.0))
    yahoo.daily.update(UP=bars([10, 12], open=11, low=11), DOWN=bars([10, 8], open=9, high=9))
    yahoo.five.update(UP=whole_day(12), DOWN=whole_day(8))
    yahoo.five["UP"].iloc[0, 0], yahoo.five["DOWN"].iloc[0, 0] = 11, 9
    outcomes.record()
    intraday.record()
    page = client.get("/api/intraday").json()
    groups = {g["name"]: g for g in page["groups"]}
    assert list(groups) == ["All movers", "Gapped up", "Gapped down"]
    up = {p["time"]: p for p in groups["Gapped up"]["path"]}
    assert list(up) == ["09:30", "09:45", "10:00", "11:00", "12:00", "16:00"]
    assert up["09:30"]["move"] == pytest.approx(0) and up["10:00"]["move"] == pytest.approx(100 / 11) and up["16:00"]["movers"] == 1
    assert groups["Gapped down"]["with_gap"] == pytest.approx(100 / 9) and groups["Gapped down"]["against"] == pytest.approx(0)
    assert page["movers"] == 2 and page["days"] == 1
    assert page["paths"] == {DAY: {"UP": pytest.approx([0, 9.1, 9.1, 9.1, 9.1]), "DOWN": pytest.approx([0, -11.1, -11.1, -11.1, -11.1])}}


def test_the_page_can_collect_what_is_missing(yahoo, client):  # noqa: F811
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(11), bars([10, 11])
    assert client.get("/api/intraday").json()["movers"] == 0
    assert client.post("/api/intraday").status_code == 403
    assert client.post("/api/intraday", headers=LOCAL).json()["movers"] == 1


def test_a_market_bar_without_a_usable_price_is_left_out(yahoo):
    """Otherwise the day would count as one on which the market fell, or stop the page."""
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(11), bars([10, 11])
    spy = whole_day(600)
    spy.iloc[0, 0], spy.iloc[5, 3] = float("nan"), 0.0
    yahoo.five["SPY"] = spy
    intraday.record()
    saved = intraday.saved()[DAY, "SPY"]
    assert len(saved) == 76 and saved[0][0] == 5 and all(p == 600 for b in saved for p in b[1:5])


def test_the_market_is_saved_for_every_day_and_is_never_a_mover(yahoo, client):  # noqa: F811
    scan(mover("AAA", 10.0))
    yahoo.five["AAA"], yahoo.daily["AAA"] = whole_day(11), bars([10, 11])
    intraday.record()
    assert len(intraday.saved()[DAY, "SPY"]) == 78 and client.get("/api/intraday").json()["movers"] == 1
    with intraday._db() as connection, connection:
        connection.execute("DELETE FROM days WHERE symbol = 'SPY'")  # as saved before the market was kept too
    assert intraday.record() == 0
    assert yahoo.asked[-1][0] == [] and (DAY, "SPY") in intraday.saved()


def test_the_calendar_is_worked_out_once_and_not_for_every_mover(yahoo, monkeypatch):
    """With 853 movers the page took minutes."""
    for day in ("2026-12-16", "2026-12-17", "2026-12-18"):
        outcomes.save_rebuilt(day, [rebuilt(f"S{i}", 12.0, day) for i in range(20)])
    calls, sessions = [], retrivingStock.sessions
    monkeypatch.setattr(retrivingStock, "sessions", lambda *a: calls.append(a) or sessions(*a))
    monkeypatch.setattr(retrivingStock, "is_session", lambda day: calls.append(day) or True)
    assert len(intraday.waiting()) == 60 and len(calls) <= 5
