"""Rebuilding scans that never ran. Never goes online."""

import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import rebuild  # noqa: E402
import retrivingStock  # noqa: E402

DAY, BEFORE = "2026-12-22", "2026-12-21"
AT = datetime(2026, 12, 22, 9, 15)
LIMITS = {"minimum_gap": 5.0, "minimum_price": 1.0, "minimum_average_volume": 100_000, "maximum_candidates": 20}


@pytest.fixture(autouse=True)
def the_last_finished_day(monkeypatch):
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-24"))


def daily(close=10.0, opened=11.0, volume=500_000, splits=None):
    days = retrivingStock.sessions("2026-09-01", "2026-12-24")
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": float(volume), "Stock Splits": 0.0}, index=days)
    df.loc[DAY, "Open"] = opened
    for day, ratio in (splits or {}).items():
        df.loc[day, "Stock Splits"] = ratio
    return df


def minutes(prices, opened=11.0):
    """5-minute bars by start time, and the first regular bar."""
    bars = {**prices, "09:30": opened}
    index = pd.DatetimeIndex([f"{DAY} {t}" for t in bars])
    return pd.DataFrame({"Open": list(bars.values()), "Close": list(bars.values())}, index=index)


def seen(d=None, m=None, at=AT):
    return rebuild.quote("AAA", at, daily() if d is None else d, minutes({"09:10": 11.0}) if m is None else m, pd.Timestamp(BEFORE))


def test_the_price_is_the_last_one_before_the_scan():
    q = seen(m=minutes({"09:05": 10.5, "09:10": 11.0, "09:15": 99.0}))
    assert (q["price"], q["before"], round(q["gap"], 6)) == (11.0, 10.0, 10.0)
    assert q["at"] == pd.Timestamp(f"{DAY} 09:15")


def test_an_old_price_is_not_fresh():
    assert seen(m=minutes({"09:05": 11.0})) is not None  # ended at 09:10, five minutes before
    assert seen(m=minutes({"09:00": 11.0})) is None
    assert seen(m=minutes({})) is None


def test_prices_from_another_day_or_the_night_do_not_count():
    m = minutes({"09:10": 11.0})
    assert seen(m=m.set_axis(m.index - pd.Timedelta(days=1))) is None
    early = pd.DataFrame({"Open": [11.0], "Close": [11.0]}, index=pd.DatetimeIndex([f"{DAY} 03:55"]))
    assert seen(m=early, at=datetime(2026, 12, 22, 4, 0)) is None


def test_volume_is_what_was_known_that_morning():
    d = daily(volume=50_000)
    d.loc[DAY:, "Volume"] = 1e9
    assert seen(d)["volume"] == 50_000


def test_a_later_split_is_undone():
    q = seen(daily(close=5.0, opened=5.5, volume=400_000, splits={"2026-12-23": 2.0}), minutes({"09:10": 5.5}, opened=5.5))
    assert (q["price"], q["before"], round(q["gap"], 6), q["volume"]) == (11.0, 10.0, 10.0, 200_000)


def unpriced(df, *days):
    """The same prices, but without a trade on these days: Yahoo then sends the day, its splits, and no prices."""
    df = df.copy()
    df.loc[list(days), ["Open", "High", "Low", "Close"]] = float("nan")
    df.loc[list(days), "Volume"] = 0.0
    return df


def test_a_split_on_a_day_without_trades_is_undone_too():
    split = daily(close=5.0, opened=5.5, volume=400_000, splits={"2026-12-23": 2.0})
    q = seen(unpriced(split, "2026-12-23"), minutes({"09:10": 5.5}, opened=5.5))
    assert (q["price"], q["before"], q["volume"]) == (11.0, 10.0, 200_000)
    assert rebuild.liquid({"AAA": unpriced(daily(volume=10_000, splits={"2026-12-23": 0.05}), "2026-12-23")}, 100_000) == ["AAA"]


def test_days_without_trades_do_not_lower_the_volume_or_stand_in_for_a_close():
    quiet = unpriced(daily(volume=500_000), "2026-12-15", "2026-12-16")
    assert seen(quiet)["volume"] == 500_000
    first = daily().index[[0, 30]].strftime("%Y-%m-%d")
    assert rebuild.liquid({"AAA": unpriced(daily(volume=100_000), *first)}, 100_000) == ["AAA"]
    assert seen(unpriced(daily(), BEFORE)) is None


@pytest.mark.parametrize("splits, now, then", [
    ({"2026-12-23": 0.025}, 40.0, 1.0),  # OMSW on 31 December: $64.00 in the daily prices, $1.60 in the others
    ({"2026-12-23": 2.0}, 0.5, 1.0),
    ({"2026-12-23": 0.5, "2026-12-24": 0.1}, 20.0, 2.0),  # only the last one is still missing
])
def test_minutes_that_lack_a_recent_split_are_converted(splits, now, then):
    """Yahoo changes its daily prices for a split at once, and its 5-minute prices sometimes a day later."""
    q = seen(daily(close=10 * now, opened=11 * now, splits=splits), minutes({"09:10": 11 * then}, opened=11 * then))
    assert (round(q["price"], 9), round(q["before"], 9), round(q["gap"], 6)) == (11.0, 10.0, 10.0)


@pytest.mark.parametrize("ratio", [1.118, 1.125, 0.9])
def test_a_small_split_that_only_one_series_has_makes_no_gap(ratio):
    """A flat stock at $10. A split of a few percent is easily taken for two series that differ a little."""
    lacking = seen(daily(close=10 / ratio, opened=10 / ratio, splits={"2026-12-23": ratio}), minutes({"09:10": 10.0}, opened=10.0))
    assert (round(lacking["price"], 9), round(lacking["before"], 9)) == (10.0, 10.0)
    ahead = seen(daily(close=10.0, opened=10.0, volume=300_000, splits={"2026-12-23": ratio}), minutes({"09:10": 10 / ratio}, opened=10 / ratio))
    assert (round(ahead["price"], 9), round(ahead["before"], 9), ahead["volume"]) == (10.0, 10.0, 300_000)


def test_international_paper_on_2_december_is_as_the_real_scan_saw_it():
    """Yahoo lists 1.118 for 1 on 7 December. Its 5-minute prices have it and its daily prices do not. The scan of that morning
    saw $32.30 after a close of $32.24."""
    q = seen(daily(close=32.24, opened=32.13, splits={"2026-12-23": 1.118}), minutes({"09:10": 28.891}, opened=28.74))
    assert (round(q["price"], 2), q["before"], round(q["gap"], 1)) == (32.30, 32.24, 0.2)


def test_a_fast_mover_with_a_later_split_keeps_its_own_price():
    """The two series may open up to a few percent apart. A split that would fit worse, or hardly better, is not the reason."""
    d = daily(close=10.0, opened=11.0, splits={"2026-12-23": 1.125})
    q = seen(d, minutes({"09:10": 11.5}, opened=11.4))
    assert (round(q["price"] / 1.125, 9), round(q["gap"], 6)) == (11.5, 15.0)
    q = seen(daily(close=10.0, opened=11.0, splits={"2026-12-23": 1.01}), minutes({"09:10": 11.0}, opened=11.06))
    assert round(q["gap"], 6) == 10.0


def test_a_fast_mover_may_open_far_apart_in_the_two_series_but_not_as_far_as_a_split():
    """NWGL opened at 2.34 in one series and 2.89 in the other on 15 December, on its way from 2.31 to 9.70. No other usable stock
    was further apart on 21 mornings. The smallest usual split, 3 for 2, makes 50%."""
    q = seen(daily(close=2.14, opened=2.89), minutes({"09:10": 2.31}, opened=2.34))
    assert round(q["gap"], 1) == 7.9
    for apart, usable in ((1.3, True), (1 / 1.3, True), (1.5, False), (1 / 1.5, False)):
        assert (seen(daily(opened=11.0), minutes({"09:10": 11.0}, opened=11.0 * apart)) is not None) == usable, apart


def split_that_morning(ratio, before, opened, after=None, volume=500_000):
    """Daily prices with a split on DAY: at before until then, and from its open on at after."""
    d = daily(close=before, opened=opened, volume=volume, splits={DAY: ratio})
    d.loc[DAY:, ["Open", "High", "Low", "Close"]] = after or opened
    return d


def with_day_before(price, opened, bars):
    """The 5-minute prices, and an open on the day before as well."""
    return pd.concat([minutes({}, opened=opened).shift(freq="-1D"), bars]) if opened else bars


@pytest.mark.parametrize("ratio, before, opened, five_before, price, gap", [
    (0.02, 6.40, 7.54, 6.40, 7.44, 16.3),  # RETO, 21 December: both series have the split
    (4.0, 78.73, 18.67, 19.68, 19.40, -1.4),  # EMBJ, 16 November: the daily prices never got it, and it looked 75% down
    (0.1, 0.153, 1.51, 1.53, 1.42, -7.2),  # YMT, the same day: it looked 828% up
    (4.0, 78.73, 18.67, None, 19.40, -1.4),  # without the day before, the jump of the daily prices tells
    (0.2, 1.285, 2.65, 1.285, 3.11, 142.0),  # TRUG, 1 December: 142% up, or 52% down? The day before tells
    (0.2, 1.285, 2.65, 6.425, 3.11, -51.6),
])
def test_a_split_that_morning(ratio, before, opened, five_before, price, gap):
    bars = with_day_before(price, five_before, minutes({"09:10": price}, opened=opened))
    q = seen(split_that_morning(ratio, before, opened), bars)
    assert (round(q["price"], 9), round(q["gap"], 1)) == (price, gap)


def test_a_split_that_morning_on_a_day_without_trades():
    """EMBJ did not trade at all on the day it split. The first price after it tells."""
    d = unpriced(split_that_morning(4.0, 78.73, 18.67), DAY)
    assert round(seen(d, minutes({"09:10": 19.40}, opened=19.39))["gap"], 1) == -1.4


def test_a_split_that_morning_that_could_mean_two_things_keeps_the_morning_open(one):
    one.update(daily=split_that_morning(0.2, 1.285, 2.65), minutes=minutes({"09:10": 3.11}, opened=2.65))
    assert DAY not in rebuild.fill()
    one.update(minutes=with_day_before(3.11, 1.285, one["minutes"]))
    assert DAY in rebuild.fill() and round(saved_on()["AAA"]["gap"], 1) == 142.0


def test_the_volume_of_a_stock_that_split_that_morning():
    """In the shares of after the split: 50,000 old ones are 200,000 new ones."""
    d = split_that_morning(4.0, 80.0, 20.0, volume=50_000)
    d.loc[DAY:, "Volume"] = 0.0
    assert seen(d, minutes({"09:10": 22.0}, opened=20.0))["volume"] == pytest.approx(200_000)
    assert rebuild.liquid({"AAA": d}, 150_000) == ["AAA"]


def test_a_later_split_that_neither_series_has():
    """CAN split 1 for 25 on 4 December without trading the days before. Its daily prices jump from 0.13 to 2.55 there, and
    5-minute prices asked for until 1 December do not have it either."""
    d = daily(close=0.131, opened=0.13, splits={"2026-12-23": 0.04})
    d.loc["2026-12-23":, ["Open", "High", "Low", "Close"]] = 2.55
    q = seen(d, minutes({"09:10": 0.13}, opened=0.13))
    assert (q["price"], q["before"]) == (0.13, 0.131)


def test_5_minute_prices_are_asked_for_from_a_week_before(yahoo, monkeypatch):
    """They tell whether a split of the first morning is in the close before it. Yahoo refuses everything if asked for too much."""
    asked, five = [], rebuild.minute_prices
    monkeypatch.setattr(rebuild, "minute_prices", lambda s, first, last: asked.append((first, last)) or five(s, first, last))
    rebuild.fill()
    monkeypatch.setattr(rebuild, "KEPT_DAYS", 5)  # today is the 27th
    rebuild.fill(["2026-12-23"])
    assert asked == [("2026-12-15", "2026-12-24"), ("2026-12-22", "2026-12-23")]


def test_prices_that_disagree_about_the_open_are_not_used():
    assert seen(m=minutes({"09:10": 22.0}, opened=22.0)) is None
    assert seen(daily(splits={"2026-12-23": 0.1}), minutes({"09:10": 22.0}, opened=22.0)) is None  # that split does not explain it


def test_a_fast_mover_may_open_a_little_apart_in_the_two_series():
    assert seen(daily(opened=11.0), minutes({"09:10": 11.5}, opened=11.6)) is not None


def test_daily_prices_reach_past_the_last_day_so_a_split_since_then_is_seen(monkeypatch):
    """Yahoo rewrites old prices as soon as a split takes effect, even if that is after the days asked about."""
    asked = {}
    monkeypatch.setattr(rebuild, "download", lambda symbols, **options: asked.update(options) or {})
    monkeypatch.setattr(rebuild, "today", lambda: pd.Timestamp("2026-12-31"))
    rebuild.daily_prices(["AAA"], "2026-12-02", "2026-12-22")
    assert asked["end"] == "2027-01-01" and asked["start"] < "2026-09-01" and asked["actions"] is True


def test_without_the_day_before_there_is_no_gap():
    assert seen(daily().drop(pd.Timestamp(BEFORE))) is None


def test_a_scan_applies_the_screeners_limits_and_order():
    def stock(price, **options):
        return daily(opened=price, **options), minutes({"09:10": price}, opened=price)

    stocks = {
        "UP": stock(11.0), "DOWN": stock(8.0), "EDGE": stock(10.5), "SMALL": stock(10.4), "THIN": stock(12.0, volume=90_000),
        "CHEAP": stock(0.9, close=0.8), "NODAILY": stock(15.0)}
    d, m = ({s: pair[i] for s, pair in stocks.items()} for i in (0, 1))
    del d["NODAILY"]
    assert [q["symbol"] for q in rebuild.scan(AT, d, m, LIMITS)] == ["DOWN", "UP", "EDGE"]
    assert [q["symbol"] for q in rebuild.scan(AT, d, m, {**LIMITS, "maximum_candidates": 1.0})] == ["DOWN"]


def test_the_day_before_skips_weekends_and_holidays():
    d = {"AAA": daily()}
    monday = pd.DataFrame({"Open": [11.0], "Close": [11.0]}, index=pd.DatetimeIndex(["2026-12-21 09:10"]))
    d["AAA"].loc["2026-12-18", "Close"] = 8.0
    (found,) = rebuild.scan(datetime(2026, 12, 21, 9, 15), d, {"AAA": monday}, LIMITS)
    assert found["before"] == 8.0


# ---------- which stocks to download ----------

def test_the_volume_floor_uses_the_shares_of_that_morning():
    """A 1 for 20 reverse split divides Yahoo's old volumes by 20: 200,000 a day then reads as 10,000 now."""
    reverse = daily(close=20.0, opened=20.0, volume=10_000, splits={"2026-12-23": 0.05})
    assert seen(reverse, minutes({"09:10": 21.0}, opened=20.0))["volume"] == pytest.approx(200_000)
    assert rebuild.liquid({"REV": reverse, "THIN": daily(volume=10_000)}, 100_000) == ["REV"]


def test_a_stock_is_not_dropped_for_its_price_before_a_scan_could_see_it():
    """Yahoo's daily high leaves premarket out, and a later split changes it: the scan applies the price floor itself."""
    assert rebuild.liquid({"AAA": daily(close=0.9, opened=0.9)}, 100_000) == ["AAA"]


def test_a_stock_with_a_missing_day_is_downloaded_whatever_its_volume(monkeypatch):
    """The missing day can hold a reverse split. Then the volume reads too low, and only the later check can tell."""
    reverse = daily(close=200.0, opened=280.0, volume=10_000, splits={"2026-12-23": 0.05})
    holed = reverse.drop(pd.Timestamp("2026-12-23"))
    thin, new = daily(volume=10_000), daily(volume=10_000).loc["2026-12-10":]
    assert rebuild.liquid({"AAA": holed, "THIN": thin, "NEW": new, "ENDED": thin.loc[:"2026-12-23"]}, 100_000) == ["AAA", "ENDED"]
    assert rebuild.unsure(AT, {"AAA": holed}, {"AAA": minutes({"09:10": 280.0}, opened=280.0)}, LIMITS, {"AAA"}) == ["AAA"]


def test_the_volume_floor_allows_for_daily_prices_without_the_split():
    ahead = daily(close=10.0, opened=10.0, volume=101_000, splits={"2026-12-23": 1.118})
    ahead.loc[DAY:, "Volume"] = 0.0
    assert seen(ahead, minutes({"09:10": 10 / 1.118}, opened=10 / 1.118))["volume"] == 101_000
    assert rebuild.liquid({"AAA": ahead}, 100_000) == ["AAA"]


def test_a_hidden_reverse_split_keeps_the_morning_open(yahoo, monkeypatch, capsys):
    """The whole way: a stock up 40% at a real volume of 200,000 a day, whose split day is missing."""
    complete, asked = rebuild.daily_prices, []
    monkeypatch.setattr(rebuild, "shares", lambda: {s: s for s in ("AAA", "RARE", *(f"S{i}" for i in range(40)))})
    split = daily(close=200.0, opened=280.0, volume=10_000, splits={"2026-12-23": 0.05})
    five = rebuild.minute_prices

    def minute_prices(symbols, *a):
        asked.append(symbols)
        found = five(symbols, *a)
        return {s: df * 28 if s == "RARE" else df for s, df in found.items()}

    def daily_prices(symbols, *a):
        return {**complete(symbols, *a), "RARE": split.drop(pd.Timestamp("2026-12-23"))}

    monkeypatch.setattr(rebuild, "daily_prices", daily_prices)
    monkeypatch.setattr(rebuild, "minute_prices", minute_prices)
    assert "2026-12-22" not in rebuild.fill()
    assert "RARE" in asked[0] and "RARE" in capsys.readouterr().out


@pytest.fixture
def one(yahoo, monkeypatch):
    """AAA's prices can be replaced; 40 other stocks are up 10% and complete. fill() tells whether 22 December was saved."""
    names = {s: s for s in ("AAA", *(f"S{i}" for i in range(40)))}
    monkeypatch.setattr(rebuild, "shares", lambda: names)
    monkeypatch.setattr(rebuild, "still_listed", lambda: set(names))
    complete, five, mine = rebuild.daily_prices, rebuild.minute_prices, {}
    monkeypatch.setattr(rebuild, "daily_prices", lambda symbols, *a: complete(symbols, *a) | ({"AAA": mine["daily"]} if "daily" in mine else {}))
    monkeypatch.setattr(rebuild, "minute_prices", lambda symbols, *a: five(symbols, *a) | ({"AAA": mine["minutes"]} if "minutes" in mine else {}))
    return mine


def saved_on(day=DAY):
    import outcomes

    return {r["symbol"]: r for r in outcomes.rebuilt() if r["day"] == day}


def test_a_broken_close_the_day_before_makes_no_mover(one):
    """PULM's close of 24 December 2026 was 11.02 on a day between 1.35 and 1.46: the split that came next was in that price only."""
    broken = daily(close=1.40, opened=1.42)
    broken.loc[BEFORE, ["Open", "High", "Low", "Close"]] = [1.43, 1.46, 1.35, 11.024]
    one.update(daily=broken, minutes=minutes({"09:10": 1.42}, opened=1.42))
    assert DAY in rebuild.fill() and "AAA" not in saved_on()  # near its range of that day, so flat: nothing to wait for


def test_a_broken_close_of_a_likely_mover_keeps_the_morning_open(one, capsys):
    broken = daily(close=1.40, opened=2.00)
    broken.loc[BEFORE, ["Open", "High", "Low", "Close"]] = [1.43, 1.46, 1.35, 11.024]
    one.update(daily=broken, minutes=minutes({"09:10": 2.00}, opened=2.00))
    assert DAY not in rebuild.fill() and "AAA" in capsys.readouterr().out


@pytest.mark.parametrize("prices", [[0.0, 11.0, 10.0, 10.5], [11.0, 8.0, 9.0, 10.0], [11.0, float("inf"), 10.0, 10.5]])
def test_broken_prices_never_stop_the_whole_rebuild(one, prices):
    """Yahoo sent an open of 0 for SVA on 20 November 2026. A stock without a premarket trade does not matter then."""
    broken = daily()
    broken.loc[DAY, ["Open", "High", "Low", "Close"]] = prices
    one.update(daily=broken, minutes=minutes({}, opened=11.0))
    assert DAY in rebuild.fill() and "AAA" not in saved_on()


def test_real_rows_a_little_outside_their_range_are_fine():
    """BNT opened at 42.01 on 2 December with a low of 42.61."""
    d = daily()
    d.loc[DAY, ["Open", "High", "Low", "Close"]] = [42.01, 43.095, 42.61, 43.05]
    same, days = retrivingStock.possible(d)
    assert same is d and not len(days)


def test_other_days_tell_which_series_has_a_split(one):
    """A stock without a trade at the open: 222 of 18,594 stocks with a fresh price had none in December, 6 of them with a later split."""
    d = daily(close=8.0, opened=8.0, splits={"2026-12-24": 1.25})
    bars = pd.concat([minutes({"09:10": 10.0}).iloc[:1], minutes({}, opened=10.0).shift(freq="D")])  # 23 December has an open
    one.update(daily=d, minutes=bars)
    assert DAY in rebuild.fill() and "AAA" not in saved_on()  # 10.0 after 10.0: only the daily prices have the split


@pytest.mark.parametrize("split, close, price, saved", [
    (0.05, 200.0, 188.0, True),  # HPAI: 6% down. In any other way it would be 95% down or 19 times up
    (0.05, 200.0, 280.0, True),
    (0.05, 200.0, 9.4, False),  # 95% down, or 6% if only the daily prices have the split
    (1.125, 10.0, 11.5, False),  # 15%, 2% or 29%
])
def test_without_any_open_a_later_split_matters_only_if_it_could_change_the_result(one, split, close, price, saved):
    one.update(daily=daily(close=close, opened=close, volume=5e6 * split, splits={"2026-12-23": split}), minutes=minutes({"09:10": price}).iloc[:1])
    assert (DAY in rebuild.fill()) == saved


def test_at_the_same_gap_the_symbol_decides():
    d, m = ({s: x for s in ("B", "A", "C")} for x in (daily(), minutes({"09:10": 11.0})))
    assert [q["symbol"] for q in rebuild.scan(AT, d, m, {**LIMITS, "maximum_candidates": 2})] == ["A", "B"]


@pytest.mark.parametrize("d, m", [
    (daily(close=10.0, opened=10.0, splits={"2026-12-23": 1.125}), minutes({"09:10": 10.0}, opened=11.0)),  # flat, or 11% down
    (daily(opened=0.0), minutes({"09:10": 11.0})),
    (daily(), minutes({"09:10": 11.0}, opened=0.0)),
    (daily(), minutes({"09:10": float("inf")})),
    (daily(close=10.0, opened=10.0).drop(pd.Timestamp("2026-12-23")), minutes({"09:10": 10.0}, opened=12.5)),  # a 5 for 4 split may hide there
])
def test_prices_that_allow_two_answers_keep_the_morning_open(one, d, m):
    one.update(daily=d, minutes=m)
    assert DAY not in rebuild.fill()
    one.clear()
    assert DAY in rebuild.fill()


@pytest.mark.parametrize("price, volume, saved", [
    (0.13, 1e7, True),  # 13 cents either way, like CAN on 2 December 2026
    (13.0, 1e3, True),  # too few shares either way
    (13.0, 1e7, False),
])
def test_a_doubt_about_a_stock_that_no_scan_would_list_does_not_matter(one, price, volume, saved):
    """A 1 for 2 split after which the daily prices are 1.4 times as high: they may have it or not. So flat, or up 100%."""
    d = daily(close=price, opened=price, volume=volume, splits={"2026-12-23": 0.5})
    d.loc["2026-12-23":, ["Open", "High", "Low", "Close"]] = price * 1.4
    one.update(daily=d, minutes=minutes({"09:10": price * 2}).iloc[:1])
    assert (DAY in rebuild.fill()) == saved


def test_the_jump_at_a_split_settles_what_the_open_cannot(one):
    """CAN on 2 December 2026: 0.131 before, 2.55 after 1 for 25, and 3.245 in the 5-minute prices. The real scan saw 0.13."""
    d = daily(close=5.24, opened=5.24, splits={"2026-12-23": 0.04})
    d.loc["2026-12-23":, ["Open", "High", "Low", "Close"]] = 5.24 * 19.5
    one.update(daily=d, minutes=minutes({"09:10": 130.0}).iloc[:1])
    assert DAY in rebuild.fill() and "AAA" not in saved_on()  # 5.20 after 5.24


def test_a_stock_that_did_not_trade_the_day_before_is_left_out_without_doubts(one):
    """CAN paused on 2 and 3 December 2026 before it split 1 for 25. There is no close to measure from, and none is made up."""
    paused = unpriced(daily(close=200.0, opened=200.0, volume=5e4, splits={"2026-12-23": 0.04}), BEFORE, DAY)
    one.update(daily=paused, minutes=minutes({"09:10": 12.0}).iloc[:1])
    assert DAY in rebuild.fill() and "AAA" not in saved_on()


def test_every_stock_a_scan_could_list_is_downloaded():
    """Splits on every day around the scan, up and down, alone or on two days in a row, against the average the scan itself works
    out. Volume rises fast until that morning and stops then, so the average of no other day can hide a wrong one."""
    days = retrivingStock.sessions("2026-12-16", "2026-12-24")
    checked = 0
    for first, second in ((0.02, 1.0), (0.5, 1.0), (3.0, 1.0), (3.0, 0.02), (0.02, 3.0)):
        for split, after in zip(days, days[1:]):
            for before, day in zip(days, days[1:]):
                d = daily(splits={f"{split:%Y-%m-%d}": first, f"{after:%Y-%m-%d}": second})
                d["Volume"] = 1000 * 1.2 ** np.arange(len(d))
                d.loc[day:, "Volume"] = 0.0
                m = pd.DataFrame({"Open": [11.0], "Close": [11.0]}, index=pd.DatetimeIndex([f"{day:%Y-%m-%d} 09:10"]))
                for table in (d, d.drop(day)):  # also a day without a single regular trade
                    q = rebuild.quote("AAA", day + pd.Timedelta(hours=9, minutes=15), table, m, before)
                    assert rebuild.liquid({"AAA": table}, q["volume"] * 0.999) == ["AAA"], (first, second, split, day)
                    checked += 1
    assert checked == 5 * 6 * 6 * 2


# ---------- filling in ----------

def test_a_failed_request_stops_the_rebuild(monkeypatch):
    monkeypatch.setattr(retrivingStock, "download_many", lambda symbols, **options: ({"AAA": daily()}, ["BBB"]))
    with pytest.raises(ConnectionError, match="1 of 2 stocks, starting with BBB"):
        rebuild.download(["AAA", "BBB"], interval="5m")


@pytest.fixture
def yahoo(monkeypatch):
    """A pretend Yahoo and a history with one scan, on 21 December. It is Sunday, 27 December."""
    import json

    from market_screener import storage
    from market_screener.diagnostics import NEW_YORK
    from market_screener.settings import data_directory
    from test_movers import result, row

    at = datetime(2026, 12, 21, 8, 30, tzinfo=NEW_YORK)
    scan_result = result(row("AAA", 10.0, premarket_time=at, quote_type="EQUITY"), at=at)
    storage.save_scan(scan_result)
    folder = data_directory() / "scans"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"symbol": s, "name": f"{s} Inc.", "quote_type": kind} for s, kind in (("AAA", "EQUITY"), ("FUND", "ETF"))]
    (folder / "scan-20261221-133000.json").write_text(json.dumps({"rows": rows}), "utf-8")
    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 27, 12, tzinfo=NEW_YORK))
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-24"))

    class Yahoo:
        asked, lacking = [], set()

    fake = Yahoo()
    fake.asked, fake.lacking = [], set()
    days = ("2026-12-22", "2026-12-23", "2026-12-24")

    def daily_prices(symbols, first, last):
        fake.asked.append((sorted(symbols), first, last))
        return {s: daily(opened=10.0, splits={"2026-12-01": 2.0}) for s in symbols if s not in fake.lacking}

    def minute_prices(symbols, first, last):
        parts = [minutes({"09:10": 11.0 if day != "2026-12-23" else 10.1}, opened=10.0) for day in days]
        shifted = [m.set_axis(m.index + (pd.Timestamp(day) - pd.Timestamp(DAY))) for m, day in zip(parts, days)]
        return {s: pd.concat(shifted) for s in symbols if f"5m {s}" not in fake.lacking}

    monkeypatch.setattr(rebuild, "daily_prices", daily_prices)
    monkeypatch.setattr(rebuild, "minute_prices", minute_prices)
    return fake


def test_only_finished_missed_mornings_are_filled_in(yahoo):
    import outcomes

    # 21 December has a scan.
    assert rebuild.fill() == {"2026-12-22": 1, "2026-12-24": 1}  # SPY is a control, never a mover
    assert yahoo.asked == [(["AAA", "SPY"], "2026-12-22", "2026-12-24")]  # shares only, and the control
    assert outcomes.rebuilt_days() == {"2026-12-22", "2026-12-24"} == set(outcomes.rebuilt_filters())
    assert outcomes.rebuilt_filters()["2026-12-22"] == {
        "minimum_gap": 5.0, "maximum_candidates": 20, "minimum_price": 1.0, "minimum_average_volume": 100_000, "freshness_minutes": 5}
    assert {(r["day"], r["symbol"], r["name"]) for r in outcomes.rows() if r["rebuilt"]} >= {("2026-12-22", "AAA", "AAA Inc.")}


def test_a_rebuild_waits_until_the_day_is_over(yahoo, monkeypatch):
    """Yahoo changes old prices for a split of today before it lists the split, and quiet stocks have no row for today yet."""
    from market_screener.diagnostics import NEW_YORK

    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 28, 15, 59, tzinfo=NEW_YORK))
    with pytest.raises(RuntimeError, match="after the close"):
        rebuild.fill()
    assert yahoo.asked == []
    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 24, 16, 30, tzinfo=NEW_YORK))  # the last finished day
    assert rebuild.fill()


def test_missed_mornings_are_caught_up_without_being_asked(yahoo, monkeypatch):
    """By the scheduled run, after the close. A morning that keeps being refused must not cost 11,000 requests every day."""
    monkeypatch.setattr(rebuild, "CATCH_UP", 2)
    assert rebuild.catch_up() == {"2026-12-24": 1}  # of the last two trading days, the 23rd has no movers
    assert yahoo.asked[-1][1:] == ("2026-12-23", "2026-12-24")
    assert rebuild.gaps() == ["2026-12-22", "2026-12-23"]


def test_nothing_is_caught_up_before_the_day_is_over_or_when_nothing_is_missing(yahoo, monkeypatch):
    from market_screener.diagnostics import NEW_YORK

    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 28, 9, 50, tzinfo=NEW_YORK))
    assert rebuild.catch_up() == {} and yahoo.asked == []
    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 27, 12, tzinfo=NEW_YORK))
    monkeypatch.setattr(rebuild, "gaps", lambda: [])
    assert rebuild.catch_up() == {} and yahoo.asked == []


def test_a_morning_without_movers_is_never_saved(yahoo):
    """Every real morning had at least 16. None at all means that something is wrong, whatever the checks say."""
    import outcomes

    assert "2026-12-23" not in rebuild.fill()  # AAA was up 1% that day
    assert "2026-12-23" not in outcomes.rebuilt_days() and rebuild.gaps() == ["2026-12-23"]
    assert rebuild.fill() == {} and yahoo.asked[1][1:] == ("2026-12-23", "2026-12-23")  # only that one again


def test_mornings_before_the_first_scan_are_filled_in_only_when_asked(yahoo, monkeypatch):
    """The first scan was on 21 December. Yahoo may have prices from weeks before."""
    monkeypatch.setattr(rebuild, "KEPT_DAYS", 11)  # from 16 December
    assert rebuild.gaps() == ["2026-12-22", "2026-12-23", "2026-12-24"]
    assert rebuild.gaps(earlier=True) == ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-22", "2026-12-23", "2026-12-24"]
    rebuild.fill()
    assert yahoo.asked[-1][1] == "2026-12-22"
    rebuild.fill(rebuild.gaps(earlier=True))
    assert yahoo.asked[-1][1] == "2026-12-16"


def test_mornings_yahoo_no_longer_keeps_are_left_alone(yahoo, monkeypatch):
    monkeypatch.setattr(rebuild, "KEPT_DAYS", 4)
    assert list(rebuild.fill()) == ["2026-12-24"]


def test_a_morning_with_a_hole_in_it_is_left_for_later(yahoo, monkeypatch):
    """Every stock arrived, but AAA without its prices of 22 December. That morning must stay open."""
    import outcomes

    whole = rebuild.minute_prices

    def holed(symbols, first, last):
        found = whole(symbols, first, last)
        found["AAA"] = found["AAA"][found["AAA"].index.normalize() != pd.Timestamp("2026-12-22")]
        return found

    monkeypatch.setattr(rebuild, "minute_prices", holed)
    assert rebuild.fill() == {"2026-12-24": 1}
    assert "2026-12-22" not in outcomes.rebuilt_days() and "2026-12-22" in rebuild.gaps()
    monkeypatch.setattr(rebuild, "minute_prices", whole)
    assert rebuild.fill() == {"2026-12-22": 1}


@pytest.mark.parametrize("missing", [
    ("04:00", "09:29"),  # only the opening price
    ("08:30", "09:29"),  # prices end before the scan: none of them is fresh
    ("09:00", "09:29"),  # the last one is 15 minutes old, and the scan takes 5
])
def test_a_morning_without_its_premarket_prices_is_left_for_later(yahoo, monkeypatch, missing):
    import outcomes

    complete = rebuild.minute_prices

    def cut(symbols, first, last):
        found = complete(symbols, first, last)
        for s, df in found.items():
            early = df.iloc[[0, 0]].set_axis(pd.DatetimeIndex(["2026-12-22 08:00", "2026-12-22 08:55"]))
            df = pd.concat([early, df])
            gone = (df.index.normalize() == pd.Timestamp("2026-12-22")) & (df.index.time >= pd.Timestamp(missing[0]).time())
            found[s] = df[~(gone & (df.index.time <= pd.Timestamp(missing[1]).time()))]
        return found

    monkeypatch.setattr(rebuild, "minute_prices", cut)
    monkeypatch.setattr(rebuild, "scan", spy := Spy(rebuild.scan))
    assert rebuild.fill() == {"2026-12-24": 1}
    assert "2026-12-22" not in outcomes.rebuilt_days() and "2026-12-22" in rebuild.gaps()
    assert "2026-12-22" not in spy.listed  # refused by the check itself, before any mover was looked for
    monkeypatch.setattr(rebuild, "minute_prices", complete)
    assert rebuild.fill() == {"2026-12-22": 1}


class Spy:
    """Notes the mornings whose movers were listed. The check of a morning also scans, but without a minimum gap."""

    def __init__(self, real):
        self.real, self.listed = real, set()

    def __call__(self, at, daily, minutes, limits):
        if limits["minimum_gap"]:
            self.listed.add(f"{at:%Y-%m-%d}")
        return self.real(at, daily, minutes, limits)


@pytest.mark.parametrize("damage, saved", [
    (lambda d: d.drop(pd.Timestamp("2026-12-21")), {"2026-12-24": 1}),  # the close every gap is measured from
    (lambda d: d.drop(pd.Timestamp("2026-12-22")), {"2026-12-24": 1}),  # the open both price series must agree about
    (lambda d: d.assign(Volume=d["Volume"].where(d.index >= "2026-12-22")), {}),  # the volume every stock is judged by
    (lambda d: d[d.index >= "2026-10-01"], {}),  # too few days for that volume: 57 before 22 December
])
def test_a_morning_with_incomplete_daily_prices_is_left_for_later(yahoo, monkeypatch, damage, saved):
    import outcomes

    complete = rebuild.daily_prices
    monkeypatch.setattr(rebuild, "daily_prices", lambda *a: {s: damage(df) for s, df in complete(*a).items()})
    monkeypatch.setattr(rebuild, "scan", spy := Spy(rebuild.scan))
    assert rebuild.fill() == saved
    assert "2026-12-22" not in outcomes.rebuilt_days() and "2026-12-22" not in spy.listed
    monkeypatch.setattr(rebuild, "daily_prices", complete)
    assert saved | rebuild.fill() == {"2026-12-22": 1, "2026-12-24": 1}


@pytest.fixture
def market(monkeypatch):
    """The busiest stocks and 70 quieter ones, all complete. The last finished day is 24 December."""
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-24"))
    d = {f"S{i}": daily(volume=1e6 - i) for i in range(rebuild.BUSIEST + 70)}
    return d, {s: minutes({"09:10": 11.0}) for s in d}


@pytest.mark.parametrize("damage", [
    lambda d: d.drop(pd.Timestamp(BEFORE)),
    lambda d: d.drop(pd.Timestamp(DAY)),
    lambda d: d[d.index <= DAY],  # a split after it would go unseen
    lambda d: d.drop(pd.Timestamp("2026-12-23")),  # and so would one on a day in between
    lambda d: unpriced(d, BEFORE),
    lambda d: unpriced(d, DAY),
    lambda d: d.assign(Volume=d["Volume"].where(d.index >= DAY)),
])
def test_daily_prices_missing_for_some_stocks_count_too(market, damage):
    """The busiest stocks can be fine while a part of the rest is not. Really at least 98.6% of all stocks are complete."""
    d, m = market
    assert rebuild.whole(DAY, d, m)
    few = {s: damage(df) if i >= len(d) - 3 else df for i, (s, df) in enumerate(d.items())}
    many = {s: damage(df) if i >= len(d) - 10 else df for i, (s, df) in enumerate(d.items())}
    assert rebuild.whole(DAY, few, m) and not rebuild.whole(DAY, many, m)


def test_a_day_without_trades_in_between_is_not_a_missing_day(market):
    d, m = market
    assert rebuild.whole(DAY, {s: unpriced(df, "2026-12-23") for s, df in d.items()}, m)


@pytest.mark.parametrize("missing", [BEFORE, "2026-12-23"])
def test_a_likely_mover_with_a_missing_day_keeps_the_morning_open(yahoo, monkeypatch, missing):
    """AAA is up 10%. A split may hide in the missing day, so its price and volume that morning are not known."""
    complete = rebuild.daily_prices
    more = [f"S{i}" for i in range(40)]
    monkeypatch.setattr(rebuild, "shares", lambda: {s: s for s in ("AAA", *more)})

    def daily_prices(symbols, *a):
        return {s: df.drop(pd.Timestamp(missing)) if s == "AAA" else df for s, df in complete(symbols, *a).items()}

    monkeypatch.setattr(rebuild, "daily_prices", daily_prices)
    assert "2026-12-22" not in rebuild.fill()
    monkeypatch.setattr(rebuild, "daily_prices", complete)
    assert rebuild.fill()["2026-12-22"] == 20


def test_a_missing_day_of_a_stock_that_hardly_moved_does_not_matter(market):
    d, m = market
    d["S99"] = d["S99"].drop(pd.Timestamp("2026-12-23"))
    limits = {**LIMITS, "minimum_gap": 5.0}
    assert rebuild.unsure(AT, d, m, limits, set(d)) == ["S99"]  # up 10%
    m["S99"] = minutes({"09:10": 10.2})
    assert rebuild.unsure(AT, d, m, limits, set(d)) == []
    d["S98"] = d["S98"].loc[DAY:]  # listed that day: nothing is missing
    assert rebuild.unsure(AT, d, m, limits, set(d)) == []


def test_prices_that_end_early_are_fine_only_for_a_stock_that_left_the_exchange(market):
    d, m = market
    d["S99"] = d["S99"].loc[:"2026-12-23"]
    assert rebuild.unsure(AT, d, m, LIMITS, set(d)) == ["S99"]
    assert rebuild.unsure(AT, d, m, LIMITS, set(d) - {"S99"}) == []


def test_an_unexplained_difference_between_the_price_series_keeps_the_morning_open(market):
    d, m = market
    m["S99"] = minutes({"09:10": 22.0}, opened=22.0)
    assert rebuild.unsure(AT, d, m, LIMITS, set(d)) == ["S99"]
    m["S99"] = minutes({"09:10": 10.1}, opened=22.0)  # a gap of 1% means nothing when the scales differ
    assert rebuild.unsure(AT, d, m, LIMITS, set(d)) == ["S99"]
    m["S99"] = minutes({}, opened=22.0)  # without a premarket price it was no mover in any case
    assert rebuild.unsure(AT, d, m, LIMITS, set(d)) == []


def test_a_morning_that_stays_open_says_why(yahoo, monkeypatch, capsys):
    complete = rebuild.daily_prices
    monkeypatch.setattr(rebuild, "daily_prices", lambda *a: {s: df.drop(pd.Timestamp("2026-12-23")) if s == "AAA" else df for s, df in complete(*a).items()})
    monkeypatch.setattr(rebuild, "whole", lambda *a: True)
    rebuild.fill()
    said = capsys.readouterr().out
    assert "2026-12-22" in said and "AAA" in said and "later" in said
    monkeypatch.setattr(rebuild, "daily_prices", complete)
    monkeypatch.setattr(rebuild, "whole", lambda *a: False)
    rebuild.fill()
    assert "2026-12-22: not rebuilt, because Yahoo's prices of that morning look incomplete" in capsys.readouterr().out


def test_a_stock_listed_later_does_not_upset_the_order_of_the_busiest(market):
    d, m = market
    d["NEW"], m["NEW"] = daily().loc["2026-12-23":], minutes({})
    quiet = {s: minutes({}) if i >= rebuild.BUSIEST else bars for i, (s, bars) in enumerate(m.items())}
    for seed in range(20):
        order = random.Random(seed).sample(list(quiet), len(quiet))
        assert rebuild.whole(DAY, d, {s: quiet[s] for s in order})


def test_a_missing_last_bar_is_noticed(market):
    """Prices until 09:10 are fresh enough for a scan, but then for hardly any stock is it the last price before 09:15."""
    d, m = market
    assert not rebuild.whole(DAY, d, {s: minutes({"09:05": 11.0}) for s in m})


def test_prices_without_a_single_split_are_refused(yahoo, monkeypatch):
    """In three months, hundreds of stocks split. Without them every later split would be missed."""
    monkeypatch.setattr(rebuild, "daily_prices", lambda symbols, *a: {s: daily(opened=10.0) for s in symbols})
    with pytest.raises(ConnectionError, match="splits"):
        rebuild.fill()
    with pytest.raises(KeyError):  # nor is a missing column taken for "no splits"
        seen(daily().drop(columns="Stock Splits"))


def test_quiet_stocks_may_lack_premarket_trades(market):
    """Only about half of all stocks trade before the open. The busiest ones always do, and they show whether prices are there."""
    d, _ = market
    traded, untraded = minutes({"09:10": 11.0}), minutes({})
    m = {s: traded if i < rebuild.BUSIEST else untraded for i, s in enumerate(d)}
    assert rebuild.whole(DAY, d, m)
    few = {**m, **{s: untraded for s in list(d)[: rebuild.BUSIEST // 5]}}
    assert not rebuild.whole(DAY, d, few)
    assert not rebuild.whole(DAY, d, {s: untraded for s in d})
    lost = {s: bars if bars is traded else bars.iloc[:0] for s, bars in m.items()}
    assert not rebuild.whole(DAY, d, lost)  # the quiet ones traded that day, so at least an opening price must be there


@pytest.mark.parametrize("lacking", [{"SPY"}, {"5m SPY"}, {"AAA"}, {"5m AAA"}])
def test_an_incomplete_download_fills_in_nothing(yahoo, lacking):
    import outcomes

    yahoo.lacking = lacking
    with pytest.raises(ConnectionError):
        rebuild.fill()
    assert outcomes.rebuilt_days() == set()


def test_prices_as_they_were_on_each_day():
    """Later splits undone, but not one that the daily prices never got: that would change prices that are right already."""
    days = pd.bdate_range("2026-11-02", periods=6)
    daily = pd.DataFrame({"Open": 40.0, "Close": 40.0, "Stock Splits": [0, 0, 0.05, 0, 2.0, 0]}, days)
    assert rebuild.later_splits(daily).tolist() == pytest.approx([0.1, 0.1, 2, 2, 1, 1])
    missing = pd.DataFrame({"Open": [2.0, 2, 40, 40, 40, 40], "Close": [2.0, 2, 40, 40, 40, 40], "Stock Splits": [0, 0, 0.05, 0, 0, 0]}, days)
    assert rebuild.later_splits(missing).tolist() == [1] * 6
