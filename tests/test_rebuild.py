"""Rebuilding scans that never ran. Never goes online."""

import random
import sys
from datetime import datetime
from pathlib import Path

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


def test_every_stock_a_scan_could_list_is_downloaded():
    """Splits on every day around the scan, up and down, against the average the scan itself works out. Trading stops that
    day, so a later average cannot hide a wrong one."""
    days = retrivingStock.sessions("2026-12-17", "2026-12-24")
    checked = 0
    for ratio in (0.02, 0.5, 3.0):
        for split in days:
            for before, day in zip(days, days[1:]):
                d = daily(volume=100_000, splits={f"{split:%Y-%m-%d}": ratio})
                d.loc[day:, "Volume"] = 0.0
                m = pd.DataFrame({"Open": [11.0], "Close": [11.0]}, index=pd.DatetimeIndex([f"{day:%Y-%m-%d} 09:10"]))
                for table in (d, d.drop(day)):  # also a day without a single regular trade
                    q = rebuild.quote("AAA", day + pd.Timedelta(hours=9, minutes=15), table, m, before)
                    assert rebuild.liquid({"AAA": table}, q["volume"] * 0.999) == ["AAA"], (ratio, split, day)
                    checked += 1
    assert checked == 3 * 6 * 5 * 2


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
    assert outcomes.rebuilt_days() == {"2026-12-22", "2026-12-24"}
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


def test_a_morning_without_movers_is_never_saved(yahoo):
    """Every real morning had at least 16. None at all means that something is wrong, whatever the checks say."""
    import outcomes

    assert "2026-12-23" not in rebuild.fill()  # AAA was up 1% that day
    assert "2026-12-23" not in outcomes.rebuilt_days() and rebuild.gaps() == ["2026-12-23"]
    assert rebuild.fill() == {} and yahoo.asked[1][1:] == ("2026-12-23", "2026-12-23")  # only that one again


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
