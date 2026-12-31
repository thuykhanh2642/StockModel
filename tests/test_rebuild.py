"""Rebuilding scans that never ran. Never goes online."""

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


def test_prices_that_disagree_about_the_open_are_not_used():
    assert seen(m=minutes({"09:10": 22.0}, opened=22.0)) is None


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
    with pytest.raises(ConnectionError, match="1 of 2"):
        rebuild.download(["AAA", "BBB"], interval="5m")


@pytest.fixture
def yahoo(monkeypatch):
    """A pretend Yahoo and a history with one scan, on 21 December. It is midday on 28 December."""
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
    monkeypatch.setattr(movers, "new_york_now", lambda: datetime(2026, 12, 28, 12, tzinfo=NEW_YORK))
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: pd.Timestamp("2026-12-24"))

    class Yahoo:
        asked, lacking = [], set()

    fake = Yahoo()
    fake.asked, fake.lacking = [], set()
    days = ("2026-12-22", "2026-12-23", "2026-12-24")

    def daily_prices(symbols, first, last):
        fake.asked.append((sorted(symbols), first, last))
        return {s: daily(opened=10.0) for s in symbols if s not in fake.lacking}

    def minute_prices(symbols, first, last):
        parts = [minutes({"09:10": 11.0 if day != "2026-12-23" else 10.1}, opened=10.0) for day in days]
        shifted = [m.set_axis(m.index + (pd.Timestamp(day) - pd.Timestamp(DAY))) for m, day in zip(parts, days)]
        return {s: pd.concat(shifted) for s in symbols if f"5m {s}" not in fake.lacking}

    monkeypatch.setattr(rebuild, "daily_prices", daily_prices)
    monkeypatch.setattr(rebuild, "minute_prices", minute_prices)
    return fake


def test_only_finished_missed_mornings_are_filled_in(yahoo):
    import outcomes

    # 21 December has a scan, and 28 December is not over yet.
    assert rebuild.fill() == {"2026-12-22": 1, "2026-12-23": 0, "2026-12-24": 1}  # SPY is a control, never a mover
    assert yahoo.asked == [(["AAA", "SPY"], "2026-12-22", "2026-12-24")]  # shares only, and the control
    assert outcomes.rebuilt_days() == {"2026-12-22", "2026-12-23", "2026-12-24"}
    assert {(r["day"], r["symbol"], r["name"]) for r in outcomes.rows() if r["rebuilt"]} >= {("2026-12-22", "AAA", "AAA Inc.")}
    assert rebuild.fill() == {} and len(yahoo.asked) == 1


def test_mornings_yahoo_no_longer_keeps_are_left_alone(yahoo, monkeypatch):
    monkeypatch.setattr(rebuild, "KEPT_DAYS", 5)
    assert list(rebuild.fill()) == ["2026-12-23", "2026-12-24"]


def test_a_morning_with_a_hole_in_it_is_left_for_later(yahoo, monkeypatch):
    """Every stock arrived, but AAA without its prices of 22 December. That morning must stay open."""
    import outcomes

    whole = rebuild.minute_prices

    def holed(symbols, first, last):
        found = whole(symbols, first, last)
        found["AAA"] = found["AAA"][found["AAA"].index.normalize() != pd.Timestamp("2026-12-22")]
        return found

    monkeypatch.setattr(rebuild, "minute_prices", holed)
    assert rebuild.fill() == {"2026-12-23": 0, "2026-12-24": 1}
    assert outcomes.rebuilt_days() == {"2026-12-23", "2026-12-24"} and rebuild.gaps() == ["2026-12-22"]
    monkeypatch.setattr(rebuild, "minute_prices", whole)
    assert rebuild.fill() == {"2026-12-22": 1}


@pytest.mark.parametrize("lacking", [{"SPY"}, {"5m SPY"}, {"AAA"}, {"5m AAA"}])
def test_an_incomplete_download_fills_in_nothing(yahoo, lacking):
    import outcomes

    yahoo.lacking = lacking
    with pytest.raises(ConnectionError):
        rebuild.fill()
    assert outcomes.rebuilt_days() == set()
