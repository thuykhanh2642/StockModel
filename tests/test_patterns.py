"""Breakdowns of what movers did. Works on a temporary data folder and never goes online."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import intraday  # noqa: E402
import outcomes  # noqa: E402
import patterns  # noqa: E402
import ranges  # noqa: E402
from test_movers import client  # noqa: E402, F401
from test_outcomes import rebuilt  # noqa: E402

DAYS = [f"2026-11-{d:02d}" for d in range(1, 31)]


def row(day="2026-11-03", gap=10.0, price=3.0, close=1.0, **more):
    return {"day": day, "symbol": "AAA", "gap": gap, "price": price, "open": 0.0, "close": close, "next": None, "week": None,
            "news": "rebuilt", "category": None, "rebuilt": True, **more}


# ---------- the middle and its range ----------

def test_the_range_contains_the_middle_and_shrinks_with_more_days():
    rng = np.random.default_rng(1)
    few, many = ((rng.normal(-3, 5, n * 20), np.repeat(np.arange(n), 20)) for n in (8, 200))
    (m1, a1, b1), (m2, a2, b2) = ranges.middle(*few), ranges.middle(*many)
    assert a1 < m1 < b1 and a2 < m2 < b2
    assert m2 == pytest.approx(np.median(many[0])) and b2 - a2 < (b1 - a1) / 2


def test_few_days_widen_the_range():
    """By Student's t: 2.365 instead of 1.960 for 8 days, and the usual correction of n / (n - 1)."""
    drawn = np.linspace(-1, 1, 2001)
    low, high = ranges.spread(0.0, drawn, 8)
    assert (low, high) == pytest.approx((-0.95 * 2.3646 / 1.96 * (8 / 7) ** 0.5, 0.95 * 2.3646 / 1.96 * (8 / 7) ** 0.5), abs=0.002)
    assert ranges.spread(0.0, drawn, 5000) == pytest.approx((-0.95, 0.95), abs=0.002)


def test_movers_of_one_day_count_as_one_observation():
    """Twenty copies of every mover say nothing new, so the range must not shrink."""
    rng = np.random.default_rng(2)
    values, days = rng.normal(0, 5, 30), np.arange(30)
    _, a, b = ranges.middle(values, days)
    _, c, d = ranges.middle(np.repeat(values, 20), np.repeat(days, 20))
    assert d - c == pytest.approx(b - a, rel=0.15)


def test_the_range_holds_the_truth_about_as_often_as_it_says():
    """400 made-up histories of 30 days with a shared move per day. 95% is the aim, and a few percent less is known of this method."""
    rng, hits = np.random.default_rng(3), 0
    for _ in range(400):
        days = np.repeat(np.arange(30), 12)
        values = rng.normal(0, 4, 30)[days] + rng.normal(0, 6, len(days))
        _, low, high = ranges.middle(values, days, draws=400)
        hits += low <= 0 <= high
    assert 0.90 <= hits / 400 <= 0.98


def test_five_day_results_overlap_and_need_a_wider_range():
    """Movers of neighbouring days share four of their five days. Drawn day by day, the range is far too narrow."""
    rng, hits, naive = np.random.default_rng(5), 0, 0
    for _ in range(300):
        daily = rng.normal(0, 2, 45)
        week = np.convolve(daily, np.ones(5), "valid")  # one five-day move from each of 41 days on
        days = np.repeat(np.arange(41), 10)
        values = week[days] + rng.normal(0, 5, len(days))
        _, low, high = ranges.middle(values, days, draws=300, block=5)
        hits += low <= 0 <= high
        _, low, high = ranges.middle(values, days, draws=300)
        naive += low <= 0 <= high
    assert naive / 300 < 0.75 and hits / 300 >= 0.82


def test_a_range_over_blocks_needs_enough_blocks():
    values, days = np.arange(24.0), np.arange(24)
    assert ranges.middle(values, days, block=5)[1:] == (None, None)
    assert None not in ranges.middle(np.arange(25.0), np.arange(25), block=5)


def test_five_day_results_use_blocks(monkeypatch):
    seen = []
    monkeypatch.setattr(patterns, "middle", lambda values, days, block=1: seen.append(block) or (0.0, None, None))
    for until in ("open", "close", "next", "week"):
        patterns.summary("x", [row(open=1.0, next=1.0, week=1.0)], until)
    assert seen == [1, 1, 2, 5]


def test_the_same_question_gets_the_same_answer():
    values, days = np.arange(60.0), np.repeat(np.arange(12), 5)
    assert ranges.middle(values, days) == ranges.middle(values, days)


def test_the_middle_of_every_draw_is_the_true_middle():
    """Of an even number of values the middle lies between two of them. Written out value by value and compared."""
    rng = np.random.default_rng(4)
    for _ in range(50):
        days, count = int(rng.integers(2, 6)), int(rng.integers(2, 12))
        values, which = rng.normal(0, 10, count).round(1), rng.integers(0, days, count)
        drawn = rng.integers(0, 4, (20, days))
        drawn = drawn[drawn[:, which].sum(1) > 0]
        assert ranges.middles(values, which, drawn) == pytest.approx([np.median(np.repeat(values, d[which])) for d in drawn])
    assert ranges.middles([1.0, 3.0], [0, 0], np.array([[1]])) == [2.0]


def test_too_few_days_have_no_range():
    assert ranges.middle([1.0, 2.0, 3.0], [1, 1, 2]) == (2.0, None, None)
    assert ranges.middle([], []) == (None, None, None)


# ---------- the groups ----------

@pytest.mark.parametrize("price, name", [(1.0, "Under $2"), (1.99, "Under $2"), (2.0, "$2 to $5"), (5.0, "$5 to $10"), (10.0, "$10 to $25"), (25.0, "$25 and up")])
def test_price_groups(price, name):
    (group,) = [g for g in patterns.breakdown([row(price=price)], "price", "close") if g["movers"]]
    assert group["name"] == name


@pytest.mark.parametrize("gap, name", [(5.0, "5% to 10%"), (-9.99, "5% to 10%"), (10.0, "10% to 20%"), (-20.0, "20% to 50%"), (50.0, "50% and up"), (-80.0, "50% and up")])
def test_gap_size_is_the_same_up_and_down(gap, name):
    (group,) = [g for g in patterns.breakdown([row(gap=gap)], "size", "close") if g["movers"]]
    assert group["name"] == name


def test_every_mover_is_in_exactly_one_group():
    rng = np.random.default_rng(4)
    rows = [row(day=DAYS[i % 30], gap=float(g), price=float(p), market=float(m)) for i, (g, p, m) in enumerate(zip(
        rng.choice([-1, 1], 300) * rng.uniform(5, 300, 300), rng.uniform(1, 900, 300), rng.normal(0, 1, 300)))]
    for by in patterns.BY:
        assert sum(g["movers"] for g in patterns.breakdown(rows, by, "close")) == (0 if by == "news" else 300), by


def test_a_group_says_how_many_rose_and_leaves_out_what_is_not_known():
    rows = [row(day=d, close=c) for d, c in zip(DAYS, [1.0, 2.0, -1.0, None, 0.0])]
    (group,) = [g for g in patterns.breakdown(rows, "direction", "close") if g["movers"]]
    assert (group["movers"], group["days"], group["rose"], group["move"]) == (4, 4, 0.5, 0.5)


def test_news_groups_only_hold_movers_that_were_written_up():
    rows = [row(news="event", category="earnings")] * 5 + [row(news="event", category="legal"), row(news="event", category=None)]
    rows += [row(news="none"), row(news="unknown"), row()]
    groups = {g["name"]: g["movers"] for g in patterns.breakdown(rows, "news", "close") if g["movers"]}
    assert list(groups.items()) == [("Earnings", 5), ("Other events", 2), ("No event found", 1)]  # rare kinds say nothing alone


def test_the_market_of_the_day_comes_from_spy():
    rows = [row(market=0.4), row(market=-0.2), row(market=None)]
    assert {g["name"]: g["movers"] for g in patterns.breakdown(rows, "market", "close")} == {"Market rose": 1, "Market fell": 1}


# ---------- the page ----------

@pytest.fixture
def two_days(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(patterns, "rows", lambda: [
        row(day="2026-11-03", gap=12.0, close=-4.0, week=-9.0), row(day="2026-11-04", gap=-12.0, close=2.0), row(day="2026-11-04", gap=30.0, close=5.0, rebuilt=False, news="none")])
    return client


def test_the_page_filters(two_days):
    def movers_in(**query):
        reply = two_days.get("/api/patterns", params=query).json()
        return sum(g["movers"] for g in reply["groups"]), reply["days"]

    assert movers_in(by="size") == (3, 2)
    assert movers_in(by="size", direction="up") == (2, 2)
    assert movers_in(by="size", direction="down") == (1, 1)
    assert movers_in(by="size", rebuilt=False) == (1, 1)
    assert movers_in(by="price", until="week") == (1, 1)


@pytest.mark.parametrize("query, without", [
    ({"by": "size"}, 0), ({"by": "news"}, 2), ({"by": "news", "direction": "up"}, 1), ({"by": "market"}, 3), ({"by": "news", "until": "week"}, 1)])
def test_the_page_says_how_many_movers_are_in_no_group(two_days, query, without):
    """Two of the three were rebuilt, so they have no news. Only movers whose outcome is known count."""
    reply = two_days.get("/api/patterns", params=query).json()
    assert reply["without"] == without == reply["all"]["movers"] - sum(g["movers"] for g in reply["groups"])


@pytest.mark.parametrize("query", [{"by": "luck"}, {"until": "2030"}, {"direction": "sideways"}])
def test_a_question_it_does_not_know_is_refused(two_days, query):
    assert two_days.get("/api/patterns", params=query).status_code == 422


def test_rows_join_the_outcome_and_the_market(client, monkeypatch):  # noqa: F811
    outcomes.save_rebuilt("2026-11-03", [rebuilt("AAA", 12.0, "2026-11-03")])
    monkeypatch.setattr(intraday, "saved", lambda: {("2026-11-03", "SPY"): [[0, 600, 601, 599, 600, 1], [385, 600, 606, 600, 606, 1]]})
    (found,) = patterns.rows()
    assert found["symbol"] == "AAA" and found["market"] == pytest.approx(1.0)
