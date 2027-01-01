"""What followed gaps like a mover's."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

import gap_history  # noqa: E402
import patterns  # noqa: E402
from test_movers import client, result, row  # noqa: E402, F401

from market_screener import storage  # noqa: E402


@pytest.fixture(autouse=True)
def fresh():
    gap_history.groups.cache_clear()
    yield
    gap_history.groups.cache_clear()


def test_the_table_has_every_kind_of_gap_once():
    groups = gap_history.groups()
    assert set(groups) == {(p, s, w) for p in patterns.PRICES for s in patterns.SIZES for w in ("up", "down")}
    for g in groups.values():
        assert 0 <= g["rose"] <= 1 and g["days"] <= g["movers"] and (g["low"] is None or g["low"] <= g["middle"] <= g["high"])
    assert sum(g["movers"] for g in groups.values()) > 40_000


@pytest.mark.parametrize("price, gap, group", [
    (1.99, 50.0, ("Under $2", "50% and up", "up")), (2.0, -49.9, ("$2 to $5", "20% to 50%", "down")), (300.0, 5.0, ("$25 and up", "5% to 10%", "up"))])
def test_a_mover_finds_its_group(price, gap, group):
    found = gap_history.like(price, gap)
    assert (found["price"], found["size"], found["way"]) == group and found["first"] == "2016-02-01"


def test_a_group_says_how_it_was_in_the_years_before_if_there_were_enough_cases():
    groups = gap_history.groups().values()
    assert {g["before"]["first"] for g in groups if g["before"]} == {"2007-02-01"}
    assert all(g["before"]["movers"] >= gap_history.FEWEST for g in groups if g["before"])
    assert gap_history.like(3.0, 12.0)["before"]["movers"] > 500 and gap_history.like(1.5, 60.0)["before"] is None


@pytest.mark.parametrize("price, gap", [(None, 10.0), (3.0, None), (3.0, 4.9), (0.99, 30.0), (15.0, -60.0), (30.0, 60.0)])  # the last two: 20 and 80 cases in ten years
def test_without_enough_cases_nothing_is_said(price, gap):
    assert gap_history.like(price, gap) is None


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"groups": [{"price": "Under $2"}]})])
def test_the_page_works_without_the_table(client, monkeypatch, tmp_path, content):  # noqa: F811
    file = tmp_path / "gone.json"
    if content is not None:
        file.write_text(content, "utf-8")
    monkeypatch.setattr(gap_history, "FILE", file)
    storage.save_scan(result(row("AAA", 25.0, premarket_price=3.0)))
    (mover,) = client.get("/api/movers").json()["scan"]["movers"]
    assert mover["history"] is None


def test_a_mover_on_the_page_has_its_history_unless_its_gap_is_in_doubt(client):  # noqa: F811
    storage.save_scan(result(row("AAA", 25.0, premarket_price=3.0), row("BAD", 900.0, premarket_price=3.0, yahoo_change_pct=0.5)))
    shown = {m["symbol"]: m for m in client.get("/api/movers").json()["scan"]["movers"]}
    assert shown["AAA"]["history"]["size"] == "20% to 50%" and shown["BAD"]["doubt"] is not None and shown["BAD"]["history"] is None
