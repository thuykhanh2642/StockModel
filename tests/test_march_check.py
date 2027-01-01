"""The check of March 2027 must not run on days that are missing or half there. Made-up days; no score is worked out."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "research")]

import march  # noqa: E402
import retrivingStock  # noqa: E402

DAYS = [f"{d:%Y-%m-%d}" for d in retrivingStock.sessions("2027-01-04", "2027-03-31")]
MOVERS = [{"day": d, "symbol": f"S{n}"} for d in DAYS for n in range(20)]
FIVE = {(m["day"], m["symbol"]) for m in MOVERS}
ALL_DAY = [[0, 1, 1, 1, 1, 1], [385, 1, 1, 1, 1, 1]]


def test_the_days_of_the_rules_are_the_ones_it_finds():
    chosen, fix, lost = march.pick(DAYS, {}, 40, set())
    assert (chosen[0], chosen[-1], len(chosen), fix, lost) == ("2027-01-04", "2027-03-02", 40, [], [])
    assert march.over(chosen, pd.Timestamp("2027-03-09")) and not march.over(chosen, pd.Timestamp("2027-03-08"))


def test_a_day_without_movers_or_five_minute_prices_is_a_fault():
    day, other = DAYS[3], DAYS[7]
    wrong = march.faults(DAYS, [m for m in MOVERS if m["day"] != day], {k for k in FIVE if k[0] != other})
    assert wrong == {
        day: ("no movers saved", "python rebuild.py"), other: ("5-minute prices of the whole day for 0 of 20 movers", "python intraday.py")}


def test_one_mover_without_five_minute_prices_is_normal_but_three_are_not():
    day = DAYS[3]
    assert march.faults(DAYS, MOVERS, FIVE - {(day, "S0")}) == {}
    assert set(march.faults(DAYS, MOVERS, FIVE - {(day, "S0"), (day, "S1"), (day, "S2")})) == {day}


def test_a_scan_that_failed_in_part_or_had_other_filters_cannot_be_repaired():
    scans = {1: {"failed_batches": 0, "batches": 40, "filters": march.FILTERS}, 2: {"failed_batches": 9, "batches": 40, "filters": march.FILTERS},
             3: {"failed_batches": 0, "batches": 40, "filters": {**march.FILTERS, "minimum_gap": 20}}}
    by_scan = {DAYS[0]: 1, DAYS[1]: 2, DAYS[2]: 3}  # the other days were rebuilt
    wrong = march.faults(DAYS, [{**m, "scan_id": by_scan.get(m["day"])} for m in MOVERS], FIVE, scans)
    assert wrong == {DAYS[1]: ("9 of 40 parts of its scan failed", None), DAYS[2]: ("its scan had other filters", None)}


def test_a_tenth_of_a_scan_may_fail_and_no_more():
    """0.1 times 40 is a little under 4 for a computer."""
    for batches in range(10, 101, 10):
        scans = {n: {"failed_batches": batches // 10 + n, "batches": batches, "filters": march.FILTERS} for n in (0, 1)}
        wrong = march.faults(DAYS[:2], [{**m, "scan_id": DAYS.index(m["day"])} for m in MOVERS if m["day"] in DAYS[:2]], FIVE, scans)
        assert list(wrong) == [DAYS[1]], batches


def test_a_rebuilt_morning_needs_the_usual_filters_too():
    movers = [{**m, "scan_id": None, "rebuilt": True} for m in MOVERS]
    used = {d: march.FILTERS for d in DAYS}
    assert march.faults(DAYS, movers, FIVE, {}, used) == {}
    used[DAYS[4]] = {**march.FILTERS, "maximum_candidates": 10.0}
    del used[DAYS[6]]
    assert march.faults(DAYS, movers, FIVE, {}, used) == {DAYS[4]: ("it was rebuilt with other filters", None), DAYS[6]: ("nobody knows its filters", None)}
    old = [{**m, "day": "2026-12-09"} for m in movers[:20]]  # rebuilt before the filters were kept, and no day of the check
    assert march.faults(["2026-12-09"], old, {("2026-12-09", m["symbol"]) for m in old}) == {}


@pytest.fixture
def computer(monkeypatch):
    """A computer on the evening of 9 March with everything saved. Tests take things away."""
    import intraday
    import outcomes
    import rebuild
    state = {"movers": [dict(m) for m in MOVERS if m["day"] <= "2027-03-09"]}
    state["five"] = {(m["day"], m["symbol"]): [list(b) for b in ALL_DAY] for m in state["movers"]}
    state["gaps"] = []
    monkeypatch.setattr(retrivingStock, "latest_session", lambda: pd.Timestamp("2027-03-09"))
    monkeypatch.setattr(rebuild, "today", lambda: pd.Timestamp("2027-03-09"))
    monkeypatch.setattr(outcomes, "seen", lambda: state["movers"])
    monkeypatch.setattr(intraday, "saved", lambda: state["five"])
    monkeypatch.setattr(rebuild, "gaps", lambda: state["gaps"])
    monkeypatch.setattr(outcomes, "rebuilt_filters", dict)
    return state


def take(state, day):
    state["five"] = {k: v for k, v in state["five"].items() if k[0] != day}


def test_an_answer_with_nothing_in_it_does_not_make_a_recent_day_lost(computer):
    """Yahoo may have it tomorrow. Only after 59 days it is gone for good."""
    take(computer, "2027-02-10")
    chosen, fix, lost, _, _ = march.saved()
    assert (fix, lost) == (["2027-02-10"], []) and len(chosen) == 39


def test_a_scan_that_was_deleted_is_not_taken_for_a_good_one(computer, monkeypatch):
    from market_screener import storage
    monkeypatch.setattr(storage, "scan_summary", lambda number: None)
    for m in computer["movers"]:
        if m["day"] == "2027-02-10":
            m["scan_id"] = 7
    _, _, lost, wrong, _ = march.saved()
    assert lost == ["2027-02-10"] and wrong["2027-02-10"][0] == "nobody knows its filters"


def test_only_a_repair_that_does_something_is_asked_for(computer):
    """A day without movers can only be rebuilt if rebuild.py takes it for a missed one."""
    computer["movers"] = [m for m in computer["movers"] if m["day"] != "2027-02-10"]
    assert march.saved()[2] == ["2027-02-10"]
    computer["gaps"] = ["2027-02-10"]
    assert march.saved()[1] == ["2027-02-10"]


def test_a_day_is_lost_once_yahoo_no_longer_keeps_it(computer):
    take(computer, "2027-01-08")  # 60 days before
    chosen, fix, lost, _, _ = march.saved()
    assert (fix, lost) == ([], ["2027-01-08"]) and chosen[-1] == "2027-03-03"
    take(computer, "2027-01-11")  # 57 days before
    assert march.saved()[1] == ["2027-01-11"]


@pytest.mark.parametrize("which, minute", [(0, 5), (1, 350)])
def test_five_minute_prices_of_a_part_of_the_day_do_not_count(computer, which, minute):
    """The question is about the move from the open to the close."""
    for key, bars in computer["five"].items():
        if key[0] == "2027-02-10":
            bars[which][0] = minute
    assert march.saved()[1] == ["2027-02-10"]


def test_a_day_that_can_be_repaired_is_never_passed_over():
    chosen, fix, lost = march.pick(DAYS, {DAYS[5]: "no movers"}, 40, {DAYS[5]})
    assert (fix, lost) == ([DAYS[5]], []) and len(chosen) == 39 and chosen[-1] == "2027-03-02"


def test_a_lost_day_is_made_up_for_by_the_next_one():
    chosen, fix, lost = march.pick(DAYS, {DAYS[5]: "no movers"}, 40, set())
    assert (fix, lost) == ([], [DAYS[5]]) and len(chosen) == 40 and chosen[-1] == "2027-03-03" and DAYS[5] not in chosen


def test_too_few_days_are_not_over():
    chosen, _, _ = march.pick(DAYS[:30], {}, 40, set())
    assert len(chosen) == 30 and not march.over(chosen, pd.Timestamp("2027-12-31"))


def test_a_trading_day_missing_from_the_prices_is_found():
    """Without its row, "5 days later" would be 6 days later for every stock."""
    days = pd.DatetimeIndex(DAYS[:20])
    closes = np.ones((20, 50))
    assert march.holes(days, closes, DAYS[0], DAYS[19]) == []
    assert march.holes(days.delete(4), np.delete(closes, 4, 0), DAYS[0], DAYS[19]) == [DAYS[4]]
    assert march.holes(days[:19], closes[:19], DAYS[0], DAYS[19]) == [DAYS[19]]  # downloaded before the last day was over
    half = closes.copy()
    half[4, :25] = np.nan
    assert march.holes(days, half, DAYS[0], DAYS[19]) == [DAYS[4]]


@pytest.mark.parametrize("every", [2, 3, 20])
def test_most_days_missing_are_found_too(every):
    """The middle number of stocks a day is 0 then, and nothing is less than that."""
    days = pd.DatetimeIndex(DAYS[:20])[::every]
    assert march.holes(days, np.ones((len(days), 50)), DAYS[0], DAYS[19]) == [d for i, d in enumerate(DAYS[:20]) if i % every]
    thin = np.ones((20, 50))
    thin[1:, :25] = np.nan
    assert march.holes(pd.DatetimeIndex(DAYS[:20]), thin, DAYS[0], DAYS[19]) == DAYS[1:20]
    assert march.holes(pd.DatetimeIndex(DAYS[:20]), thin * np.nan, DAYS[0], DAYS[19]) == DAYS[:20]


def test_a_row_on_a_day_without_trading_is_found():
    days = pd.DatetimeIndex([*DAYS[:5], "2027-01-09", *DAYS[5:20]])  # a Saturday
    assert march.holes(days, np.ones((21, 50)), DAYS[0], DAYS[19]) == ["2027-01-09 (not a trading day)"]


def test_rows_on_days_without_trading_are_taken_out_but_their_splits_are_kept():
    days = pd.DatetimeIndex(["2027-01-08", "2027-01-09", "2027-01-11", "2027-01-12"])
    daily = {"ODD": pd.DataFrame({"Close": [1.0, 1, 20, 20], "Stock Splits": [0, 0.05, 0, 0]}, days),
             "FINE": pd.DataFrame({"Close": [5.0, 5, 5], "Stock Splits": [0, 0, 2.0]}, days.delete(1))}
    found, strange = march.only_sessions(daily)
    assert strange == {"2027-01-09": 1} and list(found["ODD"].index) == list(days.delete(1)) and found["FINE"] is daily["FINE"]
    assert found["ODD"]["Stock Splits"].tolist() == [0, 0.05, 0]
    daily["ODD"].loc["2027-01-11", "Stock Splits"] = 0.5
    assert march.only_sessions(daily)[0]["ODD"]["Stock Splits"].tolist() == [0, 0.025, 0]


def test_the_freeze_covers_all_code_the_check_can_reach():
    """Followed from import to import, so that nothing has to be remembered."""
    names = march.reach(["research/mover_questions.py", "research/gap_model_confirm.py"])
    assert {"rebuild.py", "intraday.py", "outcomes.py", "retrivingStock.py", "movers.py", "ranges.py", "research/march.py", "research/gaps_ten_years.py",
            "screener/market_screener/storage.py", "screener/market_screener/scan.py"} <= set(names)
    assert "server.py" not in names and set(names) <= set(march.frozen())


def test_a_change_after_the_freeze_is_named(tmp_path, monkeypatch):
    for name in ("a.py", "b.py"):
        (tmp_path / name).write_bytes(b"x = 1\r\n")
    monkeypatch.setattr(march, "FROZEN", tmp_path / "frozen.json")
    march.freeze(tmp_path, ["a.py", "b.py"])
    (tmp_path / "a.py").write_bytes(b"x = 1\n")  # Git may change the ends of lines, which changes nothing
    assert march.changed(tmp_path) == []
    (tmp_path / "b.py").write_bytes(b"x = 2\n")
    assert march.changed(tmp_path) == ["b.py"]
    (tmp_path / "a.py").unlink()
    assert march.changed(tmp_path) == ["a.py", "b.py"]
    monkeypatch.setattr(march, "version", lambda name: "99")
    assert "numpy" in " ".join(march.changed(tmp_path))
