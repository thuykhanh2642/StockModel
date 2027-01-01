"""The 5-day experiment: nothing from the future, nothing recorded late, and honest scores."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import beat_market  # noqa: E402
import estimates  # noqa: E402
import record_forecasts  # noqa: E402
import server  # noqa: E402
from retrivingStock import sessions  # noqa: E402

NY = "America/New_York"
LAST = pd.Timestamp("2026-12-29")
EVENING = pd.Timestamp("2026-12-29 18:00", tz=NY).to_pydatetime()


def evening():
    return EVENING


def walk(seed, days=700, end=LAST):
    rng = np.random.default_rng(seed)
    dates = sessions(pd.Timestamp(end) - pd.Timedelta(days=2 * days), end)[-days:]
    return pd.DataFrame({"Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.015, days))),
                         "Volume": rng.integers(1e6, 2e6, days).astype(float)}, index=dates)


def funds(end=LAST):
    return beat_market.combine_funds({s: walk(i, end=end) for i, s in enumerate(beat_market.FUNDS)})


def reports(*times, surprise=10.0):
    return pd.DataFrame({"Surprise": surprise}, index=pd.DatetimeIndex(times), dtype=float)


def saved(prices):
    return pd.DataFrame({"Date": prices.index, "Close": prices["Close"].to_numpy(),
                         "Adj Close": prices["Close"].to_numpy(), "Volume": prices["Volume"].to_numpy()})


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A trained model whose chance the test decides, and no network."""
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(beat_market, "LOG", tmp_path / "Forecasts" / "beat_market.csv")
    world = {"chance": 0.6}
    columns = list(beat_market.inputs(walk(99), reports("2026-10-28 16:30"), funds(), "XLK").columns)
    (tmp_path / "beat_market.json").write_text(json.dumps({"year": 2026, "needed": 0.04, "columns": columns}))
    monkeypatch.setattr(beat_market, "current_funds", funds)
    monkeypatch.setattr(beat_market, "saved_funds", funds)
    monkeypatch.setattr(beat_market, "load_models", lambda info: [])
    monkeypatch.setattr(beat_market, "chances", lambda models, rows: np.full(len(rows), world["chance"]))
    monkeypatch.setattr(beat_market, "fetch_reports", lambda symbol: reports("2026-10-28 16:30"))
    monkeypatch.setattr(beat_market, "fetch_sector_fund", lambda symbol: "XLK")
    return world


def test_inputs_never_look_ahead():
    prices, market, cut = walk(50), funds(), 600
    past = reports("2026-01-28 16:30", "2026-04-28 08:00")
    before = beat_market.inputs(prices, past, market, "XLK").iloc[:cut]
    prices.iloc[cut:] *= 3
    later = market.copy()
    later.iloc[cut:] *= 2
    after = beat_market.inputs(prices, past, later, "XLK").iloc[:cut]
    pd.testing.assert_frame_equal(before, after)


def test_a_report_after_the_close_counts_from_the_next_day():
    for when, first in (("2026-10-28 16:30", "2026-10-29"), ("2026-10-28 08:00", "2026-10-28")):
        seen = beat_market.inputs(walk(50), reports(when), funds(), "XLK")["sur"]
        assert seen[seen != 0].index[0] == pd.Timestamp(first)


def test_training_learns_only_from_finished_outcomes(monkeypatch):
    taught = []

    class Spy:
        def fit(self, rows, answers):
            taught.append(rows)
            return self

    monkeypatch.setattr(beat_market, "_model", lambda seed: Spy())
    days = pd.bdate_range("2024-12-02", "2025-02-28")
    table = pd.DataFrame({"x": 1.0, "beat": 1.0, "row": 0, "known": pd.Series(days, index=days).shift(-5)}, index=days)
    beat_market.fit(table, ["x"], 2025)
    assert taught[0].index.max() == pd.Timestamp("2024-12-24")  # known on 31 December, five weekdays later


def test_it_stays_silent_unless_sure():
    assert [beat_market.decide(c, 0.04) for c in (0.53, 0.47, 0.539, 0.55, 0.45)] == ["none", "none", "none", "beat", "lag"]


def test_first_call_stands_and_late_ones_are_refused(ready):
    stock = {"GOOG": saved(walk(50))}
    assert beat_market.record(stock, evening) == 1
    ready["chance"] = 0.3
    assert beat_market.record(stock, evening) == 0
    assert beat_market.read()["call"].tolist() == ["beat"]
    late = pd.Timestamp("2026-12-30 09:30", tz=NY).to_pydatetime()
    assert beat_market.record({"NVDA": saved(walk(51))}, lambda: late) == 0


def test_a_call_carries_the_time_it_was_finished(ready):
    def slow(start):
        minutes = iter(range(100))
        return lambda: (pd.Timestamp(start, tz=NY) + pd.Timedelta(minutes=next(minutes))).to_pydatetime()

    stock = {"GOOG": saved(walk(50))}
    assert beat_market.record(stock, slow("2026-12-30 09:29")) == 0  # begun before the open, finished after it
    assert beat_market.record(stock, slow("2026-12-29 18:00")) == 1
    assert beat_market.read()["made_at"].tolist() == ["2026-12-29T18:01:00-05:00"]


def test_no_call_is_recorded_as_an_answer(ready):
    ready["chance"] = 0.51
    beat_market.record({"GOOG": saved(walk(50))}, evening)
    assert beat_market.read()["call"].tolist() == ["none"]
    state = beat_market.scorecard(lambda symbol: None, "GOOG")
    assert state["latest"]["call"] == "none" and (state["record"]["nights"], state["record"]["calls"]) == (1, 0)


def test_every_skip_is_explained(ready, monkeypatch):
    notes = []
    assert beat_market.record({"NEW": saved(walk(50, days=100))}, evening, notes.append) == 0
    monkeypatch.setattr(beat_market, "current_funds", lambda: funds(end="2026-12-28"))
    assert beat_market.record({"GOOG": saved(walk(50))}, evening, notes.append) == 0

    def offline():
        raise ConnectionError("offline")

    monkeypatch.setattr(beat_market, "current_funds", offline)
    assert beat_market.record({"GOOG": saved(walk(50))}, evening, notes.append) == 0
    (beat_market.MODEL_DIR / "beat_market.json").unlink()
    assert beat_market.record({"GOOG": saved(walk(50))}, evening, notes.append) == 0
    assert ["too little price history" in notes[0], "another day" in notes[1], "offline" in notes[2], "not trained" in notes[3]] == [True] * 4


def test_calls_are_scored_after_five_days_against_the_market(ready, monkeypatch):
    days = sessions("2026-12-01", LAST)[-8:]
    market = pd.DataFrame({"SPY": [100, 100, 100, 100, 100, 102, 102, 102]}, index=days, dtype=float)
    monkeypatch.setattr(beat_market, "saved_funds", lambda: market)
    # Up 1% while the market is up 2%: it rose, but it lagged.
    stock = pd.DataFrame({"Date": days, "Close": [100, 100, 100, 100, 100, 101, 101, 101], "Volume": 1}).astype({"Close": float})
    row = {"made_at": "2026-12-18T18:00:00-05:00", "symbol": "GOOG", "close": 100, "chance": 0.4, "needed": 0.04, "model_year": 2026, "version": 1}
    rows = [{**row, "after": f"{days[0]:%Y-%m-%d}", "call": "lag", "simple": "beat"},
            {**row, "after": f"{days[1]:%Y-%m-%d}", "call": "none", "simple": "beat"},
            {**row, "after": f"{days[6]:%Y-%m-%d}", "call": "beat", "simple": "beat"}]
    beat_market.LOG.parent.mkdir()
    pd.DataFrame(rows)[beat_market.COLUMNS].to_csv(beat_market.LOG, index=False)
    for scale in (1, 0.1):  # prices restated after a split
        record = beat_market.scorecard(lambda symbol: stock.assign(**{"Adj Close": stock["Close"] * scale}), "GOOG")["record"]
        assert (record["nights"], record["calls"], record["scored"], record["hits"], record["simple"]) == (3, 2, 1, 1, 0)


def test_a_missing_market_day_leaves_a_call_unscored(ready, monkeypatch):
    days = pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"])
    row = {"made_at": "2026-12-14T18:00:00-05:00", "symbol": "GOOG", "after": "2026-12-14", "close": 100, "chance": 0.6,
           "needed": 0.04, "call": "beat", "simple": "beat", "model_year": 2026, "version": 1}
    beat_market.LOG.parent.mkdir()
    pd.DataFrame([row])[beat_market.COLUMNS].to_csv(beat_market.LOG, index=False)
    for kept, scored in ((days, 1), (days.delete(2), 0)):  # without the 16th, five rows ahead is six sessions ahead
        monkeypatch.setattr(beat_market, "saved_funds", lambda: pd.DataFrame({"SPY": 100.0}, index=kept))
        stock = pd.DataFrame({"Date": days, "Close": 100.0, "Adj Close": [100.0, 101, 102, 103, 104, 105, 106], "Volume": 1.0})
        assert beat_market.scorecard(lambda symbol: stock, "GOOG")["record"]["scored"] == scored


def test_page_state_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(beat_market, "LOG", tmp_path / "none.csv")
    state = server.beat_market_state("goog")
    assert not state["trained"] and state["latest"] is None and state["tested_on"] and state["record"]["scored"] == 0


def test_damaged_details_read_as_not_trained_on_the_page(ready):
    (beat_market.MODEL_DIR / "beat_market.json").write_text('{"needed": 0.04}')
    assert not server.beat_market_state("goog")["trained"]


@pytest.mark.parametrize("latest, trained, times", [("2027-01-04", 2026, 1), ("2026-12-31", 2026, 0), ("2027-01-04", None, 0)])
def test_it_retrains_once_each_january(monkeypatch, capsys, latest, trained, times):
    runs = []
    monkeypatch.setattr(server, "local_symbols", lambda: [])
    monkeypatch.setattr(server.market, "state", lambda: None)
    monkeypatch.setattr(server, "record_forecasts", lambda note: 0)
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 0)
    monkeypatch.setattr(server.retrivingStock, "latest_session", lambda: pd.Timestamp(latest))
    monkeypatch.setattr(beat_market, "about", lambda: trained and {"year": trained})
    monkeypatch.setattr(beat_market, "train", lambda: runs.append(1) or {"year": 2027})
    record_forecasts.main()
    assert len(runs) == times


def test_a_saved_model_gives_the_same_chances(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(4000, 3)), columns=["a", "b", "c"])
    models = [beat_market._model(s).fit(rows.astype("float32"), rows["a"] > 0) for s in range(beat_market.SEEDS)]
    for seed, model in enumerate(models):
        model.save_model(tmp_path / f"beat_market_2026_{seed}.json")
    assert np.allclose(beat_market.chances(beat_market.load_models({"year": 2026}), rows), beat_market.chances(models, rows))


# ---------- when Yahoo refuses ----------

def refuse(*args, **kwargs):
    raise ConnectionError("HTTP 401")


def test_a_refused_sector_is_not_saved_as_the_whole_market(tmp_path, monkeypatch):
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(beat_market, "details", refuse)
    with pytest.raises(ConnectionError):
        beat_market.sector_fund("GOOG")
    assert not (tmp_path / "beat_market_sectors.json").exists()
    answers = {"GOOG": {"sector": "Communication Services"}, "SPY": {}}
    monkeypatch.setattr(beat_market, "details", lambda symbol, part: answers[symbol] if part == "assetProfile" else None)
    assert (beat_market.sector_fund("GOOG"), beat_market.sector_fund("SPY")) == ("VOX", "SPY")


def test_reports_that_could_not_be_read_are_not_a_stock_without_reports(monkeypatch):
    monkeypatch.setattr(beat_market.earnings, "table", refuse)
    with pytest.raises(ConnectionError):
        beat_market.fetch_reports("GOOG")
    monkeypatch.setattr(beat_market.earnings, "table", lambda symbol, limit: None)
    assert beat_market.fetch_reports("SPY").empty


def test_prices_that_could_not_be_read_stop_the_training(monkeypatch):
    """Otherwise up to a tenth of the companies could be missing from the model for a whole year."""
    asked = []

    def download_many(symbols, **options):
        asked.append(options)
        return {"GOOG": walk(1), "SPY": walk(2)}, failed

    monkeypatch.setattr(beat_market, "download_many", download_many)
    failed = []
    assert set(beat_market.fetch_prices(["GOOG", "GONE", "SPY"], "2024-01-01")) == {"GOOG", "SPY"}
    assert asked[0]["auto_adjust"] is True and asked[0]["start"] == "2024-01-01"
    failed = ["GONE"]
    with pytest.raises(ConnectionError, match="GONE"):
        beat_market.fetch_prices(["GOOG", "GONE", "SPY"], "2024-01-01")


def test_a_refused_training_asks_with_a_new_key_and_keeps_last_years_model(tmp_path, monkeypatch):
    keys = []
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    (tmp_path / "beat_market.json").write_text('{"year": 2026}')
    monkeypatch.setattr(beat_market, "COMPANIES", ["GOOG"])
    monkeypatch.setattr(beat_market, "fetch_reports", refuse)
    monkeypatch.setattr(beat_market, "fetch_sector_fund", lambda symbol: "XLK")
    monkeypatch.setattr(beat_market, "new_key", lambda: keys.append(1))
    monkeypatch.setattr(beat_market.time, "sleep", lambda seconds: None)
    with pytest.raises(ConnectionError):
        beat_market.train(2027)
    assert len(keys) == 2 and (tmp_path / "beat_market.json").read_text() == '{"year": 2026}'
