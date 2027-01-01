"""API tests. They run on made-up prices in a temporary folder and never go online."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import beat_market  # noqa: E402
import earnings  # noqa: E402
import forecasts  # noqa: E402
import market  # noqa: E402
import morning  # noqa: E402
import record_forecasts  # noqa: E402
import retrivingStock  # noqa: E402
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from Features import calculate_features  # noqa: E402
from move_size import (
    expected_range,
    morning_range,
    outside_range,
    reaction_days,
    report_multiples,
    shared_widths,
    widening,
)  # noqa: E402
from retrivingStock import sessions  # noqa: E402
from model_utils import (  # noqa: E402
    MODEL_VERSION,
    build_supervised_dataset,
    get_feature_columns,
    load_training_metadata,
    save_training_metadata,
)

LOCAL = {"X-StockModel": "1"}
NY = "America/New_York"
TODAY = pd.Timestamp("2026-12-29")


def prices(start, end, seed=0):
    dates = sessions(start, end)
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(dates))))
    open_ = close * (1 + rng.normal(0, 0.005, len(dates)))
    return pd.DataFrame({
        "Date": dates, "Open": open_, "High": np.maximum(open_, close) * 1.01, "Low": np.minimum(open_, close) * 0.99,
        "Close": close, "Adj Close": close * 0.98, "Volume": rng.integers(1_000_000, 5_000_000, len(dates)).astype(float),
    })


@pytest.fixture
def yahoo(monkeypatch):
    """Stand-in for Yahoo: set yahoo["df"] to what it should return, or leave None for a failure."""
    reply = {"df": None, "asked": [], "reports": None, "page": 200, "forgotten": 0}

    def fake_download(symbol, start, end, **kwargs):
        reply["asked"].append(symbol)
        if reply["df"] is None:
            raise ConnectionError("offline")
        df = reply["df"]
        return df[(df["Date"] >= start) & (df["Date"] < end)].set_index("Date")

    class FakeTicker:
        def __init__(self, symbol):
            pass

        def get_earnings_dates(self, limit):
            if isinstance(reply["reports"], Exception):
                raise reply["reports"]
            if reply["reports"] is None:
                return None
            return pd.DataFrame({"EPS": 1.0}, index=pd.DatetimeIndex(reply["reports"]).tz_localize("America/New_York"))

    class Page:
        def raise_for_status(self):
            if reply["page"] != 200:
                raise ConnectionError(f"HTTP {reply['page']}")

    def cache_get(self, url):
        assert url == "https://finance.yahoo.com/calendar/earnings?symbol=GOOG&offset=0&size=60"
        return Page()

    cache_get.cache_clear = lambda: reply.update(forgotten=reply["forgotten"] + 1)
    monkeypatch.setattr(earnings, "YfData", type("YfData", (), {"cache_get": cache_get}))
    monkeypatch.setattr(earnings.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(retrivingStock.yf, "download", fake_download)
    monkeypatch.setattr(retrivingStock.time, "sleep", lambda s: None)
    monkeypatch.setattr(retrivingStock, "latest_session", lambda now=None: TODAY)
    return reply


@pytest.fixture
def client(tmp_path, monkeypatch, yahoo):
    for name, attribute in (("Backup", "BACKUP_DIR"), ("saved_models", "MODEL_DIR"), ("ResultsCSV", "RESULTS_DIR"), ("Earnings", "EARNINGS_DIR")):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(server, attribute, tmp_path / name)
    monkeypatch.setattr(server, "training", server.Training())
    monkeypatch.setattr(market, "HISTORY", tmp_path / "market_misses.csv")
    monkeypatch.setattr(forecasts, "LOG", tmp_path / "Forecasts" / "log.csv")
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path / "saved_models")
    monkeypatch.setattr(beat_market, "LOG", tmp_path / "Forecasts" / "beat_market.csv")
    monkeypatch.chdir(tmp_path)

    goog = prices("2017-01-03", "2023-12-29")
    goog.to_csv("Backup/GOOG.csv", index=False)
    goog.to_csv("Backup/GOOG_TEST.csv", index=False)
    # The old layout: closes under Open, opens under Close, volume under Adj Close.
    old = goog[["Date", "Close", "High", "Low", "Open", "Volume"]]
    old.columns = ["Date", "Open", "High", "Low", "Close", "Adj Close"]
    old.to_csv("Backup/NVDA.csv", index=False)
    cme = goog.head(251).drop(columns="Adj Close").astype(object)
    pd.concat([pd.DataFrame([{c: "CME" for c in cme.columns if c != "Date"}]), cme])[cme.columns].to_csv("Backup/CME.csv", index=False)

    data = build_supervised_dataset(goog)
    columns = get_feature_columns(data)
    model = RandomForestClassifier(5, max_depth=3, random_state=0).fit(data[columns], data["Target"])
    for symbol in ("GOOG", "NVDA"):
        joblib.dump(model, f"saved_models/{symbol}.pkl")
    Path("saved_models/GOOG_metadata.json").write_text(json.dumps({
        "model_version": MODEL_VERSION, "holdout_auc": 0.51, "feature_columns": columns, "confusion_matrix": [[27, 148], [23, 150]], "best_cv_score": 0.52,
        "holdout_start_prediction_date": "2022-08-12", "holdout_end_prediction_date": "2023-12-29"}))
    # An older log format.
    Path("ResultsCSV/NVDA_results.csv").write_text("Score,Params\n0.5,{}\n")
    return TestClient(server.app)


# ---------- stocks ----------

def test_every_saved_ticker_is_listed_with_a_price_and_date(client):
    rows = {r["symbol"]: r for r in client.get("/api/symbols").json()["symbols"]}
    assert set(rows) == {"GOOG", "NVDA", "CME"}  # GOOG_TEST is not a ticker
    assert all(r["close"] > 0 and r["last_date"] and r["stale"] for r in rows.values())


def test_search_finds_by_symbol_and_by_name(client):
    assert client.get("/api/search?q=goog").json()["results"][0]["symbol"] == "GOOG"
    assert "NVDA" in [r["symbol"] for r in client.get("/api/search?q=nvidia").json()["results"]]
    assert client.get("/api/search?q=").json()["results"] == []


def test_files_with_a_leftover_header_row_still_load(client):
    bars = client.get("/api/bars/CME").json()["bars"]
    assert len(bars) == 251
    assert bars == sorted(bars)


def test_files_saved_under_the_wrong_headings_are_read_correctly(client):
    assert client.get("/api/bars/NVDA").json()["bars"] == client.get("/api/bars/GOOG").json()["bars"]


@pytest.mark.parametrize("symbol", ["..", "A/../B", "GOOG_TEST", "%2e%2e%2fmain", "x" * 20])
def test_bad_symbols_are_refused(client, symbol):
    assert client.get(f"/api/bars/{symbol}").status_code in (400, 404)


# ---------- updating ----------

@pytest.mark.parametrize("trouble", ["a day is missing", "the price stood still"])
def test_training_never_takes_a_later_day_for_the_next(trouble):
    df = prices("2022-01-03", "2024-12-31")
    if trouble == "a day is missing":
        df = df.drop(400)
    else:
        df.loc[300:321, ["Open", "Close"]] = df.loc[300, "Close"]  # no moves for a month, so some features have no value
    data = build_supervised_dataset(df)
    after = dict(zip(df["Date"], df["Date"].shift(-1)))
    close = dict(zip(df["Date"], df["Close"]))
    assert len(data) > 600 and (data["Prediction_Date"] == data["Date"].map(after)).all()
    assert (data["Next_Close"] == data["Prediction_Date"].map(close)).all()
    assert ((data["Prediction_Date"] - data["Date"]).dt.days <= 4).all()  # a weekend and a holiday at most
    if trouble == "a day is missing":
        assert prices("2022-01-03", "2024-12-31")["Date"][399] not in set(data["Date"])


def test_update_reaches_the_latest_close(client, yahoo):
    yahoo["df"] = prices("2016-01-04", "2026-12-29")
    row = client.post("/api/download/GOOG", headers=LOCAL).json()
    assert row["last_date"] == "2026-12-29" and not row["stale"]
    bars = client.get("/api/bars/GOOG").json()["bars"]
    assert bars[0][0] < "2017-01-04" and bars[-1][0] == "2026-12-29"


def test_unfinished_day_is_left_out(client, yahoo):
    yahoo["df"] = prices("2017-01-03", "2026-12-30")
    monday = retrivingStock.download("GOOG", "2017-01-01", "2027-01-01")
    assert monday["Date"].iloc[-1] == TODAY


@pytest.mark.parametrize("now, expected", [
    ("2026-12-29 12:00", "2026-12-28"),  # Tuesday, market open
    ("2026-12-29 16:20", "2026-12-29"),  # Tuesday, closed
    ("2026-12-28 09:00", "2026-12-24"),  # Monday morning looks back past the weekend and Christmas
    ("2027-01-01 20:00", "2026-12-31"),  # New Year's Day
    ("2026-07-03 20:00", "2026-07-02"),  # Independence Day falls on a Saturday
    ("2026-10-12 20:00", "2026-10-12"),  # Columbus Day is a trading day
])
def test_latest_session(now, expected):
    assert retrivingStock.latest_session(pd.Timestamp(now, tz="America/New_York")) == pd.Timestamp(expected)


@pytest.mark.parametrize("start, end", [("2023-12-20", "2026-12-29"), ("2017-01-03", "2020-06-30")])
def test_a_download_that_covers_less_never_replaces_the_saved_file(client, yahoo, start, end):
    yahoo["df"] = prices(start, end, seed=5)
    before = Path("Backup/GOOG.csv").read_bytes()
    assert client.post("/api/download/GOOG", headers=LOCAL).status_code == 200
    assert Path("Backup/GOOG.csv").read_bytes() == before


def test_asking_for_old_prices_does_not_shorten_the_file(client, yahoo):
    yahoo["df"] = prices("2017-01-03", "2026-12-29")
    before = Path("Backup/GOOG.csv").read_bytes()
    df = retrivingStock.retrieveStock("GOOG", end_date="2020-01-01")
    assert df["Date"].iloc[-1] < pd.Timestamp("2020-01-01")
    assert Path("Backup/GOOG.csv").read_bytes() == before


def test_offline_keeps_the_saved_prices(client):
    row = client.post("/api/download/GOOG", headers=LOCAL).json()
    assert row["last_date"] == "2023-12-29" and row["stale"]


def test_new_ticker_that_cannot_be_found_explains_itself(client):
    reply = client.post("/api/download/ZZZZ", headers=LOCAL)
    assert reply.status_code == 502 and "ZZZZ" in reply.json()["detail"]
    assert not Path("Backup/ZZZZ.csv").exists()


def test_share_classes_use_yahoos_spelling(client, yahoo):
    yahoo["df"] = prices("2017-01-03", "2026-12-29")
    assert client.post("/api/download/BRK.B", headers=LOCAL).status_code == 200
    assert yahoo["asked"] == ["BRK-B"] and Path("Backup/BRK.B.csv").exists()


# ---------- model ----------

def test_scores_sit_beside_the_always_up_baseline(client):
    score = client.get("/api/model/GOOG").json()["score"]
    assert score["days"] == 348
    assert score["accuracy"] == pytest.approx(0.5086, abs=1e-4)
    assert score["auc"] == 0.51
    assert score["base_accuracy"] == pytest.approx(0.4971, abs=1e-4)


def test_call_comes_with_its_date_and_chance(client):
    model = client.get("/api/model/GOOG").json()
    call = model["prediction"]
    assert call["after"] == "2023-12-29" and 0 <= call["chance_up"] <= 1 and call["up"] == (call["chance_up"] > 0.5)
    assert sum(f["share"] for f in call["importances"]) == pytest.approx(1)
    assert model["days_since"] == 0


def test_unreadable_model_says_so_plainly(client):
    Path("saved_models/GOOG.pkl").write_bytes(b"not a model")
    model = client.get("/api/model/GOOG").json()
    assert model["prediction"] is None and model["error"] == "The saved model could not be opened. Train it again."


def test_models_from_the_old_method_make_no_call(client):
    model = client.get("/api/model/NVDA").json()
    assert model["exists"] and model["outdated"] and "prediction" not in model
    assert client.get("/api/model/CME").json() == {"exists": False}


def test_features_ignore_the_price_level():
    df = prices("2020-01-01", "2021-12-31")
    dearer = df.copy()
    dearer[["Open", "High", "Low", "Close"]] *= 40
    pd.testing.assert_frame_equal(calculate_features(df), calculate_features(dearer))


def test_features_never_see_the_future():
    df = prices("2020-01-01", "2021-12-31")
    changed = df.copy()
    changed.loc[300:, ["Open", "High", "Low", "Close", "Volume"]] *= 3
    pd.testing.assert_frame_equal(calculate_features(df).loc[:299], calculate_features(changed).loc[:299])


def test_features_cope_without_volume():
    df = prices("2020-01-01", "2020-12-31")
    assert len(calculate_features(df.assign(Volume=0.0))) == len(calculate_features(df.drop(columns="Volume"))) > 150


def quick_search(monkeypatch):
    import main_training

    monkeypatch.setattr(main_training, "stopwatch", lambda stop: None)
    monkeypatch.setattr(main_training, "SAMPLES_PER_ROUND", 1)
    monkeypatch.setattr(main_training, "SEARCH_SPACE", {"n_estimators": [20], "max_depth": [3], "min_samples_leaf": [20]})
    return main_training


def test_training_finds_a_real_pattern_and_the_page_can_use_it(client, monkeypatch):
    training = quick_search(monkeypatch)
    df = prices("2019-01-01", "2023-12-29")
    # Alternate up and down days: tomorrow is fully predictable from today.
    df["Close"] = 50 + np.where(np.arange(len(df)) % 2, 1.0, 0.0)
    df["Open"], df["High"], df["Low"] = df["Close"], df["Close"] * 1.01, df["Close"] * 0.99
    df.to_csv("Backup/NVDA.csv", index=False)
    training.train_and_evaluate_model(df, "NVDA", max_iterations=1)
    model = client.get("/api/model/NVDA").json()
    assert model["score"]["accuracy"] > 0.95 and model["score"]["auc"] > 0.95
    assert model["log"][0]["score"] > 0.5
    assert model["score"]["days"] == len(model["calls"])
    assert model["prediction"]["up"] == (df["Close"].iloc[-1] == 50)


def test_training_finds_nothing_in_noise(client, monkeypatch):
    training = quick_search(monkeypatch)
    training.train_and_evaluate_model(prices("2017-01-03", "2023-12-29", seed=11), "GOOG", max_iterations=1)
    model = client.get("/api/model/GOOG").json()
    assert 0.4 < model["score"]["auc"] < 0.6 and model["log"][0]["score"] < 0.02


def test_test_days_are_predicted_only_from_earlier_days():
    import main_training

    class Spy:
        """Records the last day it learned from and the days it was asked about."""
        seen = []

        def get_params(self, deep=True):
            return {}

        def fit(self, X, y):
            self.last = X.index[-1]
            return self

        def predict_proba(self, X):
            Spy.seen.append((self.last, X.index[0], len(X)))
            return np.full((len(X), 2), 0.5)

    X = pd.DataFrame({"a": range(300)})
    assert len(main_training.walk_forward(Spy(), X, X["a"] % 2, 100)) == 200
    assert all(first == last + 1 for last, first, _ in Spy.seen) and sum(n for *_, n in Spy.seen) == 200


def test_too_little_history_is_refused(client):
    reply = client.post("/api/training/CME", headers=LOCAL)
    assert reply.status_code == 400 and "too little" in reply.json()["detail"]


def test_training_runs_once_stops_and_reports(client, monkeypatch):
    import main_training

    def fake(df, symbol, stop_event=None, max_iterations=None):
        stop_event.wait(10)
        return None, object(), []

    monkeypatch.setattr(main_training, "train_and_evaluate_model", fake)
    assert client.post("/api/training/NVDA?rounds=0", headers=LOCAL).json()["status"] == "running"
    # An old-format log must not break the progress report.
    assert client.get("/api/training").json()["log"] == []
    assert client.post("/api/training/GOOG", headers=LOCAL).status_code == 409
    assert client.post("/api/training/stop", headers=LOCAL).json()["status"] in ("stopping", "done")
    deadline = time.time() + 5
    while client.get("/api/training").json()["status"] != "done" and time.time() < deadline:
        time.sleep(0.05)
    assert client.get("/api/training").json()["status"] == "done"


# ---------- expected range ----------

def spells(calm=0.005, wild=0.03, days=2400, seed=3):
    """Prices that alternate between calm and stormy spells of 60 days."""
    rng = np.random.default_rng(seed)
    size = np.where(np.arange(days) // 60 % 2, wild, calm)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 1, days) * size))
    open_ = np.r_[50, close[:-1]]
    return pd.DataFrame({
        "Date": pd.bdate_range("2017-01-03", periods=days), "Open": open_, "Close": close,
        "High": np.maximum(open_, close) * (1 + size / 3), "Low": np.minimum(open_, close) * (1 - size / 3)})


def test_range_holds_as_often_as_it_says():
    result = expected_range(spells())
    assert 0.74 < result["test"]["inside"] < 0.86
    assert result["low"] < spells()["Close"].iloc[-1] < result["high"]


def test_range_widens_in_stormy_spells():
    df = spells()  # days 2280-2339 are calm, 2340-2399 stormy
    assert expected_range(df)["move"] > 2.5 * expected_range(df.head(2335))["move"]


def test_past_ranges_were_made_without_the_day_they_describe():
    df = spells()
    cut = 2300
    changed = df.copy()
    changed.loc[cut:, ["Open", "High", "Low", "Close"]] *= 2
    day = f"{df['Date'][cut]:%Y-%m-%d}"
    pick = lambda d: next(row for row in expected_range(d)["history"] if row[0] == day)
    assert pick(df) == pick(changed)


def test_range_is_served_without_training(client):
    reply = client.get("/api/range/GOOG").json()
    assert reply["exists"] and reply["after"] == "2023-12-29" and len(reply["history"]) == reply["test"]["days"]
    assert client.get("/api/range/CME").json() == {"exists": False}  # one year of prices is too little
    assert client.get("/api/range/ZZZZ").status_code == 404


# ---------- earnings ----------

def quarterly(df, every=63, hour=16):
    """A report on every 63rd day, and prices that jump at the next close."""
    df, rows = df.copy(), np.arange(100, len(df) - 1, every)
    scale = np.ones(len(df))
    scale[rows + 1] = 1.12
    for column in ("Open", "High", "Low", "Close"):
        df[column] *= np.cumprod(scale)
    return df, pd.DatetimeIndex(df["Date"][rows]) + pd.Timedelta(hours=hour), rows


def test_reports_are_matched_to_the_close_that_reacts():
    sessions = pd.DatetimeIndex(["2026-02-02", "2026-02-03", "2026-02-04", "2026-02-06", "2026-02-09"])
    reports = pd.DatetimeIndex([
        "2026-02-03 16:00",  # after the close: next session
        "2026-02-03 07:00",  # before the open: same session
        "2026-02-07 08:00",  # Saturday: Monday
        "2026-02-09 16:05",  # after the last session known
    ])
    assert list(reaction_days(reports, sessions)) == [2, 1, 4, 5]


def test_range_widens_only_when_a_report_is_due():
    df, reports, rows = quarterly(prices("2017-01-02", "2025-12-31"))
    eve = df.head(rows[-1] + 1)  # the evening of a report
    due, unaware = expected_range(eve, reports), expected_range(eve)
    assert due["earnings"]["used"] and due["earnings"]["due"] and due["move"] > 3 * unaware["move"]
    quiet = expected_range(df.head(rows[-1] - 5), reports)
    assert not quiet["earnings"]["due"] and quiet["move"] < 1.5 * unaware["move"]
    assert quiet["earnings"]["next"] == f"{reports[-1]:%Y-%m-%d}" and quiet["earnings"]["when"] == "after the close"


def test_knowing_a_future_report_does_not_change_past_ranges():
    df, reports, rows = quarterly(prices("2017-01-02", "2025-12-31"))
    cut = rows[-1] - 5
    full = {d: (low, high) for d, low, high in expected_range(df, reports)["history"]}
    early = expected_range(df.head(cut + 1), reports[:-1])
    day = f"{df['Date'][cut + 1]:%Y-%m-%d}"
    # Same prices up to the cut, same known reports: within one refit block the forecast must agree.
    assert early["low"] == pytest.approx(full[day][0], rel=0.02) and early["high"] == pytest.approx(full[day][1], rel=0.02)


def test_too_few_reports_are_not_learned_from():
    df, reports, _ = quarterly(prices("2017-01-02", "2025-12-31"))
    result = expected_range(df, reports[-3:])
    assert not result["earnings"]["used"] and result["move"] == expected_range(df)["move"]


def widths(*rows):
    return pd.DataFrame([(pd.Timestamp(d), w) for d, w in rows], columns=["Date", "Width"])


def test_shared_width_changes_report_days_only():
    df, reports, rows = quarterly(prices("2017-01-02", "2025-12-31"))
    eve, quiet = df.head(rows[-1] + 1), df.head(rows[-1] - 5)
    narrow, wide = widths(("2019-01-01", 1.0)), widths(("2019-01-01", 1.5))
    assert expected_range(eve, reports, wide)["move"] == pytest.approx(1.5 * expected_range(eve, reports, narrow)["move"])
    assert expected_range(quiet, reports, wide)["move"] == expected_range(quiet, reports, narrow)["move"]
    # Without known reports there is no report day to widen.
    assert expected_range(eve, None, wide)["move"] == expected_range(eve)["move"]


def test_shared_width_is_the_one_known_at_the_time():
    df, reports, rows = quarterly(prices("2017-01-02", "2025-12-31"))
    eve = df.head(rows[-1] + 1)
    later = widths(("2019-01-01", 1.0), ("2030-01-01", 9.0))
    assert expected_range(eve, reports, later) == expected_range(eve, reports, widths(("2019-01-01", 1.0)))
    assert expected_range(eve, reports, widths(("2030-01-01", 9.0))) == expected_range(eve, reports)


def test_stored_widths_do_not_depend_on_later_prices():
    from build_report_widths import widths as build

    df, reports, _ = quarterly(prices("2017-01-02", "2025-12-31"))
    changed = df.copy()
    changed.loc[changed["Date"] > "2022-01-01", ["Open", "High", "Low", "Close"]] *= 5
    early = lambda d: build([(d, reports)], pd.Timestamp("2025-12-31")).query("Date <= '2022-01-01'")
    pd.testing.assert_frame_equal(early(df), early(changed))


def test_the_saved_widths_are_sensible():
    table = shared_widths()
    assert table["Date"].is_monotonic_increasing and table["Width"].between(0.8, 2).all() and table["Reports"].iloc[-1] > 1000


def test_a_short_history_gives_no_report_multiples():
    assert len(report_multiples(prices("2025-01-01", "2025-12-31"), pd.DatetimeIndex(["2025-06-02 16:00"]))) == 0


def test_earnings_dates_are_saved_and_follow_yahoo(client, yahoo):
    yahoo["df"] = prices("2017-01-03", "2026-12-29")
    yahoo["reports"] = ["2026-07-22 16:00", "2026-10-28 16:00", "2027-02-03 16:00"]
    assert client.get("/api/symbols").json()["symbols"][0]["needs_earnings"]
    client.post("/api/download/GOOG", headers=LOCAL)
    assert client.get("/api/range/GOOG").json()["earnings"]["next"] == "2027-02-03"
    # The date moves, and Yahoo stops listing the oldest one.
    yahoo["reports"] = ["2026-10-28 16:00", "2027-02-04 16:00"]
    earnings.refresh_reports("GOOG")
    assert [f"{d:%Y-%m-%d}" for d in earnings.read_reports("Earnings/GOOG.csv")] == ["2026-07-22", "2026-10-28", "2027-02-04"]


@pytest.mark.parametrize("reply", [None, ConnectionError("offline")])
def test_missing_earnings_never_lose_saved_dates_or_block_prices(client, yahoo, reply):
    yahoo["df"], yahoo["reports"] = prices("2017-01-03", "2026-12-29"), reply
    pd.DataFrame({"Report": ["2026-10-28 16:00"]}).to_csv("Earnings/GOOG.csv", index=False)
    assert client.post("/api/download/GOOG", headers=LOCAL).json()["last_date"] == "2026-12-29"
    earnings.refresh_reports("GOOG")
    assert len(earnings.read_reports("Earnings/GOOG.csv")) == 1
    assert client.get("/api/range/GOOG").json()["exists"]


@pytest.mark.parametrize("page, saved", [(200, True), (404, False), (503, False)])
def test_a_page_that_failed_is_not_a_stock_without_reports(client, yahoo, page, saved):
    """Otherwise a new stock would count as a fund, and its range would not be wider around earnings."""
    yahoo["df"], yahoo["page"] = prices("2017-01-03", "2026-12-29"), page
    client.post("/api/download/GOOG", headers=LOCAL)
    found = earnings.read_reports("Earnings/GOOG.csv")
    assert (found is not None) == saved and server.needs_earnings("GOOG") != saved


def test_earnings_are_read_anew_each_time(client, yahoo):
    """The library keeps a page for as long as the app runs, so moved dates would never arrive."""
    yahoo["reports"] = ["2026-10-28 16:00"]
    earnings.refresh_reports("GOOG")
    earnings.refresh_reports("GOOG")
    assert yahoo["forgotten"] == 2


# ---------- market alarm ----------

def shaken(df, days):
    """The same prices with violent swings on the last days."""
    df = df.copy()
    jump = np.ones(len(df))
    jump[-days:] = np.where(np.arange(days) % 2, 1.25, 0.8)
    for column in ("Open", "High", "Low", "Close"):
        df[column] *= np.cumprod(jump)
    return df


def crowd(shaken_companies):
    calm = {c: prices("2020-01-01", "2026-12-29", seed=i) for i, c in enumerate(market.COMPANIES)}
    return {c: shaken(df, 3) if i < shaken_companies else df for i, (c, df) in enumerate(calm.items())}


def reading(prices_by_company, session=TODAY):
    found = market.daily_shares(prices_by_company, session, 10)
    return None if found is None else market.measure(found, session)


def test_alarm_needs_many_stocks_not_one():
    assert not reading(crowd(0))["alarm"]
    assert not reading(crowd(3))["alarm"]
    shaken_day = reading(crowd(27))
    assert shaken_day["alarm"] and shaken_day["share"] >= 0.4


def test_misses_are_judged_against_ranges_made_beforehand():
    df = prices("2020-01-01", "2026-12-29")
    before, after = outside_range(df, 5), outside_range(shaken(df, 1), 5)
    assert list(after[:4]) == list(before[:4]) and after.iloc[-1] and after.index[-1] == TODAY
    assert outside_range(df.tail(200), 5) is None


def test_too_few_or_old_companies_give_no_reading():
    few = dict(list(crowd(0).items())[:market.ENOUGH - 1])
    assert reading(few) is None
    assert reading(crowd(0), TODAY + pd.Timedelta(days=1)) is None


def test_market_record_grows_and_never_changes(client):
    days = pd.bdate_range(end="2026-12-29", periods=4)
    market.save(pd.Series([0.1, 0.2, 0.3], index=days[:3]))
    market.save(pd.Series([0.9, 0.4], index=days[2:]))
    assert list(market.shares()) == [0.1, 0.2, 0.3, 0.4] and list(market.shares().index) == list(days)


def test_market_check_runs_once_a_day_and_retries_after_a_failure(client, monkeypatch):
    calls = []

    def fake(session):
        calls.append(session)
        if len(calls) == 1:
            raise ConnectionError("offline")
        return crowd(27)

    monkeypatch.setattr(market, "download", fake)
    monkeypatch.setattr(market, "_latest", {})
    # Last opened a week ago: only the days since then are worked out.
    market.save(pd.Series(0.2, index=pd.bdate_range(end="2026-12-22", periods=30)))
    assert client.get("/api/market").json() == {"date": None}
    assert client.get("/api/market").json()["alarm"]
    assert client.get("/api/market").json()["date"] == "2026-12-29" and len(calls) == 2


# ---------- self-adjusting width ----------

def test_width_follows_the_market_only_as_known_that_evening():
    dates = pd.Series(pd.bdate_range(end="2026-12-29", periods=30))
    calm = pd.Series(0.2, index=pd.DatetimeIndex(dates))
    assert np.allclose(widening(calm, dates), 1) and np.allclose(widening(None, dates), 1)
    storm = calm.copy()
    storm.iloc[-5:] = 0.9
    wide = widening(storm, dates)
    assert np.allclose(wide[:-5], 1) and all(np.diff(wide[-6:]) > 0) and 1.4 < wide[-1] < 2.1
    # A record that stopped long ago says nothing about now.
    assert widening(storm.iloc[:10], dates)[-1] == 1


def test_wider_market_widens_the_band():
    df = prices("2017-01-02", "2026-12-29")
    storm = pd.Series(0.8, index=pd.DatetimeIndex(df["Date"].tail(10)))
    calm, wide = expected_range(df), expected_range(df, shares=storm)
    assert wide["move"] == pytest.approx(calm["move"] * (1 + wide["widened"]), rel=1e-3) and wide["widened"] > 0.5


# ---------- the morning update ----------

def test_morning_range_surrounds_the_new_price_and_holds_as_often_as_it_says():
    df = spells()
    last = df["Close"].iloc[-1]
    result = morning_range(df, 0.05, last * 1.05)
    assert result["low"] < last * 1.05 < result["high"]
    assert (result["low"] + result["high"]) / 2 == pytest.approx(last * 1.05)
    assert 0.72 < result["test"]["inside"] < 0.88


def test_morning_range_uses_nothing_from_the_day_itself():
    df = prices("2017-01-02", "2026-12-29")
    cut = 2400
    changed = df.copy()
    changed.loc[cut:, ["Open", "High", "Low", "Close"]] *= 3
    assert morning_range(df.head(cut), 0.01, 50.0) == morning_range(changed.head(cut), 0.01, 50.0)


def quote(**extra):
    base = {
        "symbol": "GOOG", "quoteType": "EQUITY", "regularMarketPrice": 100.0, "regularMarketPreviousClose": 99.0,
        "regularMarketTime": pd.Timestamp("2026-12-29 16:00", tz=NY).timestamp(), "preMarketPrice": 95.0,
        "preMarketTime": pd.Timestamp("2026-12-30 08:14", tz=NY).timestamp(), "preMarketChangePercent": -5.0}
    return {**base, **extra}


def morning_of(time, raw, close=100.0):
    df = pd.DataFrame({"Date": pd.bdate_range(end="2026-12-29", periods=3), "Close": [98.0, 99.0, close]})
    return morning.read("GOOG", df, raw, pd.Timestamp(f"2026-12-30 {time}", tz=NY).to_pydatetime())


def test_premarket_then_opening_price():
    early = morning_of("08:15", quote())
    assert early["kind"] == "premarket" and early["price"] == 95.0 and early["gap"] == pytest.approx(-0.05)
    opened = quote(regularMarketTime=pd.Timestamp("2026-12-30 11:00", tz=NY).timestamp(), regularMarketOpen=96.0,
                   regularMarketPrice=90.0, regularMarketPreviousClose=100.0)
    later = morning_of("11:00", opened)
    # The opening price, not the latest one: that is what was tested.
    assert later["kind"] == "open" and later["price"] == 96.0 and later["gap"] == pytest.approx(-0.04)


@pytest.mark.parametrize("time, raw", [
    ("03:30", {}), ("16:01", {}), ("08:50", {}),  # too early, too late, a price over half an hour old
    ("08:15", {"preMarketPrice": None}), ("09:31", {}),  # no price; not traded yet today
    ("08:15", {"regularMarketPrice": 90.0, "preMarketChangePercent": 5.55}),  # another last close than ours
])
def test_no_update_without_a_price_to_trust(time, raw):
    assert not morning_of(time, quote(**raw))["available"]


def test_a_skipped_stock_says_why():
    assert "08:14 New York, over 30 minutes old" in morning_of("08:50", quote())["reason"]
    assert "No premarket price today" in morning_of("08:15", quote(preMarketPrice=None))["reason"]


def test_morning_after_a_holiday_and_on_a_split():
    assert morning.window(pd.Timestamp("2026-12-31"), pd.Timestamp("2027-01-04 08:00", tz=NY)) == "premarket"
    assert morning.window(pd.Timestamp("2026-12-31"), pd.Timestamp("2027-01-01 08:00", tz=NY)) is None
    action = {"meta": {"eventType": "SPLIT", "splitRatio": "1:10", "dateEpochMs": pd.Timestamp("2026-12-30", tz=NY).timestamp() * 1000}}
    split = morning_of("08:15", quote(preMarketPrice=1050.0, preMarketChangePercent=5.0, corporateActions=[action]))
    assert split["available"] and split["gap"] == pytest.approx(0.05) and "reverse split" in split["split"]


def test_morning_endpoint_gives_the_redrawn_range(client, monkeypatch):
    prices("2017-01-03", "2026-12-29").to_csv("Backup/GOOG.csv", index=False)
    last = client.get("/api/symbols").json()["symbols"]
    close = next(r["close"] for r in last if r["symbol"] == "GOOG")
    raw = quote(regularMarketPrice=close, preMarketPrice=close * 0.95)
    monkeypatch.setattr(morning, "available", lambda: True)
    monkeypatch.setattr(morning, "now_in_new_york", lambda: pd.Timestamp("2026-12-30 08:15", tz=NY).to_pydatetime())
    monkeypatch.setattr(morning, "fetch", lambda symbols: {s: raw for s in symbols})
    live = client.get("/api/morning/GOOG").json()
    assert live["available"] and live["after"] == "2026-12-29" and live["low"] < close * 0.95 < live["high"]
    assert client.get("/api/morning/NVDA").json() == {"available": False, "reason": "closed"}  # its prices are old
    raw["preMarketTime"] -= 3600
    notes = []
    with monkeypatch.context() as only_here:
        only_here.setattr(forecasts, "add", lambda rows, now: len(rows))
        assert server.record_forecasts(notes.append) == 2  # the evening range and the direction still count
    assert any(n.startswith("GOOG: no updated range, its last premarket price was from 07:14") for n in notes)
    assert any(n.startswith("NVDA: skipped, its prices end on") for n in notes)
    raw["preMarketTime"] += 3600
    recorded = client.post("/api/forecasts", headers=LOCAL).json()["recorded"]
    assert recorded == 3  # evening, premarket and direction for GOOG; old prices are not forecast from
    assert client.post("/api/forecasts", headers=LOCAL).json()["recorded"] == 0


# ---------- the record of forecasts ----------

def forecast(symbol="GOOG", after="2026-12-28", kind="evening", low=-0.02, high=0.02, **extra):
    return {"symbol": symbol, "after": after, "kind": kind, "close": 100.0, "price": 100.0, "low": low, "high": high, **extra}


def at(text):
    return pd.Timestamp(text, tz=NY).to_pydatetime()


def test_first_forecast_stands_and_late_ones_are_refused(client):
    assert forecasts.add([forecast()], at("2026-12-28 18:00")) == 1
    assert forecasts.add([forecast(low=-0.5, high=0.5)], at("2026-12-29 09:00")) == 0
    assert forecasts.read()["low"].tolist() == [-0.02]
    late = [forecast("NVDA"), forecast("NVDA", kind="premarket"), forecast("NVDA", kind="direction", chance_up=0.6)]
    assert forecasts.add(late, at("2026-12-29 09:30")) == 0
    assert forecasts.add([forecast("NVDA", kind="open")], at("2026-12-29 11:00")) == 1
    assert forecasts.add([forecast("CME", kind="open")], at("2026-12-29 16:00")) == 0
    # Over New Year the next open is on Monday 4 January.
    assert forecasts.in_time("evening", "2026-12-31", at("2027-01-04 09:00"))


def test_run_log_keeps_earlier_runs_but_not_forever(tmp_path, monkeypatch):
    monkeypatch.setattr(record_forecasts, "RUN_LOG", tmp_path / "Forecasts" / "runs.log")
    monkeypatch.setattr(record_forecasts, "KEEP", 2)
    for run in ("one", "two", "three"):
        with record_forecasts.open_log() as log:
            log.write(run + "\n")
    assert record_forecasts.RUN_LOG.read_text(encoding="utf-8").split() == ["two", "three"]


def test_two_programs_recording_at_once_count_once(client):
    forecasts.add([forecast()], at("2026-12-28 18:00"))
    with forecasts.LOG.open("a") as handle:  # another program that had not seen the first row yet
        handle.write("2026-12-28T18:00:01-05:00,GOOG,2026-12-28,evening,100.0,100.0,-0.9,0.9,,False,0,2\n")
    assert forecasts.read()["low"].tolist() == [-0.02]


def test_scores_use_the_next_close_and_survive_a_split(client):
    df = pd.DataFrame({"Date": sessions("2026-12-24", "2026-12-29"), "Close": [100.0, 101.0, 95.0]})
    forecasts.add([forecast(after="2026-12-24"), forecast(after="2026-12-28"), forecast(after="2026-12-29"),
                   forecast(after="2026-12-28", kind="direction", low=None, high=None, chance_up=0.4)], at("2026-12-25 18:00"))
    for history in (df, df.assign(Close=df["Close"] * 10)):  # prices restated after a split
        card = forecasts.scorecard(lambda symbol: history, "GOOG")["kinds"]
        assert card["evening"] == {"recorded": 3, "scored": 2, "hits": 1, "own": {"scored": 2, "hits": 1}}
        assert (card["direction"]["hits"], card["direction"]["rises"]) == (1, 0)


def test_a_forecast_carries_the_time_it_was_finished(client, monkeypatch):
    """Each look at the clock is a minute later: a run takes time, and the deadline can pass meanwhile."""
    prices("2017-01-03", "2026-12-29").to_csv("Backup/GOOG.csv", index=False)
    monkeypatch.setattr(morning, "available", lambda: True)
    monkeypatch.setattr(morning, "fetch", lambda symbols: dict.fromkeys(symbols))

    def run(start):
        minutes = iter(range(100))
        monkeypatch.setattr(morning, "now_in_new_york", lambda: at(start) + pd.Timedelta(minutes=next(minutes)))
        return server.record_forecasts()

    assert run("2026-12-30 09:29") == 0  # begun before the open, finished after it
    assert run("2026-12-29 18:00") == 2
    assert set(forecasts.read()["made_at"]) == {"2026-12-29T18:01:00-05:00"}


def still(closes, end="2026-12-29"):
    """Prices whose last `closes` closes are equal, so with 15 the last 14 moves are all zero and RSI has no value."""
    df = prices("2023-01-03", end)
    df.loc[df.index[-closes:], ["Open", "High", "Low", "Close", "Adj Close"]] = 100.0
    return df


@pytest.fixture
def evening_run(client, monkeypatch):
    """Records GOOG's and AMD's forecasts on the evening of 29 December. Returns the notes it made."""
    joblib.dump(joblib.load("saved_models/GOOG.pkl"), "saved_models/AMD.pkl")
    Path("saved_models/AMD_metadata.json").write_text(Path("saved_models/GOOG_metadata.json").read_text())
    prices("2023-01-03", "2026-12-29", seed=3).to_csv("Backup/AMD.csv", index=False)
    monkeypatch.setattr(morning, "available", lambda: True)
    monkeypatch.setattr(morning, "now_in_new_york", lambda: at("2026-12-29 18:00"))

    def run(goog):
        goog.to_csv("Backup/GOOG.csv", index=False)
        notes = []
        server.record_forecasts(notes.append)
        return [n for n in notes if n.startswith("GOOG")]

    return run


def recorded():
    return {(r.symbol, r.kind) for r in forecasts.read().itertuples()}


def test_fourteen_equal_closes_still_get_a_direction_call(client, evening_run):
    assert evening_run(still(14)) == []
    assert ("GOOG", "direction") in recorded()
    assert client.get("/api/model/GOOG").json()["prediction"]["after"] == "2026-12-29"


def test_a_day_without_every_indicator_gets_no_direction_call(client, evening_run):
    note, = evening_run(still(15))
    assert "2026-12-28" in note and "2026-12-29" in note  # the last day it could have used, and the day asked for
    assert recorded() == {("GOOG", "evening"), ("AMD", "evening"), ("AMD", "direction")}
    model = client.get("/api/model/GOOG").json()
    assert model["prediction"] is None and "indicators are unavailable" in model["error"] and "Train" not in model["error"]
    assert model["score"]["auc"] == 0.51  # past scores stay


def test_direction_calls_return_once_the_price_moves(client):
    df = still(16)
    df.loc[df.index[-1], ["High", "Close", "Adj Close"]] = 100.5
    df.to_csv("Backup/GOOG.csv", index=False)
    assert client.get("/api/model/GOOG").json()["prediction"]["after"] == "2026-12-29"


def test_a_call_for_another_day_is_never_recorded(client, evening_run, monkeypatch):
    honest = server.predict_latest
    wrong = {"GOOG": {"after": "2026-12-28", "up": True, "chance_up": 0.55, "importances": []}}
    monkeypatch.setattr(server, "predict_latest", lambda symbol, *rest: wrong.get(symbol) or honest(symbol, *rest))
    note, = evening_run(prices("2023-01-03", "2026-12-29"))
    assert "2026-12-28" in note and "2026-12-29" in note
    assert recorded() == {("GOOG", "evening"), ("AMD", "evening"), ("AMD", "direction")}


def test_a_damaged_model_file_costs_only_that_stocks_direction_call(client, evening_run):
    Path("saved_models/GOOG_metadata.json").write_text('{"model_version": 2, "feat')
    note, = evening_run(prices("2023-01-03", "2026-12-29"))
    assert "no direction" in note
    assert recorded() == {("GOOG", "evening"), ("AMD", "evening"), ("AMD", "direction")}


def test_a_damaged_price_file_costs_only_that_stocks_forecasts(client, evening_run):
    Path("Backup/CME.csv").write_text("half a fi")
    evening_run(prices("2023-01-03", "2026-12-29"))
    assert recorded() == {(symbol, kind) for symbol in ("AMD", "GOOG") for kind in ("evening", "direction")}


def test_trouble_in_the_morning_or_with_the_5_day_calls_keeps_the_evening_forecasts(client, evening_run, monkeypatch):
    def broken(*args):
        raise KeyError("odd answer")

    monkeypatch.setattr(morning, "now_in_new_york", lambda: at("2026-12-30 08:15"))
    monkeypatch.setattr(morning, "fetch", dict.fromkeys)
    monkeypatch.setattr(morning, "read", broken)
    monkeypatch.setattr(beat_market, "record", broken)
    note, = evening_run(prices("2023-01-03", "2026-12-29"))
    assert "no updated range" in note
    assert recorded() == {(symbol, kind) for symbol in ("AMD", "GOOG") for kind in ("evening", "direction")}


@pytest.mark.parametrize("details", ['{"model_version": 2, "feat', '{"model_version": 2}', "[1, 2]"])
def test_the_page_is_told_when_a_model_file_is_damaged(client, details):
    Path("saved_models/GOOG_metadata.json").write_text(details)
    model = client.get("/api/model/GOOG").json()
    assert model["exists"] and "Train it again" in model["error"] and model["calls"] == model["log"] == []


def test_a_save_that_fails_halfway_leaves_the_old_model_details(client):
    save_training_metadata("GOOG", {"model_version": 1})
    endless = {"model_version": 2}
    endless["self"] = endless
    with pytest.raises(ValueError):
        save_training_metadata("GOOG", endless)
    assert load_training_metadata("GOOG") == {"model_version": 1}


class JustOver:
    """A model that finds a rise only a hair more likely than not."""
    classes_, feature_importances_ = [0, 1], [1.0]

    def predict_proba(self, rows):
        return np.array([[0.49999, 0.50001]])


def test_a_call_shown_as_up_is_scored_as_up(client, evening_run, monkeypatch):
    monkeypatch.setattr(joblib, "load", lambda path: JustOver())
    df = prices("2023-01-03", "2026-12-29")
    evening_run(df)
    assert client.get("/api/model/GOOG").json()["prediction"]["up"]
    rise = df.iloc[[-1]].assign(Date=pd.Timestamp("2026-12-30"), Close=df["Close"].iloc[-1] * 1.01)
    done = forecasts.scored({"GOOG": pd.concat([df, rise], ignore_index=True)}.get)
    assert done.loc[done["kind"] == "direction", "hit"].tolist() == [True]


def test_a_missing_day_leaves_the_forecast_unscored(client):
    days = ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28"]
    full = pd.DataFrame({"Date": pd.to_datetime(days), "Close": [100.0, 101.0, 110.0, 111.0]})
    forecasts.add([forecast(after=day) for day in days[:3]], at("2026-12-22 18:00"))
    done = forecasts.scored(lambda symbol: full.drop(1))  # no close for the 23rd
    # The 24th's close is not the next one after the 22nd, but the 28th's is after the 24th: Christmas and a weekend.
    assert done["after"].tolist() == ["2026-12-24"] and done["move"].round(4).tolist() == [0.0091]
    assert len(forecasts.scored(lambda symbol: full)) == 3


def test_a_one_off_market_closure_is_not_a_missing_day(client):
    # US markets closed on 9 January 2025 for a day of mourning, so the close after the 8th is the 10th's.
    history = pd.DataFrame({"Date": pd.to_datetime(["2025-01-08", "2025-01-10"]), "Close": [100.0, 101.0]})
    forecasts.add([forecast(after="2025-01-08")], at("2025-01-08 18:00"))
    assert forecasts.scored(lambda symbol: history)["hit"].tolist() == [True]


def test_empty_record_and_unknown_stock(client):
    card = client.get("/api/forecasts?symbol=GOOG").json()
    assert card["since"] is None and card["kinds"]["evening"]["scored"] == 0
    forecasts.add([forecast("GONE")], at("2026-12-28 18:00"))
    assert forecasts.scorecard(lambda symbol: None)["kinds"]["evening"]["scored"] == 0


# ---------- safety ----------

@pytest.mark.parametrize("path", ["/api/training/GOOG", "/api/training/stop", "/api/download/GOOG", "/api/forecasts"])
def test_other_websites_cannot_start_work(client, path):
    assert client.post(path).status_code == 403


def test_unknown_hosts_are_refused(client):
    assert client.get("/api/symbols", headers={"Host": "evil.example"}).status_code == 400


def test_scripts_are_served_as_javascript(client):
    # Windows can have .js registered as text/plain, and then the page stays blank.
    assert client.get("/app.js").headers["content-type"].startswith("text/javascript")
