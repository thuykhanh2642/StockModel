import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

LOCAL = {"X-StockModel": "1"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Work on copies, so tests never touch the real data or models."""
    for name in ("Backup", "saved_models", "ResultsCSV"):
        shutil.copytree(ROOT / name, tmp_path / name)
    monkeypatch.setattr(server, "BACKUP_DIR", tmp_path / "Backup")
    monkeypatch.setattr(server, "MODEL_DIR", tmp_path / "saved_models")
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path / "ResultsCSV")
    monkeypatch.setattr(server, "training", server.Training())
    monkeypatch.chdir(tmp_path)
    return TestClient(server.app)


def test_every_saved_ticker_is_listed_with_a_price_and_date(client):
    rows = client.get("/api/symbols").json()["symbols"]
    assert len(rows) == 11
    assert all(r["close"] > 0 and r["last_date"] for r in rows)
    assert "GOOG_TEST" not in [r["symbol"] for r in rows]


def test_search_finds_by_symbol_and_by_name(client):
    assert client.get("/api/search?q=goog").json()["results"][0]["symbol"] == "GOOG"
    assert "NVDA" in [r["symbol"] for r in client.get("/api/search?q=nvidia").json()["results"]]
    assert client.get("/api/search?q=").json()["results"] == []


def test_files_with_a_leftover_header_row_still_load(client):
    bars = client.get("/api/bars/CME").json()["bars"]
    assert len(bars) == 251
    assert bars == sorted(bars)


@pytest.mark.parametrize("symbol", ["..", "A/../B", "GOOG_TEST", "%2e%2e%2fmain", "x" * 20])
def test_bad_symbols_are_refused(client, symbol):
    assert client.get(f"/api/bars/{symbol}").status_code in (400, 404)


def test_scores_sit_beside_the_always_up_baseline(client):
    score = client.get("/api/model/GOOG").json()["score"]
    assert score["days"] == 348
    assert score["accuracy"] == pytest.approx(0.5086, abs=1e-4)
    assert score["f1"] == pytest.approx(0.6369, abs=1e-4)
    assert score["base_accuracy"] == pytest.approx(0.4971, abs=1e-4)
    assert score["base_f1"] == pytest.approx(0.6641, abs=1e-4)


def test_model_without_saved_evaluation_still_predicts(client):
    model = client.get("/api/model/NVDA").json()
    assert model["exists"] and model["score"] is None and model["prediction"]["after"] == "2023-12-29"
    assert client.get("/api/model/AAPL").json() == {"exists": False}


@pytest.mark.parametrize("path", ["/api/training/GOOG", "/api/training/stop", "/api/download/GOOG"])
def test_other_websites_cannot_start_work(client, path):
    assert client.post(path).status_code == 403


def test_unknown_hosts_are_refused(client):
    assert client.get("/api/symbols", headers={"Host": "evil.example"}).status_code == 400


def test_a_short_download_never_replaces_a_longer_history(client, monkeypatch):
    import retrivingStock

    def short_download(symbol, end_date=None):
        df = pd.read_csv(server.BACKUP_DIR / f"{symbol}.csv").tail(5)
        df.to_csv(server.BACKUP_DIR / f"{symbol}.csv", index=False)
        return df

    monkeypatch.setattr(retrivingStock, "retrieveStock", short_download)
    assert client.post("/api/download/GOOG", headers=LOCAL).status_code == 200
    assert len(client.get("/api/bars/GOOG").json()["bars"]) == 1760
    assert not list(server.BACKUP_DIR.glob("*.keep"))


def test_failed_download_explains_itself(client, monkeypatch):
    import retrivingStock

    monkeypatch.setattr(retrivingStock, "retrieveStock", lambda *a, **k: None)
    reply = client.post("/api/download/ZZZZ", headers=LOCAL)
    assert reply.status_code == 502 and "ZZZZ" in reply.json()["detail"]


def test_training_runs_once_stops_and_reports(client, monkeypatch):
    import main_training

    def fake(df, symbol, stop_event=None, max_iterations=None):
        stop_event.wait(10)
        return None, object(), []

    monkeypatch.setattr(main_training, "train_and_evaluate_model", fake)
    assert client.post("/api/training/A?rounds=0", headers=LOCAL).json()["status"] == "running"
    # A's old-format log must not break the progress report.
    assert client.get("/api/training").json()["log"] == []
    assert client.post("/api/training/BABA", headers=LOCAL).status_code == 409
    assert client.post("/api/training/stop", headers=LOCAL).json()["status"] in ("stopping", "done")
    deadline = time.time() + 5
    while client.get("/api/training").json()["status"] != "done" and time.time() < deadline:
        time.sleep(0.05)
    assert client.get("/api/training").json()["status"] == "done"


def test_scripts_are_served_as_javascript(client):
    # Windows can have .js registered as text/plain, and then the page stays blank.
    assert client.get("/app.js").headers["content-type"].startswith("text/javascript")
