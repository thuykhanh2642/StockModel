"""The premarket movers API. Works on a temporary data folder and never goes online."""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import movers  # noqa: E402
import retrivingStock  # noqa: E402
import server  # noqa: E402

if movers.PROBLEM:
    pytest.skip(movers.PROBLEM, allow_module_level=True)

from market_screener import pipeline, runner, storage  # noqa: E402
from market_screener import market as screener_market  # noqa: E402
from market_screener.analysis import Analysis, Citation  # noqa: E402
from market_screener.diagnostics import NEW_YORK  # noqa: E402
from market_screener.evidence import Evidence, EvidenceSet  # noqa: E402
from market_screener.scan import QuoteRow, ScanResult, Status  # noqa: E402
from market_screener.models import ModelListError  # noqa: E402
from market_screener.settings import load_settings  # noqa: E402

LOCAL = {"X-StockModel": "1"}
AT = datetime(2026, 12, 30, 8, 15, tzinfo=NEW_YORK)


def row(symbol, gap, **extra):
    return QuoteRow(**{
        "symbol": symbol, "name": f"{symbol} Inc.", "exchange": "Nasdaq", "status": Status.FRESH, "previous_close": 10.0,
        "premarket_price": 10 + gap / 10, "premarket_time": AT, "gap_pct": gap, "yahoo_change_pct": gap, **extra})


def result(*rows, at=AT, **extra):
    return ScanResult(**{
        "started_at": at, "finished_at": at, "seconds": 1.0, "universe_size": 5900, "batch_size": 150, "batches": 40,
        "failed_batches": 0, "batch_seconds_max": 0.4, "market_states": {}, "filtered_out": {}, "candidates": list(rows),
        "status_counts": {"Fresh": 900, "Stale": 1000}, "rows": list(rows), **extra})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_SCREENER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_job", None)
    # A pretend credential store: tests must never read or change the real one.
    vault = {}
    monkeypatch.delenv("MARKET_SCREENER_FIRECRAWL_KEY", raising=False)
    monkeypatch.setattr(movers, "saved_key", vault.get)
    monkeypatch.setattr(movers, "remember_key", vault.__setitem__)
    monkeypatch.setattr(movers, "forget_key", lambda account: vault.pop(account, None))
    monkeypatch.setattr(movers, "secure_storage", lambda: True)
    monkeypatch.setitem(movers.session, "key", None)
    monkeypatch.setattr(movers, "ollama_models", lambda settings: [("llama3:8b", ""), ("qwen3.5:9b", "")])
    yield TestClient(server.app)
    runner.wait()


def test_first_visit_has_no_scans(client):
    page = client.get("/api/movers").json()
    assert page["available"] and page["scan"] is None and page["scans"] == []
    assert page["settings"]["minimum_gap"] == 5.0 and "ollama_url" not in page["settings"]


def test_scan_shows_ranks_changes_and_watchlist(client):
    client.post("/api/movers/settings", json={"watchlist": ["goog", "BRK.B"]}, headers=LOCAL)
    storage.save_scan(result(row("AAA", 9.0), row("GOOG", 6.0), at=AT - timedelta(minutes=45)))
    goog = row("GOOG", -12.0, watchlist=True)
    storage.save_scan(result(goog, row("AAA", 9.0), row("NEW", 5.5), watchlist=[goog]))
    page = client.get("/api/movers").json()
    scan = page["scan"]
    assert [(m["symbol"], m["rank"]) for m in scan["movers"]] == [("GOOG", 1), ("AAA", 2), ("NEW", 3)]
    assert [m["change"][:1] for m in scan["movers"]] == ["▲", "▼", "N"]
    assert [(w["symbol"], w["status"]) for w in scan["watchlist"]] == [("GOOG", "Mover #1"), ("BRK-B", "Added after this scan")]
    assert scan["date"] == "2026-12-30" and scan["verdict"].startswith("Good coverage")
    older = client.get(f"/api/movers?scan={page['scans'][1]['id']}").json()["scan"]
    assert len(older["movers"]) == 2


def test_write_up_describes_its_sources_and_drops_unsafe_links(client):
    scan_id = storage.save_scan(result(row("GOOG", -7.0)))
    items = [
        Evidence(id="E1", title="EU fines Google", publisher="Reuters", url="https://news.example/a", published_at=AT),
        Evidence(id="E2", title="Why shares are down", publisher="Motley Fool", url="javascript:alert(1)", published_at=AT),
    ]
    evidence = EvidenceSet(symbol="GOOG", retrieved_at=AT, complete=True, items=items, as_of=AT)
    storage.save_research(scan_id, evidence, Analysis(
        symbol="GOOG", outcome="Documented event", category="regulatory", summary="A fine.", analyzed_at=AT,
        citations=[Citation(id="E1", title="EU fines Google", url="https://news.example/a")]))
    story = client.get("/api/movers").json()["scan"]["movers"][0]["write_up"]
    assert story["outcome"] == "Documented event" and story["category"] == "regulatory"
    assert [(s["title"], s["kind"]) for s in story["cited"]] == [("EU fines Google", "News report")]
    assert story["others"][0]["url"] == ""


def test_gaps_saved_before_splits_were_handled_are_doubted(client):
    storage.save_scan(result(row("JEM", 2040.5, yahoo_change_pct=7.0), row("WIMI", 258.0)))
    jem, wimi = client.get("/api/movers").json()["scan"]["movers"]
    assert jem["doubt"] == 7.0 and wimi["doubt"] is None


def test_market_warning_reaches_the_page(client):
    check = screener_market.MarketCheck(
        checked=True, warning=True, companies=30, falling=28, rising=2, typical_gap=3.8, range_used=1.5)
    storage.save_scan(result(row("AAA", 9.0), market=check.model_dump(mode="json")))
    market = client.get("/api/movers").json()["scan"]["market"]
    assert market["warning"] and "28 of 30 were down" in market["line"]


def test_scan_runs_in_the_background_one_at_a_time(client, monkeypatch):
    release = []

    def slow(settings, on_progress=None):
        while not release:
            time.sleep(0.01)
        scan = result(row("AAA", 9.0))
        return scan, storage.save_scan(scan), Path("x")

    monkeypatch.setattr(pipeline, "scan_and_save", slow)
    client.post("/api/movers/settings", json={"write_ups": False}, headers=LOCAL)
    assert client.post("/api/movers/scan", headers=LOCAL).json()["running"]
    assert client.post("/api/movers/scan", headers=LOCAL).status_code == 409
    release.append(1)
    runner.wait()
    job = client.get("/api/movers/job").json()
    assert not job["running"] and job["error"] is None
    assert client.get("/api/movers").json()["scan"]["movers"][0]["symbol"] == "AAA"


@pytest.mark.parametrize("changes", [
    {"watchlist": ["not a ticker"]}, {"watchlist": ["A"] * 31}, {"watchlist": "GOOG"}, {"minimum_gap": -1},
    {"ollama_url": "http://evil.example"}, {"maximum_candidates": "lots"},
])
def test_bad_settings_are_refused_and_nothing_changes(client, changes):
    before = load_settings()
    assert client.post("/api/movers/settings", json=changes, headers=LOCAL).status_code == 400
    assert load_settings() == before


@pytest.mark.parametrize("path", [
    "scan", "research/1", "settings", "connections", "connections/models", "key", "key/forget"])
def test_other_websites_cannot_start_work(client, path):
    assert client.post(f"/api/movers/{path}", json={}).status_code == 403


def test_ollama_model_and_address_can_be_changed(client):
    now = client.get("/api/movers/connections").json()
    assert now["models"] == ["llama3:8b", "qwen3.5:9b"] and now["problem"] is None and now["key"] == "none"
    changes = {"ollama_url": " http://192.168.1.20:11434/ ", "model": "llama3:8b"}
    assert client.post("/api/movers/connections", json=changes, headers=LOCAL).status_code == 200
    saved = load_settings()
    assert (saved.ollama_url, saved.model) == ("http://192.168.1.20:11434", "llama3:8b")
    assert client.get("/api/movers").json()["writer"] == "Ollama: llama3:8b"


@pytest.mark.parametrize("changes", [
    {"ollama_url": "http://evil.example:11434"}, {"ollama_url": "http://169.254.169.254"}, {"ollama_url": "https://127.0.0.1"},
    {"ollama_url": "file:///c:/"}, {"ollama_url": 5}, {"model": "bad name; rm"}, {"provider": "OpenAI API"}, {"watchlist": []},
])
def test_ollama_must_be_at_home(client, monkeypatch, changes):
    def reached(settings):
        raise AssertionError("no request may be made to a refused address")

    monkeypatch.setattr(movers, "ollama_models", reached)
    before = load_settings()
    for path in ("connections", "connections/models"):
        assert client.post(f"/api/movers/{path}", json=changes, headers=LOCAL).status_code == 400
    assert load_settings() == before


def test_unreachable_ollama_is_explained(client, monkeypatch):
    def down(settings):
        raise ModelListError("Could not reach Ollama. Start Ollama and check its address.")

    monkeypatch.setattr(movers, "ollama_models", down)
    now = client.get("/api/movers/connections").json()
    assert now["models"] == [] and "Start Ollama" in now["problem"] and now["model"] == "qwen3.5:9b"


def test_key_is_saved_used_and_removed_but_never_sent_back(client):
    secret = "fc-test-0123456789"
    replies = [client.post("/api/movers/key", json={"key": f" {secret} "}, headers=LOCAL)]
    assert replies[0].json() == {"key": "saved"} and movers.firecrawl_key() == secret
    replies += [client.get("/api/movers/connections"), client.get("/api/movers")]
    assert all(secret not in reply.text for reply in replies)
    assert client.post("/api/movers/key/forget", headers=LOCAL).json() == {"key": "none"}
    assert movers.firecrawl_key() is None


@pytest.mark.parametrize("body", [
    {"key": "short"}, {"key": "has a space inside it"}, {"key": "line\nbreak-0123456789"}, {"key": ["fc-0123456789"]}, {"key": "x" * 201}, {},
])
def test_bad_keys_are_refused_without_repeating_them(client, body):
    reply = client.post("/api/movers/key", json=body, headers=LOCAL)
    assert reply.status_code == 400 and client.get("/api/movers/connections").json()["key"] == "none"
    assert str(body.get("key")) not in reply.text


def test_failed_storage_never_leaves_the_key_behind(client, monkeypatch):
    def broken(account, secret):
        raise movers.CredentialError(f"could not store {secret}")

    monkeypatch.setattr(movers, "remember_key", broken)
    reply = client.post("/api/movers/key", json={"key": "fc-test-0123456789"}, headers=LOCAL)
    assert reply.status_code == 500 and "fc-test" not in reply.text and movers.firecrawl_key() is None


def test_without_a_credential_store_the_key_lasts_until_the_server_stops(client, monkeypatch, tmp_path):
    monkeypatch.setattr(movers, "secure_storage", lambda: False)
    assert client.post("/api/movers/key", json={"key": "fc-test-0123456789"}, headers=LOCAL).json() == {"key": "session"}
    assert movers.firecrawl_key() == "fc-test-0123456789"
    assert all(b"fc-test" not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


def test_deleted_scans_say_so(client):
    storage.save_scan(result(row("AAA", 9.0)))
    assert client.get("/api/movers?scan=99").status_code == 404
    assert client.post("/api/movers/research/99", headers=LOCAL).status_code == 404


def test_missing_packages_leave_the_rest_working(client, monkeypatch):
    monkeypatch.setattr(movers, "PROBLEM", "The movers page needs the package httpx.")
    assert client.get("/api/movers").json() == {"available": False, "problem": "The movers page needs the package httpx."}
    assert client.post("/api/movers/scan", headers=LOCAL).status_code == 503


def test_both_halves_take_turns_downloading():
    assert screener_market.YAHOO is retrivingStock.YAHOO
