"""Premarket movers for the StockModel page, using the screener in screener/market_screener.

Scans, write-ups and settings stay where the screener has always kept them
(%LOCALAPPDATA%/MarketScreener on Windows), so its history and its own app keep working.
"""

import math
import re
import sqlite3
import sys
from datetime import datetime
from datetime import time as clock
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Header, HTTPException

import pandas as pd

import gap_history
import retrivingStock

# Added last, so the screener's own launch.py and tests can never shadow StockModel's files.
sys.path.append(str(Path(__file__).resolve().parent / "screener"))

try:
    from market_screener import market as screener_market
    from market_screener import runner, storage, summary
    from market_screener import scan as screener_scan
    from market_screener.credentials import (
        CredentialError,
        environment_key,
        forget_key,
        remember_key,
        saved_key,
        secure_storage,
    )
    from market_screener.diagnostics import NEW_YORK
    from market_screener.evidence import EvidenceSet
    from market_screener.models import ModelListError, ollama_models
    from market_screener.settings import (
        WATCHLIST_LIMIT,
        Provider,
        Settings,
        load_settings,
        save_settings,
        ticker,
    )
    from market_screener.sources import label, support_note
    from market_screener.universe import cached_listings, load_funds
    from market_screener.websearch import company_name

    # Both halves download through yfinance, which cannot run two downloads at once safely.
    screener_market.YAHOO = retrivingStock.YAHOO
    PROBLEM = None
except ImportError as exc:
    PROBLEM = f"The movers page needs the package {exc.name}. Run: python -m pip install -r requirements.txt"

router = APIRouter(prefix="/api/movers")
UNREADABLE = "Saved scans could not be read. Your saved files have not been changed."


def ready() -> None:
    if PROBLEM:
        raise HTTPException(503, PROBLEM)


def local_page(x_stockmodel: str | None) -> None:
    """Other websites cannot send this header, so they cannot start work here."""
    if x_stockmodel != "1":
        raise HTTPException(403, "This action is only available from the StockModel page.")
    ready()


def current_settings() -> "Settings":
    try:
        return load_settings()
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "The screener's settings file could not be read.") from exc


def new_york_now() -> datetime:
    return datetime.now(NEW_YORK)


def scanned_days(scans: list[dict]) -> set[str]:
    """The days with a scan that found fresh prices before the open."""
    started = [(datetime.fromisoformat(s["started_at"]).astimezone(NEW_YORK), s["fresh"]) for s in scans]
    return {f"{at:%Y-%m-%d}" for at, fresh in started if fresh and summary.premarket_open(at)}


def missed_days(scans: list[dict], now: datetime | None = None) -> list[str]:
    """Trading days since the first scan whose premarket ended without one."""
    done = scanned_days(scans)
    if not done:
        return []
    now = now or new_york_now()
    today = pd.Timestamp(f"{now:%Y-%m-%d}")
    last = today if now.time() >= clock(9, 30) else today - pd.Timedelta(days=1)
    return [day for day in retrivingStock.sessions(min(done), last).strftime("%Y-%m-%d") if day not in done]


# ---------- what the page shows ----------

def job_state() -> dict | None:
    job = runner.current()
    if job is None:
        return None
    return {
        "kind": job.kind, "stage": job.stage, "done": job.done, "total": job.total, "scan_id": job.scan_id,
        "running": not job.finished, "error": job.error, "note": job.note, "recent": job.recent,
    }


def source(item: dict) -> dict:
    tag = label(item)
    url = item.get("url") or ""
    flags = ["Unconfirmed wording"] * tag.unconfirmed + ["Price-move headline"] * tag.move_story
    return {
        "title": item.get("title") or "", "url": url if url.startswith("https://") else "",
        "publisher": tag.publisher, "kind": tag.kind.value, "flags": flags,
    }


def write_up(item: dict, missing: str) -> dict:
    """One mover's write-up, with each cited source described."""
    analysis, evidence = item["analysis"], item["evidence"] or {}
    news = evidence.get("items") or []
    if analysis is None:
        return {"outcome": None, "missing": missing, "cited": [], "others": [source(n) for n in news[:5]]}
    by_id = {n.get("id"): n for n in news}
    cited = [by_id.get(c["id"], c) for c in analysis.get("citations") or []]
    cited_ids = {c["id"] for c in analysis.get("citations") or []}
    foot = [summary.plural(len(news), "news item")]
    if status := evidence.get("web_search"):
        foot.append(summary.WEB_SEARCH_WORDS.get(status, f"web search {status}"))
    if evidence.get("retrieved_at") and EvidenceSet.model_validate(evidence).late:
        foot.append("news fetched over an hour after the scan")
    if analysis.get("model"):
        foot.append(f"written by {analysis['model']}")
    category = analysis.get("category")
    return {
        "outcome": analysis["outcome"],
        "category": None if category in (None, "none") else category.replace("_", " "),
        "summary": analysis.get("summary") or "", "uncertainty": analysis.get("uncertainty") or "",
        "problem": analysis.get("problem") or "",
        "cited": [source(n) for n in cited], "caution": support_note([label(n) for n in cited]),
        "others": [source(n) for n in news if n.get("id") not in cited_ids][:5],
        "foot": " · ".join(foot),
    }


def doubtful_change(quote: dict) -> float | None:
    """Yahoo's own change, when a gap saved before splits were handled is far from it."""
    gap, yahoo = quote.get("gap_pct"), quote.get("yahoo_change_pct")
    if gap is None or yahoo is None or min(gap, yahoo) <= -100:
        return None
    return yahoo if abs(math.log((1 + gap / 100) / (1 + yahoo / 100))) > screener_scan.CLOSE_TOLERANCE else None


def quote_row(quote: dict) -> dict:
    return {
        "symbol": quote["symbol"], "name": company_name(quote["symbol"], quote.get("name") or ""),
        "gap": quote.get("gap_pct"), "price": quote.get("premarket_price"), "time": quote.get("premarket_time"),
        "close": quote.get("previous_close"), "split": quote.get("split"),
        "doubt": doubtful_change(quote),
    }


def scan_view(scans: list[dict], scan_id: int, settings: "Settings") -> dict:
    info = storage.scan_summary(scan_id)
    if info is None:
        raise HTTPException(404, "That scan was deleted.")
    counts = info.get("status_counts") or {}
    fresh, stale = counts.get("Fresh", 0), counts.get("Stale", 0)
    missing = counts.get("No premarket price today", 0)
    verdict = summary.coverage_verdict(fresh, stale, info["started_at"])
    job = runner.current()
    running = runner.busy() and job.scan_id == scan_id
    rows = storage.scan_candidates(scan_id)
    before = summary.previous_with_movers(scans, scan_id) if any(s["id"] == scan_id for s in scans) else None
    changes = summary.rank_changes(rows, storage.scan_candidates(before) if before else None)
    reason = summary.not_researched_reason(info.get("research"), running)
    reason = reason.replace("Use Research remaining.", 'Choose "Write them up" to finish.')
    movers = [
        {
            **(shown := quote_row(item["quote"])), "rank": item["rank"], "change": change,
            "history": None if shown["doubt"] is not None else gap_history.like(shown["price"], shown["gap"]),
            "watched": bool(item["quote"].get("watchlist")),
            "research": summary.research_label(item["analysis"]), "write_up": write_up(item, reason),
        }
        for item, change in zip(rows, changes, strict=True)
    ]
    ranks = {m["symbol"]: m["rank"] for m in movers}
    saved = summary.watch_rows(info, settings.watchlist)
    minimum = (info.get("filters") or {}).get("minimum_gap", settings.minimum_gap)
    checked = screener_market.MarketCheck.model_validate(info["market"]) if info.get("market") else None
    started = datetime.fromisoformat(info["started_at"]).astimezone(NEW_YORK)
    return {
        "id": scan_id, "started_at": info["started_at"], "date": f"{started:%Y-%m-%d}",
        "premarket": summary.premarket_open(started), "seconds": info.get("seconds"),
        "verdict": verdict, "low": verdict.startswith(("Low", "No")),
        "counts": {
            "total": info.get("universe_size") or 0, "fresh": fresh, "stale": stale, "missing": missing,
            "doubtful": counts.get("Previous close in doubt", 0), "failed_batches": info.get("failed_batches") or 0,
        },
        "filters": summary.filters_line(info["filters"]) if info.get("filters") else "",
        "filtered_out": info.get("filtered_out") or {},
        "market": checked and {
            "checked": checked.checked, "warning": checked.warning, "line": screener_market.market_line(checked),
            "headlines": [source(h.model_dump(mode="json")) for h in checked.headlines],
            "headlines_complete": checked.headlines_complete,
        },
        "movers": movers,
        "unfinished": 0 if running or info.get("research") == "off" else sum(map(runner.needs_research, rows)),
        "watchlist": [
            {
                **(quote_row(saved[s]) if s in saved else {"symbol": s, "name": "", "gap": None, "price": None}),
                "status": summary.watch_status(saved[s], ranks, minimum) if s in saved else "Added after this scan",
            }
            for s in settings.watchlist
        ],
    }


@router.get("")
def movers(scan: int | None = None):
    """Everything the movers page needs for one scan: the newest, unless told otherwise."""
    if PROBLEM:
        return {"available": False, "problem": PROBLEM}
    settings = current_settings()
    try:
        scans = storage.recent_scans(limit=50)
        chosen = scan if scan is not None else scans[0]["id"] if scans else None
        view = scan_view(scans, chosen, settings) if chosen is not None else None
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise HTTPException(500, UNREADABLE) from exc
    today = f"{new_york_now():%Y-%m-%d}"
    missed = missed_days(scans)[-1:]
    # Only a miss that nothing has followed: an old one cannot be put right.
    latest = missed[0] if missed and missed[0] > max(scanned_days(scans)) else None
    return {
        "available": True,
        "open": summary.premarket_open(),
        "missed": latest, "today": today,
        "job": job_state(),
        "scans": [{"id": s["id"], "started_at": s["started_at"], "movers": s["candidates"]} for s in scans],
        "scan": view,
        "settings": settings.model_dump(include={*summary.SCAN_SETTINGS, "watchlist"}),
        "writer": f"{settings.provider.value}: {settings.model}",
    }


@router.get("/job")
def job():
    ready()
    return job_state()


@router.get("/names")
def names(q: str = ""):
    """Stocks and ETFs by ticker or name, from the list the last scan downloaded."""
    ready()
    query = q.strip().upper()
    if not query:
        return {"results": []}
    try:
        known = {**load_funds(), **{x.symbol: company_name(x.symbol, x.name) for x in cached_listings()}}
    except (OSError, ValueError):
        known = {}
    dashed = query.replace(".", "-")
    ranked = sorted(
        (0 if s == dashed else 1 if s.startswith(dashed) else 2 if n.upper().startswith(query) else 3, len(s), s, n)
        for s, n in known.items()
        if s.startswith(dashed) or n.upper().startswith(query) or f" {query}" in n.upper()
    )
    return {"results": [{"symbol": s, "name": n} for _, _, s, n in ranked[:8]]}


# ---------- actions ----------

KEY = re.compile(r"[!-~]{8,200}")
session = {"key": None}  # only where there is no secure storage: gone when the server stops


def firecrawl_key() -> str | None:
    try:
        return session["key"] or saved_key("Firecrawl")
    except CredentialError:
        return None


def key_state() -> str:
    """Whether there is a Firecrawl key, and where. The key itself never leaves the server."""
    if session["key"]:
        return "session"
    if environment_key("Firecrawl"):
        return "environment"
    try:
        return "saved" if saved_key("Firecrawl") else "none"
    except CredentialError:
        return "unreadable"


def models_at(settings: "Settings") -> dict:
    try:
        models = [name for name, _ in ollama_models(settings)]
    except ModelListError as exc:
        return {"models": [], "problem": str(exc)}
    return {"models": models, "problem": None if models else (
        "Ollama is running but has no models yet. Install one in a terminal, such as: ollama pull qwen3.5:9b")}


def with_ollama(changes: dict[str, Any]) -> "Settings":
    """The current settings with a new Ollama address or model, refused unless both are allowed."""
    if unknown := set(changes) - {"ollama_url", "model"}:
        raise HTTPException(400, f"These settings cannot be changed here: {', '.join(sorted(unknown))}.")
    values = {name: value.strip() if isinstance(value, str) else value for name, value in changes.items()}
    try:
        return Settings(**{**current_settings().model_dump(), **values, "provider": Provider.OLLAMA})
    except ValueError as exc:
        raise HTTPException(
            400, "Check the model name and the address. It must be this computer or one on your home network, "
            "such as http://127.0.0.1:11434.") from exc


@router.get("/connections")
def connections():
    """Read only when the settings are opened: it asks Ollama which models it has."""
    ready()
    settings = current_settings()
    return {
        "ollama_url": settings.ollama_url, "model": settings.model, **models_at(settings),
        "key": key_state(), "secure": secure_storage(), "credits": settings.web_search_max_credits,
    }


@router.post("/connections/models")
def list_models(changes: dict[str, Any] = Body(), x_stockmodel: str | None = Header(default=None)):
    """The models at an address that has not been saved yet."""
    local_page(x_stockmodel)
    return models_at(with_ollama(changes))


@router.post("/connections")
def save_connections(changes: dict[str, Any] = Body(), x_stockmodel: str | None = Header(default=None)):
    local_page(x_stockmodel)
    updated = with_ollama(changes)
    try:
        save_settings(updated)
    except OSError as exc:
        raise HTTPException(500, "The settings could not be saved.") from exc
    return {"ollama_url": updated.ollama_url, "model": updated.model}


@router.post("/key")
def save_key(changes: dict[str, Any] = Body(), x_stockmodel: str | None = Header(default=None)):
    """Keep the Firecrawl key in the system's credential store. Errors never repeat it."""
    local_page(x_stockmodel)
    key = changes.get("key")
    key = key.strip() if isinstance(key, str) else ""
    if not KEY.fullmatch(key):
        raise HTTPException(400, "That does not look like a Firecrawl key. Copy it again from your Firecrawl account.")
    if not secure_storage():
        session["key"] = key
        return {"key": key_state()}
    try:
        remember_key("Firecrawl", key)
    except CredentialError:
        raise HTTPException(500, "The key could not be saved securely, so it was not saved.") from None
    return {"key": key_state()}


@router.post("/key/forget")
def remove_key(x_stockmodel: str | None = Header(default=None)):
    local_page(x_stockmodel)
    session["key"] = None
    if secure_storage():
        try:
            forget_key("Firecrawl")
        except CredentialError as exc:
            raise HTTPException(500, "The saved key could not be removed.") from exc
    return {"key": key_state()}


@router.post("/scan")
def scan(x_stockmodel: str | None = Header(default=None)):
    local_page(x_stockmodel)
    settings = current_settings()
    if not runner.start_scan(settings, settings.write_ups, firecrawl_key()):
        raise HTTPException(409, "A scan or its write-ups are still running.")
    return job_state()


@router.post("/research/{scan_id}")
def research(scan_id: int, x_stockmodel: str | None = Header(default=None)):
    """Finish a saved scan's write-ups."""
    local_page(x_stockmodel)
    if storage.scan_summary(scan_id) is None:
        raise HTTPException(404, "That scan was deleted.")
    if not runner.start_research(scan_id, current_settings(), firecrawl_key()):
        raise HTTPException(409, "A scan or its write-ups are still running.")
    return job_state()


@router.post("/settings")
def change_settings(changes: dict[str, Any] = Body(), x_stockmodel: str | None = Header(default=None)):
    """Scan settings and the watchlist. They apply to the next scan."""
    local_page(x_stockmodel)
    if unknown := set(changes) - {*summary.SCAN_SETTINGS, "watchlist"}:
        raise HTTPException(400, f"These settings cannot be changed here: {', '.join(sorted(unknown))}.")
    if "watchlist" in changes:
        entries = changes["watchlist"]
        if not isinstance(entries, list) or len(entries) > WATCHLIST_LIMIT:
            raise HTTPException(400, f"The watchlist holds at most {WATCHLIST_LIMIT} stocks.")
        for entry in entries:
            try:
                ticker(str(entry))
            except ValueError as exc:
                raise HTTPException(400, f"{str(entry)[:20]} is not a ticker symbol.") from exc
    try:
        updated = Settings(**{**current_settings().model_dump(), **changes})
    except ValueError as exc:
        raise HTTPException(400, "Check the values: one of them is outside its allowed range.") from exc
    try:
        save_settings(updated)
    except OSError as exc:
        raise HTTPException(500, "The settings could not be saved.") from exc
    return updated.model_dump(include={*summary.SCAN_SETTINGS, "watchlist"})
