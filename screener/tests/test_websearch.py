import json
import os
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from market_screener import pipeline
from market_screener.analysis import Outcome, analyze, build_prompt
from market_screener.evidence import EvidenceSet, add_web_results
from market_screener.pipeline import research_candidates
from market_screener.settings import Settings
from market_screener.storage import save_scan, scan_candidates
from market_screener.websearch import (
    FirecrawlSearch,
    SearchError,
    SearchStatus,
    company_query,
    newest,
    out_by,
    parse_search_items,
    time_filter,
    too_old,
)
from tests.test_analysis import MOVE, FakeProvider, answer
from tests.test_pipeline import news, row, scan_result

NOW = datetime(2026, 12, 2, 13, 0, tzinfo=UTC)
NEWS_ITEM = {
    "title": "Acme wins big contract",
    "url": "https://wire.example/acme-contract",
    "snippet": "Acme signed a five-year deal.",
    "date": "3 hours ago",
}


class FakePost:
    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, url, body):
        self.bodies.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def searcher(tmp_path, *replies, cap=20):
    post = FakePost(*replies)
    return FirecrawlSearch("fc-test", cap, cache_dir=tmp_path, post=post), post


def ok(items=(NEWS_ITEM,), credits=2):
    return 200, {"success": True, "data": {"news": list(items)}, "creditsUsed": credits}


def test_company_query_drops_share_class_wording():
    name = "Glass House Brands Inc. Subordinate Voting Shares"
    assert company_query("GLAS", name) == '"Glass House Brands Inc." GLAS stock'
    assert company_query("AAPL", "Apple Inc. - Common Stock") == '"Apple Inc." AAPL stock'
    assert company_query("BF-B", "Brown Forman Inc Class B Common Stock").startswith(
        '"Brown Forman Inc"'
    )


def test_time_filter():
    assert [time_filter(h) for h in (1, 24, 48)] == ["qdr:h", "qdr:d", "qdr:w"]


def test_search_counts_credits_and_caches(tmp_path):
    search, post = searcher(tmp_path, ok(credits=2))
    assert search.search("ACME", "Acme Corp", 24) == [NEWS_ITEM]
    assert search.search("ACME", "Acme Corp", 24) == [NEWS_ITEM]  # served from cache
    assert len(post.bodies) == 1 and search.credits_used == 2
    body = post.bodies[0]
    assert body["sources"] == ["news"] and body["tbs"] == "qdr:d" and body["limit"] == 10


def test_search_stops_at_the_credit_cap(tmp_path):
    search, post = searcher(tmp_path, ok(), cap=3)
    search.search("ONE", "One Inc", 24)
    with pytest.raises(SearchError) as error:
        search.search("TWO", "Two Inc", 24)
    assert error.value.status == SearchStatus.CAPPED and len(post.bodies) == 1


@pytest.mark.parametrize(
    "reply, status",
    [
        ((401, {"error": "Invalid token fc-test"}), SearchStatus.KEY_REJECTED),
        ((402, {"error": "Insufficient credits"}), SearchStatus.OUT_OF_CREDITS),
        ((429, {}), SearchStatus.RATE_LIMITED),
        ((500, {"success": False}), SearchStatus.FAILED),
        ((200, {"success": False}), SearchStatus.FAILED),
        (httpx.ConnectTimeout("timed out"), SearchStatus.FAILED),
    ],
)
def test_search_failures_become_statuses(tmp_path, reply, status):
    search, _ = searcher(tmp_path, reply)
    with pytest.raises(SearchError) as error:
        search.search("ACME", "Acme Corp", 24)
    assert error.value.status == status
    assert "fc-test" not in str(error.value) and search.credits_used == 0


def test_parse_search_items():
    raw = [NEWS_ITEM, {"title": "No link"}, {"title": "Plain", "url": "http://x.example"}]
    items = parse_search_items(raw)
    assert len(items) == 1
    assert items[0]["publisher"] == "wire.example" and items[0]["date_text"] == "3 hours ago"
    assert items[0]["published_at"] is None and items[0]["source"] == "Web search"


@pytest.mark.parametrize(
    "date, surely_out_after",
    [
        ("3 hours ago", -180),
        ("1 hour ago", -60),
        ("an hour ago", -60),
        ("2 minutes ago", -2),
        ("1 day ago", -24 * 60),
        ("5 mins ago", -5),
        ("2 hrs ago", -120),
        ("30 seconds ago", -0.5),
        ("Just now", 0),  # could be as new as the search itself
        ("Today", 0),
        ("Dec 2, 2026", 0),  # today
        # Up to the last moment of that day in New York; the search is at 08:00 there.
        ("Yesterday", -8 * 60),
        ("Dec 1, 2026", -8 * 60),
        ("December 1, 2026", -8 * 60),
        ("2026-12-01", -8 * 60),
        ("2026-12-01T15:00:00Z", -8 * 60),
        ("Nov 20, 2026", -(11 * 24 + 8) * 60),
    ],
)
def test_a_web_result_counts_only_once_it_was_surely_out(date, surely_out_after):
    item = parse_search_items([{**NEWS_ITEM, "date": date}])[0]
    moment = NOW + timedelta(minutes=surely_out_after)
    assert out_by(item, moment, searched_at=NOW)
    assert not out_by(item, moment - timedelta(seconds=1), searched_at=NOW)


@pytest.mark.parametrize("date", ["", "Recently", "Feb 30, 2026", "20/11/2026", "Dec 20, 2026"])
def test_a_web_result_of_unknown_age_never_counts(date):
    item = parse_search_items([{**NEWS_ITEM, "date": date}])[0]
    assert newest(item, NOW) is None
    assert not out_by(item, NOW + timedelta(days=1), searched_at=NOW)


def test_an_impossibly_old_web_result_is_just_old():
    item = parse_search_items([{**NEWS_ITEM, "date": "9999 years ago"}])[0]
    assert too_old(item, NOW - timedelta(days=7), searched_at=NOW)


def cached_dates(tmp_path, monkeypatch, *dates, hours=48):
    """What is kept of an answer Firecrawl gave 20 minutes ago, before the scan's price."""
    items = [
        {**NEWS_ITEM, "date": date, "url": f"https://wire.example/{n}"}
        for n, date in enumerate(dates)
    ]
    search, _ = searcher(tmp_path / "cache", ok(items))
    search.search("NONEWS", "NONEWS Inc.", hours)
    file = next((tmp_path / "cache").glob("*.json"))
    os.utime(file, (time.time() - 20 * 60,) * 2)
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    stock = row("NONEWS", 12.0)
    scan_id = save_scan(scan_result(stock), tmp_path)
    settings = Settings(news_lookback_hours=hours)
    return pipeline.collect_evidence(scan_id, [stock], settings, tmp_path, news, search)[0]


def test_dates_in_a_cached_answer_are_held_to_the_lookback(tmp_path, monkeypatch):
    dates = ["Nov 20, 2026", "Nov 29, 2026", "Dec 1, 2026", "Yesterday", "", "Recently"]
    evidence = cached_dates(tmp_path, monkeypatch, *dates)
    assert [item.date_text for item in evidence.items] == ["Dec 1, 2026", "Yesterday"]
    assert evidence.complete and evidence.web_search == "searched"


@pytest.mark.parametrize(
    "dates, status",
    [
        (["Nov 20, 2026", "6 days ago"], "searched"),  # surely too old: nothing was found
        (["Nov 20, 2026", "Recently"], "gave no clear answer"),  # one may be from the window
    ],
)
def test_only_results_of_unknown_age_are_not_no_news(tmp_path, monkeypatch, dates, status):
    evidence = cached_dates(tmp_path, monkeypatch, *dates)
    assert evidence.items == [] and evidence.web_search == status


def test_a_malformed_web_link_costs_only_itself(tmp_path, monkeypatch):
    bad = {**NEWS_ITEM, "url": "https://[bad/acme"}
    result = scan_result(row("NONEWS", 12.0), row("BIG", 8.0))
    scan_id = save_scan(result, tmp_path)
    search, _ = searcher(tmp_path / "cache", ok([bad, NEWS_ITEM]))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    analyses = research_candidates(
        scan_id, result, Settings(), FakeProvider(answer()), tmp_path, news=news, search=search
    )
    assert len(analyses) == 2
    evidence = EvidenceSet.model_validate(scan_candidates(scan_id, tmp_path)[0]["evidence"])
    assert [item.url for item in evidence.items] == [NEWS_ITEM["url"]]


def test_a_malformed_web_link_is_not_no_news(tmp_path, monkeypatch):
    bad = {**NEWS_ITEM, "url": "https://[bad/acme"}
    search, _ = searcher(tmp_path / "cache", ok([bad, {**NEWS_ITEM, "date": "6 days ago"}]))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    stock = row("NONEWS", 12.0)
    scan_id = save_scan(scan_result(stock), tmp_path)
    evidence = pipeline.collect_evidence(scan_id, [stock], Settings(), tmp_path, news, search)[0]
    assert evidence.items == [] and evidence.web_search == "gave no clear answer"


def test_web_results_from_after_the_price_are_left_out(tmp_path, monkeypatch):
    dates = ["3 hours ago", "12 minutes ago", "9 minutes ago", ""]
    items = [
        {**NEWS_ITEM, "date": date, "url": f"https://wire.example/{n}"}
        for n, date in enumerate(dates)
    ]
    result = scan_result(row("NONEWS", 12.0))  # priced a minute before NOW
    scan_id = save_scan(result, tmp_path)
    search, _ = searcher(tmp_path / "cache", ok(items))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW + timedelta(minutes=9))
    research_candidates(scan_id, result, Settings(), None, tmp_path, news=news, search=search)
    evidence = EvidenceSet.model_validate(scan_candidates(scan_id, tmp_path)[0]["evidence"])
    assert [item.date_text for item in evidence.items] == ["3 hours ago", "12 minutes ago"]


@pytest.mark.parametrize(
    "hours, kept",
    [
        (2, ["1 hour ago", "2 hours ago"]),
        (24, ["1 hour ago", "2 hours ago", "12 hours ago", "1 day ago"]),
        (48, ["1 hour ago", "2 hours ago", "12 hours ago", "1 day ago", "2 days ago"]),
    ],
)
def test_web_results_older_than_the_lookback_are_left_out(tmp_path, monkeypatch, hours, kept):
    dates = ["1 hour ago", "2 hours ago", "12 hours ago", "1 day ago", "2 days ago", "6 days ago"]
    items = [
        {**NEWS_ITEM, "date": date, "url": f"https://wire.example/{n}"}
        for n, date in enumerate(dates)
    ]
    result = scan_result(row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    search, _ = searcher(tmp_path / "cache", ok(items))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    settings = Settings(news_lookback_hours=hours)
    research_candidates(scan_id, result, settings, None, tmp_path, news=news, search=search)
    evidence = EvidenceSet.model_validate(scan_candidates(scan_id, tmp_path)[0]["evidence"])
    assert [item.date_text for item in evidence.items] == kept
    assert evidence.lookback_hours == hours  # so an old scan can still be checked


@pytest.mark.parametrize("minutes, kept", [(0, ["2 hours ago"]), (29, [])])
def test_the_age_of_a_cached_answer_counts(tmp_path, monkeypatch, minutes, kept):
    items = [{**NEWS_ITEM, "date": "2 hours ago"}]
    search, post = searcher(tmp_path / "cache", ok(items))
    search.search("NONEWS", "NONEWS Inc.", 2)
    file = next((tmp_path / "cache").glob("*.json"))
    os.utime(file, (time.time() - 60 * minutes,) * 2)
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    stock = row("NONEWS", 12.0)
    scan_id = save_scan(scan_result(stock), tmp_path)
    settings = Settings(news_lookback_hours=2)
    evidence = pipeline.collect_evidence(scan_id, [stock], settings, tmp_path, news, search)[0]
    assert len(post.bodies) == 1  # the second search came from the cache
    assert [item.date_text for item in evidence.items] == kept
    # The words are counted from when Firecrawl answered, so that moment is kept with them.
    age = NOW - evidence.web_searched_at
    assert timedelta(minutes=minutes) <= age < timedelta(minutes=minutes, seconds=30)


def test_a_cached_answer_that_was_already_out_is_kept(tmp_path, monkeypatch):
    # "Just now" 29 minutes ago is older than a price from one minute ago.
    search, _ = searcher(tmp_path / "cache", ok([{**NEWS_ITEM, "date": "Just now"}]))
    search.search("NONEWS", "NONEWS Inc.", 24)
    file = next((tmp_path / "cache").glob("*.json"))
    os.utime(file, (time.time() - 29 * 60,) * 2)
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    stock = row("NONEWS", 12.0)
    scan_id = save_scan(scan_result(stock), tmp_path)
    evidence = pipeline.collect_evidence(scan_id, [stock], Settings(), tmp_path, news, search)[0]
    assert [item.date_text for item in evidence.items] == ["Just now"]


@pytest.mark.parametrize(
    "payload",
    [
        {"success": True},  # Firecrawl's own code answers like this after an internal error
        {"success": True, "data": {}},
        {"success": True, "data": None},
        {"success": True, "data": []},
        {"success": True, "data": {"news": None}},
        {"success": True, "data": {"news": "oops"}},
        {"success": True, "data": {"news": ["oops"]}},
        {"success": True, "data": {"news": [{"error": "x"}]}},
        {"success": True, "data": {"news": [{**NEWS_ITEM, "date": None}]}},
        {"success": True, "data": {"news": [{**NEWS_ITEM, "date": "Recently"}]}},
        {"success": True, "data": {"news": [{**NEWS_ITEM, "url": "https://[bad/acme"}]}},
    ],
)
def test_an_unclear_web_answer_is_not_no_news(tmp_path, monkeypatch, payload):
    result = scan_result(row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    search, _ = searcher(tmp_path / "cache", (200, payload))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    analysis = research_candidates(
        scan_id, result, Settings(), FakeProvider(answer()), tmp_path, news=news, search=search
    )[0]
    assert analysis.outcome == Outcome.INCOMPLETE
    assert analysis.problem == "No Yahoo news, and web search gave no clear answer"


def test_a_web_search_that_found_nothing_says_so(tmp_path, monkeypatch):
    result = scan_result(row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    search, _ = searcher(tmp_path / "cache", ok([]))
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW)
    analysis = research_candidates(
        scan_id, result, Settings(), FakeProvider(answer()), tmp_path, news=news, search=search
    )[0]
    assert analysis.outcome == Outcome.NO_CATALYST


def test_an_empty_web_search_does_not_hide_that_yahoo_failed():
    failed_yahoo = EvidenceSet(symbol="ACME", retrieved_at=NOW, complete=False)
    merged = add_web_results(failed_yahoo, [], "searched")
    result = analyze(MOVE, merged, FakeProvider(answer()))
    assert (result.outcome, result.problem) == (Outcome.INCOMPLETE, "News retrieval failed")


def test_web_results_continue_numbering_and_complete_research():
    failed_yahoo = EvidenceSet(symbol="ACME", retrieved_at=NOW, complete=False)
    merged = add_web_results(failed_yahoo, parse_search_items([NEWS_ITEM] * 2), "searched")
    assert [item.id for item in merged.items] == ["E1"]  # duplicate URL dropped
    assert merged.complete and merged.web_search == "searched"
    prompt = build_prompt(MOVE, merged)
    assert "[E1] 3 hours ago | wire.example | Acme wins big contract" in prompt


@pytest.mark.parametrize(
    "status, complete, outcome, problem",
    [
        ("searched", True, Outcome.NO_CATALYST, "No news on Yahoo Finance or web search"),
        ("not set up", True, Outcome.NO_CATALYST, "No Yahoo news; web search not set up"),
        (
            "out of credits",
            True,
            Outcome.INCOMPLETE,
            "No Yahoo news, and web search out of credits",
        ),
        (
            "skipped: credit cap reached",
            True,
            Outcome.INCOMPLETE,
            "No Yahoo news, and web search skipped: credit cap reached",
        ),
        ("not set up", False, Outcome.INCOMPLETE, "News retrieval failed"),
    ],
)
def test_empty_evidence_labels(status, complete, outcome, problem):
    evidence = EvidenceSet(symbol="ACME", retrieved_at=NOW, complete=complete, web_search=status)
    provider = FakeProvider(answer())
    result = analyze(MOVE, evidence, provider)
    assert (result.outcome, result.problem) == (outcome, problem)
    assert provider.calls == 0


def test_pipeline_searches_only_stocks_without_yahoo_news(tmp_path):
    result = scan_result(row("BIG", 20.0), row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    search, post = searcher(tmp_path / "cache", ok())
    reply = json.dumps(answer(citations=["E1"], event_type="contract_partnership"))

    class Provider(FakeProvider):
        def complete(self, system, user, schema):
            return reply, {"output_tokens": 5}

    analyses = research_candidates(
        scan_id, result, Settings(), Provider(), directory=tmp_path, news=news, search=search
    )
    assert len(post.bodies) == 1 and "NONEWS" in post.bodies[0]["query"]
    assert [a.outcome for a in analyses] == [Outcome.DOCUMENTED_EVENT] * 2
    assert analyses[1].citations[0].url == "https://wire.example/acme-contract"


def test_pipeline_without_key_labels_not_set_up(tmp_path):
    result = scan_result(row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    analyses = research_candidates(
        scan_id, result, Settings(), FakeProvider(answer()), directory=tmp_path, news=news
    )
    assert analyses[0].problem == "No Yahoo news; web search not set up"


def test_zero_credit_cap_turns_web_search_off(tmp_path):
    search, post = searcher(tmp_path, ok(), cap=0)
    with pytest.raises(SearchError) as error:
        search.search("ACME", "Acme Corp", 24)
    assert error.value.status == SearchStatus.OFF and post.bodies == []
    evidence = EvidenceSet(symbol="ACME", retrieved_at=NOW, complete=True, web_search="off")
    result = analyze(MOVE, evidence, FakeProvider(answer()))
    assert result.outcome == Outcome.NO_CATALYST  # a setting, not a failure
    assert "web search is off" in result.problem


def test_web_search_is_skipped_long_after_the_scan(tmp_path, monkeypatch):
    # Firecrawl searches back from now, so hours later it would mix in news about the move.
    result = scan_result(row("NONEWS", 12.0))
    scan_id = save_scan(result, tmp_path)
    search, post = searcher(tmp_path / "cache", ok())
    monkeypatch.setattr(pipeline, "utcnow", lambda: NOW + timedelta(hours=2))
    analyses = research_candidates(
        scan_id, result, Settings(), FakeProvider(answer()), tmp_path, news=news, search=search
    )
    assert post.bodies == []
    assert analyses[0].outcome == Outcome.INCOMPLETE
