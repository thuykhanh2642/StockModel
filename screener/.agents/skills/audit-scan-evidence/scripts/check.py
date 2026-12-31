"""Offline quote and news checks. Use only synthetic quotes and temporary storage."""

import json
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from market_screener import pipeline, scan  # noqa: E402
from market_screener.analysis import Outcome, analyze  # noqa: E402
from market_screener.evidence import gather_evidence  # noqa: E402
from market_screener.settings import Settings  # noqa: E402
from market_screener.universe import Listing  # noqa: E402
from market_screener.websearch import FirecrawlSearch  # noqa: E402

NOW = datetime(2026, 12, 30, 14, 15, tzinfo=UTC)


def quote(now=NOW, age=10, price=105, previous=100):
    data = {
        "quoteType": "EQUITY",
        "regularMarketTime": (NOW - timedelta(hours=17)).timestamp(),
        "regularMarketPrice": previous,
        "preMarketPrice": price,
        "preMarketTime": (now - timedelta(seconds=age)).timestamp(),
        "averageDailyVolume3Month": 500000,
    }
    return scan.classify(Listing(symbol="TEST", name="Test", exchange="NYSE"), data, now, 5)


def news(symbol, count):
    return [
        {
            "title": str(n),
            "pubDate": (NOW - timedelta(seconds=n)).isoformat(),
            "canonicalUrl": {"url": f"https://news.example/{n}"},
        }
        for n in (9, 10, 7210, 7211)
    ]


class Writer:
    name = model = "fixture"

    def __init__(self, citations, outcome):
        self.citations = citations
        self.outcome = outcome

    def complete(self, system, user, schema):
        return json.dumps(
            {
                "citations": self.citations,
                "event_type": "earnings",
                "explanation": "Conflicting reports.",
                "uncertainty": "Unknown.",
                "outcome": self.outcome,
            }
        ), {}


class EvidenceChecks(unittest.TestCase):
    def test_price_age(self):
        for age, status in [(300, scan.Status.FRESH), (301, scan.Status.STALE)]:
            self.assertEqual(quote(age=age).status, status)

    def test_premarket_only(self):
        now = NOW.replace(minute=30)
        self.assertFalse(
            scan.rank([quote(now, age=10)], Settings())[0],
            "A pre-open tick was ranked by a scan run at the regular open",
        )

    def test_exact_gap(self):
        # The decimal boundary occurs in saved quotes. Whole dollar controls alone miss it.
        for previous, price, expected in [
            (20, 21, 1),
            (20, 19, 1),
            (1.60, 1.68, 1),
            (1.40, 1.33, 1),
            (1.60, 1.6799, 0),
            (1.40, 1.3301, 0),
        ]:
            with self.subTest(previous=previous, price=price):
                item = quote(price=price, previous=previous)
                result, _ = scan.rank([item], Settings(minimum_gap=5))
                self.assertEqual(len(result), expected, f"computed gap {item.gap_pct!r}")

    def test_yahoo_cutoffs(self):
        items = gather_evidence("TEST", 2, fetch=news, now=NOW, as_of=quote().premarket_time)
        self.assertEqual([i.title for i in items.items], ["10", "7210"])

    def check_search_window(self, hours, old):
        items = [
            {"title": d, "url": f"https://news.example/{i}", "date": d}
            for i, d in enumerate(["Just now", "1 hour ago", old])
        ]
        with (
            TemporaryDirectory() as tmp,
            patch.object(pipeline, "utcnow", return_value=NOW),
            patch.object(pipeline, "save_evidence"),
        ):
            search = FirecrawlSearch(
                "fixture",
                2,
                cache_dir=Path(tmp),
                post=lambda *_: (200, {"success": True, "data": {"news": items}}),
            )
            results = pipeline.collect_evidence(
                1, [quote()], Settings(news_lookback_hours=hours), Path(tmp), lambda *_: [], search
            )
            self.assertEqual([i.title for i in results[0].items], ["1 hour ago"])

    def test_search_window(self):
        for hours, old in [(2, "12 hours ago"), (48, "6 days ago")]:
            with self.subTest(hours=hours):
                self.check_search_window(hours, old)

    def test_malformed_news(self):
        data = gather_evidence("TEST", 2, fetch=lambda *_: {"error": "bad response"}, now=NOW)
        result = analyze(pipeline.move_for(quote()), data, Writer([], "no_verified_catalyst"))
        self.assertEqual(result.outcome, Outcome.INCOMPLETE)

    def test_search_retry_after_rate_limit(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(pipeline, "utcnow", return_value=NOW),
            patch.object(pipeline, "save_evidence"),
        ):
            search = FirecrawlSearch("fixture", 2, cache_dir=Path(tmp), post=lambda *_: (429, {}))
            results = pipeline.collect_evidence(
                1, [quote()], Settings(), Path(tmp), lambda *_: [], search
            )
            self.assertFalse(pipeline.reusable(results[0]))
            outcome = analyze(
                pipeline.move_for(quote()), results[0], Writer([], "no_verified_catalyst")
            )
            self.assertEqual(outcome.outcome, Outcome.INCOMPLETE)

    def test_citation_integrity(self):
        evidence = gather_evidence("TEST", 2, fetch=news, now=NOW, as_of=quote().premarket_time)
        for ids, reason in [
            (["E99"], "documented_event"),
            ([], "documented_event"),
            (["E1", "E1"], "conflicting_evidence"),
        ]:
            with self.subTest(reason=reason, ids=ids):
                result = analyze(pipeline.move_for(quote()), evidence, Writer(ids, reason))
                self.assertEqual(result.outcome, Outcome.INCOMPLETE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
