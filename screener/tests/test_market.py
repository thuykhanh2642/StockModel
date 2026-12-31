"""The morning warning for days when the whole market is moving."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from market_screener import market, pipeline
from market_screener.diagnostics import NEW_YORK
from market_screener.market import (
    COMPANIES,
    MarketCheck,
    check_market,
    market_headlines,
    market_line,
    normal_range,
)
from market_screener.scan import Status
from market_screener.settings import Settings
from market_screener.storage import save_scan, scan_summary
from tests.test_pipeline import NOW, row, scan_result
from tests.test_scan_page import app, html_text  # noqa: F401 - app is a fixture


def daily(days=900, size=0.01, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, days) * size))
    dates = pd.bdate_range(end="2026-12-01", periods=days)
    spread = 1 + np.abs(rng.normal(0, size, days))
    return pd.DataFrame({"High": close * spread, "Low": close / spread, "Close": close}, dates)


def history(symbols, today):
    return {symbol: daily(seed=i) for i, symbol in enumerate(symbols)}


def story(title, publisher="Reuters", hours=2, url="https://news.example/a"):
    published = (NOW - timedelta(hours=hours)).isoformat()
    provider = {"displayName": publisher}
    content = {"title": title, "pubDate": published, "canonicalUrl": {"url": url}}
    return {"content": {**content, "provider": provider}}


def morning(gap, companies=30):
    return scan_result(*[row(symbol, gap) for symbol in COMPANIES[:companies]])


def test_normal_range_holds_four_moves_in_five_and_grows_with_swings():
    calm, wild = normal_range(daily(size=0.01)), normal_range(daily(size=0.03))
    assert 0.010 < calm < 0.017  # 80% of normal moves lie within 1.28 standard deviations
    assert wild > 2 * calm
    assert normal_range(daily(days=200)) is None


def test_warns_when_most_large_stocks_gap_and_explains_with_headlines():
    check = check_market(morning(-4.0), history, lambda s, n: [story("Stocks slide on tariffs")])
    assert check.checked and check.warning
    assert (check.companies, check.rising, check.falling) == (30, 0, 30)
    assert [item.title for item in check.headlines] == ["Stocks slide on tariffs"]
    assert "30 of 30 were down" in market_line(check) and "times its normal" in market_line(check)


def test_stays_quiet_on_a_normal_morning_and_does_not_fetch_news():
    def news(symbol, count):
        raise AssertionError("news is only for warnings")

    check = check_market(morning(0.3), history, news)
    assert check.checked and not check.warning and check.headlines == []
    assert market_line(check).startswith("Market check: normal")


def test_a_few_wild_stocks_are_not_the_market():
    rows = [row(s, 40.0 if i < 12 else 0.2) for i, s in enumerate(COMPANIES)]
    assert not check_market(scan_result(*rows), history, lambda s, n: []).warning


def test_failures_are_reported_and_never_raised():
    def broken(symbols, today):
        raise RuntimeError("secret request details")

    few = check_market(morning(-4.0, companies=19), history)
    failed = check_market(morning(-4.0), broken)
    old = check_market(
        morning(-4.0), lambda s, t: {k: v.iloc[:-20] for k, v in history(s, t).items()}
    )
    for check, words in ((few, "too few"), (failed, "could not be"), (old, "incomplete")):
        assert not check.checked and not check.warning and words in market_line(check)
    assert "secret" not in failed.model_dump_json()


def test_unusable_prices_do_not_count():
    result = morning(-4.0)
    for item in result.rows[:15]:
        item.status = Status.DOUBTFUL_CLOSE
    assert not check_market(result, history).checked


def test_a_failed_news_search_keeps_the_warning():
    def broken(symbol, count):
        raise RuntimeError("down")

    check = check_market(morning(-4.0), history, broken)
    assert check.warning and check.headlines == [] and not check.headlines_complete


def test_a_failure_while_choosing_headlines_keeps_the_warning(monkeypatch):
    def broken(now, news):
        raise RuntimeError("unexpected")

    # The scan is saved after this check, so an error here would lose the whole scan.
    monkeypatch.setattr(market, "market_headlines", broken)
    check = check_market(morning(-4.0), history)
    assert check.warning and check.headlines == [] and not check.headlines_complete


def test_headlines_are_about_the_market_recent_and_not_opinion():
    items = [
        story("Wall Street futures fall", url="https://news.example/1"),
        story("Acme opens a plant", url="https://news.example/2"),
        story("Prediction: the stock market will soar", "Motley Fool", url="https://x.example/3"),
        story("Dow ends higher", hours=20, url="https://news.example/4"),  # before the close
    ]
    kept, complete = market_headlines(NOW, lambda s, n: items)
    assert complete and [item.title for item in kept] == ["Wall Street futures fall"]
    # On a Monday, news since Friday's close still counts.
    monday = datetime(2026, 12, 7, 8, 0, tzinfo=NEW_YORK)
    weekend = story("Stocks brace for tariffs")
    weekend["content"]["pubDate"] = "2026-12-05T15:00:00Z"
    assert len(market_headlines(monday, lambda s, n: [weekend])[0]) == 1


def test_scan_saves_the_check(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_SCREENER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "load_universe", lambda: [])
    monkeypatch.setattr(pipeline, "run_scan", lambda *a, **k: morning(-4.0))
    check = MarketCheck(checked=True, warning=True, typical_gap=4.0, range_used=2.5, companies=30)
    monkeypatch.setattr(pipeline, "check_market", lambda result: check)
    _, scan_id, path = pipeline.scan_and_save(Settings())
    assert scan_summary(scan_id)["market"]["warning"] and '"range_used": 2.5' in path.read_text()


@pytest.mark.parametrize("gap", [-4.0, 0.3])
def test_page_warns_only_when_it_should(app, tmp_path, gap):  # noqa: F811
    result = morning(gap)
    news = [story("Stocks <b>slide</b> on tariffs")]
    result.market = check_market(result, history, lambda s, n: news).model_dump(mode="json")
    save_scan(result, tmp_path)
    app.run()
    assert not app.exception
    page = html_text(app)
    assert ("Unusual market: by this scan" in page) == (gap == -4.0)
    assert ("Market check: normal" in page) == (gap == 0.3)
    assert ("Stocks &lt;b&gt;slide&lt;/b&gt; on tariffs" in page) == (gap == -4.0)
