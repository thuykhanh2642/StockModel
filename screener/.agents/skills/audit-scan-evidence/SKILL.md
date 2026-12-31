---
name: audit-scan-evidence
description: Check StockModel Movers and standalone Market Screener quote freshness, gap ranking, news cutoffs, retry behavior and citation integrity. Use for reviews of scans, screening rules and catalyst write-ups.
---

# Audit scan evidence

From the StockModel root, run `python -B screener/.agents/skills/audit-scan-evidence/scripts/check.py` with screener dependencies. For the standard suite run `python -B -m pytest -p no:cacheprovider tests` from screener. Run with an isolated MARKET_SCREENER_DATA_DIR. Treat nonzero exits as diagnostic findings to investigate.

1. Trace the timestamps of the previous regular close, premarket quote, completed scan, publication, retrieval and analysis. Compare in timezone-aware time. Check trading-session boundaries, both signs of the minimum gap, quote freshness, split handling and watchlist exceptions.
2. Use fake Yahoo and Firecrawl results. Test both ends of a custom lookback window. Check cached results against their original retrieval times. Verify how empty, incomplete, undated, capped and malformed responses affect the final outcome. Test retries with saved evidence.
3. Exercise the full evidence-to-analysis path with a fake model. Check that an event cites supplied evidence and that a claimed conflict has distinct supporting reports. Inspect stored items separately from what the API and browser present.
4. For saved scans use SQLite read-only mode. Count freshness, missing data, completion, citation matches and unverified timestamps separately. Never treat an ID match as proof that a source supports a claim. Avoid provider calls, secrets and real scan writes.
5. Report each reproducible discrepancy with the exact fixture, expected and actual results, and potential user impact. Distinguish synthetic failures from actual saved examples and tests blocked by the environment.
