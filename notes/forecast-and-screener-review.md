# StockModel review · December 30, 2026

Reviewed `main` at `9cdd719`. The stale direction fix in `033ad08` held. The next priority is keeping the recorder running when one model file fails, then making the forecast horizon consistent across training and scoring.

## What the saved data shows

- All eight logged direction calls matched their feature dates when replayed against the saved prices. None had a recorded probability of exactly 0.5. These are reconstructions from today's files. The log does not separately preserve the input feature date.
- Across 11 saved histories and 25,808 daily bars, the project calendar found no duplicate or skipped sessions and no missing feature rows after warm-up. One historical file, ADR, ends in 2017. Its age is a different issue from silently falling back to old indicators.
- The ten sufficiently long histories had 4,009 of 5,000 closes inside their evening bands in the app's historical tests. That is 80.18% pooled coverage. It is a check of the current local histories, not an independent replication of the original experiment or a new holdout.
- December's 704 estimate rows cover 176 symbols on one date, with no duplicate symbol/date/period keys or wrong-month rows.
- In 16 saved scans there were 216 candidates, 83 documented events, 65 with no verified catalyst, 15 incomplete and 53 without analysis. All 288 citation IDs and URLs matched stored evidence. This checks linkage only. It does not establish that each article supports the generated explanation.
- Of the 288 citations, 156 lacked a precise publication timestamp. In 41 of the 83 documented events, every citation lacked one. No precisely timestamped cited article was later than its quote. Historical scan summaries omit the selected news lookback, so the current 48-hour setting cannot be assumed for earlier scans.

## Observed filter error

On scan 16 at 09:15 ET, BDRX moved from $1.60 to $1.68 with a fresh quote and sufficient volume. The computed gain was 4.999999999999982%, which failed the inclusive 5% filter in `screener/market_screener/scan.py`. The correct top 20 would have been unchanged because the smallest move in that list was about 5.67%. The audit also reproduces the negative boundary on $1.40 to $1.33. Use an exact decimal comparison or a narrowly bounded floating-point tolerance consistently in ranking and watchlist status. Retain the just-below-threshold controls.

## Prioritized fixes from isolated tests

| Priority | Reproduction and impact | Suggested change |
|---|---|---|
| High | A truncated metadata JSON for the second stock raises in `server.record_forecasts` before any accumulated forecasts are saved. The scheduled run also skips estimates and backup. The web error path then reads an absent score and throws in `web/model-panel.js`. | Publish metadata atomically in `model_utils.py`. Catch read errors per symbol, preserve valid ranges, separate collection and backup failure handling, and render the API error without assuming score data. |
| High | On November 27 and December 24, 2026, `forecasts.in_time` accepts open-based forecasts at and after the 13:00 ET early close until 16:00. The morning window and daily refresh also assume a regular close. | Use one session-specific close for recording, morning availability, daily refresh and earnings timing. Verify the instant before, at and after the close. See the [NYSE Group calendar](https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/default.aspx). |
| High | With a missing session, `move_size._Stock` uses a two-session return as one. Removing March 16 from synthetic SPY prices shifted the March 13 five-day training label to March 23 instead of March 20. Live scoring rejects that gap. | Generate labels against explicit target sessions and require a consistent calendar for range calibration, five-day training and scoring. Reject duplicates before indexing. |
| High | With a 48-hour lookback the Firecrawl path accepted “6 days ago”. With two hours it accepted “12 hours ago”. Scan 16 includes a six-day-old ALLT citation, but the original setting was not recorded. | Enforce both ends of the interval in `pipeline.collect_evidence`. Preserve the original retrieval time for cached relative dates. Store the requested lookback and mark uncertainty when a publication time cannot be established. |
| Medium | An invalid Yahoo response shaped like an error object became “No verified catalyst found”. A repeated citation ID supported “Conflicting evidence” with only one distinct item. | Validate response shape before marking retrieval complete. Require distinct evidence for a claim of conflicting reports or send the case for review. |
| Medium | A probability of 0.50001 displayed as Up but rounded to 0.5000 in the log. The scorer treated it as non-up on a rising day. | Save the actual binary decision or full probability and round only for display. Preserve older records. |
| Medium | `retrivingStock.follows` uses a less-than-or-equal comparison. It accepted December 24 twice and accepted December 25 as the next session after December 24. Duplicate dates can also break score lookup. | Check strict equality with the expected session, validate both dates, and reject ambiguous duplicate prices. |
| Medium | A scan at 09:30 ET ranked a 09:29:50 premarket quote as fresh. The interface warns about off-hours coverage, but ranking can still proceed. | Decide explicitly whether completed scans may rank final premarket quotes after the open. Align the CLI, UI, saved status and documentation. |
| Lower | A collection started before month-end and answered just after midnight wrote a January row into December's file. A retry wrote it again in January. | Select the file and deduplication date from each response time, or stop and restart the batch at the date boundary. |

## Verification and reruns

The standard StockModel suite passed 159 of 161 tests. The other two require a local Git push. An independent temporary-repository reproduction showed that the Windows sandbox prevented Git's shell from starting. The latest saved recorder log reported a successful backup. No real backup was run or independently verified here. The screener passed all 230 tests. All four application JavaScript modules passed Node syntax checks. The score-rendering failure was reproduced through the JavaScript function with a simulated failed API response.

The project-local skills include separate offline diagnostics. Run from the StockModel root with the corresponding dependencies installed.

```powershell
python -B research/.agents/skills/audit-forecast-integrity/scripts/check.py
python -B screener/.agents/skills/audit-scan-evidence/scripts/check.py
```

At the reviewed revision, 7 of 10 forecast methods and 5 of 8 screener methods exposed discrepancies. Some methods check several inputs. A nonzero exit is expected until the affected behavior changes. These targeted checks are separate from the normal test suites.

No application changes, live provider requests, model retraining, evaluation of the reserved FINAL sample or changes to saved forecasts were made. The 16 historical research experiments were not rerun.
