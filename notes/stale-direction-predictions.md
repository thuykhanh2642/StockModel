# StockModel | Stale next-day direction predictions

**Fixed in `033ad08`** · Reproduced December 30, 2026 · Reviewed at `d2cfd3b`

The text below describes the code before the fix. The research question at the end is still open.

The recorder can score a Random Forest prediction against the wrong trading day. **Only show and record a next-day prediction when its features come from the latest saved close.** If that row is incomplete, skip the direction call and keep the other forecasts.

## What happened in the reproduction

I trained a Random Forest on synthetic daily prices and set the final 15 closes to $100. The last 14 returns were all zero. On December 30, the model received the December 29 feature vector.

| Step | Observed result |
|---|---|
| Dashboard | 55% chance of a rise after December 29 |
| Intended outcome | December 30 closed at $100, unchanged. The up call missed. |
| Forecast log | The recorder saved the same 55% probability as a call after December 30. |
| Scoring | December 31 closed at $100.50. The scorer counted a hit. |

The December 31 price change also made the latest feature row usable again. The 55% probability is specific to the synthetic run. The date mismatch is the bug.

## Where the dates diverge

1. In `Features.py`, `calculate_features()` computes RSI as `gain / (gain + loss)`. Fourteen zero returns give 0/0. The final `dropna()` removes the entire row. Zero volatility can also leave `band_position` or `volatility_change` undefined.
2. In `model_utils.py`, `build_latest_feature_row()` selects the last surviving feature row. It never checks whether the latest price row survived.
3. In `server.py`, `predict_latest()` returns the feature date in `call["after"]`. The dashboard uses that date. But `record_forecasts()` takes the probability from the call and pairs it with the latest price date.
4. In `forecasts.py`, `scored()` evaluates the next close after the recorded date. Once the recorder discards the feature date, the scorer cannot detect the mismatch.

## Impact on saved data

At review time, all 11 saved price histories had complete features after the 60-session warm-up. Rebuilding features through each of the eight logged direction dates produced eight matching dates. I found no evidence that this bug affected those calls. The log does not independently store the original feature date, so this check relies on the saved price histories.

## Proposed fix and regression checks

- [x] Require the final price row to have a complete feature vector before running inference. Never fall back to an earlier row.
- [x] At recording time, reject a call if `call["after"] != after`. Log the symbol and both dates. Keep the range forecasts and continue processing other symbols.
- [x] Show “No direction forecast for this close. Some indicators are unavailable.” Keep the historical scores visible. Retraining cannot restore missing inputs.
- [x] Test 14 equal closes preceded by a different close, then a 15th equal close. Confirm the first case works and the second produces neither a direction call nor a log entry.
- [x] Test recovery after a price move. Also inject a mismatched prediction date directly into the recorder to verify the second check independently.

**Separate research question**  
Would neutral values for undefined indicators improve coverage without hurting accuracy? Candidates include RSI 0.5, band position 0 and volatility ratio 1. Evaluate these separately with retraining and walk-forward tests. The date checks can ship without changing the features or retraining the model.
