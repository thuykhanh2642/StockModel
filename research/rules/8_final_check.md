# Final check of try 17 on the reserved stocks, rules written 31 Dec 2026 before any of their prices was downloaded
Question: does the ranking of try 17 still work on stocks and years nothing here has been chosen on?

Stocks: the 60 in FINAL (lists.py). One without prices is left out and not replaced. Forecast evenings: 2 January 2025 to 29 December
2026, so the last session scored is 30 December 2026.
Model: try 17 with all 51 inputs, nothing changed. Trained on the 110 used stocks only: for 2025 on outcomes complete before 2025, for
2026 on outcomes complete before 2026. Breadth stays the share of those 110 stocks that rose. The reserved stocks never train it.
Outcome and score as in try 17: next session, open to close, against SPY; each day's rank correlation over the stocks, averaged.
Interval: resampling 20-day blocks. The 60-day blocks of try 17 would leave only 8.

CONFIRMED needs all of these:
1. rank correlation above 0, whole 95% interval (one try, so 95%)
2. better than the simple rule, the opposite of today's move
3. the best tenth beats the worst tenth, open to close
Otherwise NOT CONFIRMED. If the interval also lies wholly below 0.0252, the effect is weaker than it was in 2012-2024.

Either way the app gets no up-or-down call from this: the effect was about 0.04% a day before costs and reversed overnight.
After this run the reserved stocks are used for 2025-2026. Their earlier years are not looked at.

Checks first, without any outcome of a reserved stock: new downloads must give the old inputs and the old 2024 forecasts on the 110
stocks; and how often this check would find an effect as strong as in 2012-2024, or as weak as in 2022-2024.
Printed for understanding only: the same forecasts on the 110 used stocks in 2025-2026.
