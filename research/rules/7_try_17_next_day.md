# Next-day direction with market context, rules written 31 Dec 2026 before any result (direction try 17)
Question: after the close, can the 110 stocks be ranked by how they will do against SPY during the next session, from its open to its close?
From the open, because the forecast comes after the close and nobody can still trade at that price.

Data: the 110 used stocks, 2004-2024, the same files as tries 1 to 14. Nothing from 2025 on. The 60 reserved stocks stay untouched.
Model: the XGBoost of try 13, settings unchanged (300 trees, depth 3, rate 0.03, half of rows and columns per tree, min child weight 300,
L2 10, average of 3 seeds). One model for all stocks, trained on "beats SPY from open to close", every day (next-day outcomes do not
overlap). Refitted each January on outcomes complete before then. Scored 2012-2024.

Inputs: the app's 42, plus 9 fixed now:
- today's move against SPY (x1) and against its sector fund (insec1), and the sector fund's against SPY (sec1)
- market breadth: the share of the 110 stocks that rose today
- today's change in VIX
- beta over 250 days; the move left after beta times SPY, over 1 and 5 days, against its usual size
- where the close fell between the day's low and high

Score: each day's rank correlation between forecast and outcome over all stocks, averaged over days.
Simple rule to beat: the opposite of today's move.
Intervals: resampling 60-day blocks of dates. This is try 17, so passing uses 99.7%, not 95%.

THE ONE TRY THAT COUNTS: the model with all 51 inputs. PASS needs all of these:
1. its rank correlation is above 0, whole 99.7% interval
2. it is better than the simple rule, whole 99.7% interval
3. better than the simple rule in at least 9 of 13 years, and still better without its best year

Does market context help? Read from all 51 against the 42 without the new ones. It helps only if the 95% interval of the difference is
above 0 and it is better in at least 9 of 13 years. This cannot turn a fail into a pass.

If it passes: ask the user before one run on the reserved stocks, 2025-01 to 2026-12. If it fails: stop testing direction until the saved
analyst estimates cover about a year. No other horizon, target or model is tried on these inputs.

Checks before the run, without reading any real input's result: junk inputs must give nothing, planted signals of rank correlation 0.01
and 0.02 show what the test can see, and inputs rebuilt from files cut off at a date must equal the full ones up to that date.
Known limits: stocks picked today are survivors; trading costs are ignored; 2012-2024 has been used by 16 tries before this one.
