# Three more inputs for the evening range, rules written 31 Dec 2026 before any price of the new companies was downloaded
Question: does the evening range (`move_size.py`) get better when its regression also sees, as logarithms, today's
- volume against its 20-day average (1 where volume is missing or zero, never below 0.05)
- high minus low, as a share of the close
- standard deviation of the last 20 daily moves?

Where the idea comes from: an outside investigation of the 10 saved stocks, then a rerun on the same 10. The raw values failed in
2021-2024, so logarithms were tried next. They cut the error by 0.84% in 2025-2026 and 0.51% in 2021-2024. That was found by
looking, so it proves nothing. This is the test.

Companies: 60 that no forecast in this project has used: 30 from the S&P 500, 15 from the S&P 400 (medium) and 15 from the
S&P 600 (small), from Wikipedia's lists today. Drawn in a random order (seed 20261231). Left out: the 112 names in TUNE, the 60
reserved ones in FINAL, the saved ones, and second share classes. A company without prices on at least 98% of sessions from
3 January 2017 to 30 December 2026, or without 8 earnings reports before 2021, is passed over for the next one in the order.
Nothing about its forecasts is looked at when choosing.

Both models: refitted every 63 sessions on earlier days only, with earnings dates, the shared report-day width and the widening
that the app uses. Scored on closes forecast from January 2021 to December 2026.
Score: pinball loss of the 80% band, each company's as a share of its own loss today, then averaged over companies.
Interval: resampling 20-day blocks of dates and the companies, both at once, 4,000 times.

THE ONE TRY THAT COUNTS: all three inputs, as logarithms. Volume alone is printed only for understanding, and cannot pass.
PASS needs all of these:
1. the error falls by at least 0.3%, and the 95% interval is above 0
2. better on at least 36 of the 60 companies
3. better in 2021-2024 and in 2025-2026, and in at least 4 of the 6 years
4. closes inside the band stay between 78% and 82%
5. no company's error rises by more than 5%

If it passes: it may go into the evening range. It goes into the morning range too only if the morning error also falls, on at
least half of the companies. If it fails: the app stays as it is, and these inputs are not tried again in another form.

Known limits: today's index members are survivors. The years 2021-2026 were already seen on other companies, and stocks move
together, so this is a test on new companies, not on new times.
