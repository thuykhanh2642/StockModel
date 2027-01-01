# Rebuilding missed premarket scans, rules written 31 Dec 2026 before any 5-minute price was compared
Question: can a scan that never ran be rebuilt afterwards from Yahoo's saved 5-minute premarket prices, well enough to use its movers in
the Outcomes view?

How a scan is rebuilt for a time T: a stock's price is the close of the last 5-minute bar that ended by T. It is fresh only if that bar
ended within the 5 minutes before T. The previous close and the 3-month average volume come from daily prices up to the day before. Then the
screener's own rules and its default limits: gap at least 5%, price at least $1, average volume at least 100,000, the 20 largest gaps.
Stocks: every symbol in the saved scans of December, so companies delisted during the month are included.

Test: the last premarket scan with movers on each of the 6 mornings that have one (2, 7, 10, 17, 29 and 30 December), rebuilt at that
scan's own time. Movers whose saved gap is in doubt because of a split are left out, as in Outcomes.

GOOD ENOUGH needs all of these:
1. at least 75% of the real movers are among the rebuilt ones, over the 6 mornings together, and at least 60% on every one
2. for movers in both, half of the prices are within 0.5% of the scan's, and 90% within 3%
3. measured with the same prices afterwards, the shares that went further, gave some back and reversed by the close are each within 10
   points of the real ones, and the middle move to the close within 2 points

If it passes, the missed mornings are rebuilt at 09:15 New York time, the later of the two scheduled scans. They are marked as rebuilt, carry
no news, and can be left out on the page. A morning with a real scan is never replaced. If it fails, nothing is filled in.

Known limits: a rebuilt scan has no write-ups. The 5-minute prices may have been corrected since. The volume average is computed here, not
Yahoo's own figure.

---

## What happened, and the retest. Written 31 Dec 2026, 02:05 Pacific, before this morning's scans ran

The first comparison FAILED mark 1: on 7 December only 55% of the movers were found. That scan ran at 07:02, two minutes into a 5-minute bar,
as trading picked up, and a rebuilt scan cannot see inside a bar. Looking further showed two flaws in the rebuild:
- it dropped stocks whose opening price differed by over 2% between Yahoo's two series, which is common for fast movers. Now 20%, which only
  a split exceeds.
- it did not look for splits after the last day asked about, though they had already changed the old prices. Now it looks up to today.

With both fixed the same six mornings meet all three marks (89% found, 65% on 7 December, 95% to 100% at 08:30 and 09:15). They were used to
find the flaws, so that does not count as a pass.

RETEST, once: the two scheduled scans of 31 December, 08:30 and 09:15 New York time, each rebuilt at its own time with the code as it is now.
GOOD ENOUGH needs both: marks 1 and 2 above, over the two scans. Mark 3 needs the close and too few movers are left to judge it, so it is
only printed. If a scan does not run, the next morning with a scheduled scan is used instead.
Only then are the missed mornings filled in, at 09:15. If the retest fails, nothing is filled in and this is dropped.

Known limit: a split that takes effect today changes Yahoo's old prices before the split itself is listed. Such a stock can be judged at the
wrong price level until the next day.

## Result of the retest, added 31 Dec 2026, 07:12 Pacific

GOOD ENOUGH. Both scans ran, and the code and the text above were unchanged (rebuild.py 77b4d7d200272bac, this file 3caddf217be79cc5).
- 08:30: 19 of the 20 real movers found. 09:15: 20 of 20. Together 98%.
- half of the prices equal to the real ones, 90% within 0.48%.

The 14 missed mornings from 3 to 28 December were then filled in, at 09:15, with 20 movers each. Real scans were left as they were.
What this does not show: how well a rebuild matches a scan at a busy moment. On 7 December, at 07:02, it found only 65%.

## Faults found by reviews the same day, after the mornings were filled in

- **Splits.** The list of stocks to download was cut by average volume before later splits were undone. Yahoo divides old volumes by 20
  after a 1 for 20 reverse split, so such a stock looked too thin. All 14 mornings were worked out again with the 157 stocks it had left out:
  one mover was missing, DPU on 4 December (up 22%). It was put in, and FCHL, which had its place in the top 20, was taken out. The other 279 movers stayed the same.
- **Failed requests.** Up to 10% of the stocks could fail to download without stopping the rebuild, and a morning is saved only once. Now one
  stock without an answer stops it, and a morning with holes stays open. The follow-up in outcomes.py had the same fault for mornings over 15
  trading days old. The December download itself was complete: Yahoo has no 5-minute prices for the 3 stocks missing from it.

Two more reviews found gaps in the second fix. A morning still passed as whole with only its 09:30 prices, with prices that ended at 09:00,
or without the closes of the day before, and would have been saved without movers. The check looked at signs of a complete morning, not at
what a scan needs. Now the scan itself is asked about the 30 busiest stocks: it must be able to use 90% of them, and on 21 real mornings it
could use 29 or 30. At least 95% of all stocks must have complete daily prices (really 98.6% or more), and a morning without any mover is
never saved. Three real mornings were then damaged in 14 ways, for all stocks at once: every one was refused.
A server error, or an answer with opening but no closing prices, could also pass for "no prices". Now only Yahoo's own words for that
count, or an answer without any price, and a retry no longer gets yfinance's remembered answer.
The 14 mornings pass the stricter check.
Then 28 December was rebuilt again from a full new download, on a copy. That showed two more things:
- the stricter code took a quiet stock for a failed request, because Yahoo answers with today's price whatever the period. Only prices of
  the period count now.
- the limit about splits of the same day, above, had done harm. OMSW split 1 for 40 on 31 December, hours after the prices were downloaded,
  and counted at 40 times its real price on 7 mornings. On 5 it was really below $1: it was taken out, and the next mover put in (VBIO,
  ALAB, VBIO, TOP, BTDR). On 11 and 18 December it stays, at its real price. No other rebuilt mover split that day. A rebuild now only runs
  after the close on a trading day: at 10:09 New York time only 91% of the stocks had a row for the day.
A fourth review found that a missing trading day could hide a split. The cause: Yahoo sends the day of a split without trades as a row
without prices, and the download dropped that row with its split. That had happened to 6 stocks, all with splits before December. Such rows
are kept now. If Yahoo leaves out a day of a stock with enough of a gap to be a mover, the morning is not saved. The follow-up asks again
for every missing price, also when a later one is known, for 15 trading days from the first try.
A full rebuild of all 14 mornings then lost OMSW on 2 of them: Yahoo's 5-minute prices did not have its split yet, and a stock whose two
price series disagree was dropped. Now they are converted when a listed split explains the difference (else the morning is not saved).
A fifth review found two more faults with splits. A stock whose split day is missing could fall below the volume floor before the check of
missing days saw it; such stocks are always downloaded now. And a small split that only one of the two price series has was taken for a
fast mover. That was real: International Paper, listed as 1.118 for 1 on 7 December, counted as 11% down on 3 December when it was flat,
and only the larger gaps of others kept it off the list. Its daily prices never got the split and its 5-minute prices did, the other way
round from OMSW. Now the opening prices are compared for every way the later splits can be in one series or both, and the best fit is used.
With it, 2 December gives $32.30 after $32.24, which is what the real scan saw. Without a split to explain it, two opens may be 35% apart:
real fast movers reached 19%.
A sixth review came with 89 checks (notes/rebuild_checks.py), of which 17 failed. 15 are fixed:
- Every way the later splits can be in the two price series is kept until something rules it out: the opens of other days, or a gap that no
  stock makes. If what is left could change whether a stock is on the list, the morning is not saved. The volume floor, the follow-up and
  the comparison with real scans use the same rules, so a mover like IP gets its outcomes.
- Yahoo sends an impossible price about once in 75,000 daily rows: SVA opened at 0 on 20 November, PULM closed at 11.02 on 24 December on a
  day below 1.47. Such prices are left out, on the day before a morning too, and no longer stop a rebuild. No saved mover was measured
  from one.
- A connection error is retried, rows outside the period or listed twice do not count, and equal gaps are ordered by symbol.
- A later day's outcome only needs its close, and "No prices on Yahoo" appears once the retries are over.
The last two were fixed later that day: an outcome now belongs to the last close it was measured from, and the page starts at the first
rebuilt day.

November: the 20 mornings from 3 November to 1 December, before the first scan, were rebuilt on 31 December as well. 2 November was
refused, because Yahoo had already dropped its prices from 08:30 on. A rehearsal on a copy found what no review had:
- A split on the morning itself. The close before it is not always changed for the split: EMBJ, 4 for 1 on 16 November, looked 75% down,
  and YMT, 1 for 10 the same day, 828% up. Both were flat. Daily prices that lack a split jump by it on that date (6 of 194 splits in the
  two months, mostly on days without trades), and the 5-minute prices of the days before tell the rest. No December mover had this.
- A day without trades. Yahoo then repeats the last close with a volume of 0, and that had been recorded as an outcome: CNEY, halted from
  18 December on, had "-30%" three times. Eight such values of two stocks were emptied. 2% of Yahoo's daily rows are like that.
After it, all 34 mornings were rebuilt from a new download once more: the same 680 movers and outcomes as saved.
The scheduled run now rebuilds a missed morning by itself, for the last 5 trading days.
After each of these changes all 14 mornings were rebuilt from a new download: the same 280 movers, prices and outcomes as saved.

The code therefore changed after the retest. Both comparisons above were repeated on the saved prices, and the retest also with the
stocks the old list had left out: every number is the same. That checks the change. It is not a second pass.

Known limit: a stock that did not trade at all on the day before is left out, though a scan could show it.
Known limit: a split of the next trading day may change prices before Yahoo lists it, for a rebuild on the evening or weekend before.
Known limit: if the premarket prices of only a small part of the stocks were missing, up to about one in eight, the check could miss it.
Known limit: a stock Yahoo has daily but no 5-minute prices for cannot be found. OMH opened 68% up on 22 December and is one of these.
