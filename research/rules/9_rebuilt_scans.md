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

## Two faults found by a review the same day, after the mornings were filled in

- **Splits.** The list of stocks to download was cut by average volume before later splits were undone. Yahoo divides old volumes by 20
  after a 1 for 20 reverse split, so such a stock looked too thin. All 14 mornings were worked out again with the 157 stocks it had left out:
  one mover was missing, DPU on 4 December (up 22%). It was put in, and FCHL, which had its place in the top 20, was taken out. The other 279 movers stayed the same.
- **Failed requests.** Up to 10% of the stocks could fail to download without stopping the rebuild, and a morning is saved only once. Now one
  stock without an answer stops it, and a morning with holes stays open. The follow-up in outcomes.py had the same fault for mornings over 15
  trading days old. The December download itself was complete: Yahoo has no 5-minute prices for the 3 stocks missing from it.

The code therefore changed after the retest. Both comparisons above were repeated on the saved prices, and the retest also with the
stocks the old list had left out: every number is the same. That checks the change. It is not a second pass.

Known limit: a stock Yahoo has daily but no 5-minute prices for cannot be found. OMH opened 68% up on 22 December and is one of these.
