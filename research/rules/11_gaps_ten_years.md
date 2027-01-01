# Cheap gappers over ten years, rules written 31 Dec 2026, 15:39 Pacific, before any price of these years was downloaded for it

Question 1 of 10_movers.md gave a candidate on 41 days: movers under $5 did worse than similar stocks. Is that also true of other years?
Those years have no premarket prices, so a mover is found by its opening gap instead.

Days: 1 February 2016 to 23 October 2026. All before the first day of the 41, and none looked at for this question before.
Stocks: every share in the saved scans of December 2026, about 5,900. Prices and volumes as they were on the day, with later splits undone.
Movers: of the stocks that opened 5% or more away from the last close, at $1 or more, with a usual volume of 100,000 shares or more, the
20 with the largest gaps of the day. Of those, the ones that opened under $5.
Controls: as in question 1. Not a mover, opened within 5% of the last close, last close between 2/3 and 3/2 of the mover's, usual daily
swing between 0.8 and 1.25 of the mover's, usual volume 100,000 or more, no split from the day before until the end. At least 10.

Score: from the CLOSE of the day to the close 5 trading days later, mover minus the middle of its controls. The middle of all.
Not from the open, as in question 1: here the open itself chose the movers, and a single odd opening price would look like a gap that is
then given back. The close had no part in the choice. On the 41 days this score was -9.5, range -13.5 to -5.2 (at 98.75%).

CONFIRMED needs all of these:
1. 2 points or more below 0, and the whole 95% range below 0 (days drawn again in blocks of 5)
2. below 0 in at least 9 of the 11 calendar years
3. the average, with the outer 2% at each end cut off, also below 0 with its whole range
Otherwise NOT CONFIRMED.

Known weakness: stocks that have left the exchange since are missing, movers and controls alike. A stock that gapped and then went under is
not here, so the movers look better than they were. That works against a pass.
Checks first, without the answer: how many movers there are, how far the stocks of a year are covered, and pretend movers.
Printed for understanding only: by year, by price, up and down gaps, by size of gap, by horizon, and stocks of $5 and more.
A pass still is not a trade: see results/mover_costs.txt on borrowing the shares.

## Answer, 31 Dec 2026, 15:45 Pacific (results/gaps_ten_years.txt)

The time of the rules was first written down wrong here (15:45). Corrected at 15:56 from the log of the session: rules 15:39, download
15:41, answer 15:45.

CONFIRMED, and much smaller than on the 41 days. 16,582 cheap movers on 2,650 days: middle -2.3 points, range -2.6 to -2.0. Average, outer
2% cut off, -1.1, range -1.4 to -0.8. Below 0 in 11 of 11 years. (Two lines of the script were changed after the download and before any
answer: fewer draws, because of memory, and a copy of a read-only table.)

What it means (gaps_ten_years_doubts.py): it depends on the size of the gap. Average of the movers minus the average of their controls:
under 20% -1.2, 20% to 50% -2.9, 50% and more -8.6 (range -11.1 to -5.8, 913 movers, below 0 in 10 of 11 years). Stocks of $10 and more:
next to nothing. So for ordinary gaps the costs of trading would take all of it, and the large ones are the hardest to borrow.
The 41 days of November and December 2026 were a strong stretch, not a normal one: a tenth of all two-month stretches were below -5.3.
A sample of 60 days, calculated again with separate code, gave the same number.

LIMIT found later the same day: in 2007 to October 2015 it was much weaker, -0.6 in the middle and not below 0 on average (+0.2, range -0.2
to +0.6). See rules/13_gap_model_older_years.md. So this is a pattern of the last ten years, not a law.

The check of rules/10_movers.md after 9 March 2027 stays as it is: it asks about premarket movers and the move from the open.

## Correction, 31 Dec 2026, 19:20 Pacific, after an independent review

The 20 movers of a day were chosen after leaving out stocks that split in the 5 days to come, which nobody could know that morning. Another
stock then took the place. The chosen 20 differed on 55 of 2,699 days. Now only a split of the very day counts, and stocks with a split
before the end are left out after the choice (46 cheap ones). The mode "checks" now erases everything after the open of every third day and
chooses again: the same 20 come out on all 900 days. With the old choice they differed on 16.
The answer is the same: 16,562 cheap movers, middle -2.3, range -2.6 to -2.0, average -1.1, range -1.4 to -0.8, 11 of 11 years. CONFIRMED.
The older years too: -0.6, and +0.2 on average. The table of the app was made again; no number in it moved by more than 0.1 points.

The pretend movers of the checks were compared with a group that still had them in it, which pulls every middle to exactly 0 and makes the
check say little. Found by a second review and corrected on 31 December 2026, 20:06 Pacific: now against the others only. 40 times, none
passed, the middle between -0.17 and +0.17 (2007 to 2015: -0.26 and +0.21). No answer changes.
