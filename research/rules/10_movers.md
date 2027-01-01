# Four questions about premarket movers, rules written 31 Dec 2026, 15:26 Pacific, before any of the four was calculated

Data: every mover in Outcomes from 3 November to 31 December 2026, 41 days, 34 of them rebuilt. Daily prices of about 5,900 stocks and
the movers' 5-minute prices.

SEEN BEFORE, so these 41 days cannot confirm anything: movers under $5 fell most over 5 days, gaps of 50% and more too, and movers that
gapped up lose most in the first half hour (all three from the Outcomes page). On 15 days of December cheap movers also did worse than
similar stocks (question 1, roughly). Questions 3 and 4 were not looked at in any form.
So a pass here only makes a CANDIDATE. It is CONFIRMED only if the same code passes again on the next 40 trading days, from 4 January
2027 on, which nobody has seen. Nothing goes into the app as a call before that.

1. CHEAP MOVERS AND SIMILAR STOCKS. Do movers priced under $5 at the scan do worse than stocks like them that did not gap?
   Each mover against its controls of the same day: not a mover, opened within 5% of the last close, at least 100,000 shares a day, last
   close between 2/3 and 3/2 of the mover's, usual daily swing (20 days) between 0.8 and 1.25 of the mover's, no split from the day
   before until the end. At least 10 controls, or the mover is left out.
   Score: the mover's move from the open to the close 5 trading days later, minus the middle move of its controls. The middle of all.
   PASS: 2 points or more below 0, and the whole range below 0.
2. EXTREME GAPS. Do gaps of 50% and more give more back than gaps of 10% to 50%?
   Score: the move from the open to the close of the day, counted in the direction of the gap. The middle of the extreme ones minus the
   middle of the others.
   PASS: 2 points or more below 0, and the whole range below 0.
3. EARLY VOLUME. Does a lot of volume in the first 15 minutes go with a move that continues?
   Volume of the first 15 minutes as a share of a usual whole day (20 days). Against the move from 09:50 to the close, in the direction
   of the gap. Rank correlation within each day with at least 10 movers, averaged over the days. Movers with a split after the day are left
   out, because Yahoo's two volumes may then be on different scales. (Added 15:27, after the checks and before any answer.)
   PASS: 0.05 or more away from 0, and the whole range on one side.
4. THE FIRST 15 MINUTES. Do they say how the rest of the day goes?
   The move from 09:30 to 09:45 against the move from 09:50 to the close. Scored as in 3. The five minutes between keep one odd price at
   09:45 from counting in both, which alone would look like a reversal.
   PASS: as in 3.

Ranges: whole days are drawn again (blocks of 5 for question 1). Four questions, so 98.75% ranges instead of 95%.
Checks first, without any answer: how many movers and controls there are; and the same scores on pretend movers, picked at random from
the controls, 200 times: about 1 in 80 or fewer may pass.
Printed for understanding only: up and down gaps apart, question 1 without the day's own move, with controls that also ran alike in the
5 days before, and what the movers left out (halted or without prices) would do to it.
Trading costs are not in any score. Cheap stocks have wide spreads and are hard to sell short, so even a confirmed answer is not a trade.

## Answers, 31 Dec 2026, 15:28 Pacific (results/mover_questions.txt)

The times of the rules and of the addition were first written down wrong here (15:35 and 15:40). They were corrected at 15:56 from the log
of the session: rules 15:26, addition 15:27, answers 15:28.

1. CANDIDATE. Cheap movers did 12.1 points worse than their controls over 5 days, range -15.6 to -6.7. 336 movers, 36 days.
2. CANDIDATE. Gaps of 50% and more gave back 6.1 points more by the close than gaps of 10% to 50%, range -15.5 to -0.8. 67 movers.
3. NOT PASSED. Early volume: -0.044, range -0.165 to +0.082.
4. NOT PASSED. The first 15 minutes: -0.015, range -0.109 to +0.077. They say nothing about the rest of the day.

Doubts looked at afterwards (mover_doubts.py, results/mover_doubts.txt), none of which can change the verdict:
- Movers swing three times as much as their controls afterwards, and that alone pulls a middle down. But the averages say the same: -11.8
  points, range -15.8 to -7.6. So it is not that.
- The same with each stock once in two weeks (-10.0), from the first evening on (-10.7), in November (-9.6) and in December (-13.7), and
  for gaps up (-11.2) and down (-12.7).
- Five of the 336 rose by 100% or more within the 5 days. Anyone betting against such a stock would have lost everything on it.

NEXT, fixed now: the same code on movers from 4 January 2027 on, once, when 40 trading days and the 5 after them are over. That is after
the close of 9 March 2027. Questions 1 and 2 only, so 97.5% ranges. Until then nobody looks at an interim score.

Added 31 Dec 2026, 16:59 Pacific, before any of those days: mover_questions.py has a mode for this check, "confirm". The days, the range and
the two questions are fixed in it, and it refuses to run early. It was tried on days that are used up, only to see that it runs. Without it
the script would have left out the last 5 days of movers, because in December their outcomes were not known yet.

## Corrections, 31 Dec 2026, 19:20 Pacific, after an independent review, and a stricter check in March

The first answers above stay as they were given. Three things were wrong or weak:
- Question 2, the range. Of an even number of movers the middle lies between two of them, and the script took the lower one. Corrected:
  -6.1, range -15.5 to -0.3. Questions 1, 3 and 4 did not use that code.
- Question 2, the prices. With the open and close of the DAILY prices instead of the 5-minute ones it is -7.8, range -17.1 to +2.0, and
  does not pass. Most of the 67 extreme movers are within 2 points of each other in both, 12 are not. One of them, POAS on 12 November,
  opened at 3.37 in one and 2.66 in the other, and without it the 5-minute prices do not pass either. So the pass was luck of the source.
  It is FRAGILE, and no more than an idea.
- Question 1, the controls (found while checking the review). Last closes and volumes were compared after later splits. 11 of the 336
  movers split before the end of December and were compared with stocks of 8 to 25 times their price. Now as they were that morning:
  -12.2, range -16.4 to -7.0, 335 movers. Still a CANDIDATE.

Changed for the check after 9 March 2027, before any of its days has begun:
- Question 2 is CONFIRMED only if it passes with the 5-minute prices AND with the daily ones.
- Question 1 compares prices and volumes as they were that morning. By March far more movers will have split since.
Everything else stays. If the 41 days were the whole truth, question 2 would pass on 40 new days about half of the time (52%). So if it
fails in March, that says little; if it passes, more.

## Every day must be there, added 31 Dec 2026, 20:06 Pacific, after a second review, before any of the days has begun

The check ran on whatever days were saved. Question 2 hangs on single days: of the 36 days it was tried on, leaving out any one of 22 would
have turned its verdict. So research/march.py now decides which days count, from what was saved and never from a result:
- The days are the first 40 trading days from 4 January 2027 on that are complete: movers saved, and 5-minute prices for 90% of them or more
  (the lowest of the 41 days of 2026 was 95%). With nothing missing they end on 2 March, as planned.
- While a day can still be repaired the check refuses to run and says how to repair it. Yahoo keeps 5-minute prices for 59 days.
- A day that is lost for good is left out of both questions, and the check runs on by one day. It must then wait for the 5 days after that.
- The daily prices must have every trading day, from 45 days before the first to the 5th after the last. One missing row would have
  turned "5 days later" into 6 for every stock. None is missing from the prices of 2026 or of rules 11 and 13.
Tried on copies with a morning, the 5-minute prices of a day, and a day of daily prices taken out: it refused each time.

FROZEN from now on: research/frozen.json holds the checksums of the scripts and rules of the check, and the check names every file that is
not as it was. A change before March has to be written down here, with its reason.

## Which days count, made exact, 31 Dec 2026, 21:06 Pacific, after a third review, before any of the days has begun

- A day is lost only when it is more than 59 days old, or when its own scan was at fault (below). The first version called a day lost as soon
  as Yahoo had answered with nothing that day, though the prices might come back the next. If prices never come, the check waits until then.
- 5-minute prices count only if they begin with the open, which both moves of question 2 need. 95% or more did on each of the 41 days.
- A day is left out if more than a tenth of its scan failed, or if the scan had other filters than all scans of 2026 (gap 5%, price $1,
  volume 100,000, 20 movers). Neither can be repaired. So the filters must stay as they are until the check.
- Rows of the daily prices on days without trading are taken out, and a split on one counts from the next trading day on. One such row
  for a single stock would have moved every "5 days later". If more than a tenth of all stocks have one, the calendar is wrong and the
  check stops. In the prices of 2026 there is none, and those of rules 11 and 13 never took such rows in.
- If the exchange is closed on a day nobody knew of, the check stops too. The day then goes into the calendar in retrivingStock.py.

The freeze now covers every file of the project that the check can reach, found by following the imports (31 files with the frozen model
and the two rules files), and the versions of numpy, pandas, scipy and yfinance. Some of them belong to the app and may have to change before
March. Then the reason goes in here, and the trial on used-up days must still give what it gives today:
    python research/mover_questions.py research/data/november/daily.pkl confirm try
    1. -12.2 [-15.5, -7.7]    2. -6.1 [-14.6, -1.4] and by the daily prices -7.7 [-15.4, -0.5]

## Repairs that repair, 31 Dec 2026, 21:29 Pacific, after a fourth review, before any of the days has begun

Changed in intraday.py, outcomes.py, rebuild.py, research/march.py and research/mover_questions.py:
- A day that came in part was named for repair, but intraday.py took it for done and asked for nothing. Both now share one idea of a whole
  day, from the open to the last half hour, and intraday.py asks again for what is not whole. An answer with less in it changes nothing.
  Of the 851 days of movers saved so far 3 are not whole. The lowest share of whole ones on a day is still 95%.
- In the same way a day without movers is only named for repair if rebuild.py would rebuild it.
- A rebuilt morning now keeps the filters it was rebuilt with, and needs the usual ones like a scan. From 4 January on a morning whose
  filters nobody knows does not count. The 34 rebuilt in December kept none; they are not part of the check.
- Missing days in the daily prices were measured against the middle day, which is empty itself if more than half are missing. Now against
  the fullest day. In no half year since October 2006 does that name a day wrongly.
- Exactly a tenth of a scan may fail. 4 of 40 was refused, because 0.1 times 40 is a little under 4 for a computer.
Tried on copies with real answers from Yahoo: a day with its first ten minutes cut off came back exactly as it was, and a morning rebuilt
with 10 movers instead of 20 was left out. The trial on used-up days gives the same numbers as above.

## Repairs add and never swap, 31 Dec 2026, 21:45 Pacific, after a fifth review, before any of the days has begun

Changed in intraday.py, research/mover_questions.py and research/mover_costs.py:
- A second answer with the open and the close but only 2 bars took the place of 76 saved ones. Now both answers are put together minute by
  minute. Only if their prices are more than 2% apart, as after a split that one of them lacks, the longer one is kept alone.
- Histories without the open or the close are left out of the questions about 5-minute prices. In 2026 these are 3 of 851. Question 2 had none of them
  with 5-minute prices and stays at -6.1, range -15.5 to -0.3. By the daily prices two fall out: -7.8, range -17.0 to +2.0. Question 3 is
  -0.042 and question 4 -0.014, neither passes.
- So the trial on used-up days now gives: 1. -12.2 [-15.5, -7.7]    2. -6.1 [-14.6, -1.4] and by the daily prices -7.7 [-15.4, -0.4]. The
  last number was -0.5. These are the ones to compare with after any later change.
- Histories with few bars stay in. Of the 20 with the fewest all hold 89% or more of the day's volume, so the stocks were halted or quiet.
  Leaving them out would leave out just those that moved in the wildest way.
