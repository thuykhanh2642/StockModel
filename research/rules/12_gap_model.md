# Can a model rank a day's gappers better than a simple table? Rules written 31 Dec 2026, 15:52 Pacific, before any model was trained

Rules 11 showed that cheap stocks with large gaps do worst afterwards. That is a table with three columns: price, size and direction. Does
a model with more to go on tell better which movers of a day will do worse than the others?

Data: the 40,240 movers with controls of rules/11_gaps_ten_years.md, of every price, 2016 to 23 October 2026. SEEN BEFORE: how the groups
of the table did over all years, so the table itself is not on trial here. Nothing about any other input was looked at.
Outcome: the move from the close of the day to the close 5 trading days later, minus the middle of the controls. As its rank among the
movers of the day, so that a few wild stocks do not decide.
Known at that close: price; gap, and its size; move from the open to the close; volume of the day against the usual; usual traded value;
usual daily swing; move over the 5 and the 20 days before; how many of the 20 days before opened 10% or more away; a split in the 60 days
before; the middle move of all stocks that day.
Models, settings fixed here and not tuned: gradient-boosted trees (300 rounds, learning rate 0.05, 15 leaves, at least 200 movers in a
leaf, l2 1), and ridge regression on the ranks of the inputs. The trees are the one on trial; ridge is printed for understanding.
Table: the average outcome of each price, size and direction group in the same training data.
Each year from 2019 to 2026 is forecast by models trained only on movers whose 5 days were over before that year began.
Score: the rank correlation of forecast and outcome among the movers of a day (10 or more), averaged over the days. Ranges: days drawn
again in blocks of 5.

PASS needs all of these:
1. the trees' score is above 0 with its whole 95% range
2. it is at least 0.02 above the table's, and the whole range of the difference is above 0
3. it is above the table's in at least 6 of the 8 years
Otherwise NOT PASSED, and the table stays.

A pass is a CANDIDATE only: every year here is used up by it. It would have to hold on movers from 4 January 2027 on, 40 trading days, once.
Check first: the same with the outcomes of each day mixed up at random must score about 0 and not pass.
Printed for understanding: the fifth of each day's movers with the worst forecast against the fifth with the best, the inputs that matter
most, cheap movers alone, and each year.

## Answer, 31 Dec 2026, 15:53 Pacific (results/gap_model.txt)

The time of the rules was first written down wrong here (15:58). Corrected at 15:56 from the log of the session: rules 15:52, answer 15:53.

CANDIDATE. Score of the trees +0.121, range +0.108 to +0.135. Of the table +0.084. Difference +0.037, range +0.025 to +0.049, better in 8 of 8
years. Ridge +0.110, nearly as good as the trees, so what there is, is simple.
Doubts looked at afterwards (gap_model_doubts.py): it holds on stocks it never learned from (+0.106), on stocks that trade $1 million a day
(+0.101), with only what is known at the open (+0.106), and for the outcome from the next day's close on (+0.089).
What it goes on: stocks that had risen 12% or more in the 5 days before, that had gapped before in the last month, and that traded more than
8 times their usual volume did worst.

Not as written: the rules say 300 rounds. The package stops early by itself when there are more than 10,000 movers to learn from, and
stopped after 26 to 74 rounds in all years but the first. Noticed after both answers. With 300 rounds in every year the score is +0.119.

The check on 40 new days planned above could not have settled it: see rules/13_gap_model_older_years.md, where it was NOT CONFIRMED.

## Correction, 31 Dec 2026, 19:20 Pacific

With the corrected choice of movers (see rules/11_gaps_ten_years.md, 39 of 40,240 drop out): trees +0.126, table +0.085, difference +0.041,
range +0.028 to +0.053, 8 of 8 years. The verdict is the same.
