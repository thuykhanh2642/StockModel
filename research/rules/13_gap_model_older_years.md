# Does the gap model hold in years it has never seen? Rules written 31 Dec 2026, 15:56 Pacific, before any price of these years was downloaded for it

rules/12_gap_model.md gave a candidate: trees rank a day's movers better than the table of price, size and direction. It planned a check on
40 new days in 2027. Worked out afterwards: 40 days have a 72% chance to show the trees above 0, but only a 13% chance to show them above
the table. That would take about 500 days. So the check against the table is done on older years instead, which are there now.

Model: FROZEN BEFORE the older prices are downloaded. The trees, the ridge and the table of rules 12 with the same settings, learned once
from all movers of 1 February 2016 to 23 October 2026, and saved in research/gap_model.npz. Its checksum is printed with the answer.
Days: 1 February 2007 to 30 October 2015. No gap test here has used them. (The direction tests used 2012 to 2024, with 110 large stocks and
another question.) They end 3 months before the first day the model learned from, so no price is in both.
Movers, controls, inputs, outcome and score: the same code as rules 11 and 12. Same stocks, so only those that still exist.

CONFIRMED needs all of these:
1. the trees' score is above 0 with its whole 95% range
2. it is at least 0.02 above the table's, and the whole range of the difference is above 0
3. it is above the table's in at least 7 of the 9 years
Otherwise NOT CONFIRMED. If only 1 holds: the ranking is real, but the model is not worth more than the table, and the table stays.

Known weakness: more stocks are missing than in the later years, because more have left the exchange since. And it looks back in time: a
pattern that is new since 2016 would fail here though it works today, and one that has faded would still be in both.
Checks first, without the answer: how many movers there are each year, and the same with the outcomes of each day mixed up.
Printed for understanding: the ridge, each year, the worst and best fifth of each day, and the outcome from the next day's close on.

STILL PLANNED FOR 2027, once, after the close of 9 March 2027, with the same frozen file: movers of the 40 trading days from 4 January 2027
on, of the stocks named in the frozen file. PASS: the trees' score is above 0 with its whole 95% range. The table is printed but decides
nothing, for the reason above. Until then nobody looks at an interim score.

## Answer, 31 Dec 2026, 16:00 Pacific (results/gap_model_older.txt)

NOT CONFIRMED. 15,362 movers on 1,046 days. Trees +0.045, range +0.027 to +0.062. Table +0.028. Difference +0.017, range -0.004 to +0.039,
better in 6 of 9 years. Only mark 1 holds: the ranking is real, but the model is not worth more than the table, and the table stays.
It is also of no use in points: the movers it ranked worst did 0.2 points worse than similar stocks, and under $5 even 0.6 better.

What it says about rules 11, looked at afterwards (results/gaps_older_years.txt): in 2007 to October 2015 cheap movers did 0.6 points worse
in the middle, range -1.0 to -0.2, but not on average, +0.2, range -0.2 to +0.6. In 2016 to 2026 it was -2.3 and -1.1. Either the pattern
has grown, or the stocks that went under and are missing hide it in the older years. These prices cannot tell which. For gaps of 20% to 50%
it was there too (-2.1, 260 movers). Of 50% and more there are only 42.

The frozen trees stopped after 130 rounds instead of 300 (see rules/12_gap_model.md). With 300 the difference from the table is +0.004, range
-0.017 to +0.028, so the verdict would be the same.

The frozen file was saved at 15:57:38, and the download of the older prices began after it. The first frozen file, half a minute older, was
replaced because the copy of the ridge did not match the package. The trees and the table were the same in both.

Added 31 Dec 2026, 16:59 Pacific: the 2027 check was tried once on August to October 2026, only to see that it runs. The model had learned from
those days, so its score there (+0.40) says nothing.

## Correction, 31 Dec 2026, 19:20 Pacific

With the corrected choice of movers (see rules/11_gaps_ten_years.md, 5 of 15,362 drop out): trees +0.044, table +0.028, difference +0.017,
range -0.004 to +0.039, 6 of 9 years. Still NOT CONFIRMED. The frozen file was not touched. It has learned from the 40,240 movers of the first
choice, 39 of which would not be chosen now. The check of 2027 chooses its movers the corrected way.

Added 31 Dec 2026, 20:06 Pacific: the check of 2027 refuses to run if a trading day is missing from its prices, and names every file that was
changed since it was frozen (research/frozen.json, see the end of rules/10_movers.md).
