# What would selling cheap gappers short have earned, after costs, and how bad did it get? Written 31 Dec 2026, 19:17 Pacific, before it was run

NOT A TEST, and nothing can pass here. Rules 11 to 13 have used these days already, and it is known that cheap movers did worse than
similar stocks in 2016 to 2026 and hardly in 2007 to 2015. Open is what was left after costs, and how deep the losses on the way were.

Days: 1 February 2016 to 23 October 2026, and apart from them 1 February 2007 to 30 October 2015 (the prices of rules 11 and 13).
Trades: every stock among the 20 largest opening gaps of a day that opened at $1 to $5, chosen from nothing later than that open. Sold
short at the close of that day, bought back at the close 5 trading days later, or at the next close there is. Not only movers with
controls, as in rules 11: whether there are controls is known only afterwards. Three groups: all, gaps of 20% and more, 50% and more.
Size: each trade 1% of the money there is at that moment. Twice the size would mean about twice the gain and twice the loss.
Costs, as no record of them exists here: buying and selling together 1%, 2% or 4% of the trade, spread and slippage in one (on the 41
days the spread alone was 1.0% in the middle and above 1.8% for a quarter, mover_costs.py); and a fee for borrowing the shares of 0%, 50%,
100% or 300% a year on what the shares are worth each day. Shown in full for 2% and 100%.
Shown: average gain of a trade with its 95% range (days drawn again in blocks of 5), the fee at which nothing is left, gain of each year,
deepest fall from a high, longest time below a high, worst day, trades that lost more than half and more than everything put into them,
and the same with every trade closed at the first close that is 50% or more against it.

Known weaknesses: stocks that have left the exchange are missing. Many of them fell, so the gains look smaller than they were; some were
bought at a high price, which works the other way. Trades with a split before the end are left out and counted. Only closes are known, so
the worst moment of a day is not in it. Whether the shares could be borrowed at all is not known, and no price can tell.

Paper trades on new days are NOT made before 9 March 2027. Their result would be an early look at the check of rules 10.

## What came out, 31 Dec 2026, 19:20 Pacific (results/short_simulation.txt, results/short_simulation_older.txt)

2016 to October 2026, average of a trade:
- All cheap gappers: +2.0% before costs. Buying and selling at 2% takes all of it, before any fee.
- Gaps of 20% and more: +4.9% before costs, +1.0% after 2% and a fee of 100% a year, range -0.4% to +2.3%. 4 of 11 years lost.
- Gaps of 50% and more: +9.4% before costs, +5.5% after, range +3.0% to +7.8%. About 110 trades a year. Nothing is left at a fee of 394% a
  year. 2% of the trades lost more than was put in. The worst lost 553% in five days (RVSN, January 2024).
2007 to October 2015: nothing to earn in any group even before costs (-0.1%, +0.5%, +0.8%, all ranges around 0), and losses after them.

With 1% of the money in each trade, after 2% and 100%: gaps of 50% and more fell 8% from a high at the deepest, gaps of 20% and more 31%, and
all cheap gappers lost nearly everything. Closing at 50% against made every group worse, not better.
62% of what the largest gaps earned came from 2024 to 2026. That group was picked after seeing that it did best.

So the only part that could survive its costs is also the part where borrowing is hardest, and that is the one number not known. Before a
simulator is worth building, somebody has to write down what a broker asks for these shares on the day, and whether it has any.
Checked: without compounding, the account of every day adds up to the same as each trade worked out by itself.

## Corrections, 31 Dec 2026, 20:06 Pacific, after a second review

- Costs. The gain of a trade took the whole cost from what was sold at the start, the account took half of it at each end on what the
  shares were worth there. Now both do the second. The check named above had used a third calculation, so it could not see this. The script now
  compares its own two at every run. After 2% and 100% a year: all -1.9% (was -2.0%), 20% and more +1.0% (the same), 50% and more +5.6%,
  range +3.1% to +7.9% (was +5.5%). Nothing is left there at a fee of 399% a year (was 394%).
- Giving up at 50% against. The trade was closed at the very close that showed the loss, when it was too late to trade at it. Now at the
  next close. 2016 to 2026: all -2.0%, 20% and more +0.8%, 50% and more +5.4% (was +4.5%). Still no better than holding on in any group,
  but the difference is small.
The accounts, the yearly gains and the deepest falls of trades held to the end were right and have not moved.
