# Analyst ratings, rules written 30 Dec 2026 before any result (direction try 14)
Question: do dated upgrades, downgrades and price-target changes improve the 5-day model against SPY?
Same 110 used stocks, nothing from 2025 on, the 60 reserved stocks untouched. Ratings start in 2012, so scored years are 2015-2024.
A = the app's 42 inputs. B = A plus 12 rating inputs. Same rows, settings, seeds, yearly refits (train from 2004; rating inputs empty before a
stock's first note). A rating counts from the first close after its New York time stamp.
Rating inputs, fixed now: upgrades minus downgrades over 5, 20, 60 sessions; targets raised minus lowered over 5, 20, 60; average target
change over 20 and 60; notes in 5 sessions; notes in 20 against the stock's usual; last up/downgrade fading over 20 sessions; the stock's
move against SPY on that day, fading the same way.
Data fixes: target changes beyond x1.6 or /1.6 ignored (splits, typing errors); CB before 15 Jan 2016 dropped (another company).
Main score: B minus A in average daily rank correlation with the 5-day return against SPY from the NEXT OPEN.
HELPS needs all: 99.6% interval above 0; better in at least 7 of 10 years; still better without its best year; still better when every
rating is used one full day late.  Above 0 at 95% only = a hint, no change to the app.
PASS (only then may the reserved stocks be used, once) needs HELPS and, for B's calls on 1 day in 10: at least 52% right, better than the
best of five simple rules with a 99.6% interval above 0, in at least 7 of 10 years.
Controls: another stock's ratings (should add nothing); planted signals of rank correlation 0.02 and 0.04 (shows what the test can see).
For understanding only: ratings alone; average move after upgrades and downgrades over 5, 20 and 60 sessions.
