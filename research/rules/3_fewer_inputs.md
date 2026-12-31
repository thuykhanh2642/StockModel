# Feature selection, rules written 30 Dec 2026 before any result
Main score: average daily rank correlation between the prediction and the 5-day return against SPY FROM THE NEXT OPEN, 2012-2024.
Fair selection: for test year Y, fit on outcomes known before Y-3, shuffle each feature on years Y-3 to Y-1, keep the best 5, 10 or 20, refit
on everything before Y. Five junk columns are in the pool, to see whether selection falls for them. Also L1 logistic (picks its own features).
Controls: all 50 features; random 10 of 50 (8 draws); 7 features named by published work, not by our results.
Hindsight selection (best 10 judged on 2012-2024 itself) is run only to show the size of the trap. It cannot count.
Selection HELPS only if a fair version beats all 50 with a 95% interval above 0 and in at least 9 of 13 years. Diagnosis only: no pass possible.
