# Direction test, written 30 Dec 2026 before any result was seen
Question: after the close, will the stock be higher 5, 10, 15 trading days later (A)? Will it beat SPY over them (B)?
Data: tuning stocks, histories from 2005. Yearly walk-forward 2012-2024: each year is predicted by a model fitted only on
labels that were complete before that year began. One pooled model for all stocks. Nothing from 2025 on is looked at.
Models: logistic regression; shallow boosted trees. Settings fixed now, not tuned.
Simple rules: always the commoner answer in the training years; sign of last 20 days; sign of last 250 days; opposite of last 5 days.
Score: share right minus the best simple rule's share right (best chosen on the same days, so the bar is strict). Also AUC.
Intervals: resampling 60-day blocks of dates, all stocks together, because stocks move together.
12 tries (3 horizons x 2 questions x 2 models), so the interval used for passing is 99.6%, not 95%.
PASS needs all: interval above 0; better in at least 9 of 13 years; still positive without its best year.
Only the best passing version goes to the final check: stocks never used, 2025-01 to 2026-12, run once.
Known limits: stocks picked today are survivors, which flatters "up" and flatters B; trading costs are ignored.
