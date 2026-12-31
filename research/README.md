# Direction research

Can anything predict whether large US stocks will rise, or beat the market, over the next 1 to 60 trading days? Sixteen tries on 2012–2024, 5 to 60 days ahead, all missed their pass marks. The seventeenth, the next session only, passed, but its final check on reserved stocks in 2025–2026 found nothing. This folder holds the code, the rules written before each result, and the results.

The tests were run with Claude, an AI assistant, on 30 and 31 December 2026. No one has reviewed them independently.

## Results

| Try | What was tested | Result [95% interval] |
|---|---|---|
| 1–6 | Up or down over 5, 10 and 15 days | 1.3 to 3.0 points worse than always saying "up" |
| 7–12 | Beating SPY over 5, 10 and 15 days | −0.40 to +0.09 points against the best simple rule |
| 13 | Beating SPY over 5 days, with a call on about 1 day in 10 | +0.9 points [−0.3, +2.1] |
| 14 | Try 13's model without insider trades, plus analyst ratings | Rank correlation 0.0000 [−0.0029, +0.0027] |
| 15 | Seven financial clues, 60 trading days ahead | Rank correlation −0.0056 [−0.0220, +0.0128] |
| 16 | The model of try 14 without ratings, plus the seven clues | Rank correlation +0.0004 [−0.0048, +0.0056] |
| 17 | Ranking stocks by the next session, open to close, against SPY | Rank correlation +0.0252 [+0.0175, +0.0331]: **passed** |
| Final check of 17 | The same model on 59 of the 60 reserved stocks, 2025–2026 | Rank correlation −0.0016 [−0.0180, +0.0148]: **not confirmed** |

Tries 14 and 16 show the change against the same model without the new inputs. The full output of each step is in `results/`.

## What try 17 does and does not show

It passed marks set beforehand, on 110 stocks, and a separate recount gave the same number. Then its one final check failed:

- **Nothing on new stocks.** On 59 reserved stocks in 2025–2026 the rank correlation was −0.0016, and the interval rules out the strength seen in 2012–2024. One reserved stock, EQR, had no prices.

The signs were there before:

- **It faded.** Rank correlation was about +0.03 in 2012–2021 and +0.007 [−0.006, +0.018] in 2022–2024. Since 2022 the best 11 stocks have beaten the worst 11 by less than 0.01% a day.
- **It is only for the session itself.** Overnight, the same ranking points the wrong way. From close to close, best and worst differ by 0.02% a day, which could be luck.
- **It is small.** The best 11 gained 0.04% a day on SPY and the worst 11 lost 0.05%, before the cost of buying and selling every day.
- **Market context was not the reason.** The nine new inputs added +0.001 [−0.001, +0.003]. Asking about the next session was what mattered.

`results/final_check.txt` has the final check. `results/try17_doubts.txt` has the other numbers; they were worked out after the result, so they are not tests.

## One test of the expected range

The other tests here are about direction. This one, run on 31 December 2026, asked whether the evening range (`move_size.py`) improves when it also sees volume, the day's trading range and 20-day volatility, as logarithms. On 60 companies no forecast here had used, 2021–2026, the error fell by 0.29% [0.12%, 0.47%], and on 48 of the 60. The mark set beforehand was 0.3%, so it **failed** and the app was not changed. The effect looks real but is too small to matter. Rules: `rules/6_range_inputs.md`. Result: `results/range_inputs.txt`.

To rerun it, from this folder: `python range_inputs.py pick`, then `python range_inputs.py run`. `pick` reads today's index lists, so a later draw can give other companies. The 60 used are named in `rules/6_range_inputs_companies.txt`.

## Before you use it

- **The 60 reserved stocks are used up for 2025–2026.** They are `FINAL` in `lists.py`. The final check of try 17 spent them on 31 December 2026. Their years before 2025 are still unseen as outcomes, so keep them that way. The rules for try 13 say 57, which was a miscount.
- **The 110 stocks are survivors.** They were picked in 2026. Try 15 started from the January 2012 index, but only 286 of its 500 companies had usable prices.
- **2012–2024 has been used many times.** Count these 17 tries when you judge a new one.
- **Yahoo's past earnings surprises and ratings may have been revised** since they were first published.
- **Trading costs are ignored.**

## Rerun it

You need Python 3.14 and the packages in the main `requirements.txt`, plus `lxml` for one Wikipedia table. The downloads are not in the repository. They take about 1 GB, most of it from the SEC.

Work in a data folder, because every script reads and writes in the current folder:

```sh
mkdir research/data
cd research/data
```

Then download, in this order:

```sh
python ../get_prices.py TUNE 2025-01-01
python ../get_funds.py
python ../get_ratings.py
python ../get_sec.py
python ../members.py
python ../cik.py
python ../link.py
python ../px_fin.py
python ../get_fin.py
```

`get_sec.py` and `get_fin.py` ask for a contact email, because the SEC requires one from scripts. It is sent only to the SEC and is not saved.

Finally, run the tests. This overwrites `results/`:

```sh
python ../run_all.py
```

Yahoo adjusts past prices from time to time, so a new download can change the last digits. Keep `n_jobs=3` in the XGBoost settings: its random sampling depends on the number of threads.

## What each script does

| Scripts | Purpose |
|---|---|
| `lists.py` | The stocks used and the stocks reserved |
| `feats.py`, `feats2.py`, `insiders.py`, `build.py` | Inputs and outcomes of the 5-day tests |
| `try01_12.py`, `try13.py` | Tries 1 to 13 |
| `diagnose_size.py`, `diagnose_inputs.py`, `diagnose_ranking.py`, `build_rich.py`, `sel.py` | Why the 5-day model fails: its size, its inputs, its ranking and choosing fewer inputs |
| `try14.py`, `ratings_report.py`, `ratings_drift.py`, `ratings_check.py`, `ratings_hand.py` | Try 14 and its checks |
| `power.py`, `power2.py` | How strong a clue must be for a test to see it |
| `members.py`, `cik.py`, `link.py`, `px_fin.py` | The January 2012 index members, their SEC numbers and their prices |
| `parse.py`, `finfeats.py`, `parse_hand.py`, `fin_check.py` | The financial clues and their checks |
| `try15.py`, `try15_controls.py`, `try15_sanity.py`, `try16.py` | Tries 15 and 16 |
| `try17.py`, `try17_doubts.py` | Try 17, and the reasons to doubt it |
| `final_check.py` | The one check of try 17 on the reserved stocks. `run_all.py` leaves it out |

The code was written to be run once, so variable names are short. It was reformatted for this folder without changing its logic.
