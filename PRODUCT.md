# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Custom web frontend (HTML/CSS/JS) served by a small Python API over the existing modules. Chosen by the owner over keeping Streamlit. The specific libraries were left to the builder.

## Users

One person: the owner, using it as their own research tool to look at tickers, train models and compare results. No onboarding audience, no public visitors.

## Product Purpose

Look up a stock's daily price history, train a random-forest model that predicts whether the next trading day's close is higher, and judge that model on a holdout window it never trained on.

## Operating Context

- Runs locally on the owner's machine.
- The first question the page answers is "How is the stock doing?". The model comes second.
- Training runs as a long search that the user stops when satisfied.

## Capabilities and Constraints

- Daily bars from yfinance, with CSV copies in `Backup/` as fallback.
- Data currently ends at 2023-12-29 because the end date is fixed at 2024-01-01 in the code. The interface must show the data's real date and never imply it is live.
- One model per ticker in `saved_models/`. Only models with a metadata file have a saved evaluation.
- Search logs in `ResultsCSV/` exist in an old and a new format.
- Engineering fixes (live data, evaluation method, features) are deliberately deferred by the owner until after the redesign.

## Evidence on Hand

- `saved_models/GOOG_metadata.json`: holdout accuracy 0.509 over 348 days. Always predicting "up" scores 0.497 accuracy and 0.664 F1, against the model's 0.637 F1.
- No evidence of a predictive edge exists. The interface must not suggest one.

## Product Principles

1. The stock comes first and the model second.
2. Every model score appears next to its naive baseline.
3. Dates are always visible: what the data covers, and what a prediction refers to.
4. Dense and fast beats explained.
