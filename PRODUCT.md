# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Custom web frontend (HTML/CSS/JS) served by a small Python API over the existing modules. Chosen by the owner over keeping Streamlit. The specific libraries were left to the builder.

## Users

One person: the owner, using it as their own research tool to look at tickers, train models and compare results. No onboarding audience, no public visitors.

## Product Purpose

One app with two pages. **Charts** shows how a stock is doing, how far its next close is likely to move, and how past forecasts turned out. **Movers** scans the market before the open and looks for what may explain the biggest moves.

## Operating Context

- Runs locally on the owner's machine: `python server.py`.
- The first question the page answers is "How is the stock doing?". The forecasts come second.
- A scheduled Windows task updates prices and records forecasts before the open, just after it and after the close, so the track record does not depend on opening the page.
- Training the up-or-down model runs as a long search that the user stops when satisfied.

## Capabilities and Constraints

- Daily bars from Yahoo Finance, updated when the page opens and kept in `Backup/`. The interface shows the data's real date and never implies that it is live.
- The expected range of the next close: one regression per stock, wider when earnings are due, redrawn each morning.
- Two experiments on direction: a random forest per stock for the next day, and one shared XGBoost model for beating the market over 5 days, which mostly says "no call".
- Warnings when the whole market is in trouble or has moved sharply before the open.
- Every forecast is logged before its outcome is known. One that finishes after its deadline is refused.
- Movers has two views: each scan, and Outcomes, which records what every mover did next. Outcomes describes the past and must not read as a forecast.
- Every middle value in Outcomes that is compared comes with how many movers and days are behind it, and how far chance could move it. The movers of one day count as one observation.
- A mover's details say what followed gaps of the same price, size and direction since 2016, and in the years before if there are enough cases. That is the past of a group, never a forecast for the stock.
- The page warns when the latest trading day had no scan before the open.
- The Movers page uses the screener's code in `screener/`, which also still runs as its own app.
- No order entry and no broker.

## Evidence on Hand

- The expected range works: 79% of closes landed inside the 80% range on companies not used to design it.
- Direction does not: 16 tries over 5 to 60 trading days all missed pass marks set beforehand. See `research/README.md`.
- No evidence of a predictive edge exists. The interface must not suggest one.

## Product Principles

1. The stock comes first and the model second.
2. Every model score appears next to its naive baseline.
3. Dates are always visible: what the data covers, and what a prediction refers to.
4. Dense and fast beats explained.
