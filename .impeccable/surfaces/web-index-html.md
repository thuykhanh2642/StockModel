---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: ["server.py"]
---

# StockModel workspace

Mode: Operate. Audience: the owner, researching daily-bar stocks and judging their own next-day direction model. Desktop first, usable on a phone.

Must have (owner's words): search for a stock, select a stock, zoom in and out, highlight, and "all the tools that a trader might need". No order entry: the product has no broker.

Constraints: daily bars that end at the last close, so always show dates. Every model score sits beside "always up". The expected range leads; direction calls are labelled as experiments.

## Direction contract

THESIS: Judge the model the way forecasters judge theirs: every past call, hit or miss, on the same dates as the price. Dark by default at the owner's request (30 Dec 2026), as the same office at night: brand navy, never a black trading terminal. Light stays available.
OWN-WORLD: Weather-service verification charts. By day: near-white chart ground, pale blue rail, deep navy ink and selection, chart blue for rises and hits, orange for falls and misses. Libre Franklin throughout, tabular numerals.
STORY: Find a ticker, read its price, mark up the chart, then see whether the model's calls were any good.
FIRST VIEWPORT: Left rail with search on top and tickers below. Centre: symbol, large last close with its date, period returns; a toolbar; drawing tools down the chart's left edge; a chart that owns the height, with the hit-or-miss strip on its own dates underneath. Right: model call, model against always-up, train button.
FORM: Forecast Office, position 1 on the grounded list, chosen by the owner. seed:7272fce12107c616
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
