# StockModel

A local workspace for researching US stocks. It runs on your computer, in your browser.

- **Charts:** daily prices with drawing tools and indicators, the expected range of the next close, and a trainable model of its direction.
- **Movers:** a premarket scan of about 5,900 stocks, what may explain the biggest moves, a watchlist, and a warning when the whole market is moving. **Outcomes** shows what each mover did next, through the day and up to five days later, and compares groups of movers. Each mover also shows how stocks went on after gaps like its own since 2016.

It is a research tool. It gives no buy or sell advice and places no orders.

## Start

```sh
python -m pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:8000. Prices update when the page opens. Scans need premarket hours, 04:00 to 09:30 New York time on weekdays. Write-ups need a local [Ollama](https://ollama.com) model: choose it under Connections on the Movers page, where you can also add a Firecrawl key for web news.

## What the forecasts are worth

| Forecast | Tested on days it had not seen | Verdict |
|---|---|---|
| Expected range (`move_size.py`) | About 79% of closes inside an 80% range | Useful. Less certain when earnings are due |
| The same, redrawn each morning (`morning.py`) | 14% better than the evening range, on all 20 stocks | Useful. Tested with opening prices, not premarket ones |
| Lasting market trouble (`market.py`) | On those days about 6 in 10 closes stay in range | Late by design: it sees trouble that lasts |
| Morning shock (`screener/market_screener/market.py`) | Caught 5 of the 15 worst days, with 4 false alarms | Useful. Many bad days start after the open |
| Up or down (`main_training.py`) | About as good as a coin flip | An experiment. Do not rely on it |
| Beating the market over 5 days (`beat_market.py`) | Right on 53.1% of its calls. A one-line rule got 52.4% on the same days | An experiment that did not pass. It mostly says "no call" |

Each file explains its method and how it was tested.

**Can direction be predicted at all?** Not usefully with anything tried so far. Sixteen tries used prices, sectors, interest rates, insider trades, analyst ratings and company financials to look 5 to 60 trading days ahead, and all of them missed pass marks set beforehand. A seventeenth, ranking stocks by the next session from open to close, passed, but found nothing in its final check on reserved stocks in 2025–2026. The rules, code and results are in [`research/`](research/README.md).

### The real track record

Every forecast is written to `Forecasts/log.csv` before its outcome is known, and never changed afterwards. It carries the time it was finished, and one finished after its deadline is refused. If a trading day is missing from the prices, the forecast for that day stays unscored. The page scores them under **Real track record**. It records whenever the page is open. To keep the record complete without opening it, run this after the close, before the open and just after it (Windows Task Scheduler can do it):

```sh
python record_forecasts.py
```

The same run looks up what the premarket movers did next, for the Outcomes view: at the open, at the close, and one and five trading days later. A mover counts once a day, from its last scanned price before the open. Only finished days are recorded, and a recorded price is never changed. This describes the past: nothing in it was tested as a forecast, and it needs about 40 days of scans before a pattern means much.

It also saves the 5-minute prices of every mover's day, for the chart "Through the day": Yahoo keeps them for 59 days only. And if a morning of the last five trading days has no scan, the run after the close rebuilds it, as described below.

To rebuild every morning without a scan that Yahoo still has 5-minute prices for:

```sh
python rebuild.py
```

It takes some minutes and about 11,000 requests. On a trading day it only runs after the close, when the splits of that day are known. A morning is only saved when its prices are complete; it says which ones were not, and you can run it again later. With `--earlier` it also fills in the mornings before your first scan. Rebuilt days have no news, are marked as rebuilt and can be left out on the page. How closely they match real scans is in `research/rules/9_rebuilt_scans.md`.

The same run also saves analysts' earnings and sales estimates to `Estimates/`, once a day, for about 180 stocks. Yahoo keeps only 90 days of them, so a missed day is hard to get back. If Yahoo refuses, the run waits three minutes and tries once more. No model uses them yet: they are being collected to test later. The folder is not in this repository. If you make it a private git repository of its own, with a remote, each run also commits and pushes it.

Each run also saves the list of shares that Interactive Brokers can lend for short selling, with their fees, to `Estimates/Borrowing/` (`borrowing.py` explains it). The list only shows the present, so a missed day is gone. It is one broker's indication, no model uses it, and the broker allows copies for your own, non-commercial use only: never publish that folder.

## Layout

| Path | What it is |
|---|---|
| `server.py`, `movers.py` | The local web server |
| `web/` | The page |
| `retrivingStock.py`, `earnings.py` | Prices and earnings dates from Yahoo Finance |
| `move_size.py`, `morning.py`, `market.py` | The expected range, its morning update and the lasting-trouble warning |
| `forecasts.py`, `record_forecasts.py` | The record of forecasts and how they did |
| `Features.py`, `model_utils.py`, `main_training.py` | The direction model |
| `beat_market.py` | The 5-day call against the market. `python beat_market.py` trains it; the scheduled recorder does so each January |
| `outcomes.py` | What each premarket mover did next, for the Outcomes view |
| `rebuild.py` | Rebuilds the movers of a morning without a scan |
| `intraday.py` | Saves the 5-minute prices of each mover's day, and reads the path from them |
| `patterns.py`, `ranges.py` | Compares groups of movers, and says how sure a middle value is |
| `health.py` | What is missing or odd in the movers' record |
| `gap_history.py`, `DATA/gap_history.json` | How stocks went on after gaps like a mover's, 2016 to 2026 |
| `estimates.py` | Saves analysts' estimates every day, for a later test |
| `borrowing.py` | Saves three times a weekday which shares could be borrowed to sell short, and at what fee |
| `Backup/`, `Earnings/`, `Forecasts/`, `saved_models/`, `ResultsCSV/` | Saved data, forecasts and models |
| `screener/` | The premarket screener. The Movers page uses its code, and it still runs as its own app: see `screener/README.md` |
| `research/` | The 17 direction tests and the tests of premarket movers: rules, code and results. The app only uses the table in `gap_history.json`, which was made there |
| `PRODUCT.md`, `DESIGN.md` | What the app is for, and how it should look |
| `prototype.py` | The original dashboard: `streamlit run prototype.py` |

Scans, what followed them, the watchlist and scan settings are kept in `%LOCALAPPDATA%\MarketScreener`, outside this folder.

## Tests

```sh
python -m pip install pytest
python -m pytest
```

The screener has its own tests. Run them with `uv run --frozen pytest` from `screener/`.
