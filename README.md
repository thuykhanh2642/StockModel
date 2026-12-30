# StockModel

A local workspace for researching US stocks. It runs on your computer, in your browser.

- **Charts:** daily prices with drawing tools and indicators, the expected range of the next close, and a trainable model of its direction.
- **Movers:** a premarket scan of about 5,900 stocks, what may explain the biggest moves, a watchlist, and a warning when the whole market is moving.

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
| Lasting market trouble (`market.py`) | On those days about 6 in 10 closes stay in range | Late by design: it sees trouble that lasts |
| Morning shock (`screener/market_screener/market.py`) | Caught 5 of the 15 worst days, with 4 false alarms | Useful. Many bad days start after the open |
| Up or down (`main_training.py`) | About as good as a coin flip | An experiment. Do not rely on it |

Each file explains its method and how it was tested.

## Layout

| Path | What it is |
|---|---|
| `server.py`, `movers.py` | The local web server |
| `web/` | The page |
| `retrivingStock.py`, `earnings.py` | Prices and earnings dates from Yahoo Finance |
| `move_size.py`, `market.py` | The expected range and the lasting-trouble warning |
| `Features.py`, `model_utils.py`, `main_training.py` | The direction model |
| `Backup/`, `Earnings/`, `saved_models/`, `ResultsCSV/` | Saved data and models |
| `screener/` | The premarket screener. The Movers page uses its code, and it still runs as its own app: see `screener/README.md` |
| `prototype.py` | The original dashboard: `streamlit run prototype.py` |

Scans, the watchlist and scan settings are kept in `%LOCALAPPDATA%\MarketScreener`, outside this folder.

## Tests

```sh
python -m pip install pytest
python -m pytest
```

The screener has its own tests. Run them with `uv run --frozen pytest` from `screener/`.
