"""Local web workspace for StockModel.

Run:  python server.py     then open http://127.0.0.1:8000

A thin API over the existing modules. It only listens on this computer.
"""

import csv
import mimetypes
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # the existing modules use paths relative to the project

import beat_market  # noqa: E402
import earnings  # noqa: E402
import forecasts  # noqa: E402
import health  # noqa: E402
import market  # noqa: E402
import morning  # noqa: E402
import movers  # noqa: E402
import intraday  # noqa: E402
import outcomes  # noqa: E402
import patterns  # noqa: E402
import retrivingStock  # noqa: E402
from move_size import expected_range, morning_range, shared_widths  # noqa: E402
from model_utils import (  # noqa: E402
    MIN_ROWS,
    MODEL_VERSION,
    IncompleteDay,
    build_latest_feature_row,
    build_supervised_dataset,
    load_training_metadata,
)

BACKUP_DIR = ROOT / "Backup"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "ResultsCSV"
EARNINGS_DIR = ROOT / "Earnings"
SYMBOL_LIST = ROOT / "DATA" / "12data_stocks.csv"
US_EXCHANGES = {"NASDAQ": 0, "NYSE": 0, "CBOE": 1, "OTC": 2}
SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")

# Windows can have .js registered as plain text, which browsers refuse to run.
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(title="StockModel", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


# ---------- helpers ----------

def clean_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not SYMBOL_RE.match(symbol):
        raise HTTPException(400, "That is not a valid ticker symbol.")
    return symbol


def require_local_page(x_stockmodel: str | None) -> None:
    """Other websites cannot send this header, so they cannot start work here."""
    if x_stockmodel != "1":
        raise HTTPException(403, "This action is only available from the StockModel page.")


def read_backup(symbol: str) -> pd.DataFrame | None:
    return retrivingStock.read_backup(BACKUP_DIR / f"{symbol}.csv")


@lru_cache(maxsize=1)
def symbol_names() -> dict[str, tuple[str, str, str]]:
    """US listings only: other exchanges need suffixes the data source would misread."""
    names: dict[str, tuple[str, str, str]] = {}
    if not SYMBOL_LIST.exists():
        return names
    with SYMBOL_LIST.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            if row["country"] != "United States" or row["exchange"] not in US_EXCHANGES:
                continue
            symbol = row["symbol"]
            known = names.get(symbol)
            if known is None or US_EXCHANGES[row["exchange"]] < US_EXCHANGES[known[1]]:
                names[symbol] = (row["name"], row["exchange"], row["type"])
    return names


def name_of(symbol: str) -> str:
    return symbol_names().get(symbol, ("", "", ""))[0]


def local_symbols() -> list[str]:
    return sorted(p.stem for p in BACKUP_DIR.glob("*.csv") if SYMBOL_RE.match(p.stem))


def needs_earnings(symbol: str) -> bool:
    """True when the earnings dates have not been checked since the latest close."""
    path = EARNINGS_DIR / f"{symbol}.csv"
    if not path.exists():
        return True
    checked = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").tz_convert("America/New_York").tz_localize(None)
    return checked < retrivingStock.close_times([retrivingStock.latest_session()])[0] + retrivingStock.SETTLES


def summarize(symbol: str, df: pd.DataFrame) -> dict:
    close = df["Close"]
    change = (close.iloc[-1] / close.iloc[-2] - 1) * 100 if len(close) > 1 else 0.0
    return {
        "symbol": symbol,
        "name": name_of(symbol),
        "close": round(float(close.iloc[-1]), 4),
        "change": round(float(change), 4),
        "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "stale": bool(df["Date"].iloc[-1] < retrivingStock.latest_session()),
        "needs_earnings": needs_earnings(symbol),
        "has_model": (MODEL_DIR / f"{symbol}.pkl").exists(),
    }


# ---------- stocks ----------

@app.get("/api/symbols")
def symbols():
    rows = []
    for symbol in local_symbols():
        df = read_backup(symbol)
        if df is not None:
            rows.append(summarize(symbol, df))
    return {"symbols": rows}


@app.get("/api/search")
def search(q: str = ""):
    query = q.strip().upper()
    if not query:
        return {"results": []}
    saved = set(local_symbols())
    ranked = []
    for symbol, (name, exchange, kind) in symbol_names().items():
        upper = name.upper()
        if symbol == query:
            rank = 0
        elif symbol.startswith(query):
            rank = 1
        elif upper.startswith(query):
            rank = 2
        elif f" {query}" in upper:
            rank = 3
        else:
            continue
        if not SYMBOL_RE.match(symbol):
            continue
        order = (rank, symbol not in saved, US_EXCHANGES[exchange], kind != "Common Stock", len(symbol), symbol)
        ranked.append((order, {"symbol": symbol, "name": name, "exchange": exchange, "saved": symbol in saved}))
    ranked.sort(key=lambda item: item[0])
    return {"results": [item[1] for item in ranked[:12]]}


@app.get("/api/bars/{symbol}")
def bars(symbol: str):
    symbol = clean_symbol(symbol)
    df = read_backup(symbol)
    if df is None:
        raise HTTPException(404, f"{symbol} has not been downloaded yet.")
    volume = df["Volume"].fillna(0) if "Volume" in df else pd.Series(0, index=df.index)
    return {
        **summarize(symbol, df),
        "bars": [
            [d.strftime("%Y-%m-%d"), float(o), float(h), float(low), float(c), float(v)]
            for d, o, h, low, c, v in zip(df["Date"], df["Open"], df["High"], df["Low"], df["Close"], volume)
        ],
    }


download_lock = threading.Lock()


@app.post("/api/download/{symbol}")
def download(symbol: str, x_stockmodel: str | None = Header(default=None)):
    """Bring one ticker's prices and earnings dates up to date, saved in Backup/ and Earnings/."""
    require_local_page(x_stockmodel)
    symbol = clean_symbol(symbol)
    with download_lock:
        known = read_backup(symbol)
        if known is None or known["Date"].iloc[-1] < retrivingStock.latest_session():
            retrivingStock.retrieveStock(symbol)
        if needs_earnings(symbol) and read_backup(symbol) is not None:
            earnings.refresh_reports(symbol)  # the range still works without them
    df = read_backup(symbol)
    if df is None:
        raise HTTPException(
            502, f"No daily prices found for {symbol}. Check your connection, or try another ticker.")
    return summarize(symbol, df)


@lru_cache(maxsize=256)
def fetch_about(symbol: str) -> str:
    import yfinance as yf

    text = yf.Ticker(symbol.replace(".", "-")).info.get("longBusinessSummary")
    if not text:
        raise LookupError(symbol)
    return text


@app.get("/api/about/{symbol}")
def about(symbol: str):
    symbol = clean_symbol(symbol)
    try:
        return {"text": fetch_about(symbol)}
    except Exception as exc:  # failures are not cached, so the next try can succeed
        raise HTTPException(502, f"No description available for {symbol} right now.") from exc


# ---------- model ----------

def read_search_log(symbol: str) -> list[dict]:
    path = RESULTS_DIR / f"{symbol}_results.csv"
    if not path.exists():
        return []
    try:
        log = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return []
    if not {"Iteration", "Score"}.issubset(log.columns):
        return []  # older log format
    log = log.dropna(subset=["Iteration", "Score"])
    return [{"round": int(r.Iteration), "score": float(r.Score)} for r in log.itertuples()]


def read_calls(symbol: str) -> list[dict]:
    path = RESULTS_DIR / f"{symbol}_holdout_results.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return [
        {"date": str(d)[:10], "called_up": bool(p), "went_up": bool(a)}
        for d, p, a in zip(df["Prediction_Date"], df["Predicted_Price_Change"], df["Actual_Price_Change"])
    ]


def score_against_baseline(matrix: list[list[int]]) -> dict:
    """Compare the model with always predicting "up" on the same days."""
    (down_down, down_up), (up_down, up_up) = matrix
    total = down_down + down_up + up_down + up_up
    ups = up_down + up_up
    return {
        "days": total,
        "matrix": matrix,
        "accuracy": (down_down + up_up) / total,
        "base_accuracy": ups / total,
        "called_up": (down_up + up_up) / total,
    }


@app.get("/api/range/{symbol}")
def price_range(symbol: str):
    """Needs no training: it is fitted on the saved prices each time."""
    symbol = clean_symbol(symbol)
    df = read_backup(symbol)
    if df is None:
        raise HTTPException(404, f"{symbol} has not been downloaded yet.")
    try:
        return {"exists": True, **expected_range(df, *range_inputs(symbol))}
    except ValueError:
        return {"exists": False}


def range_inputs(symbol: str) -> tuple:
    """What the range uses beyond the stock's own prices."""
    return earnings.read_reports(EARNINGS_DIR / f"{symbol}.csv"), shared_widths(), market.shares()


@app.get("/api/morning/{symbol}")
def morning_state(symbol: str):
    """The range redrawn around this morning's price, while today's session is still to close."""
    symbol = clean_symbol(symbol)
    df = read_backup(symbol)
    if df is None:
        raise HTTPException(404, f"{symbol} has not been downloaded yet.")
    if not morning.available():
        return {"available": False, "reason": "closed"}
    now = morning.now_in_new_york()
    if morning.window(df["Date"].iloc[-1], now) is None:
        return {"available": False, "reason": "closed"}
    try:
        reading = morning.read(symbol, df, morning.fetch([symbol])[symbol], now)
        if not reading["available"]:
            return reading
        return {**reading, **morning_range(df, reading["gap"], reading["price"], *range_inputs(symbol))}
    except ValueError:
        return {"available": False, "reason": "too little price history"}
    except Exception as exc:
        print(f"{symbol}: this morning's price could not be read: {type(exc).__name__}")
        return {"available": False, "reason": "Yahoo could not be reached."}


# ---------- the record of forecasts ----------

@app.get("/api/forecasts")
def forecast_scores(symbol: str = ""):
    return forecasts.scorecard(read_backup, clean_symbol(symbol) if symbol else None)


def why(exc: Exception) -> str:
    return str(exc) if type(exc) is ValueError else type(exc).__name__  # only our own ValueErrors read as a reason


def record_forecasts(note=lambda text: None) -> int:
    """Write down today's forecasts for every saved stock, if they can still be called forecasts.

    note(text) is told about every stock that gets no forecast, and why. A damaged file or an odd answer costs
    only the forecast that needed it.
    """
    if not morning.available():
        note("Nothing recorded: the screener's packages are not installed.")
        return 0
    now, rows, histories = morning.now_in_new_york(), [], {}
    for symbol in local_symbols():
        try:
            df = read_backup(symbol)
        except Exception as exc:
            note(f"{symbol}: skipped, its saved prices could not be read: {type(exc).__name__}")
            continue
        if df is None or df["Date"].iloc[-1] != retrivingStock.latest_session():
            note(f"{symbol}: skipped, " + ("no saved prices" if df is None else f"its prices end on {df['Date'].iloc[-1]:%d %b %Y}"))
            continue
        histories[symbol] = df
        close, after = float(df["Close"].iloc[-1]), f"{df['Date'].iloc[-1]:%Y-%m-%d}"
        if not forecasts.in_time("evening", after, now):
            continue
        try:
            rows.append(forecasts.evening_row(symbol, close, expected_range(df, *range_inputs(symbol))))
        except Exception as exc:
            note(f"{symbol}: no evening range, {why(exc)}")
        try:
            metadata = load_training_metadata(symbol)
            if not metadata or metadata.get("model_version") != MODEL_VERSION or not (MODEL_DIR / f"{symbol}.pkl").exists():
                note(f"{symbol}: no direction, it has no up-to-date trained model")
                continue
            call = predict_latest(symbol, df, metadata["feature_columns"])
            if call["after"] == after:
                rows.append(forecasts.direction_row(symbol, close, after, call["chance_up"]))
            else:  # scored later as a call for the wrong day
                note(f"{symbol}: no direction, the call was for {call['after']} and not for {after}")
        except IncompleteDay as exc:
            note(f"{symbol}: no direction, {exc}")
        except Exception as exc:
            note(f"{symbol}: no direction, its saved model could not be used: {type(exc).__name__}")
    active = [s for s, df in histories.items() if morning.window(df["Date"].iloc[-1], now)]
    if active:
        try:
            quotes = morning.fetch(active)
        except Exception as exc:
            print(f"This morning's prices could not be read: {type(exc).__name__}")
            quotes = None
        for symbol in active if quotes is not None else []:
            df = histories[symbol]
            try:
                reading = morning.read(symbol, df, quotes.get(symbol), now)
                if not reading["available"]:
                    note(f"{symbol}: no updated range, {reading['reason']}")
                    continue
                forecast = morning_range(df, reading["gap"], reading["price"], *range_inputs(symbol))
                rows.append(forecasts.morning_row(symbol, float(df["Close"].iloc[-1]), reading, forecast))
            except Exception as exc:
                note(f"{symbol}: no updated range, {why(exc)}")
    # The clock is read again: a forecast counts from when it was finished, not from when the run began.
    saved = forecasts.add(rows, morning.now_in_new_york())
    try:
        saved += beat_market.record(histories, morning.now_in_new_york, note)
    except Exception as exc:
        note(f"No 5-day market calls: {type(exc).__name__}: {exc}")
    return saved


@app.get("/api/beat-market/{symbol}")
def beat_market_state(symbol: str):
    """The experiment's latest recorded call for a stock, and how all its calls have done."""
    return beat_market.scorecard(read_backup, clean_symbol(symbol))


record_lock = threading.Lock()


@app.post("/api/forecasts")
def record(x_stockmodel: str | None = Header(default=None)):
    require_local_page(x_stockmodel)
    with record_lock:
        return {"recorded": record_forecasts()}


@app.get("/api/market")
def market_state():
    """Whether so many stocks are breaking their ranges that no range should be relied on."""
    return market.state() or {"date": None}


def predict_latest(symbol: str, df: pd.DataFrame, columns: list[str]) -> dict:
    import joblib

    # Pickles can run code when loaded: only this project's own model files are opened.
    model = joblib.load(MODEL_DIR / f"{symbol}.pkl")
    row = build_latest_feature_row(df)
    chance = float(model.predict_proba(row[columns])[0, list(model.classes_).index(1)])
    return {
        "after": row["Date"].iloc[0].strftime("%Y-%m-%d"),
        "up": chance > 0.5,
        "chance_up": chance,  # not rounded: 0.50001 is an up call, and must be scored as one
        "importances": sorted(
            ({"feature": c, "share": float(v)} for c, v in zip(columns, model.feature_importances_)),
            key=lambda item: -item["share"],
        ),
    }


UNREADABLE = "The saved model could not be opened. Train it again."


@app.get("/api/model/{symbol}")
def model(symbol: str):
    symbol = clean_symbol(symbol)
    df = read_backup(symbol)
    if not (MODEL_DIR / f"{symbol}.pkl").exists() or df is None:
        return {"exists": False}
    try:
        metadata = load_training_metadata(symbol)
        if not metadata or metadata.get("model_version") != MODEL_VERSION:
            return {"exists": True, "outdated": True, "calls": [], "log": []}
        trained_to = metadata["holdout_end_prediction_date"]
        result = {
            "exists": True,
            "outdated": False,
            "error": None,
            "prediction": None,
            "trained_to": trained_to,
            "days_since": int((df["Date"] > pd.Timestamp(trained_to)).sum()),
            "score": {
                **score_against_baseline(metadata["confusion_matrix"]),
                "auc": metadata["holdout_auc"],
                "from": metadata["holdout_start_prediction_date"],
                "to": trained_to,
            },
            "calls": read_calls(symbol),
            "log": read_search_log(symbol),
        }
    except Exception as exc:  # cut off halfway, or a field missing
        print(f"{symbol}: the saved model's details could not be read: {type(exc).__name__}")
        return {"exists": True, "outdated": False, "error": UNREADABLE, "calls": [], "log": []}
    try:
        result["prediction"] = predict_latest(symbol, df, metadata["feature_columns"])
    except IncompleteDay:  # training again would not help
        result["error"] = "No direction forecast for this close. Some indicators are unavailable."
    except Exception as exc:
        print(f"{symbol}: the saved model could not be used: {exc}")
        result["error"] = UNREADABLE
    return result


# ---------- training: one job at a time, owned by the server so a page refresh cannot lose it ----------

class Training:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = {"status": "idle"}

    def start(self, symbol: str, df: pd.DataFrame, rounds: int | None):
        with self.lock:
            if self.state["status"] in ("running", "stopping"):
                raise HTTPException(409, f"{self.state['symbol']} is still training. Stop it first.")
            self.stop = threading.Event()
            self.state = {"status": "running", "symbol": symbol, "rounds": rounds, "started": time.time()}
        threading.Thread(target=self._run, args=(symbol, df, rounds, self.stop), daemon=True).start()

    def _run(self, symbol, df, rounds, stop):
        try:
            from main_training import train_and_evaluate_model

            _, best, _ = train_and_evaluate_model(df, symbol, stop_event=stop, max_iterations=rounds)
            outcome = {"status": "done"} if best is not None else {
                "status": "stopped", "message": "Stopped before the first round finished. Nothing was saved."}
        except Exception as exc:
            outcome = {"status": "failed", "message": f"Training failed. {exc}"}
        with self.lock:
            self.state = {**self.state, **outcome, "finished": time.time()}

    def request_stop(self):
        with self.lock:
            if self.state["status"] == "running":
                self.state = {**self.state, "status": "stopping"}
                self.stop.set()

    def report(self) -> dict:
        state = dict(self.state)
        if state["status"] == "idle":
            return state
        state["elapsed"] = round(state.get("finished", time.time()) - state["started"], 1)
        path = RESULTS_DIR / f"{state['symbol']}_results.csv"
        # Until the first round finishes, the file on disk belongs to an earlier run.
        fresh = path.exists() and path.stat().st_mtime >= state["started"]
        state["log"] = read_search_log(state["symbol"]) if fresh else []
        return state


training = Training()


@app.get("/api/training")
def training_status():
    return training.report()


@app.post("/api/training/stop")
def training_stop(x_stockmodel: str | None = Header(default=None)):
    require_local_page(x_stockmodel)
    training.request_stop()
    return training.report()


@app.post("/api/training/{symbol}")
def training_start(symbol: str, rounds: int = 10, x_stockmodel: str | None = Header(default=None)):
    """rounds=0 keeps searching until stopped."""
    require_local_page(x_stockmodel)
    symbol = clean_symbol(symbol)
    if not 0 <= rounds <= 1000:
        raise HTTPException(400, "Choose between 1 and 1000 rounds.")
    df = read_backup(symbol)
    if df is None:
        raise HTTPException(404, f"{symbol} has not been downloaded yet.")
    if len(build_supervised_dataset(df)) < MIN_ROWS:
        raise HTTPException(400, f"{symbol} has too little price history to train on. It needs about two years.")
    training.start(symbol, df, rounds or None)
    return training.report()


app.include_router(movers.router)
app.include_router(outcomes.router)
app.include_router(intraday.router)
app.include_router(patterns.router)
app.include_router(health.router)


# ---------- page ----------

@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=ROOT / "web"), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
