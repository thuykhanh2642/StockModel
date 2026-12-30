"""Local web workspace for StockModel.

Run:  python server.py     then open http://127.0.0.1:8000

A thin API over the existing modules. It only listens on this computer.
"""

import csv
import mimetypes
import os
import re
import shutil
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

from model_utils import (  # noqa: E402
    build_latest_feature_row,
    build_supervised_dataset,
    get_feature_columns,
    load_training_metadata,
)

# The project's data window. Everything the page shows follows from this one date.
DATA_END = "2024-01-01"
BACKUP_DIR = ROOT / "Backup"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "ResultsCSV"
SYMBOL_LIST = ROOT / "DATA" / "12data_stocks.csv"
US_EXCHANGES = {"NASDAQ": 0, "NYSE": 0, "CBOE": 1, "OTC": 2}
SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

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
    path = BACKUP_DIR / f"{symbol}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Some files carry a leftover ticker row under the header.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in [*PRICE_COLUMNS, "Volume"]:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Date", *PRICE_COLUMNS]).sort_values("Date").reset_index(drop=True)
    return None if df.empty else df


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


def summarize(symbol: str, df: pd.DataFrame) -> dict:
    close = df["Close"]
    change = (close.iloc[-1] / close.iloc[-2] - 1) * 100 if len(close) > 1 else 0.0
    return {
        "symbol": symbol,
        "name": name_of(symbol),
        "close": round(float(close.iloc[-1]), 4),
        "change": round(float(change), 4),
        "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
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
    """Fetch a ticker through the project's own downloader, which saves it in Backup/."""
    require_local_page(x_stockmodel)
    symbol = clean_symbol(symbol)
    path = BACKUP_DIR / f"{symbol}.csv"
    keep = path.with_suffix(".csv.keep")
    with download_lock:
        from retrivingStock import retrieveStock

        before = read_backup(symbol)
        if before is not None:
            shutil.copy2(path, keep)
        try:
            # Yahoo writes share classes with a dash (BRK-B); the list uses a dot.
            df = retrieveStock(symbol.replace(".", "-"), end_date=DATA_END)
            if symbol != symbol.replace(".", "-"):
                dashed = BACKUP_DIR / f"{symbol.replace('.', '-')}.csv"
                if dashed.exists():
                    os.replace(dashed, path)
            # Never let a short download replace a longer history.
            if before is not None and (df is None or len(df) < len(before)):
                os.replace(keep, path)
        finally:
            keep.unlink(missing_ok=True)
    after = read_backup(symbol)
    if after is None:
        raise HTTPException(
            502,
            f"No daily prices found for {symbol} before {pd.Timestamp(DATA_END):%d %b %Y}. "
            "Check your connection, or try another ticker.",
        )
    return summarize(symbol, after)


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
    f1 = 2 * up_up / (2 * up_up + down_up + up_down) if up_up else 0.0
    share = ups / total
    return {
        "days": total,
        "matrix": matrix,
        "accuracy": (down_down + up_up) / total,
        "f1": f1,
        "base_accuracy": share,
        "base_f1": 2 * share / (1 + share),
        "called_up": (down_up + up_up) / total,
    }


def predict_latest(symbol: str, metadata: dict | None) -> dict:
    import joblib

    # Pickles can run code when loaded: only this project's own model files are opened.
    model = joblib.load(MODEL_DIR / f"{symbol}.pkl")
    row = build_latest_feature_row(read_backup(symbol))
    columns = (metadata or {}).get("feature_columns") or get_feature_columns(row)
    missing = [c for c in columns if c not in row.columns]
    if missing:
        raise ValueError(f"The saved model needs features that no longer exist: {', '.join(missing)}. Train it again.")
    importances = getattr(model, "feature_importances_", None)
    return {
        "after": row["Date"].iloc[0].strftime("%Y-%m-%d"),
        "up": bool(model.predict(row[columns])[0] == 1),
        "importances": []
        if importances is None
        else sorted(
            ({"feature": c, "share": float(v)} for c, v in zip(columns, importances)),
            key=lambda item: -item["share"],
        ),
    }


@app.get("/api/model/{symbol}")
def model(symbol: str):
    symbol = clean_symbol(symbol)
    if not (MODEL_DIR / f"{symbol}.pkl").exists() or read_backup(symbol) is None:
        return {"exists": False}
    metadata = load_training_metadata(symbol)
    result = {"exists": True, "error": None, "prediction": None, "score": None, "calls": [], "log": []}
    try:
        result["prediction"] = predict_latest(symbol, metadata)
    except Exception as exc:
        result["error"] = f"The saved model could not be used. {exc}"
    if metadata:
        result["score"] = {
            **score_against_baseline(metadata["confusion_matrix"]),
            "from": metadata["holdout_start_prediction_date"],
            "to": metadata["holdout_end_prediction_date"],
            "cv_f1": metadata["best_cv_score"],
            "trained_at": metadata.get("trained_at"),
        }
        result["calls"] = read_calls(symbol)
        result["log"] = read_search_log(symbol)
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
    if len(build_supervised_dataset(df)) < 100:
        raise HTTPException(400, f"{symbol} has too little price history to train on.")
    training.start(symbol, df, rounds or None)
    return training.report()


# ---------- page ----------

@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=ROOT / "web"), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
