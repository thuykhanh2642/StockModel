"""An experiment: will a stock beat the US market (SPY) over the next 5 trading days?

    python beat_market.py      trains the model for this year (about a minute)

One XGBoost model is shared by all stocks. It speaks only when it is unusually sure, on about 1 day in 10, and
otherwise makes no call. The record in Forecasts/beat_market.csv is written before each outcome is known.

It did NOT pass its test. On 110 large US stocks, 2012 to 2024, refitted each January on earlier data only:
- its calls were right 53.1% of the time (95% interval 51.1 to 54.8)
- betting against the last 5 days was right 52.4% of the time on the same stock-days
- the difference, 0.7 points, could be luck (-0.5 to +1.8), and it was ahead in 8 of 13 years
The version tested first also used SEC insider trades. It scored 53.3% and failed too. Those files come out only
once a quarter, so this one goes without. Stocks picked today are survivors, and trading costs are ignored.
"""

import csv
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import earnings
import forecasts
from retrivingStock import close_times, details, download_many, follows, latest_session, new_key

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "saved_models"
LOG = ROOT / "Forecasts" / "beat_market.csv"
COLUMNS = ["made_at", "symbol", "after", "close", "chance", "needed", "call", "simple", "model_year", "version"]
VERSION = 1
DAYS = 5
SPEAKS = 0.10  # share of days it should speak on
SEEDS = 3
FIRST_DATE = "2004-01-01"
TESTED = {"right": 0.531, "simple": 0.524, "stocks": 110, "from": 2012, "to": 2024, "ahead": 8, "years": 13}

MARKET = "SPY"
SECTOR_FUNDS = {
    "Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV", "Energy": "XLE", "Industrials": "XLI",
    "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Utilities": "XLU", "Basic Materials": "XLB",
    "Real Estate": "VNQ", "Communication Services": "VOX",
}
FUNDS = [MARKET, "^VIX", "^TNX", "^IRX", "LQD", "IEF", "HYG", *SECTOR_FUNDS.values()]
COMPANIES = """MSFT AMZN META TSLA JPM BAC XOM CVX JNJ PFE UNH WMT KO PG DIS NFLX INTC BA CAT NKE V MA HD LOW MCD SBUX
CSCO ORCL CRM ADBE QCOM TXN GS MS AXP UPS GE MMM T VZ PEP ABBV MRK LLY TMO ABT COST TGT LMT RTX DE HAL SLB C WFC USB F GM
DAL UAL AAPL GOOG NVDA AMD ADP AEP AFL AIG AMAT AMGN AMT APD BDX BIIB BMY BSX CB CCI CHD CI CL CLX CMI COF COP CSX CTAS
CVS D DHR DUK DVN EBAY ECL ED EL EMN EMR ETN EXC FCX FDX GD GILD GIS GLW HIG HPQ HSY HUM""".split()
_lock = threading.Lock()


# ---------- what the model sees ----------

def inputs(prices: pd.DataFrame, reports: pd.DataFrame, funds: pd.DataFrame, sector_fund: str) -> pd.DataFrame:
    """One row per market day, using only what was known by that evening.

    prices: Close (adjusted for splits and dividends) and Volume by date. reports: Surprise by New York report time.
    """
    days = funds.index
    close, volume = np.log(prices["Close"].reindex(days)), prices["Volume"].reindex(days).replace(0, np.nan)
    spy, sector = np.log(funds[MARKET]), np.log(funds[sector_fund])
    daily, market = close.diff(), spy.diff()
    usual, market_usual = daily.rolling(60).std(), market.rolling(60).std()
    ahead = close - spy
    out = {}
    for n in (1, 5, 10, 20, 60, 120, 250):
        out[f"r{n}"] = close.diff(n) / (usual * np.sqrt(n))
    for n in (5, 20, 60, 250):
        out[f"x{n}"] = ahead.diff(n) / (usual * np.sqrt(n))
    out["vol"], out["volr"] = np.log(usual), np.log(daily.rolling(20).std() / usual)
    out["hi"], out["lo"] = (close - close.rolling(250).max()) / usual, (close - close.rolling(250).min()) / usual
    out["vm"] = np.log(volume.rolling(5).mean() / volume.rolling(60).mean())
    out.update(_last_report(days, reports, (daily - market) / usual.shift(1)))
    for n in (5, 20, 60, 250):
        out[f"m{n}"] = spy.diff(n) / (market_usual * np.sqrt(n))
    out["mvol"] = np.log(market.rolling(20).std())
    out["vix"], out["vix5"] = np.log(funds["^VIX"]), np.log(funds["^VIX"] / funds["^VIX"].shift(5))
    for n in (5, 20, 60):
        out[f"sec{n}"], out[f"insec{n}"] = (sector - spy).diff(n) * 100, (close - sector).diff(n) * 100
    for n in (5, 20, 60):
        out[f"tnx{n}"] = funds["^TNX"].diff(n)
        out[f"ig{n}"] = np.log(funds["LQD"] / funds["IEF"]).diff(n) * 100
        out[f"hy{n}"] = np.log(funds["HYG"] / funds["IEF"]).diff(n) * 100
    out["slope"] = funds["^TNX"] - funds["^IRX"]
    return pd.DataFrame(out, index=days)


CORE = ["r250", "x250", "vol", "volr", "hi", "vm", "m250", "vix5"]  # without these there is too little history


def _last_report(days: pd.DatetimeIndex, reports: pd.DataFrame, reaction: pd.Series) -> dict:
    """The last report's surprise and the move it caused, fading to nothing over 63 sessions."""
    times = reports.index
    # A report after the close first shows in the next session's close.
    at = days.searchsorted(times.normalize() + pd.to_timedelta((times >= close_times(times)).astype(int), unit="D"))
    found = pd.Series(reports["Surprise"].clip(-50, 50).fillna(0).to_numpy() / 10, index=at)
    found = found[found.index < len(days)]
    found = found[~found.index.duplicated(keep="last")]
    surprise, moved, since = (pd.Series(np.nan, index=range(len(days))) for _ in range(3))
    surprise.loc[found.index] = found
    moved.loc[found.index] = reaction.clip(-10, 10).to_numpy()[found.index]
    since.loc[found.index] = found.index
    age = np.arange(len(days)) - since.ffill()
    near = (1 - age / 64).where(age <= 63, 0).to_numpy()
    return {
        "sur": surprise.ffill().fillna(0).to_numpy() * near, "react": moved.ffill().fillna(0).to_numpy() * near,
        "near": near,
    }


# ---------- Yahoo ----------

def fetch_prices(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Close and Volume by date up to the latest finished session, adjusted for splits and dividends. A day given twice
    counts as missing. A stock that Yahoo has no prices for is left out, but a failed request raises."""
    end = f"{latest_session() + pd.Timedelta(days=1):%Y-%m-%d}"
    found, failed = download_many(symbols, start=start, end=end, auto_adjust=True)
    if failed:
        raise ConnectionError(f"Yahoo did not answer about the prices of {', '.join(failed[:10])}")
    return {s: df[["Close", "Volume"]].dropna(subset=["Close"]) for s, df in found.items()}


def fetch_reports(symbol: str) -> pd.DataFrame:
    """How far earnings per share beat or missed estimates, in percent, for reports already out."""
    table = earnings.table(symbol, 100)
    if table is None:
        return pd.DataFrame({"Surprise": []}, index=pd.DatetimeIndex([]), dtype=float)
    table = table[table["Reported EPS"].notna()].sort_index()
    return pd.DataFrame({"Surprise": table["Surprise(%)"].to_numpy(float)},
                        index=table.index.tz_convert("America/New_York").tz_localize(None))


def fetch_sector_fund(symbol: str) -> str:
    return SECTOR_FUNDS.get(details(symbol, "assetProfile").get("sector"), MARKET)


def combine_funds(found: dict[str, pd.DataFrame]) -> pd.DataFrame:
    missing = [s for s in FUNDS if s not in found or found[s].empty]
    if missing:
        raise ValueError(f"no prices for {', '.join(missing)}")
    days = found[MARKET].index
    # Bond yields skip a few days when stocks trade.
    return pd.DataFrame({s: found[s]["Close"].reindex(days).ffill() for s in FUNDS})


def _funds_file() -> Path:
    return MODEL_DIR / "beat_market_funds.csv"


def saved_funds() -> pd.DataFrame | None:
    path = _funds_file()
    return pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else None


def current_funds() -> pd.DataFrame:
    """The market, sector, rate and credit series up to the latest close, fetched once a day."""
    funds = saved_funds()
    if funds is None or funds.index[-1] < latest_session():
        start = latest_session() - pd.Timedelta(days=3 * 365)
        funds = combine_funds(fetch_prices(FUNDS, f"{start:%Y-%m-%d}"))
        funds.to_csv(f"{_funds_file()}.tmp")
        os.replace(f"{_funds_file()}.tmp", _funds_file())
    return funds


def sector_fund(symbol: str) -> str:
    path = MODEL_DIR / "beat_market_sectors.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    if symbol not in known:
        known[symbol] = fetch_sector_fund(symbol)
        path.write_text(json.dumps(known, indent=1, sort_keys=True))
    return known[symbol]


# ---------- the model ----------

def _model(seed: int):
    import xgboost

    # Its random sampling depends on the number of threads: 3 gives the tested model exactly, on any computer.
    return xgboost.XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.5, colsample_bytree=0.5, min_child_weight=300,
        reg_lambda=10, tree_method="hist", base_score=0.5, n_jobs=3, random_state=seed)


def training_table() -> pd.DataFrame:
    """Every company's inputs and outcomes. A row's outcome is known on its `known` date."""
    with ThreadPoolExecutor(6) as pool:
        reports = dict(zip(COMPANIES, pool.map(_patiently(fetch_reports), COMPANIES)))
        sectors = dict(zip(COMPANIES, pool.map(_patiently(fetch_sector_fund), COMPANIES)))
    prices = fetch_prices([*COMPANIES, *FUNDS], FIRST_DATE)
    funds = combine_funds(prices)
    whole = follows(funds.index.to_series(), DAYS)  # no market day is missing on the way
    market = (funds[MARKET].shift(-DAYS) / funds[MARKET]).where(whole)
    known = pd.Series(funds.index, index=funds.index).shift(-DAYS)
    parts = []
    for symbol in COMPANIES:
        if symbol not in prices or len(prices[symbol]) < 750:
            print(f"{symbol}: left out of the training, too few prices")
            continue
        table = inputs(prices[symbol], reports[symbol], funds, sectors[symbol])
        close = prices[symbol]["Close"].reindex(funds.index)
        gain = close.shift(-DAYS) / close
        table["beat"] = (gain > market).astype(float).where(gain.notna() & market.notna())
        table["known"], table["row"] = known, np.arange(len(table))
        parts.append(table.dropna(subset=CORE))
    if len(parts) < 0.9 * len(COMPANIES):
        raise ValueError(f"only {len(parts)} of {len(COMPANIES)} companies could be read")
    return pd.concat(parts)


def _patiently(fetch):
    def attempt(symbol):
        for wait in (1, 3, None):
            try:
                return fetch(symbol)
            except Exception:
                if wait is None:
                    raise
                time.sleep(wait)
                new_key()
    return attempt


def fit(table: pd.DataFrame, columns: list[str], year: int) -> list:
    """Models that know only outcomes from before the year began. Outcomes overlap, so every fifth day is enough."""
    past = table[(table["known"] < pd.Timestamp(year, 1, 1)) & (table["row"] % 5 == 0) & table["beat"].notna()]
    return [_model(seed).fit(past[columns].astype("float32"), past["beat"]) for seed in range(SEEDS)]


def chances(models: list, rows: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(rows.astype("float32"))[:, 1] for m in models], axis=0)


def train(year: int | None = None) -> dict:
    """Fit this year's model, and find how sure it must be from its own blind predictions of the two years before."""
    year = year or latest_session().year
    table = training_table()
    columns = [c for c in table.columns if c not in ("beat", "known", "row")]
    sure = []
    for before in (year - 2, year - 1):
        rows = table[(table.index.year == before) & table["beat"].notna()]
        sure.append(np.abs(chances(fit(table, columns, before), rows[columns]) - 0.5))
    models = fit(table, columns, year)
    MODEL_DIR.mkdir(exist_ok=True)
    for seed, model in enumerate(models):
        model.save_model(MODEL_DIR / f"beat_market_{year}_{seed}.json")
    about = {
        "year": year, "needed": round(float(np.quantile(np.concatenate(sure), 1 - SPEAKS)), 6), "columns": columns,
        "version": VERSION, "trained": f"{datetime.now():%Y-%m-%d}",
    }
    # Written last: until then, last year's model stays in use.
    path = MODEL_DIR / "beat_market.json"
    Path(f"{path}.tmp").write_text(json.dumps(about, indent=1))
    os.replace(f"{path}.tmp", path)
    return about


def about() -> dict | None:
    """What is known about the trained model, or None before the first training. ValueError when its file is damaged."""
    path = MODEL_DIR / "beat_market.json"
    if not path.exists():
        return None
    info = json.loads(path.read_text())
    right = {"year": int, "needed": float, "columns": list}
    if not isinstance(info, dict) or any(type(info.get(name)) is not kind for name, kind in right.items()):
        raise ValueError(f"{path.name} is damaged. Run python beat_market.py to train the model again")
    return info


def load_models(info: dict) -> list:
    models = []
    for seed in range(SEEDS):
        model = _model(seed)
        model.load_model(MODEL_DIR / f"beat_market_{info['year']}_{seed}.json")
        models.append(model)
    return models


# ---------- calls and their record ----------

def decide(chance: float, needed: float) -> str:
    if abs(chance - 0.5) <= needed:
        return "none"
    return "beat" if chance > 0.5 else "lag"


def read() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame(columns=COLUMNS)
    # "none" is a real answer here, not a missing one.
    log = pd.read_csv(LOG, dtype={"symbol": str, "after": str}, keep_default_na=False)
    return log.drop_duplicates(["symbol", "after"], ignore_index=True)


def record(histories: dict[str, pd.DataFrame], clock: Callable[[], datetime], note=lambda text: None) -> int:
    """Write down tonight's call for each stock, before the next open. A call already recorded stands.

    clock() gives New York time. It is read again at the end, because the calls take a while to make.
    """
    info = about()
    if info is None:
        note("No 5-day market calls: the model is not trained. Run python beat_market.py")
        return 0
    now, seen = clock(), set(read()[["symbol", "after"]].itertuples(index=False, name=None))
    due = {}
    for symbol, df in histories.items():
        after = f"{df['Date'].iloc[-1]:%Y-%m-%d}"
        if (symbol, after) not in seen and forecasts.in_time("evening", after, now):
            due[symbol] = after
    if not due:
        return 0
    try:
        funds, models = current_funds(), load_models(info)
    except Exception as exc:
        note(f"No 5-day market calls: {type(exc).__name__}: {exc}")
        return 0
    rows = []
    for symbol, after in due.items():
        df = histories[symbol].set_index("Date")
        if f"{funds.index[-1]:%Y-%m-%d}" != after:
            note(f"{symbol}: no 5-day market call, the market's prices end on another day")
            continue
        try:
            prices = pd.DataFrame({"Close": df["Adj Close"], "Volume": df["Volume"]})
            latest = inputs(prices, fetch_reports(symbol), funds, sector_fund(symbol)).iloc[[-1]]
        except Exception as exc:
            note(f"{symbol}: no 5-day market call, its data could not be read: {type(exc).__name__}")
            continue
        if latest[CORE].isna().any(axis=None):
            note(f"{symbol}: no 5-day market call, too little price history")
            continue
        chance = float(chances(models, latest[info["columns"]])[0])
        rows.append({
            "symbol": symbol, "after": after,
            "close": float(df["Close"].iloc[-1]), "chance": round(chance, 4), "needed": round(info["needed"], 4),
            "call": decide(chance, info["needed"]), "simple": "beat" if latest["x5"].iloc[0] <= 0 else "lag",
            "model_year": info["year"], "version": VERSION,
        })
    with _lock:
        seen = set(read()[["symbol", "after"]].itertuples(index=False, name=None))
        now = clock()
        rows = [{**r, "made_at": now.isoformat(timespec="seconds")} for r in rows
                if (r["symbol"], r["after"]) not in seen and forecasts.in_time("evening", r["after"], now)]
        if rows:
            LOG.parent.mkdir(exist_ok=True)
            new = not LOG.exists()
            with LOG.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerows(rows)
    return len(rows)


def scorecard(prices, symbol: str) -> dict:
    """The stock's latest call, and how every recorded call has done. prices(symbol) gives the saved history."""
    log, funds = read(), saved_funds()
    calls = log[log["call"] != "none"]
    scored = hits = simple = 0
    if funds is not None:
        market = funds[MARKET]
        whole = follows(market.index.to_series(), DAYS)  # no market day is missing on the way
        for name, rows in calls.groupby("symbol"):
            df = prices(name)
            if df is None or "Adj Close" not in df:
                continue
            close = df.set_index("Date")["Adj Close"].reindex(market.index)
            ahead = (close.shift(-DAYS) / close - market.shift(-DAYS) / market).where(whole).dropna()
            ahead.index = ahead.index.strftime("%Y-%m-%d")
            rows = rows[rows["after"].isin(ahead.index)]
            won = np.where(rows["after"].map(ahead).astype(float) > 0, "beat", "lag")
            scored, hits, simple = scored + len(rows), hits + int((rows["call"] == won).sum()), simple + int((rows["simple"] == won).sum())
    own = log[log["symbol"] == symbol]
    try:
        info = about()
    except (OSError, ValueError):  # the page then says how to train it
        info = None
    return {
        "trained": info is not None, "year": info and info["year"], "tested": TESTED,
        "tested_on": symbol in COMPANIES, "days": DAYS,
        "latest": None if own.empty else own.iloc[-1][["after", "call", "chance", "simple"]].to_dict(),
        "record": {
            "since": None if log.empty else str(log["made_at"].min())[:10], "nights": len(log), "calls": len(calls),
            "scored": scored, "hits": hits, "simple": simple, "enough": 200,
        },
    }


if __name__ == "__main__":
    print(train())
