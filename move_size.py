"""How far the next close is likely to be from the last one.

Direction is close to a coin flip, but calm and stormy spells last, so size can be forecast. A linear
regression predicts tomorrow's trading range from the ranges of the last 1, 5, 20 and 60 days. Past days
then set how wide a band around the last close must be to hold 80% of the closes that followed.

Earnings reports break that pattern, and their dates are known ahead, so the regression is also told when one
is due before the next close and when one has just moved the price.

A stock has only four reports a year, too few to say how wide its report-day band should be. That one number is
shared: build_report_widths.py works it out from 30 companies. Everything else is fitted on the stock alone.

Tested once in 2025-2026 on companies not used to design each part:
- Knowing the earnings dates cut the error by 3.9%, better on 19 of 20 stocks.
- The shared width raised report-day closes inside the band from 72% to 81% (75% in 2021-2024). It makes the 80%
  honest, not the forecast sharper: the error on those days did not change.
- 79% of all closes landed inside the 80% band.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model_utils import MIN_ROWS
from retrivingStock import next_session

COVERAGE = 0.8
REFIT_DAYS = 63
TEST_SHARE = 0.2
SPANS = (1, 5, 20, 60)
MIN_REPORTS = 8  # two years of them; fewer say little about how this stock reacts
REPORT_WIDTHS = Path(__file__).resolve().parent / "DATA" / "report_widths.csv"
SMALLEST = 1e-4  # a day with no trading range at all would have no logarithm


def _log_ranges(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Each day's trading range, overnight gap included, as a share of the previous close."""
    previous = df["Close"].shift()
    day = (np.maximum(df["High"], previous) - np.minimum(df["Low"], previous)) / previous
    log = lambda s: np.log(s.clip(lower=SMALLEST))  # noqa: E731
    return log(day), pd.DataFrame({f"range_{n}": log(day.rolling(n).mean()) for n in SPANS})


def reaction_days(reports: pd.DatetimeIndex, sessions: pd.DatetimeIndex) -> np.ndarray:
    """The position of the first session whose close could react to each report.

    A report at or after 16:00 New York time moves the next session, any other moves the same day.
    Reports later than the last session get len(sessions).
    """
    late = reports.hour >= 16
    days = reports.normalize()
    return np.where(late, sessions.searchsorted(days, side="right"), sessions.searchsorted(days, side="left"))


def _band(sizes, moves):
    """The multiple of each size that would have held the chosen share of moves."""
    return np.quantile(moves / sizes, COVERAGE)


def _loss(moves, bands):
    """Pinball loss: punishes bands that are too narrow and bands that are needlessly wide."""
    return np.where(moves > bands, COVERAGE * (moves - bands), (1 - COVERAGE) * (bands - moves)).mean()


def _sizes(X, next_range, past, days):
    """The expected trading range on each of the given days, learned from past days only."""
    return np.exp(LinearRegression().fit(X[past], next_range[past]).predict(X[days]))


def _due(dates: pd.Series, reports: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Whether a report falls between each close and the next, and the reports still to come."""
    sessions = pd.DatetimeIndex([*dates, next_session(dates.iloc[-1])])
    reports = reports.sort_values()
    reacts = reaction_days(reports, sessions)
    due = np.zeros(len(dates), dtype=bool)
    due[reacts[(reacts >= 1) & (reacts <= len(dates))] - 1] = True
    return due, reports[reacts >= len(dates)]


def _with_reports(inputs: pd.DataFrame, due: np.ndarray) -> pd.DataFrame:
    return inputs.assign(report_due=due, just_reported=np.r_[False, due[:-1]])


def report_multiples(df: pd.DataFrame, reports: pd.DatetimeIndex) -> np.ndarray:
    """Every past report's move as a multiple of the range this stock's own regression gives that day."""
    log_range, inputs = _log_ranges(df)
    due, _ = _due(df["Date"], reports)
    known = np.flatnonzero(inputs.notna().all(axis=1))
    known = known[known < len(df) - 1]
    if len(known) < MIN_ROWS:
        return np.array([])
    X = _with_reports(inputs, due).to_numpy(dtype=float)
    on_report = known[due[known]]
    moves = df["Close"].pct_change().abs().shift(-1).to_numpy()[on_report]
    return moves / _sizes(X, log_range.shift(-1).to_numpy(), known, on_report)


@lru_cache(maxsize=1)
def shared_widths() -> pd.DataFrame | None:
    """The report-day width of the 30 companies in build_report_widths.py, as known on each date."""
    return pd.read_csv(REPORT_WIDTHS, parse_dates=["Date"]) if REPORT_WIDTHS.exists() else None


def outside_range(df: pd.DataFrame, days: int) -> np.ndarray | None:
    """Whether each of the last closes landed outside the band made the evening before, earnings aside."""
    log_range, inputs = _log_ranges(df)
    X = inputs.to_numpy()
    next_range = log_range.shift(-1).to_numpy()
    next_move = df["Close"].pct_change().abs().shift(-1).to_numpy()
    known = np.flatnonzero(inputs.notna().all(axis=1))
    known = known[known < len(df) - 1]
    if len(known) < MIN_ROWS + days:
        return None
    misses = []
    for day in known[-days:]:
        past = known[known < day]
        band = _sizes(X, next_range, past, [day])[0] * _band(_sizes(X, next_range, past, past), next_move[past])
        misses.append(next_move[day] > band)
    return np.array(misses)


def expected_range(
    df: pd.DataFrame, reports: pd.DatetimeIndex | None = None, shared: pd.DataFrame | None = None
) -> dict:
    """The band for the next close, and how such bands did on the newest 20% of days.

    reports: earnings times in New York, past and expected. Leave out when unknown.
    shared: how wide a report-day band must be, worked out from many companies because one has too few reports
    to say. Everything else is this stock's own.
    """
    close = df["Close"]
    move = close.pct_change().abs()
    log_range, inputs = _log_ranges(df)
    recent = move.rolling(20).mean().clip(lower=SMALLEST)
    usable = np.flatnonzero(inputs.notna().all(axis=1) & recent.notna())
    known = usable[usable < len(df) - 1]  # the last day's outcome is still to come
    if len(known) < MIN_ROWS:
        raise ValueError("too little price history")

    test = known[-int(len(known) * TEST_SHARE):]
    report_due = np.zeros(len(df), dtype=bool)  # between this close and the next
    use_reports, upcoming = False, None
    if reports is not None and len(reports):
        report_due, later = _due(df["Date"], reports)
        upcoming = later[0] if len(later) else None
        use_reports = report_due[known[known < test[0]]].sum() >= MIN_REPORTS
        if use_reports:
            inputs = _with_reports(inputs, report_due)

    X = inputs.to_numpy(dtype=float)
    next_range, next_move = log_range.shift(-1).to_numpy(), move.shift(-1).to_numpy()

    def forecast(past, days):
        fitted, sizes = _sizes(X, next_range, past, past), _sizes(X, next_range, past, days)
        width = _band(fitted, next_move[past])
        if not use_reports or shared is None:
            return sizes * width
        known_then = shared.loc[shared["Date"] <= df["Date"][days[0]], "Width"]
        if known_then.empty:
            return sizes * width
        ordinary = ~report_due[past]
        width = _band(fitted[ordinary], next_move[past][ordinary])
        return sizes * np.where(report_due[days], known_then.iloc[-1], width)

    bands, simple = [], []
    for start in range(0, len(test), REFIT_DAYS):
        days = test[start:start + REFIT_DAYS]
        past = known[known < days[0]]
        bands.append(forecast(past, days))
        simple.append(recent.to_numpy()[days] * _band(recent.to_numpy()[past], next_move[past]))
    bands, simple = np.concatenate(bands), np.concatenate(simple)
    moves = next_move[test]

    last = float(close.iloc[-1])
    band = float(forecast(known, usable[-1:])[0])
    dates = df["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    base = close.to_numpy()[test]
    simple_loss = _loss(moves, simple)
    inside, on_report = moves <= bands, report_due[test]
    return {
        "after": dates[-1],
        "coverage": COVERAGE,
        "move": band,
        "low": last * (1 - band),
        "high": last * (1 + band),
        "usual": float(np.median(bands[-252:])),
        "test": {
            "days": len(test),
            "from": dates[test[0] + 1],
            "to": dates[test[-1] + 1],
            "inside": float(inside.mean()),
            "gain": float(1 - _loss(moves, bands) / simple_loss) if simple_loss else 0.0,
        },
        "earnings": {
            "used": bool(use_reports),
            "due": bool(report_due[-1]),
            "next": None if upcoming is None else f"{upcoming:%Y-%m-%d}",
            "when": None if upcoming is None else "after the close" if upcoming.hour >= 16
            else "before the open" if upcoming.hour < 9 else "during the day",
            "tested": int(on_report.sum()),
            "inside": int(inside[on_report].sum()),
        },
        # Each band was made the evening before the day it is listed under.
        "history": [
            [d, round(float(c * (1 - b)), 4), round(float(c * (1 + b)), 4)] for d, c, b in zip(dates[test + 1], base, bands)
        ],
    }
