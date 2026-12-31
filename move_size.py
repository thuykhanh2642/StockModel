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

Once a stock has moved overnight, morning_range() redraws the band around the new price. Tested once in 2025-2026
on 20 more unused companies, with opening prices: 14% better than the evening band (an interval score, which
rewards narrow bands that still hold), better on all 20, with 78.5% inside. After a night when most stocks
jumped, it still held only about 7 times in 10.

widening() is insurance, not a better forecast. It cost 0.1% to 0.2% in 2021-2026. In the crash of 2020 it
raised closes inside from 46% to 60% in the evening, and from 63% to 76% in the morning.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model_utils import MIN_ROWS
from retrivingStock import close_times, follows, next_session

COVERAGE = 0.8
REFIT_DAYS = 63
TEST_SHARE = 0.2
SPANS = (1, 5, 20, 60)
MIN_REPORTS = 8  # two years of them; fewer say little about how this stock reacts
REPORT_WIDTHS = Path(__file__).resolve().parent / "DATA" / "report_widths.csv"
NORMAL_MISSES = 1 - COVERAGE
MEMORY = 3  # days for a day of market-wide misses to count half as much
WIDENING = 1.0
SMALLEST = 1e-4  # a day with no trading range at all would have no logarithm


def _log_ranges(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Each day's trading range, overnight gap included, as a share of the previous close."""
    previous = df["Close"].shift()
    day = (np.maximum(df["High"], previous) - np.minimum(df["Low"], previous)) / previous
    log = lambda s: np.log(s.clip(lower=SMALLEST))  # noqa: E731
    return log(day), pd.DataFrame({f"range_{n}": log(day.rolling(n).mean()) for n in SPANS})


def reaction_days(reports: pd.DatetimeIndex, sessions: pd.DatetimeIndex) -> np.ndarray:
    """The position of the first session whose close could react to each report.

    A report at or after the close moves the next session, any other moves the same day.
    Reports later than the last session get len(sessions).
    """
    late = reports >= close_times(reports)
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


def _known(inputs: pd.DataFrame, dates: pd.Series) -> np.ndarray:
    """The days with every input whose next close is on file: after a missing day, the next row is a later one."""
    return np.flatnonzero(inputs.notna().all(axis=1) & follows(dates))


def report_multiples(df: pd.DataFrame, reports: pd.DatetimeIndex) -> np.ndarray:
    """Every past report's move as a multiple of the range this stock's own regression gives that day."""
    log_range, inputs = _log_ranges(df)
    due, _ = _due(df["Date"], reports)
    known = _known(inputs, df["Date"])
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


def outside_range(df: pd.DataFrame, days: int) -> pd.Series | None:
    """Whether each of the last closes landed outside the band made the evening before, by date.

    Earnings and widening are left out, so this measures the market the same way every day.
    """
    log_range, inputs = _log_ranges(df)
    X = inputs.to_numpy()
    next_range = log_range.shift(-1).to_numpy()
    next_move = df["Close"].pct_change().abs().shift(-1).to_numpy()
    known = _known(inputs, df["Date"])
    days = min(days, len(known) - MIN_ROWS)
    if days < 1:
        return None
    misses = {}
    for day in known[-days:]:
        past = known[known < day]
        band = _sizes(X, next_range, past, [day])[0] * _band(_sizes(X, next_range, past, past), next_move[past])
        misses[df["Date"][day + 1]] = next_move[day] > band
    return pd.Series(misses)


def widening(shares: pd.Series | None, dates: pd.Series) -> np.ndarray:
    """How much wider to make each evening's band, from the market's recent misses.

    shares: by date, the share of 30 large companies that closed outside their bands (see market.py). When
    many do, swings are growing faster than any one stock's own history shows. One means no change.
    """
    if shares is None or shares.empty:
        return np.ones(len(dates))
    recent = shares.sort_index().ewm(halflife=MEMORY).mean()
    known = recent.reindex(pd.DatetimeIndex(dates), method="ffill", tolerance=pd.Timedelta(days=5))
    return np.exp(WIDENING * (known.fillna(NORMAL_MISSES).to_numpy() - NORMAL_MISSES))


class _Stock:
    """One stock's inputs and outcomes. Row i is what was known at close i; "next" is the session after it."""

    def __init__(self, df, reports=None, shared=None, shares=None):
        close, following = df["Close"], df.shift(-1)
        self.dates, self.close, self.shared = df["Date"], close.to_numpy(), shared
        log_range, inputs = _log_ranges(df)
        self.recent = close.pct_change().abs().rolling(20).mean().clip(lower=SMALLEST).to_numpy()
        self.next_move = (following["Close"] / close - 1).abs().to_numpy()
        self.next_range = log_range.shift(-1).to_numpy()
        self.widen = widening(shares, df["Date"])

        # From the open to the close, for the update once the opening price is known.
        session = (df["High"] - df["Low"]) / df["Open"]
        log = lambda x: np.log(x.clip(lower=SMALLEST))  # noqa: E731
        self.sessions = np.column_stack([log(session.rolling(n).mean()) for n in SPANS])
        self.next_session = log(session).shift(-1).to_numpy()
        self.next_gap = (following["Open"] / close - 1).to_numpy()
        self.next_after_open = (following["Close"] / following["Open"] - 1).to_numpy()

        self.usable = np.flatnonzero(inputs.notna().all(axis=1) & ~np.isnan(self.recent))
        self.known = np.intersect1d(self.usable, _known(inputs, df["Date"]))  # the last day's outcome is still to come
        if len(self.known) < MIN_ROWS:
            raise ValueError("too little price history")
        self.test = self.known[-int(len(self.known) * TEST_SHARE):]

        self.due, self.upcoming, self.use_reports = np.zeros(len(df), dtype=bool), None, False
        if reports is not None and len(reports):
            self.due, later = _due(df["Date"], reports)
            self.upcoming = later[0] if len(later) else None
            self.use_reports = bool(self.due[self.known[self.known < self.test[0]]].sum() >= MIN_REPORTS)
            if self.use_reports:
                inputs = _with_reports(inputs, self.due)
        self.X = inputs.to_numpy(dtype=float)

    def evening(self, past, days):
        """Bands around the last close, for past days (as fitted) and for the days asked about."""
        fitted, sizes = _sizes(self.X, self.next_range, past, past), _sizes(self.X, self.next_range, past, days)
        shared = None
        if self.use_reports and self.shared is not None:
            shared = self.shared.loc[self.shared["Date"] <= self.dates[days[0]], "Width"]
        if shared is None or shared.empty:
            width = _band(fitted, self.next_move[past])
            return fitted * width, sizes * width
        ordinary = ~self.due[past]
        width = _band(fitted[ordinary], self.next_move[past][ordinary])
        report = shared.iloc[-1]
        return fitted * np.where(self.due[past], report, width), sizes * np.where(self.due[days], report, width)

    def morning(self, past, days, gaps):
        """Bands around the opening price, once it is known how far the stock moved overnight."""
        before, after = self.evening(past, days)

        def inputs(rows, gap, band):
            jump = np.log(np.clip(np.abs(gap) / band, 0.02, None))  # against the move expected all day
            return np.column_stack([self.X[rows], self.sessions[rows], jump])

        model = LinearRegression().fit(inputs(past, self.next_gap[past], before), self.next_session[past])
        fitted = np.exp(model.predict(inputs(past, self.next_gap[past], before)))
        width = _band(fitted, np.abs(self.next_after_open[past]))
        return np.exp(model.predict(inputs(days, gaps, after))) * width

    def backtest(self, forecast):
        """The forecast for every test day, refitted each quarter on the days before."""
        parts = []
        for start in range(0, len(self.test), REFIT_DAYS):
            days = self.test[start:start + REFIT_DAYS]
            parts.append(forecast(self.known[self.known < days[0]], days))
        return np.concatenate(parts)


def expected_range(
    df: pd.DataFrame,
    reports: pd.DatetimeIndex | None = None,
    shared: pd.DataFrame | None = None,
    shares: pd.Series | None = None,
) -> dict:
    """The band for the next close, and how such bands did on the newest 20% of days.

    reports: earnings times in New York, past and expected. Leave out when unknown.
    shared: how wide a report-day band must be, worked out from many companies because one has too few reports
    to say. Everything else is this stock's own.
    shares: the market's recent misses, which widen or narrow every band a little. See widening().
    """
    stock = _Stock(df, reports, shared, shares)
    test, known = stock.test, stock.known
    bands = stock.backtest(lambda past, days: stock.evening(past, days)[1]) * stock.widen[test]
    simple = stock.backtest(lambda past, days: stock.recent[days] * _band(stock.recent[past], stock.next_move[past]))
    moves = stock.next_move[test]

    today = stock.usable[-1:]
    last = float(stock.close[-1])
    band = float(stock.evening(known, today)[1][0] * stock.widen[-1])
    dates = df["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    base = stock.close[test]
    simple_loss = _loss(moves, simple)
    inside, on_report, upcoming = moves <= bands, stock.due[test], stock.upcoming
    return {
        "after": dates[-1],
        "coverage": COVERAGE,
        "move": band,
        "low": last * (1 - band),
        "high": last * (1 + band),
        "usual": float(np.median(bands[-252:])),
        "widened": round(float(stock.widen[-1]) - 1, 4),
        "test": {
            "days": len(test),
            "from": dates[test[0] + 1],
            "to": dates[test[-1] + 1],
            "inside": float(inside.mean()),
            "gain": float(1 - _loss(moves, bands) / simple_loss) if simple_loss else 0.0,
        },
        "earnings": {
            "used": stock.use_reports,
            "due": bool(stock.due[-1]),
            "next": None if upcoming is None else f"{upcoming:%Y-%m-%d}",
            "when": None if upcoming is None else "after the close" if upcoming >= close_times([upcoming])[0]
            else "before the open" if upcoming.hour < 9 else "during the day",
            "tested": int(on_report.sum()),
            "inside": int(inside[on_report].sum()),
        },
        # Each band was made the evening before the day it is listed under.
        "history": [
            [d, round(float(c * (1 - b)), 4), round(float(c * (1 + b)), 4)] for d, c, b in zip(dates[test + 1], base, bands)
        ],
    }


def morning_range(
    df: pd.DataFrame,
    gap: float,
    price: float,
    reports: pd.DatetimeIndex | None = None,
    shared: pd.DataFrame | None = None,
    shares: pd.Series | None = None,
) -> dict:
    """The band for today's close, redrawn around a price from this morning.

    gap: that price against the last close, as a share, on the same side of any stock split.
    """
    stock = _Stock(df, reports, shared, shares)
    test, known, today = stock.test, stock.known, stock.usable[-1:]
    bands = stock.backtest(lambda past, days: stock.morning(past, days, stock.next_gap[days])) * stock.widen[test]
    band = float(stock.morning(known, today, np.array([gap]))[0] * stock.widen[-1])
    return {
        "after": f"{df['Date'].iloc[-1]:%Y-%m-%d}",
        "price": price,
        "gap": gap,
        "move": band,
        "low": price * (1 - band),
        "high": price * (1 + band),
        "test": {"days": len(test), "inside": float((np.abs(stock.next_after_open[test]) <= bands).mean())},
    }
