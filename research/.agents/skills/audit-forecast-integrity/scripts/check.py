"""Offline behavioral checks for StockModel. No writes to real application storage."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
import beat_market as beat
import estimates
import forecasts
import model_utils as mu
import move_size
import retrivingStock as calendar
import server


def ny(value):
    return pd.Timestamp(value, tz="America/New_York").to_pydatetime()


def bars(flat=0):
    days = pd.bdate_range("2023-01-03", "2026-12-30")
    days = days.difference(calendar.MarketHolidays().holidays(days[0], days[-1]))
    rng = np.random.default_rng(43)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    if flat:
        c[-flat:] = 100
    return pd.DataFrame(
        {
            "Date": days,
            "Close": c,
            "Adj Close": c,
            "Open": c,
            "High": c + 1,
            "Low": c - 1,
            "Volume": rng.integers(100, 500, len(c)),
        }
    )


class ForecastChecks(unittest.TestCase):
    def test_flat_and_recovery(self):
        for n in (14, 15, 20, 80):
            with self.subTest(n=n):
                df = bars(n)
                if n >= 15:
                    with self.assertRaises(mu.IncompleteDay):
                        mu.build_latest_feature_row(df)
                else:
                    self.assertEqual(
                        mu.build_latest_feature_row(df).Date.iloc[0], df.Date.iloc[-1]
                    )
                df.loc[df.index[-1], "Close"] = 100.5
                self.assertEqual(
                    mu.build_latest_feature_row(df).Date.iloc[0], df.Date.iloc[-1]
                )

    def test_direction_labels_ignore_future_price_changes(self):
        df = bars()
        original = mu.build_supervised_dataset(df)
        cut = df.Date.iloc[-30]
        df.loc[df.Date >= cut, ["Open", "High", "Low", "Close"]] *= 2
        changed = mu.build_supervised_dataset(df)
        pd.testing.assert_frame_equal(
            original[original.Prediction_Date < cut],
            changed[changed.Prediction_Date < cut],
        )

    def test_session_identity(self):
        for next_date, expected in (
            ("2026-12-24", False),
            ("2026-12-25", False),
            ("2026-12-28", True),
            ("2026-12-29", False),
        ):
            with self.subTest(candidate=next_date):
                dates = pd.Series(pd.to_datetime(["2026-12-24", next_date]))
                self.assertEqual(bool(calendar.follows(dates).iloc[0]), expected)

    def test_open_forecast_deadline(self):
        # NYSE Group 2026 calendar, 13:00 ET on Nov 27 and Dec 24.
        for prior, day, hour in (
            ("2026-11-25", "2026-11-27", 13),
            ("2026-12-23", "2026-12-24", 13),
            ("2026-12-28", "2026-12-29", 16),
        ):
            with self.subTest(day=day):
                close = ny(f"{day} {hour}:00")
                self.assertTrue(
                    forecasts.in_time("open", prior, close - pd.Timedelta(seconds=1))
                )
                self.assertFalse(forecasts.in_time("open", prior, close))

    def test_range_horizon(self):
        df = bars().drop(index=800).reset_index(drop=True)
        stock = move_size._Stock(df)
        self.assertFalse(
            799 in stock.known and np.isfinite(stock.next_move[799]),
            "Two-session movement entered one-session calibration",
        )

    def test_five_day_training_horizon(self):
        frame = bars().set_index("Date")[["Close", "Volume"]]
        prices = {s: frame for s in ["TEST", *beat.FUNDS]}
        prices[beat.MARKET] = frame.drop(pd.Timestamp("2026-03-16"))
        reports = pd.DataFrame({"Surprise": []}, index=pd.DatetimeIndex([]))
        with (
            patch.object(beat, "COMPANIES", ["TEST"]),
            patch.object(beat, "fetch_prices", return_value=prices),
            patch.object(beat, "fetch_reports", return_value=reports),
            patch.object(beat, "fetch_sector_fund", return_value="XLK"),
        ):
            table = beat.training_table()
        start = pd.Timestamp("2026-03-13")
        self.assertIn(pd.Timestamp("2026-03-12"), table.index)
        if start in table.index and pd.notna(table.loc[start, "beat"]):
            self.assertEqual(table.loc[start, "known"], pd.Timestamp("2026-03-20"))

    def test_bad_metadata_does_not_drop_other_symbols(self):
        frame = bars()
        now = ny("2026-12-30 18:00")
        with (
            TemporaryDirectory() as tmp,
            patch.object(forecasts, "LOG", Path(tmp) / "log.csv"),
            patch.object(server, "local_symbols", return_value=["GOOD", "BAD"]),
            patch.object(server, "read_backup", return_value=frame),
            patch.object(server, "range_inputs", return_value=(None, None, None)),
            patch.object(server.morning, "available", return_value=True),
            patch.object(server.morning, "now_in_new_york", return_value=now),
            patch.object(calendar, "latest_session", return_value=frame.Date.iloc[-1]),
            patch.object(beat, "record", return_value=0),
            patch.object(
                server,
                "load_training_metadata",
                side_effect=[None, json.JSONDecodeError("partial file", "{", 1)],
            ),
        ):
            try:
                server.record_forecasts()
            except json.JSONDecodeError:
                self.fail(
                    f"Malformed metadata stopped the batch with {len(forecasts.read())} rows saved"
                )
            saved = forecasts.read()
            self.assertIn("GOOD", saved.loc[saved.kind == "evening", "symbol"].values)

    def test_display_agrees_with_score(self):
        df = bars()
        with (
            TemporaryDirectory() as tmp,
            patch.object(forecasts, "LOG", Path(tmp) / "log.csv"),
            patch("joblib.load") as load,
        ):
            model = load.return_value
            model.classes_ = [0, 1]
            model.feature_importances_ = [1.0]
            model.predict_proba.return_value = np.array([[0.49999, 0.50001]])
            call = server.predict_latest("TEST", df, ["rsi"])
            after = call["after"]
            row = forecasts.direction_row(
                "TEST", df.Close.iloc[-1], after, call["chance_up"]
            )
            self.assertEqual(forecasts.add([row], ny(after + " 18:00")), 1)
            actual = pd.DataFrame(
                {"Date": pd.to_datetime([after, "2026-12-31"]), "Close": [100.0, 101.0]}
            )
            hit = forecasts.scored(lambda _: actual).hit.iloc[0]
            self.assertEqual(
                bool(hit), call["up"], f"Stored probability {call['chance_up']}"
            )

    def test_month_rollover(self):
        clock = iter(
            map(
                ny,
                [
                    "2026-12-31 23:59:59",
                    "2027-01-01 00:00:01",
                    "2027-01-01 00:05:00",
                    "2027-01-01 00:05:01",
                ],
            )
        )
        data = {"trend": [{"period": "0q", "earningsEstimate": {"avg": {"raw": 1}}}]}
        with (
            TemporaryDirectory() as tmp,
            patch.object(estimates, "FOLDER", Path(tmp)),
            patch.object(estimates, "fetch", return_value=data),
            patch.object(estimates, "PAUSE", 0),
        ):
            for _ in range(2):
                estimates.record(["TEST"], lambda: next(clock))
            saved = []
            for path in Path(tmp).glob("*.csv"):
                with path.open(encoding="utf-8", newline="") as handle:
                    saved.extend(
                        (path.stem, row["date"]) for row in csv.DictReader(handle)
                    )
            self.assertEqual(saved, [("2027-01", "2027-01-01")])

    def test_five_day_window(self):
        days = pd.Series(
            pd.to_datetime(
                [
                    "2026-12-21",
                    "2026-12-22",
                    "2026-12-23",
                    "2026-12-24",
                    "2026-12-28",
                    "2026-12-29",
                    "2026-12-30",
                ]
            )
        )
        self.assertTrue(calendar.follows(days, beat.DAYS).iloc[0])
        self.assertFalse(calendar.follows(days.drop(2), beat.DAYS).iloc[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
