"""Rebuild DATA/report_widths.csv, which sets how wide the expected range is on earnings days.

Run it about once a year:  python build_report_widths.py

For each quarter since 2019 it takes 30 companies' past reports, as known on that date, and finds the multiple
of the forecast range that held 80% of the moves that followed. The companies are fixed, so the result does
not depend on which stocks you follow.
"""

import os

import numpy as np
import pandas as pd

from earnings import fetch_reports
from market import COMPANIES
from move_size import COVERAGE, REPORT_WIDTHS, report_multiples
from retrivingStock import FIRST_DATE, download, latest_session


def widths(companies: list[tuple[pd.DataFrame, pd.DatetimeIndex]], end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for date in [*pd.date_range("2019-01-01", end, freq="QS", inclusive="left"), end]:
        # Only prices up to that date: nothing later can reach the width stored for it.
        parts = [report_multiples(df[df["Date"] <= date], reports) for df, reports in companies]
        multiples = np.concatenate(parts)
        rows.append((date, round(float(np.quantile(multiples, COVERAGE)), 4), len(multiples)))
    return pd.DataFrame(rows, columns=["Date", "Width", "Reports"])


def main():
    end = latest_session()
    until = f"{end + pd.Timedelta(days=1):%Y-%m-%d}"
    table = widths([(download(s, FIRST_DATE, until), fetch_reports(s)) for s in COMPANIES], end)
    table.to_csv(f"{REPORT_WIDTHS}.tmp", index=False)
    os.replace(f"{REPORT_WIDTHS}.tmp", REPORT_WIDTHS)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
