"""Update prices and record today's forecasts without opening the page.

    python record_forecasts.py

Windows runs it on weekdays through the scheduled task "StockModel forecasts". Extra or late runs are harmless:
a forecast already recorded stands, and one made too late is refused.
"""

import sys
from datetime import datetime
from pathlib import Path

RUN_LOG = Path(__file__).resolve().parent / "Forecasts" / "last_run.log"


def main() -> None:
    import market
    import server

    print(f"Started {datetime.now():%Y-%m-%d %H:%M}")
    for symbol in server.local_symbols():
        try:
            server.download(symbol, x_stockmodel="1")
        except Exception as exc:  # one stock must not stop the others
            print(f"{symbol}: could not be updated: {type(exc).__name__}")
    market.state()
    print(f"{server.record_forecasts()} forecasts recorded in {server.forecasts.LOG}")


if __name__ == "__main__":
    if sys.stdout is None:  # started without a window: keep what happened in a file
        RUN_LOG.parent.mkdir(exist_ok=True)
        sys.stdout = sys.stderr = RUN_LOG.open("w", encoding="utf-8", buffering=1)
    main()
