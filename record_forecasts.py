"""Update prices, record today's forecasts, follow up the movers, save analysts' estimates and borrowing fees, without the page.

    python record_forecasts.py

Windows runs it on weekdays through the scheduled task "StockModel forecasts". Extra or late runs are harmless:
a forecast already recorded stands, one made too late is refused, and estimates are saved once a day.
"""

import sys
from datetime import datetime
from pathlib import Path

RUN_LOG = Path(__file__).resolve().parent / "Forecasts" / "runs.log"
KEEP = 1000  # lines, about a month of runs


def attempt(work, trouble: str):
    """The result of work(), or None after saying what went wrong: one failed step must not stop the next."""
    try:
        return work()
    except Exception as exc:
        print(f"{trouble}: {type(exc).__name__}: {exc}")


def main() -> None:
    import beat_market
    import borrowing
    import estimates
    import intraday
    import market
    import morning
    import outcomes
    import rebuild
    import server

    print(f"Started {datetime.now():%Y-%m-%d %H:%M}")
    for symbol in server.local_symbols():
        try:
            server.download(symbol, x_stockmodel="1")
        except Exception as exc:  # one stock must not stop the others
            print(f"{symbol}: could not be updated: {type(exc).__name__}")
    attempt(market.state, "The market could not be checked")
    info = attempt(beat_market.about, "The 5-day model's details could not be read")
    if info and info["year"] < server.retrivingStock.latest_session().year:
        # Each January it learns the past year, as it was tested.
        trained = attempt(beat_market.train, "The 5-day model could not be retrained, so last year's stays")
        if trained:
            print(f"The 5-day model was retrained for {trained['year']}")
    recorded = attempt(lambda: server.record_forecasts(note=print), "Forecasts could not be recorded")
    if recorded is not None:
        print(f"{recorded} forecasts recorded in {server.forecasts.LOG.parent}")
    # From here on nothing has a deadline, so nothing below can delay a forecast.
    fees = attempt(lambda: borrowing.record(note=print), "The borrowing fees could not be saved")  # first: in the morning run from before the open
    if fees:
        print(f"Borrowing fees saved: {fees}")
    def follow_movers():
        followed = attempt(outcomes.record, "The movers could not be followed up")
        if followed is not None:
            print(f"{followed} movers followed up")
        days = attempt(intraday.record, "The movers' 5-minute prices could not be saved")  # Yahoo drops them after 59 days
        if days is not None:
            print(f"5-minute prices of {days} movers saved")

    follow_movers()
    saved = attempt(
        lambda: estimates.record(estimates.everyone(server.local_symbols()), morning.now_in_new_york, note=print),
        "Analysts' estimates could not be saved")
    if saved is not None:
        print(f"Analysts' estimates saved for {saved} more stocks")
    backup = attempt(lambda: estimates.back_up() or "Analysts' estimates have no backup", "The estimates could not be backed up")
    if backup:
        print(backup)
    # Last, because it can take five minutes and the task is stopped after 15.
    caught = attempt(rebuild.catch_up, "Missed mornings could not be rebuilt")
    for day, count in (caught or {}).items():
        print(f"The missed morning of {day} was rebuilt: {count} movers")
    if caught:
        follow_movers()


def open_log():
    """The log of runs, with earlier runs kept and the oldest lines dropped."""
    RUN_LOG.parent.mkdir(exist_ok=True)
    old = RUN_LOG.read_text(encoding="utf-8").splitlines()[-KEEP:] if RUN_LOG.exists() else []
    log = RUN_LOG.open("w", encoding="utf-8", buffering=1)
    log.writelines(line + "\n" for line in [*old, ""])
    return log


if __name__ == "__main__":
    if sys.stdout is None:  # started without a window: keep what happened in a file
        sys.stdout = sys.stderr = open_log()
    main()
