"""Saving analysts' estimates: nothing lost, nothing saved twice, and Yahoo left alone when it refuses."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import beat_market  # noqa: E402
import borrowing  # noqa: E402
import estimates  # noqa: E402
import record_forecasts  # noqa: E402
import server  # noqa: E402


def at(text):
    return pd.Timestamp(text, tz="America/New_York").to_pydatetime()


MORNING = at("2026-12-30 09:15")


def morning():
    return MORNING


def raw(**numbers):
    return {name: {"raw": number, "fmt": str(number)} for name, number in numbers.items()}


def period(name="0q", ends="2026-12-31", eps=3.24937):
    """One period as Yahoo sends it, copied from its answer for GOOG on 30 December 2026."""
    return {
        "maxAge": 1, "period": name, "endDate": ends, "growth": {"raw": 0.1523, "fmt": "15.23%"},
        "earningsEstimate": {**raw(avg=eps, low=2.89611, high=3.73, yearAgoEps=2.82, numberOfAnalysts=16), "earningsCurrency": "USD"},
        "revenueEstimate": {**raw(avg=142267751210, low=139000000000, high=148055000000, numberOfAnalysts=39,
                                  yearAgoRevenue=113828000000), "revenueCurrency": "USD"},
        "epsTrend": {**raw(**{"current": eps, "7daysAgo": 3.24875, "30daysAgo": 3.25312, "60daysAgo": 3.28328, "90daysAgo": 3.40948}),
                     "epsTrendCurrency": "USD"},
        "epsRevisions": {**raw(upLast7days=0, upLast30days=3, downLast30days=9, downLast7Days=2), "downLast90days": {},
                         "epsRevisionsCurrency": "USD"},
    }


def answer(*periods):
    return {"trend": list(periods or [period()]), "defaultMethodology": "gaap"}


@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    """Yahoo's answers by symbol, chosen by the test. An exception as answer is raised."""
    world = {"answers": {}, "asked": [], "waited": []}

    def fetch(symbol):
        world["asked"].append(symbol)
        found = world["answers"].get(symbol, answer())
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(estimates, "FOLDER", tmp_path / "Estimates")
    monkeypatch.setattr(estimates, "PAUSE", 0)
    monkeypatch.setattr(estimates, "fetch", fetch)
    monkeypatch.setattr(estimates, "new_key", lambda: world["asked"].append("new key"))
    monkeypatch.setattr(estimates.time, "sleep", lambda seconds: world["waited"].append(seconds) if seconds else None)
    return world


def saved(month="2026-12"):
    return pd.read_csv(estimates.FOLDER / f"{month}.csv")


def test_everything_yahoo_sends_is_kept_with_the_date_the_period_ends():
    row, = estimates.rows("GOOG", answer(), MORNING)
    assert row == {
        "made_at": "2026-12-30T09:15:00-05:00", "date": "2026-12-30", "symbol": "GOOG", "period": "0q", "ends": "2026-12-31",
        "eps": 3.24937, "eps_low": 2.89611, "eps_high": 3.73, "eps_analysts": 16, "eps_year_ago": 2.82,
        "eps_7d": 3.24875, "eps_30d": 3.25312, "eps_60d": 3.28328, "eps_90d": 3.40948,
        "up_7d": 0, "up_30d": 3, "down_7d": 2, "down_30d": 9,
        "revenue": 142267751210, "revenue_low": 139000000000, "revenue_high": 148055000000, "revenue_analysts": 39,
        "revenue_year_ago": 113828000000, "eps_currency": "USD", "revenue_currency": "USD", "basis": "gaap",
    }


def test_a_number_yahoo_leaves_out_stays_empty_instead_of_becoming_zero(yahoo):
    thin = period()
    thin["epsTrend"]["90daysAgo"] = {}
    del thin["epsRevisions"]
    yahoo["answers"]["GOGO"] = answer(thin)
    assert estimates.record(["GOGO"], morning) == 1
    row = saved().iloc[0]
    assert row["eps"] == 3.24937 and row[["eps_90d", "up_7d", "down_30d"]].isna().all()


def test_a_period_without_any_estimate_is_not_saved():
    empty = {"period": "+1y", "endDate": "2027-12-31", "earningsEstimate": {"avg": {}}, "revenueEstimate": {"avg": {}}}
    assert [r["period"] for r in estimates.rows("GOGO", answer(period(), empty), MORNING)] == ["0q"]


def test_the_first_save_of_a_day_stands_and_later_runs_fill_the_gaps(yahoo):
    yahoo["answers"] = {"CME": ConnectionError("down")}
    assert estimates.record(["GOOG", "CME"], morning) == 1
    yahoo["answers"] = {"GOOG": answer(period(eps=9.0)), "CME": answer(period(eps=2.5))}
    assert estimates.record(["GOOG", "CME"], lambda: at("2026-12-30 18:00")) == 1
    assert dict(zip(saved()["symbol"], saved()["eps"])) == {"GOOG": 3.24937, "CME": 2.5}
    assert yahoo["asked"] == ["GOOG", "CME", "new key", "CME", "CME"]


def test_each_day_is_added_below_the_days_before(yahoo):
    estimates.record(["GOOG"], morning)
    before = (estimates.FOLDER / "2026-12.csv").read_text(encoding="utf-8")
    estimates.record(["GOOG"], lambda: at("2026-12-31 09:15"))
    estimates.record(["GOOG"], lambda: at("2027-01-04 09:15"))
    assert (estimates.FOLDER / "2026-12.csv").read_text(encoding="utf-8").startswith(before)
    assert saved()["date"].tolist() == ["2026-12-30", "2026-12-31"] and saved("2027-01")["date"].tolist() == ["2027-01-04"]


def test_each_stock_carries_the_time_of_its_own_answer(yahoo):
    minutes = iter(range(100))
    estimates.record(["GOOG", "CME"], lambda: MORNING + pd.Timedelta(minutes=next(minutes)))
    assert saved()["made_at"].tolist() == ["2026-12-30T09:16:00-05:00", "2026-12-30T09:17:00-05:00"]


def test_a_run_past_midnight_on_the_last_day_of_a_month_uses_the_new_months_file(yahoo):
    times = iter(["2026-12-31 23:58", "2026-12-31 23:59", "2027-01-01 00:01"])
    assert estimates.record(["GOOG", "CME"], lambda: at(next(times))) == 2
    assert saved()["symbol"].tolist() == ["GOOG"] and saved("2027-01")["symbol"].tolist() == ["CME"]
    assert estimates.record(["CME"], lambda: at("2027-01-01 00:05")) == 0  # already there for the 1st


def test_a_stock_that_gives_nothing_is_named_and_does_not_stop_the_others(yahoo):
    notes = []
    yahoo["answers"] = {"ADR": {}, "CME": ValueError("odd answer")}
    assert estimates.record(["ADR", "CME", "GOOG"], morning, notes.append) == 1
    assert saved()["symbol"].tolist() == ["GOOG"]
    assert any("ADR" in n for n in notes) and any("CME" in n and "ValueError" in n for n in notes)


def test_it_stops_asking_when_yahoo_keeps_refusing(yahoo):
    symbols, notes = [f"S{i}" for i in range(50)], []
    yahoo["answers"] = {s: ConnectionError("too many requests") for s in symbols[3:]}
    assert estimates.record(symbols, morning, notes.append) == 3
    assert len(yahoo["asked"]) == 3 + estimates.GIVE_UP + 1 + estimates.GIVE_UP  # once more with a new key, and no third time
    assert yahoo["waited"] == [estimates.REFUSED]
    assert len(notes) == 2 and "47 stocks" in notes[-1] and "wait for the next run" in notes[-1]


def test_a_refusal_that_passes_costs_nothing(yahoo, monkeypatch):
    """31 December 2026: the library kept a refusal as its key, and every later request of the run failed."""
    symbols, refused = [f"S{i}" for i in range(30)], ConnectionError("too many requests")
    yahoo["answers"] = {s: refused for s in symbols[3:]}
    monkeypatch.setattr(estimates, "new_key", yahoo["answers"].clear)
    assert estimates.record(symbols, morning) == 30
    assert sorted(saved()["symbol"]) == sorted(symbols) and yahoo["waited"] == [estimates.REFUSED]


def test_stocks_without_estimates_are_no_refusal(yahoo):
    """However many in a row: Yahoo did answer, so the others are asked for and nobody waits."""
    symbols, notes = [f"S{i}" for i in range(30)], []
    yahoo["answers"] = {s: {} for s in symbols[:25]}
    assert estimates.record(symbols, morning, notes.append) == 5
    assert yahoo["asked"] == symbols and yahoo["waited"] == []
    assert len(notes) == 25 and all("Yahoo has none" in n for n in notes)


def test_a_refusal_is_not_an_empty_answer(monkeypatch):
    monkeypatch.setattr(estimates, "details", lambda symbol, part: {"trend": [symbol, part]})
    assert estimates.fetch("GOOG") == {"trend": ["GOOG", "earningsTrend"]}


def test_it_covers_the_users_stocks_the_trained_ones_and_the_reserved_ones_once_each():
    everyone = estimates.everyone(["GOGO", "GOOG", "ADI"])
    assert {"GOGO", "GOOG", "MSFT", "ADI", "PSA"} <= set(everyone) and len(everyone) == len(set(everyone))
    assert len(estimates.RESERVED) == 60 and not set(estimates.RESERVED) & set(beat_market.COMPANIES)


def git(folder, *words):
    return subprocess.run(["git", "-C", str(folder), *words], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def backed_up(tmp_path):
    """The estimates folder as its own repository, with a copy elsewhere to push to."""
    copy = tmp_path / "copy.git"
    subprocess.run(["git", "init", "--quiet", "--bare", "--initial-branch=main", str(copy)], check=True)
    estimates.FOLDER.mkdir()
    git(estimates.FOLDER, "init", "--quiet", "--initial-branch=main")
    for name, value in (("user.name", "Test"), ("user.email", "test@example.com"), ("push.autoSetupRemote", "true")):
        git(estimates.FOLDER, "config", name, value)
    git(estimates.FOLDER, "remote", "add", "origin", str(copy))
    return copy


def test_new_estimates_are_copied_to_the_backup(yahoo, backed_up):
    estimates.record(["GOOG"], morning)
    assert estimates.back_up() == "Estimates backed up"
    assert git(backed_up, "show", "main:2026-12.csv").splitlines()[1].split(",")[2] == "GOOG"
    estimates.back_up()  # nothing new: no empty commit
    assert git(backed_up, "rev-list", "--count", "main") == "1"


def test_a_failed_backup_is_reported_and_caught_up_later(yahoo, backed_up):
    estimates.record(["GOOG"], morning)
    away = backed_up.rename(backed_up.with_name("away.git"))
    assert "could not be backed up" in estimates.back_up()
    away.rename(backed_up)
    assert estimates.back_up() == "Estimates backed up"
    assert git(backed_up, "ls-tree", "--name-only", "main") == "2026-12.csv"


def test_without_its_own_repository_nothing_is_committed_to_the_one_around_it(yahoo, tmp_path):
    git(tmp_path, "init", "--quiet")
    estimates.record(["GOOG"], morning)
    assert estimates.back_up() is None
    assert git(tmp_path, "status", "--porcelain") == "?? Estimates/"  # not even added


@pytest.fixture
def run(monkeypatch):
    """The scheduled run with everything but the estimates switched off."""
    order = []
    monkeypatch.setattr(server, "local_symbols", lambda: ["GOGO"])
    monkeypatch.setattr(server, "download", lambda symbol, x_stockmodel: None)
    monkeypatch.setattr(server.market, "state", lambda: None)
    monkeypatch.setattr(beat_market, "about", lambda: None)
    monkeypatch.setattr(server, "record_forecasts", lambda note: order.append("forecasts") or 0)
    return order


def test_the_scheduled_run_saves_estimates_after_the_forecasts(run, monkeypatch, capsys):
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: run.append(symbols) or 170)
    record_forecasts.main()
    assert run[0] == "forecasts" and "GOGO" in run[1] and "PSA" in run[1]
    assert "170" in capsys.readouterr().out


def test_the_scheduled_run_saves_the_borrowing_fees_between_the_forecasts_and_the_estimates(run, monkeypatch, capsys):
    """Nothing may delay a forecast, and the morning's list should be from before the open."""
    monkeypatch.setattr(borrowing, "record", lambda note: run.append("fees") or "2027-01-04_0918.csv.xz")
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: run.append("estimates") or 170)
    record_forecasts.main()
    assert run == ["forecasts", "fees", "estimates"] and "2027-01-04_0918" in capsys.readouterr().out


def test_trouble_with_the_borrowing_fees_stops_nothing_else(run, monkeypatch, capsys):
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 170)
    record_forecasts.main()  # the broker refuses every test
    out = capsys.readouterr().out
    assert "borrowing fees could not be saved" in out and "no test goes online" in out and "170" in out


def test_the_scheduled_run_backs_up_even_when_saving_failed(run, monkeypatch, capsys):
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 1 / 0)
    monkeypatch.setattr(estimates, "back_up", lambda: "Estimates backed up")
    record_forecasts.main()
    assert "Estimates backed up" in capsys.readouterr().out


@pytest.mark.parametrize("module, step", [(server, "record_forecasts"), (server.market, "state"), (beat_market, "about")])
def test_trouble_before_the_estimates_does_not_stop_them_or_the_backup(run, monkeypatch, capsys, module, step):
    def broken(*args, **kwargs):
        raise ValueError("damaged file")

    monkeypatch.setattr(module, step, broken)
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 170)
    monkeypatch.setattr(estimates, "back_up", lambda: "Estimates backed up")
    record_forecasts.main()
    out = capsys.readouterr().out
    assert "damaged file" in out and "170" in out and "Estimates backed up" in out
    assert run == ([] if step == "record_forecasts" else ["forecasts"])


@pytest.mark.parametrize("details", [
    '{"needed": 0.04, "columns": ["r1"]}', '{"year": "2026", "needed": 0.04, "columns": ["r1"]}', '{"year": null}',
    '{"year": 2026, "needed": "a lot", "columns": ["r1"]}', '{"year": 2026, "needed": 0.04}', "[1, 2]", "{",
])
def test_wrong_details_of_the_5_day_model_stop_nothing_else(tmp_path, monkeypatch, capsys, details):
    monkeypatch.setattr(beat_market, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(beat_market, "train", lambda: 1 / 0)
    monkeypatch.setattr(server, "local_symbols", lambda: [])
    monkeypatch.setattr(server.market, "state", lambda: None)
    monkeypatch.setattr(server, "record_forecasts", lambda note: 4)
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 170)
    monkeypatch.setattr(estimates, "back_up", lambda: "Estimates backed up")
    (tmp_path / "beat_market.json").write_text(details)
    record_forecasts.main()
    out = capsys.readouterr().out
    assert "5-day model's details could not be read" in out and "retrained" not in out
    assert "4 forecasts" in out and "170" in out and "Estimates backed up" in out


def test_a_backup_that_breaks_is_reported(run, monkeypatch, capsys):
    monkeypatch.setattr(estimates, "record", lambda symbols, now, note: 170)
    monkeypatch.setattr(estimates, "back_up", lambda: 1 / 0)
    record_forecasts.main()
    assert "The estimates could not be backed up: ZeroDivisionError" in capsys.readouterr().out


def test_trouble_with_estimates_does_not_break_the_run(run, monkeypatch, capsys):
    def broken(symbols, now, note):
        raise PermissionError("file is open elsewhere")

    monkeypatch.setattr(estimates, "record", broken)
    record_forecasts.main()
    assert "PermissionError" in capsys.readouterr().out
