"""What borrowing shares costs. Made-up lists in a temporary folder; never goes online."""

import lzma
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import borrowing  # noqa: E402

REAL = borrowing.FOLDER  # before the tests get another one

HEAD = "#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE|FIGI|"
ROWS = ["AAA|USD|AAA INC|1|US1|3.8900|0.2500|>10000000|F1|", "BF B|USD|BROWN|2|US2|-74.1470|78.2870|100000||", "NA|USD|NANO|3|US3|NA|NA|2000||",
        "TRUE|USD|TRUECAR|4|US4|3.0000|1.1400|500|F4|", "1JV1|EUR|GNOME|5|CA5|2.2990|0.4000|100000||"]


def made(rows=ROWS, at="2027.01.04|09:18:51", head=HEAD, count=None, end="\r\n"):
    return (end.join([f"#BOF|{at}", head, *rows, f"#EOF|{len(rows) if count is None else count}"]) + end).encode()


@pytest.fixture
def broker(tmp_path, monkeypatch):
    class Broker:
        web, ftp, asked = made(), made(), []

    fake = Broker()
    fake.asked = []

    def answer(name):
        def get():
            fake.asked.append(name)
            got = getattr(fake, name)
            if isinstance(got, Exception):
                raise got
            return got
        return get

    monkeypatch.setattr(borrowing, "FOLDER", tmp_path / "Borrowing")
    monkeypatch.setattr(borrowing, "FEWEST", 3)
    monkeypatch.setattr(borrowing, "from_web", answer("web"))
    monkeypatch.setattr(borrowing, "from_ftp", answer("ftp"))
    monkeypatch.setattr(borrowing, "terms", lambda: "the notice")
    return fake


def files():
    return sorted(p.relative_to(borrowing.FOLDER).as_posix() for p in borrowing.FOLDER.rglob("*") if p.is_file())


def test_the_list_is_kept_under_the_time_it_was_made(broker):
    path = borrowing.record()
    assert files() == ["2027-01/2027-01-04_0918.csv.xz", "NOTICE.txt"] and broker.asked == ["web"]
    assert lzma.open(path, "rt", encoding="utf-8").read().splitlines() == [
        "symbol,fee,rebate,available", "AAA,0.2500,3.8900,>10000000", "BF B,78.2870,-74.1470,100000", "NA,NA,NA,2000", "TRUE,1.1400,3.0000,500"]


def test_it_is_read_back_under_the_apps_own_symbols(broker):
    """Yahoo writes BF-B. And NA and TRUE are stocks, not gaps in a table."""
    found = borrowing.read(borrowing.record())
    assert list(found.index) == ["AAA", "BF-B", "NA", "TRUE"]
    assert found.loc["BF-B"].tolist() == [78.287, -74.147, 100_000] and found.at["AAA", "available"] == 10_000_000
    assert found.loc["NA", ["fee", "rebate"]].isna().all() and found.at["NA", "available"] == 2000


def test_the_same_list_is_kept_once(broker):
    assert borrowing.record() and borrowing.record() is None and len(files()) == 2
    broker.web = made(at="2027.01.04|18:03:10")
    assert borrowing.record().name == "2027-01-04_1803.csv.xz" and len(files()) == 3


@pytest.mark.parametrize("bad", [
    OSError("403"), b"", b"<html>busy</html>", made(count=6), made()[:-12], made()[: len(made()) // 2], made(head="#SYM|CUR|PRICE|"),
    made([*ROWS, "CUT|USD|CU"]), made(ROWS[:2]), made(at="soon")])
def test_a_broken_list_is_never_kept_and_the_other_way_is_tried(broker, bad):
    broker.web = bad
    assert borrowing.record() and broker.asked == ["web", "ftp"] and len(files()) == 2


def test_without_any_good_list_nothing_is_kept(broker):
    broker.web, broker.ftp = OSError("refused"), made(count=99)
    with pytest.raises(ConnectionError, match="refused.*99"):
        borrowing.record()
    assert not borrowing.FOLDER.exists() or files() == []


def test_a_run_that_is_stopped_leaves_no_half_list(broker, monkeypatch):
    def stopped(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(borrowing.os, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        borrowing.record()
    assert not [f for f in files() if f.endswith(".xz")]


def test_without_the_terms_the_list_is_kept_and_they_are_asked_for_again(broker, monkeypatch):
    monkeypatch.setattr(borrowing, "terms", lambda: (_ for _ in ()).throw(OSError("busy")))
    said = []
    assert borrowing.record(said.append) and files() == ["2027-01/2027-01-04_0918.csv.xz"] and "notice" in said[0]
    monkeypatch.setattr(borrowing, "terms", lambda: "the notice")
    assert borrowing.record() is None and (borrowing.FOLDER / "NOTICE.txt").read_text("utf-8") == "the notice"


def test_the_folder_is_not_in_the_public_repository():
    """The broker allows copies for one's own use only."""
    root = Path(borrowing.__file__).resolve().parent
    assert REAL.parent == root / "Estimates" and "Estimates/" in (root / ".gitignore").read_text("utf-8").splitlines()
