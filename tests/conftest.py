"""What holds for every test here."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import borrowing  # noqa: E402
import estimates  # noqa: E402


@pytest.fixture(autouse=True)
def no_real_estimates(tmp_path, monkeypatch):
    """The real folder cannot be downloaded again, and it is backed up online: no test may reach it."""
    monkeypatch.setattr(estimates, "FOLDER", tmp_path / "Estimates")


@pytest.fixture(autouse=True)
def no_real_borrowing(tmp_path, monkeypatch):
    """The lists of shares to borrow cannot be downloaded again either, and the broker is not to be asked by tests."""
    def refuse():
        raise OSError("no test goes online")
    monkeypatch.setattr(borrowing, "FOLDER", tmp_path / "Estimates" / "Borrowing")
    for name in ("from_web", "from_ftp", "terms"):
        monkeypatch.setattr(borrowing, name, refuse)


@pytest.fixture(autouse=True)
def no_real_scans(tmp_path, monkeypatch):
    """The saved scans and what followed them are the owner's record: no test may read or change it."""
    monkeypatch.setenv("MARKET_SCREENER_DATA_DIR", str(tmp_path / "screener"))
