"""What holds for every test here."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimates  # noqa: E402


@pytest.fixture(autouse=True)
def no_real_estimates(tmp_path, monkeypatch):
    """The real folder cannot be downloaded again, and it is backed up online: no test may reach it."""
    monkeypatch.setattr(estimates, "FOLDER", tmp_path / "Estimates")
