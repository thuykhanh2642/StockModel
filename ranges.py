"""How sure a middle value is, when things of the same day move together."""

import numpy as np
from scipy.stats import t as student

FEWEST = 5  # days, or blocks of days, before a range is given
DRAWS = 2000


def middle(values, days, draws: int = DRAWS, block: int = 1, level: float = 0.95) -> tuple[float | None, float | None, float | None]:
    """The median, and the range that holds 95% (level) of the medians when whole days are drawn again at random.

    block: how many days in a row are drawn together. Five-day moves from neighbouring days share four days, so they need
    blocks of five.
    """
    values, days = np.asarray(values, float), np.asarray(days)
    if not len(values):
        return None, None, None
    which = np.unique(days, return_inverse=True)[1]
    count = which.max() + 1
    if count < FEWEST * block:
        return float(np.median(values)), None, None
    found = float(np.median(values))
    return found, *spread(found, middles(values, which, redraw(count, draws, block)), count / block, level)


def middles(values, which, drawn: np.ndarray) -> np.ndarray:
    """The median of every draw. which: the day of each value, as its column in drawn."""
    order = np.argsort(values, kind="stable")
    values = np.asarray(values, float)[order]
    weight = np.cumsum(drawn[:, np.asarray(which)[order]], axis=1)
    half = weight[:, -1:] / 2
    return (values[(weight >= half).argmax(1)] + values[(weight > half).argmax(1)]) / 2  # of an even number, between the two in the middle


def redraw(count: int, draws: int, block: int) -> np.ndarray:
    """How often each of the days was drawn, for every draw."""
    blocks = -(-count // block)
    starts = np.random.default_rng(0).integers(0, count, size=(draws, blocks))
    picked = ((starts[:, :, None] + np.arange(block)) % count).reshape(draws, -1)[:, :count]  # after the last day comes the first
    drawn = np.zeros((draws, count), int)
    np.add.at(drawn, (np.arange(draws)[:, None], picked), 1)
    return drawn


def spread(found: float, drawn: np.ndarray, n: float, level: float = 0.95) -> tuple[float, float]:
    """The range around a result, from the results of the draws. n: how many days, or blocks of days, there are."""
    low, high = np.quantile(drawn, [(1 - level) / 2, (1 + level) / 2])
    # Drawing again from few days makes too narrow a range. Student's t says by how much. Tried on made-up histories of 41
    # days, the truth was inside 94% of the time for one day, 92% for two and 90% for five, where only 8 blocks are left.
    tail = (1 + level) / 2
    wider = float(student.ppf(tail, n - 1) / student.ppf(tail, 1e9) * (n / (n - 1)) ** 0.5)
    return found + (float(low) - found) * wider, found + (float(high) - found) * wider
