"""What is known about each mover at the close of its day, and what followed. For gap_model.py and gap_model_confirm.py."""

import contextlib, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "screener")]
kept, sys.argv = sys.argv, sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    from gaps_ten_years import AHEAD, C, O, S, V, ahead, days, found, gap, np, pd, ranges, shift, size, swing, usual
sys.argv = kept
import gap_history

i, j = np.array([f[0] for f in found]), np.array([f[1] for f in found])
splits_before = pd.DataFrame(S.astype(float)).rolling(60, min_periods=1).sum().to_numpy()  # up to and with the day
clean = lambda n: pd.DataFrame(S.astype(float)).rolling(n, min_periods=1).sum().to_numpy() == 0  # prices as they were jump at a split
run = lambda n: np.where(shift(clean(n + 1).astype(float), 1) == 1, shift(C, 1) / shift(C, n + 1) - 1, np.nan)
often = pd.DataFrame((np.nan_to_num(size) >= 0.1).astype(float)).rolling(20, min_periods=1).sum().shift(1).to_numpy()
crowd = np.nanmedian(C / shift(C, 1) - 1, axis=1)
X = pd.DataFrame({
    "price": np.log(O[i, j]), "gap": gap[i, j], "size of gap": size[i, j], "open to close": (C / O - 1)[i, j], "volume": np.log((V / usual)[i, j]),
    "usual value traded": np.log((usual * shift(C, 1))[i, j]), "usual swing": swing[i, j], "5 days before": run(5)[i, j], "20 days before": run(20)[i, j],
    "gaps in 20 days": often[i, j], "split in 60 days": (splits_before[i, j] > 0).astype(float), "all stocks that day": crowd[i]}).replace([np.inf, -np.inf], np.nan)
raw = np.array([ahead[a, b] - np.median(ahead[a, c]) for a, b, c in found])
group = pd.Series([f"{gap_history.price_group(O[a, b])}|{gap_history.size_group(size[a, b] * 100)}|{gap[a, b] > 0}" for a, b in zip(i, j)])
