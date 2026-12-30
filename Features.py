"""Author: Kyle Nguyen"""
import numpy as np
import pandas as pd


def calculate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Describe each day by relative moves, never by price levels.

    A model that learns price levels has nothing to go on once a stock trades outside its old range.
    Each row uses only that day and earlier ones.
    """
    close = data["Close"]
    daily = close.pct_change()
    features = pd.DataFrame(index=data.index)

    for days in (1, 2, 5, 10, 20, 60):
        features[f"return_{days}"] = close.pct_change(days)
    for days in (20, 60):
        features[f"vs_average_{days}"] = close / close.rolling(days).mean() - 1

    features["volatility"] = daily.rolling(20).std()
    features["volatility_change"] = daily.rolling(5).std() / features["volatility"]
    features["band_position"] = (close - close.rolling(20).mean()) / (2 * close.rolling(20).std())

    gain = daily.clip(lower=0).rolling(14).mean()
    loss = -daily.clip(upper=0).rolling(14).mean()
    features["rsi"] = gain / (gain + loss)

    features["day_range"] = (data["High"] - data["Low"]) / close
    features["gap"] = data["Open"] / close.shift() - 1
    # Some saved files have no volume, or zeros: that reads as "nothing unusual".
    volume = data["Volume"] if "Volume" in data else pd.Series(np.nan, index=data.index)
    features["volume_change"] = (volume / volume.rolling(20).mean() - 1).replace([np.inf, -np.inf], np.nan).fillna(0)

    return features.replace([np.inf, -np.inf], np.nan).dropna()
