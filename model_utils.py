import json
import os

import pandas as pd

from Features import calculate_features
from retrivingStock import follows


MODEL_DIR = "saved_models"
RESULTS_DIR = "ResultsCSV"
HOLDOUT_RATIO = 0.2
MIN_ROWS = 400  # below this, neither the search nor the test means anything
MODEL_VERSION = 2  # raise when features or labels change, so older saved models are not used by mistake


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("Input dataframe is empty.")

    working_df = df.copy()
    working_df["Date"] = pd.to_datetime(working_df["Date"], errors="coerce")
    working_df = working_df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    # Found before any row is dropped for a missing feature: otherwise a later day would pass for the next one.
    next_day = working_df[["Close", "Date"]].shift(-1).where(follows(working_df["Date"]))

    dataset = calculate_features(working_df)
    dataset["Date"] = working_df["Date"]
    dataset["Close"] = working_df["Close"]
    dataset["Next_Close"] = next_day["Close"]
    dataset["Prediction_Date"] = next_day["Date"]
    dataset = dataset.dropna(subset=["Date", "Close", "Next_Close", "Prediction_Date"]).reset_index(drop=True)
    dataset["Target"] = (dataset["Next_Close"] > dataset["Close"]).astype(int)
    return dataset


class IncompleteDay(ValueError):
    """The latest day lacks an indicator, for example RSI after 15 equal closes, so there is nothing to predict from."""


def build_latest_feature_row(df: pd.DataFrame) -> pd.DataFrame:
    """The features of the last day in df, and never those of an earlier one."""
    if df is None or df.empty:
        raise ValueError("Input dataframe is empty.")

    working_df = df.copy()
    working_df["Date"] = pd.to_datetime(working_df["Date"], errors="coerce")
    working_df = working_df.sort_values("Date").reset_index(drop=True)

    features = calculate_features(working_df)
    if features.empty:
        raise ValueError("Not enough history to compute features.")

    latest_index = features.index[-1]
    if latest_index != working_df.index[-1]:
        last, asked = (f"{working_df.loc[i, 'Date']:%Y-%m-%d}" for i in (latest_index, working_df.index[-1]))
        raise IncompleteDay(f"some indicators are unavailable for {asked}, the last complete day is {last}")
    latest_row = features.iloc[[-1]].copy()
    latest_row["Date"] = working_df.loc[latest_index, "Date"]
    latest_row["Close"] = working_df.loc[latest_index, "Close"]
    return latest_row.reset_index(drop=True)


def get_feature_columns(dataset: pd.DataFrame) -> list[str]:
    excluded = {"Date", "Close", "Next_Close", "Prediction_Date", "Target"}
    return [col for col in dataset.columns if col not in excluded]


def split_train_holdout(dataset: pd.DataFrame, holdout_ratio: float = HOLDOUT_RATIO) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(dataset) < MIN_ROWS:
        raise ValueError(f"Not enough price history: {len(dataset)} usable days, and at least {MIN_ROWS} are needed.")

    holdout_size = max(1, int(len(dataset) * holdout_ratio))
    train_size = len(dataset) - holdout_size

    train_df = dataset.iloc[:train_size].copy()
    holdout_df = dataset.iloc[train_size:].copy()
    return train_df, holdout_df


def build_prediction_results(dataset: pd.DataFrame, predictions, chances=None) -> pd.DataFrame:
    results_df = pd.DataFrame({
        "Feature_Date": dataset["Date"].values,
        "Prediction_Date": dataset["Prediction_Date"].values,
        "Actual_Close": dataset["Close"].values,
        "Next_Close": dataset["Next_Close"].values,
        "Actual_Price_Change": dataset["Target"].values,
        "Predicted_Price_Change": predictions,
    })
    if chances is not None:
        results_df["Chance_Up"] = chances
    results_df["Date"] = results_df["Prediction_Date"]
    return results_df


def get_artifact_paths(stock_symbol: str) -> dict[str, str]:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return {
        "model": os.path.join(MODEL_DIR, f"{stock_symbol}.pkl"),
        "metadata": os.path.join(MODEL_DIR, f"{stock_symbol}_metadata.json"),
        "holdout_results": os.path.join(RESULTS_DIR, f"{stock_symbol}_holdout_results.csv"),
        "search_log": os.path.join(RESULTS_DIR, f"{stock_symbol}_results.csv"),
    }


def save_dataframe(df: pd.DataFrame, path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    temp_path = f"{path}.tmp"
    df.to_csv(temp_path, index=False)
    os.replace(temp_path, path)


def save_training_metadata(stock_symbol: str, metadata: dict) -> None:
    path = get_artifact_paths(stock_symbol)["metadata"]
    with open(f"{path}.tmp", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, default=str)
    os.replace(f"{path}.tmp", path)  # in one step, so nobody can read half a file


def load_training_metadata(stock_symbol: str) -> dict | None:
    artifact_paths = get_artifact_paths(stock_symbol)
    metadata_path = artifact_paths["metadata"]
    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, "r", encoding="utf-8") as metadata_file:
        return json.load(metadata_file)
