"""Author: Kyle Nguyen"""
"""Prediction entry point for saved stock models."""

import os

import joblib
import pandas as pd

from model_utils import (
    build_latest_feature_row,
    get_feature_columns,
    load_training_metadata,
)
from retrivingStock import retrieveStock


def load_model(stock_symbol):
    model_file = f"saved_models/{stock_symbol}.pkl"
    if not os.path.exists(model_file):
        return None

    try:
        return joblib.load(model_file)
    except Exception as exc:
        print(f"Unable to load model from {model_file}: {exc}")
        return None


def print_holdout_summary(metadata):
    if not metadata:
        print("\nNo saved holdout metrics were found for this model.")
        print("Retrain the model to generate an out-of-sample evaluation report.")
        return

    print("\nSaved holdout evaluation from training:")
    print(
        f"Holdout window: {metadata['holdout_start_prediction_date']} "
        f"to {metadata['holdout_end_prediction_date']}"
    )
    if "score_definition" in metadata:
        print(f"Search score against a constant guess: {metadata['best_cv_score']:+.2%}")

    report = metadata.get("classification_report", {})
    accuracy = report.get("accuracy")
    if accuracy is not None:
        print(f"Holdout accuracy: {accuracy:.4f}")

    positive_class = report.get("1", {})
    if positive_class:
        print(
            "Holdout positive-class metrics: "
            f"precision={positive_class.get('precision', 0):.4f}, "
            f"recall={positive_class.get('recall', 0):.4f}, "
            f"f1={positive_class.get('f1-score', 0):.4f}"
        )

    print(f"Label definition: {metadata['label_definition']}")


def main():
    name = input("Enter Stock Symbol or Q to end Program: ").strip().upper()
    if name == "Q":
        print("Exiting program.")
        return

    model = load_model(name)
    if model is None:
        print("No trained model found.")
        return

    try:
        df = retrieveStock(name)
        if df is None or df.empty:
            print(f"Error: No data available for {name}.")
            return

        latest_feature_row = build_latest_feature_row(df)
        metadata = load_training_metadata(name)

        feature_columns = metadata.get("feature_columns") if metadata else None
        if not feature_columns:
            feature_columns = get_feature_columns(latest_feature_row)
        missing_columns = [col for col in feature_columns if col not in latest_feature_row.columns]
        if missing_columns:
            raise ValueError(
                "The saved model expects features that are not available in the current dataset: "
                f"{missing_columns}. Retrain the model to refresh its artifacts."
            )

        prediction = model.predict(latest_feature_row[feature_columns])[0]
        latest_date = pd.to_datetime(latest_feature_row["Date"].iloc[0]).date()
        latest_close = latest_feature_row["Close"].iloc[0]
        direction = "UP" if prediction == 1 else "DOWN"

        print(f"\nLatest available market date: {latest_date}")
        print(f"Latest close: {latest_close:.2f}")
        print(f"Predicted next trading day direction: {direction}")

        print_holdout_summary(metadata)
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
