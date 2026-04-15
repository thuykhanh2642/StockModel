"""Author: Kyle Nguyen"""
"""Model training entry point and training utilities."""

import os
import sys
import threading
import time

import joblib
import pandas as pd
from scipy.stats import randint
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from model_utils import (
    build_prediction_results,
    build_supervised_dataset,
    get_artifact_paths,
    get_feature_columns,
    save_dataframe,
    save_training_metadata,
    split_train_holdout,
)
from retrivingStock import retrieveStock


def exit_program(stop_event: threading.Event):
    while not stop_event.is_set():
        try:
            userinput = input("Press q then enter to stop training.").strip().lower()
        except EOFError:
            break

        if userinput == "q":
            print("\nStop requested. Finishing the current search iteration...")
            stop_event.set()
            break


def stopwatch(stop_event: threading.Event):
    start_time = time.time()
    try:
        while not stop_event.is_set():
            elapsed_time = time.time() - start_time
            sys.stdout.write(f"\rTraining Time: {elapsed_time:.2f} seconds")
            sys.stdout.flush()
            time.sleep(0.1)
    finally:
        elapsed_time = time.time() - start_time
        sys.stdout.write(f"\rTraining Time: {elapsed_time:.2f} seconds (Completed)")
        sys.stdout.flush()


def random_grid():
    return {
        "n_estimators": randint(50, 501),
        "max_depth": [None, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200],
        "min_samples_split": randint(2, 51),
        "min_samples_leaf": randint(1, 31),
        "max_features": ["sqrt", "log2", None],
        "class_weight": ["balanced", None],
    }


def train_and_evaluate_model(df, stock_symbol, stop_event=None, max_iterations=None):
    stop_event = stop_event or threading.Event()
    artifact_paths = get_artifact_paths(stock_symbol)

    dataset = build_supervised_dataset(df)
    feature_columns = get_feature_columns(dataset)
    train_df, holdout_df = split_train_holdout(dataset)

    X_train = train_df[feature_columns]
    y_train = train_df["Target"]
    X_holdout = holdout_df[feature_columns]
    y_holdout = holdout_df["Target"]

    n_splits = min(8, len(train_df) - 1)
    if n_splits < 2:
        raise ValueError("Not enough training rows for time-series cross-validation.")

    print(
        f"Start training for {stock_symbol}. "
        f"Optimizing on {len(train_df)} rows and holding out {len(holdout_df)} rows."
    )

    timer_thread = threading.Thread(target=stopwatch, args=(stop_event,), daemon=True)
    timer_thread.start()

    training_log_rows = []
    best_model = None
    best_score = float("-inf")
    best_parameters = None
    iteration = 0

    try:
        while not stop_event.is_set():
            iteration += 1
            search = RandomizedSearchCV(
                RandomForestClassifier(random_state=42),
                random_grid(),
                n_iter=3,
                cv=TimeSeriesSplit(n_splits=n_splits),
                scoring="f1",
                n_jobs=1,
                random_state=int(time.time()),
                verbose=0,
            )
            search.fit(X_train, y_train)

            training_log_rows.append({
                "Iteration": iteration,
                "Score": search.best_score_,
                "Parameters": str(search.best_params_),
            })
            save_dataframe(pd.DataFrame(training_log_rows), artifact_paths["search_log"])

            if search.best_score_ > best_score:
                best_model = search.best_estimator_
                best_parameters = search.best_params_
                best_score = search.best_score_
                print(f"\nNew best cross-validation f1 for {stock_symbol}: {best_score:.4f}")
                print(f"Best parameters: {best_parameters}")

            if max_iterations is not None and iteration >= max_iterations:
                break

    finally:
        stop_event.set()
        timer_thread.join(timeout=1)

    results_df = pd.DataFrame(training_log_rows)
    if not results_df.empty:
        save_dataframe(results_df, artifact_paths["search_log"])

    if best_model is None:
        print("\nTraining stopped before a model finished fitting.")
        return results_df, None, feature_columns

    holdout_predictions = best_model.predict(X_holdout)
    holdout_results = build_prediction_results(holdout_df, holdout_predictions)
    save_dataframe(holdout_results, artifact_paths["holdout_results"])

    report_dict = classification_report(y_holdout, holdout_predictions, output_dict=True)
    report_text = classification_report(y_holdout, holdout_predictions)
    matrix = confusion_matrix(y_holdout, holdout_predictions)

    print("\nHoldout Classification Report:")
    print(report_text)
    print("Holdout Confusion Matrix:")
    print(matrix)

    deployment_model = clone(best_model)
    deployment_model.fit(dataset[feature_columns], dataset["Target"])
    joblib.dump(deployment_model, artifact_paths["model"])
    print(f"\nDeployment model saved as {artifact_paths['model']}.")

    metadata = {
        "stock_symbol": stock_symbol,
        "label_definition": "Predict whether the next trading day's close is higher than the current day's close.",
        "best_cv_score": best_score,
        "best_parameters": best_parameters,
        "feature_columns": feature_columns,
        "training_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "holdout_start_feature_date": str(holdout_df["Date"].iloc[0].date()),
        "holdout_start_prediction_date": str(holdout_df["Prediction_Date"].iloc[0].date()),
        "holdout_end_prediction_date": str(holdout_df["Prediction_Date"].iloc[-1].date()),
        "classification_report": report_dict,
        "confusion_matrix": matrix.tolist(),
        "trained_at": pd.Timestamp.utcnow().isoformat(),
    }
    save_training_metadata(stock_symbol, metadata)

    return results_df, deployment_model, feature_columns


def main():
    stock_symbol = input("Enter Stock Symbol: ").strip().upper()
    if not stock_symbol:
        print("No stock symbol entered.")
        return

    try:
        print(f"\nTraining started for {stock_symbol}...\n")
        df = retrieveStock(stock_symbol, end_date="2024-01-01")
        if df is None or df.empty:
            print(
                f"Error: No data retrieved for {stock_symbol}. "
                "Check if the stock symbol is correct or if data is available."
            )
            return

        stop_event = threading.Event()
        exit_thread = threading.Thread(target=exit_program, args=(stop_event,), daemon=True)
        exit_thread.start()

        _, best_model, _ = train_and_evaluate_model(df, stock_symbol, stop_event=stop_event)
        if best_model is None:
            print("\nNo model was saved.")
    except Exception as e:
        print(f"Error with {stock_symbol}: {e}")


if __name__ == "__main__":
    main()
