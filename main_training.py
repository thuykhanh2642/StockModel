"""Author: Kyle Nguyen"""
"""Model training entry point and training utilities."""

import os
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit

from model_utils import (
    MODEL_VERSION,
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


REFIT_DAYS = 63  # about three months
SEARCH_FOLDS = 5
SAMPLES_PER_ROUND = 3

# Shallow trees with large leaves: daily moves are mostly noise, and deeper trees memorise it.
SEARCH_SPACE = {
    "n_estimators": [200, 300],
    "max_depth": [2, 3, 4, 5, 6],
    "min_samples_leaf": [20, 40, 60, 80, 120],
    "max_features": ["sqrt", 0.5, None],
}


def skill(y_true, chances, constant):
    """How much better than one constant guess the chances were, in log loss. Zero means no better."""
    guess = log_loss(y_true, np.full(len(y_true), constant), labels=[0, 1])
    return 1 - log_loss(y_true, chances, labels=[0, 1]) / guess


def cross_validate(model, X, y):
    """Average skill over folds that always train on the past and test on what followed."""
    scores = []
    for past, future in TimeSeriesSplit(n_splits=SEARCH_FOLDS).split(X):
        fitted = clone(model).fit(X.iloc[past], y.iloc[past])
        scores.append(skill(y.iloc[future], fitted.predict_proba(X.iloc[future])[:, 1], y.iloc[past].mean()))
    return float(np.mean(scores))


def walk_forward(model, X, y, first_test_row):
    """Predict each test day the way the model is used: refit every quarter on everything before it."""
    chances = []
    for start in range(first_test_row, len(X), REFIT_DAYS):
        fitted = clone(model).fit(X.iloc[:start], y.iloc[:start])
        chances.append(fitted.predict_proba(X.iloc[start:start + REFIT_DAYS])[:, 1])
    return np.concatenate(chances)


def train_and_evaluate_model(df, stock_symbol, stop_event=None, max_iterations=None):
    """Search settings on the older 80% of days, test on the newest 20%, then fit on everything and save."""
    stop_event = stop_event or threading.Event()
    artifact_paths = get_artifact_paths(stock_symbol)

    dataset = build_supervised_dataset(df)
    feature_columns = get_feature_columns(dataset)
    train_df, holdout_df = split_train_holdout(dataset)
    X, y = dataset[feature_columns], dataset["Target"]
    X_train, y_train = train_df[feature_columns], train_df["Target"]
    y_holdout = holdout_df["Target"]

    print(
        f"Start training for {stock_symbol}. "
        f"Searching on {len(train_df)} days and testing on the {len(holdout_df)} days after them."
    )

    timer_thread = threading.Thread(target=stopwatch, args=(stop_event,), daemon=True)
    timer_thread.start()

    training_log_rows = []
    best_parameters = None
    best_score = float("-inf")
    iteration = 0

    try:
        while not stop_event.is_set():
            iteration += 1
            round_best = (float("-inf"), None)
            for parameters in ParameterSampler(SEARCH_SPACE, SAMPLES_PER_ROUND, random_state=iteration):
                model = RandomForestClassifier(random_state=42, **parameters)
                round_best = max(round_best, (cross_validate(model, X_train, y_train), parameters), key=lambda r: r[0])

            score, parameters = round_best
            training_log_rows.append({"Iteration": iteration, "Score": score, "Parameters": str(parameters)})
            save_dataframe(pd.DataFrame(training_log_rows), artifact_paths["search_log"])

            if score > best_score:
                best_score, best_parameters = score, parameters
                print(f"\nBest so far for {stock_symbol}: {best_score:+.2%} against a constant guess, {parameters}")

            if max_iterations is not None and iteration >= max_iterations:
                break
    finally:
        stop_event.set()
        timer_thread.join(timeout=1)

    results_df = pd.DataFrame(training_log_rows)
    if best_parameters is None:
        print("\nTraining stopped before the first round finished.")
        return results_df, None, feature_columns

    best_model = RandomForestClassifier(random_state=42, **best_parameters)
    chances = walk_forward(best_model, X, y, len(train_df))
    predictions = (chances > 0.5).astype(int)
    save_dataframe(build_prediction_results(holdout_df, predictions, chances), artifact_paths["holdout_results"])
    matrix = confusion_matrix(y_holdout, predictions, labels=[0, 1])

    print("\nTest on days the search never saw:")
    print(classification_report(y_holdout, predictions, zero_division=0))
    print(matrix)

    deployment_model = clone(best_model).fit(X, y)
    joblib.dump(deployment_model, f"{artifact_paths['model']}.tmp")
    os.replace(f"{artifact_paths['model']}.tmp", artifact_paths["model"])
    print(f"\nModel saved as {artifact_paths['model']}.")

    metadata = {
        "model_version": MODEL_VERSION,
        "stock_symbol": stock_symbol,
        "label_definition": "Predict whether the next trading day's close is higher than the current day's close.",
        "score_definition": "Improvement in log loss over one constant guess. Zero means no better.",
        "best_cv_score": best_score,
        "best_parameters": best_parameters,
        "feature_columns": feature_columns,
        "training_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "holdout_start_feature_date": str(holdout_df["Date"].iloc[0].date()),
        "holdout_start_prediction_date": str(holdout_df["Prediction_Date"].iloc[0].date()),
        "holdout_end_prediction_date": str(holdout_df["Prediction_Date"].iloc[-1].date()),
        "holdout_auc": float(roc_auc_score(y_holdout, chances)) if y_holdout.nunique() == 2 else None,
        "holdout_skill": skill(y_holdout, chances, y_train.mean()),
        "classification_report": classification_report(y_holdout, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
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
        df = retrieveStock(stock_symbol)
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
