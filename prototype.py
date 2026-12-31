import os
import queue
import random
import threading
import time
from datetime import date

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from main import load_model
from main_training import train_and_evaluate_model
from model_utils import (
    IncompleteDay,
    build_latest_feature_row,
    get_artifact_paths,
    get_feature_columns,
    load_training_metadata,
)
from plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_predictions,
    plot_price_history,
    plot_training_scores,
)
from retrivingStock import retrieveStock


st.set_page_config(
    page_title="StockModel Live Dashboard",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg-1: #071226;
        --bg-2: #0f1f3d;
        --card: rgba(9, 20, 42, 0.82);
        --border: rgba(125, 211, 252, 0.16);
        --text: #eef6ff;
        --muted: #95a7c4;
        --accent: #38bdf8;
        --accent-2: #f59e0b;
        --success: #22c55e;
        --danger: #ef4444;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(56, 189, 248, 0.14), transparent 28%),
            radial-gradient(circle at top right, rgba(245, 158, 11, 0.10), transparent 24%),
            linear-gradient(180deg, var(--bg-2), var(--bg-1));
        color: var(--text);
    }
    .block-container {
        padding-top: 2.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 0.8rem 1rem;
        box-shadow: 0 18px 50px rgba(3, 10, 24, 0.22);
    }
    .hero {
        padding: 1.4rem 1.5rem;
        border-radius: 24px;
        background:
            linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(15, 23, 42, 0.72)),
            linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));
        border: 1px solid var(--border);
        box-shadow: 0 24px 60px rgba(2, 8, 23, 0.32);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        letter-spacing: -0.03em;
    }
    .hero p {
        margin: 0.5rem 0 0 0;
        color: var(--muted);
        max-width: 72ch;
    }
    .section-card {
        padding: 1rem 1rem 0.4rem 1rem;
        border-radius: 20px;
        background: var(--card);
        border: 1px solid var(--border);
        box-shadow: 0 18px 50px rgba(3, 10, 24, 0.18);
        margin-bottom: 1rem;
    }
    .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.16em;
        font-size: 0.72rem;
        color: #7dd3fc;
        margin-bottom: 0.35rem;
        font-weight: 700;
    }
    .selector-card {
        padding: 0.85rem 1rem 0.2rem 1rem;
        border-radius: 18px;
        background: rgba(9, 20, 42, 0.72);
        border: 1px solid var(--border);
        box-shadow: 0 14px 36px rgba(3, 10, 24, 0.14);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


for key, default in {
    "is_training": False,
    "training_thread": None,
    "training_queue": None,
    "training_stop_event": None,
    "training_started_at": None,
    "training_result": None,
    "training_stop_requested": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def run_training_job(raw_df, stock_symbol, result_queue, stop_event):
    try:
        results_df, best_model, feature_columns = train_and_evaluate_model(
            raw_df,
            stock_symbol,
            stop_event=stop_event,
        )
        artifact_paths = get_artifact_paths(stock_symbol)
        holdout_results = (
            pd.read_csv(artifact_paths["holdout_results"], parse_dates=["Date", "Feature_Date", "Prediction_Date"])
            if os.path.exists(artifact_paths["holdout_results"])
            else pd.DataFrame()
        )
        metadata = load_training_metadata(stock_symbol)
        feature_importance = None
        if best_model is not None and hasattr(best_model, "feature_importances_"):
            feature_importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": best_model.feature_importances_,
            })

        result_queue.put({
            "status": "completed",
            "stock_symbol": stock_symbol,
            "results_df": results_df,
            "holdout_results": holdout_results,
            "metadata": metadata,
            "feature_importance": feature_importance,
        })
    except Exception as exc:
        result_queue.put({
            "status": "error",
            "stock_symbol": stock_symbol,
            "error": str(exc),
        })


def start_training(raw_df, stock_symbol):
    result_queue = queue.Queue()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=run_training_job,
        args=(raw_df, stock_symbol, result_queue, stop_event),
        daemon=True,
    )
    worker.start()

    st.session_state.is_training = True
    st.session_state.training_thread = worker
    st.session_state.training_queue = result_queue
    st.session_state.training_stop_event = stop_event
    st.session_state.training_started_at = time.time()
    st.session_state.training_result = None
    st.session_state.training_stop_requested = False


def stop_training():
    stop_event = st.session_state.training_stop_event
    if stop_event is not None:
        stop_event.set()
        st.session_state.training_stop_requested = True
        st.warning("Stopping training after the current search iteration finishes...")


def poll_training_status():
    if not st.session_state.is_training or st.session_state.training_queue is None:
        return

    try:
        result = st.session_state.training_queue.get_nowait()
    except queue.Empty:
        return

    st.session_state.training_result = result
    st.session_state.is_training = False
    st.session_state.training_thread = None
    st.session_state.training_queue = None
    st.session_state.training_stop_event = None
    st.session_state.training_started_at = None
    st.session_state.training_stop_requested = False


ALPHA_VANTAGE_API_KEY = "YOUR_API_KEY"


@st.cache_data
def load_tickers():
    ticker_file = "stockTickers.csv"
    if os.path.exists(ticker_file):
        return pd.read_csv(ticker_file)

    backup_tickers = {
        os.path.splitext(filename)[0]
        for filename in os.listdir("Backup")
        if filename.lower().endswith(".csv")
    } if os.path.isdir("Backup") else set()

    model_tickers = {
        os.path.splitext(filename)[0]
        for filename in os.listdir("saved_models")
        if filename.lower().endswith(".pkl")
    } if os.path.isdir("saved_models") else set()

    tickers = sorted(backup_tickers | model_tickers)
    if not tickers:
        raise FileNotFoundError("No stock ticker source was found.")

    return pd.DataFrame({
        "Ticker": tickers,
        "Name": tickers,
    })


@st.cache_data(ttl=900, show_spinner=False)
def load_stock_history(ticker):
    df = retrieveStock(ticker)
    if df is None or df.empty:
        return pd.DataFrame()

    working_df = df.copy()
    working_df["Date"] = pd.to_datetime(working_df["Date"], errors="coerce")
    return working_df.sort_values("Date").reset_index(drop=True)


@st.cache_data
def fetch_stock_description_yahoo(ticker):
    try:
        time.sleep(random.uniform(1, 3))
        stock = yf.Ticker(ticker)
        info = stock.info
        if info and "longBusinessSummary" in info:
            return info["longBusinessSummary"]
    except Exception:
        pass

    return None


@st.cache_data
def fetch_stock_description_alpha_vantage(ticker):
    try:
        url = f"https://www.alphavantage.co/query?function=OVERVIEW&symbol={ticker}&apikey={ALPHA_VANTAGE_API_KEY}"
        response = requests.get(url, timeout=10)
        data = response.json()
        return data.get("Description", "Stock description is currently unavailable.")
    except Exception:
        return "Stock description is currently unavailable."


@st.cache_data
def fetch_stock_description(ticker):
    description = fetch_stock_description_yahoo(ticker)
    if description:
        return description

    try:
        df = pd.read_csv("stock_descriptions.csv")
        description = df[df["Ticker"] == ticker]["Description"].values
        if len(description) > 0:
            return description[0]
    except Exception:
        pass

    api_description = fetch_stock_description_alpha_vantage(ticker)
    if api_description and api_description != "Stock description is currently unavailable.":
        return api_description

    return f"{ticker} is available in the local project dataset."


def read_search_log(stock_symbol):
    artifact_paths = get_artifact_paths(stock_symbol)
    path = artifact_paths["search_log"]
    if not os.path.exists(path):
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def read_holdout_results(stock_symbol):
    artifact_paths = get_artifact_paths(stock_symbol)
    path = artifact_paths["holdout_results"]
    if not os.path.exists(path):
        return pd.DataFrame()

    try:
        return pd.read_csv(path, parse_dates=["Date", "Feature_Date", "Prediction_Date"])
    except Exception:
        return pd.DataFrame()


def render_hero(name, ticker, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">StockModel Live Dashboard</div>
            <h1>{name} <span style="color:#7dd3fc;">({ticker})</span></h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_market_snapshot(price_df, ticker):
    if price_df.empty:
        st.info("No historical price data is available for this ticker.")
        return

    latest_close = price_df["Close"].iloc[-1]
    previous_close = price_df["Close"].iloc[-2] if len(price_df) > 1 else latest_close
    close_delta = latest_close - previous_close
    close_delta_pct = 0 if previous_close == 0 else (close_delta / previous_close) * 100
    year_start_close = price_df["Close"].iloc[0]
    period_return = 0 if year_start_close == 0 else ((latest_close / year_start_close) - 1) * 100
    rolling_high = price_df["High"].tail(30).max()
    rolling_low = price_df["Low"].tail(30).min()

    metric_cols = st.columns(4)
    metric_cols[0].metric("Latest Close", f"{latest_close:.2f}", f"{close_delta_pct:+.2f}%")
    metric_cols[1].metric("Period Return", f"{period_return:+.2f}%")
    metric_cols[2].metric("30D High", f"{rolling_high:.2f}")
    metric_cols[3].metric("30D Low", f"{rolling_low:.2f}")

    st.plotly_chart(plot_price_history(price_df.tail(220), ticker), use_container_width=True)


def render_training_live_section(stock_symbol):
    search_log = read_search_log(stock_symbol)
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Live Training</div>', unsafe_allow_html=True)
        st.subheader("Search Progress", anchor=False)
        if search_log.empty:
            st.info("Waiting for the first completed search iteration...")
        else:
            latest_row = search_log.sort_values("Iteration").iloc[-1]
            best_score = search_log["Score"].max()
            metric_cols = st.columns(3)
            metric_cols[0].metric("Iterations", int(latest_row["Iteration"]))
            metric_cols[1].metric("Latest Score", f"{latest_row['Score']:.4f}")
            metric_cols[2].metric("Best Score", f"{best_score:.4f}")
            st.plotly_chart(plot_training_scores(search_log), use_container_width=True)
            st.caption(f"Latest parameter sample: {latest_row['Parameters']}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_holdout_section(stock_symbol, metadata, holdout_results=None):
    if not metadata:
        st.info("No saved holdout evaluation was found yet. Train the model to generate one.")
        return

    holdout_results = holdout_results if holdout_results is not None else read_holdout_results(stock_symbol)
    report = metadata["classification_report"]
    accuracy = report.get("accuracy", 0)
    positive_class = report.get("1", {})
    metric_cols = st.columns(4)
    metric_cols[0].metric("Holdout Accuracy", f"{accuracy:.3f}")
    metric_cols[1].metric("Up Precision", f"{positive_class.get('precision', 0):.3f}")
    metric_cols[2].metric("Up Recall", f"{positive_class.get('recall', 0):.3f}")
    metric_cols[3].metric("Up F1", f"{positive_class.get('f1-score', 0):.3f}")

    st.write(
        f"Holdout prediction window: {metadata['holdout_start_prediction_date']} "
        f"to {metadata['holdout_end_prediction_date']}"
    )

    chart_cols = st.columns([1.5, 1])
    if not holdout_results.empty:
        chart_cols[0].plotly_chart(plot_predictions(holdout_results.tail(120)), use_container_width=True)
    chart_cols[1].plotly_chart(plot_confusion_matrix(metadata["confusion_matrix"]), use_container_width=True)

    with st.expander("Classification Report"):
        st.json(report)


poll_training_status()

stock_df = load_tickers()
stock_options = stock_df["Ticker"].tolist()
st.markdown('<div class="selector-card">', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Dataset</div>', unsafe_allow_html=True)
selected_stock = st.selectbox(
    "Select dataset for prediction",
    stock_options,
    label_visibility="visible",
)
st.markdown("</div>", unsafe_allow_html=True)
selected_stock_name = stock_df[stock_df["Ticker"] == selected_stock]["Name"].values[0]
stock_description = fetch_stock_description(selected_stock)
price_df = load_stock_history(selected_stock)

render_hero(selected_stock_name, selected_stock, stock_description)

left_col, right_col = st.columns([1.7, 1])
with left_col:
    render_market_snapshot(price_df, selected_stock)

with right_col:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Controls</div>', unsafe_allow_html=True)
    st.subheader("Model Actions", anchor=False)
    mode = st.radio("Choose mode", ["Train Model", "Load & Predict"], label_visibility="collapsed")

    if st.session_state.is_training:
        elapsed = 0
        if st.session_state.training_started_at is not None:
            elapsed = time.time() - st.session_state.training_started_at
        status_label = "Stopping" if st.session_state.training_stop_requested else "Training"
        st.metric("Status", status_label)
        st.metric("Elapsed", f"{elapsed:.1f}s")
    else:
        st.metric("Status", "Idle")
        metadata = load_training_metadata(selected_stock)
        if metadata:
            st.metric("Last Search Score", f"{metadata['best_cv_score']:.4f}")
        else:
            st.metric("Last Search Score", "N/A")

    execute_clicked = st.button("Execute", key="execute_button", use_container_width=True)
    if st.session_state.is_training:
        if st.button("Stop Training", key="stop_training_btn", use_container_width=True):
            stop_training()
    st.markdown("</div>", unsafe_allow_html=True)


if execute_clicked:
    if price_df.empty:
        st.error(f"No data was available for {selected_stock}.")
    elif mode == "Train Model":
        if st.session_state.is_training:
            st.warning("A training job is already running.")
        else:
            start_training(price_df, selected_stock)
            st.success(f"Training started for {selected_stock}.")
            st.rerun()
    else:
        model = load_model(selected_stock)
        if model is None:
            st.error("No trained model found.")
        else:
            try:
                latest_feature_row = build_latest_feature_row(price_df)
            except IncompleteDay:
                st.info("No direction forecast for this close. Some indicators are unavailable.")
                st.stop()
            metadata = load_training_metadata(selected_stock)
            feature_columns = metadata.get("feature_columns") if metadata else None
            if not feature_columns:
                feature_columns = get_feature_columns(latest_feature_row)

            missing_columns = [col for col in feature_columns if col not in latest_feature_row.columns]
            if missing_columns:
                st.error(
                    "The saved model is out of sync with the current feature set. "
                    f"Missing columns: {missing_columns}. Retrain the model."
                )
                st.stop()

            prediction = model.predict(latest_feature_row[feature_columns])[0]
            latest_date = pd.to_datetime(latest_feature_row["Date"].iloc[0]).date()
            latest_close = latest_feature_row["Close"].iloc[0]
            direction = "UP" if prediction == 1 else "DOWN"

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">Forecast</div>', unsafe_allow_html=True)
            st.subheader("Next Trading Day Outlook", anchor=False)
            forecast_cols = st.columns(3)
            forecast_cols[0].metric("Latest Market Date", str(latest_date))
            forecast_cols[1].metric("Latest Close", f"{latest_close:.2f}")
            forecast_cols[2].metric("Predicted Direction", direction)
            render_holdout_section(selected_stock, metadata)
            st.markdown("</div>", unsafe_allow_html=True)


if st.session_state.is_training:
    render_training_live_section(selected_stock)


training_result = st.session_state.training_result
if training_result and training_result.get("stock_symbol") == selected_stock:
    if training_result["status"] == "completed":
        st.success(f"Training completed for {selected_stock}.")

        completed_cols = st.columns([1.1, 1])
        with completed_cols[0]:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">Results</div>', unsafe_allow_html=True)
            st.subheader("Completed Search", anchor=False)
            results_df = training_result.get("results_df")
            if results_df is not None and not results_df.empty:
                st.plotly_chart(plot_training_scores(results_df), use_container_width=True)
                st.dataframe(results_df.tail(), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with completed_cols[1]:
            feature_importance = training_result.get("feature_importance")
            if feature_importance is not None and not feature_importance.empty:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.markdown('<div class="eyebrow">Model Lens</div>', unsafe_allow_html=True)
                st.subheader("Feature Importance", anchor=False)
                st.plotly_chart(plot_feature_importance(feature_importance), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Validation</div>', unsafe_allow_html=True)
        st.subheader("Holdout Performance", anchor=False)
        render_holdout_section(
            selected_stock,
            training_result.get("metadata"),
            holdout_results=training_result.get("holdout_results"),
        )
        st.markdown("</div>", unsafe_allow_html=True)
    elif training_result["status"] == "error":
        st.error(f"Training failed: {training_result['error']}")


if st.session_state.is_training:
    time.sleep(2)
    st.rerun()
