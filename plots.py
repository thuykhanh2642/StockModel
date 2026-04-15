import pandas as pd
import plotly.graph_objects as go


PLOT_BG = "rgba(7, 18, 38, 0.0)"
PAPER_BG = "rgba(0, 0, 0, 0.0)"
GRID_COLOR = "rgba(148, 163, 184, 0.18)"
UP_COLOR = "#16a34a"
DOWN_COLOR = "#dc2626"
LINE_COLOR = "#38bdf8"
ACCENT_COLOR = "#f59e0b"


def _apply_dark_theme(fig):
    fig.update_layout(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font={"color": "#e5eefc"},
        margin={"l": 24, "r": 24, "t": 48, "b": 24},
        xaxis={"gridcolor": GRID_COLOR},
        yaxis={"gridcolor": GRID_COLOR},
    )
    return fig


def plot_feature_importance(importance_df: pd.DataFrame):
    working_df = importance_df.sort_values("Importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=working_df["Importance"],
            y=working_df["Feature"],
            orientation="h",
            marker={"color": working_df["Importance"], "colorscale": "Blues"},
            hovertemplate="%{y}<br>Importance=%{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=max(320, 28 * len(working_df) + 120),
    )
    return _apply_dark_theme(fig)


def plot_predictions(results_df: pd.DataFrame):
    working_df = results_df.sort_values("Date").copy()
    fig = go.Figure()

    if {"Date", "Actual_Close"}.issubset(working_df.columns):
        fig.add_trace(
            go.Scatter(
                x=working_df["Date"],
                y=working_df["Actual_Close"],
                mode="lines",
                name="Actual Close",
                line={"color": LINE_COLOR, "width": 2},
            )
        )

    if "Predicted_Price_Change" in working_df.columns:
        up_points = working_df[working_df["Predicted_Price_Change"] == 1]
        down_points = working_df[working_df["Predicted_Price_Change"] == 0]

        if not up_points.empty:
            fig.add_trace(
                go.Scatter(
                    x=up_points["Date"],
                    y=up_points["Actual_Close"],
                    mode="markers",
                    name="Predicted Up",
                    marker={"color": UP_COLOR, "size": 10, "symbol": "triangle-up"},
                )
            )

        if not down_points.empty:
            fig.add_trace(
                go.Scatter(
                    x=down_points["Date"],
                    y=down_points["Actual_Close"],
                    mode="markers",
                    name="Predicted Down",
                    marker={"color": DOWN_COLOR, "size": 10, "symbol": "triangle-down"},
                )
            )

    fig.update_layout(
        title="Prediction Timeline",
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    return _apply_dark_theme(fig)


def plot_price_history(price_df: pd.DataFrame, ticker: str):
    working_df = price_df.sort_values("Date").copy()
    working_df["ma_20"] = working_df["Close"].rolling(window=20, min_periods=1).mean()
    working_df["ma_60"] = working_df["Close"].rolling(window=60, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=working_df["Date"],
            open=working_df["Open"],
            high=working_df["High"],
            low=working_df["Low"],
            close=working_df["Close"],
            name=ticker,
            increasing_line_color=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=working_df["Date"],
            y=working_df["ma_20"],
            mode="lines",
            name="20D MA",
            line={"color": LINE_COLOR, "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=working_df["Date"],
            y=working_df["ma_60"],
            mode="lines",
            name="60D MA",
            line={"color": ACCENT_COLOR, "width": 2},
        )
    )
    fig.update_layout(
        title=f"{ticker} Price History",
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.08, "x": 0},
        height=460,
    )
    return _apply_dark_theme(fig)


def plot_training_scores(results_df: pd.DataFrame):
    working_df = results_df.sort_values("Iteration").copy()
    working_df["Best_So_Far"] = working_df["Score"].cummax()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=working_df["Iteration"],
            y=working_df["Score"],
            mode="lines+markers",
            name="Iteration Score",
            line={"color": LINE_COLOR, "width": 2},
            marker={"size": 8},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=working_df["Iteration"],
            y=working_df["Best_So_Far"],
            mode="lines",
            name="Best So Far",
            line={"color": ACCENT_COLOR, "width": 3, "dash": "dash"},
        )
    )
    fig.update_layout(
        title="Training Search Progress",
        xaxis_title="Iteration",
        yaxis_title="Cross-Validation F1",
        hovermode="x unified",
        height=360,
    )
    return _apply_dark_theme(fig)


def plot_confusion_matrix(matrix, labels=("Down", "Up")):
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[f"Predicted {label}" for label in labels],
            y=[f"Actual {label}" for label in labels],
            colorscale=[[0, "#0f172a"], [0.5, "#1d4ed8"], [1, "#38bdf8"]],
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>Count=%{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Prediction",
        yaxis_title="Actual",
        height=320,
    )
    return _apply_dark_theme(fig)
