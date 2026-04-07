"""
model.py
--------
Machine-learning module: automatic model selection, training,
evaluation, feature importance, and predictions.
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    r2_score,
    accuracy_score,
    mean_absolute_error,
    classification_report,
)
import plotly.express as px
import plotly.graph_objects as go


# ─────────────────────────────────────────────
# Task detection
# ─────────────────────────────────────────────

def detect_task(series: pd.Series) -> str:
    """
    Decide whether the target column represents a regression or
    classification task.
    Rule: if the column is numeric AND has > 10 unique values → regression.
          otherwise → classification.
    """
    if pd.api.types.is_numeric_dtype(series):
        if series.nunique() > 10:
            return "regression"
    return "classification"


# ─────────────────────────────────────────────
# Feature preparation
# ─────────────────────────────────────────────

def prepare_features(
    df: pd.DataFrame,
    target_col: str,
    col_types: dict,
) -> tuple:
    """
    Build feature matrix X and target vector y.
    - Drop datetime columns (they can't be used directly).
    - Label-encode categorical columns.
    - Encode target if categorical.

    Returns (X, y, feature_names, label_encoder | None, task)
    """
    df = df.copy()
    task = detect_task(df[target_col])

    # Encode target if categorical
    le_target = None
    if task == "classification" and not pd.api.types.is_numeric_dtype(df[target_col]):
        le_target = LabelEncoder()
        df[target_col] = le_target.fit_transform(df[target_col].astype(str))

    # Drop target and datetime columns from features
    drop_cols = [target_col] + [
        c for c, t in col_types.items() if t == "datetime"
    ]
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Encode remaining categorical features
    for col in feature_df.columns:
        if not pd.api.types.is_numeric_dtype(feature_df[col]):
            le = LabelEncoder()
            feature_df[col] = le.fit_transform(feature_df[col].astype(str))

    # Drop any remaining non-numeric columns
    feature_df = feature_df.select_dtypes(include=[np.number])

    X = feature_df
    y = df[target_col]

    return X, y, list(X.columns), le_target, task


# ─────────────────────────────────────────────
# Model training + evaluation (cached)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def train_model(
    _X: pd.DataFrame,
    _y: pd.Series,
    task: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Train a model based on the task type.
    Uses RandomForest for better feature importance in both tasks.

    Returns (model, X_train, X_test, y_train, y_test, metrics_dict)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        _X, _y, test_size=test_size, random_state=random_state
    )

    if task == "regression":
        model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = {
            "R² Score": round(r2_score(y_test, y_pred), 4),
            "MAE": round(mean_absolute_error(y_test, y_pred), 4),
            "Task": "Regression",
        }
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = {
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Task": "Classification",
        }

    return model, X_train, X_test, y_train, y_test, metrics


# ─────────────────────────────────────────────
# Feature importance chart
# ─────────────────────────────────────────────

def plot_feature_importance(model, feature_names: list, top_n: int = 15) -> go.Figure:
    """Return a horizontal bar chart of the top N feature importances."""
    importances = model.feature_importances_
    feat_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=True)
        .tail(top_n)
    )
    fig = px.bar(
        feat_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Top {top_n} Feature Importances",
        color="Importance",
        color_continuous_scale="Viridis",
        template="plotly_dark",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        height=420,
    )
    return fig


# ─────────────────────────────────────────────
# Actual vs. Predicted chart
# ─────────────────────────────────────────────

def plot_predictions(y_test, y_pred, task: str, le_target=None) -> go.Figure:
    """Scatter plot of actual vs. predicted values (regression) or
    a bar chart of class-wise accuracy (classification)."""
    if task == "regression":
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=y_test.values,
                y=y_pred,
                mode="markers",
                marker=dict(color="#6c63ff", opacity=0.6, size=6),
                name="Predictions",
            )
        )
        # Perfect-fit diagonal
        mn = min(y_test.min(), y_pred.min())
        mx = max(y_test.max(), y_pred.max())
        fig.add_trace(
            go.Scatter(
                x=[mn, mx],
                y=[mn, mx],
                mode="lines",
                line=dict(color="#f72585", dash="dash"),
                name="Perfect Fit",
            )
        )
        fig.update_layout(
            title="Actual vs Predicted",
            xaxis_title="Actual",
            yaxis_title="Predicted",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
        )
    else:
        from sklearn.metrics import confusion_matrix
        import plotly.figure_factory as ff

        labels = le_target.classes_ if le_target else sorted(set(y_test))
        cm = confusion_matrix(y_test, y_pred)
        fig = ff.create_annotated_heatmap(
            z=cm,
            x=[str(l) for l in labels],
            y=[str(l) for l in labels],
            colorscale="Viridis",
        )
        fig.update_layout(
            title="Confusion Matrix",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
        )
    return fig


# ─────────────────────────────────────────────
# Time-series future forecasting
# ─────────────────────────────────────────────

def forecast_timeseries(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    periods: int = 30,
) -> go.Figure:
    """
    Simple trend-based forecast using LinearRegression on Unix timestamps.
    Plots historical data + forecast.
    """
    ts_df = df[[date_col, target_col]].dropna().copy()
    ts_df = ts_df.sort_values(date_col)
    ts_df["__ts"] = ts_df[date_col].astype(np.int64) // 10**9  # Unix seconds

    X = ts_df[["__ts"]].values
    y = ts_df[target_col].values

    model = LinearRegression()
    model.fit(X, y)

    # Generate future timestamps
    last_ts = ts_df["__ts"].iloc[-1]
    freq_secs = (last_ts - ts_df["__ts"].iloc[0]) / max(len(ts_df) - 1, 1)
    future_ts = np.array(
        [last_ts + freq_secs * i for i in range(1, periods + 1)]
    ).reshape(-1, 1)
    future_dates = pd.to_datetime(future_ts.flatten(), unit="s")
    future_preds = model.predict(future_ts)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts_df[date_col],
            y=ts_df[target_col],
            mode="lines",
            name="Historical",
            line=dict(color="#6c63ff"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_preds,
            mode="lines",
            name="Forecast",
            line=dict(color="#f72585", dash="dot"),
        )
    )
    fig.update_layout(
        title=f"{target_col} – {periods}-Step Forecast",
        xaxis_title=date_col,
        yaxis_title=target_col,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=420,
    )
    return fig
