"""
data_processing.py
------------------
Handles all data ingestion, type detection, preprocessing, and
summary statistics for the AI Analytics application.
"""

import pandas as pd
import numpy as np
import streamlit as st
from io import StringIO


# ─────────────────────────────────────────────
# Column-type detection
# ─────────────────────────────────────────────

def detect_column_types(df: pd.DataFrame) -> dict:
    """
    Inspect each column and classify it as:
      'datetime', 'numerical', or 'categorical'.

    Returns
    -------
    dict  {column_name: type_string}
    """
    col_types = {}
    for col in df.columns:
        # Skip columns that are already datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            col_types[col] = "datetime"
            continue

        # Try parsing as datetime
        if df[col].dtype == object:
            try:
                parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                # Accept if more than 80 % of non-null values parsed
                if parsed.notna().sum() / max(df[col].notna().sum(), 1) > 0.8:
                    col_types[col] = "datetime"
                    continue
            except Exception:
                pass

        if pd.api.types.is_numeric_dtype(df[col]):
            col_types[col] = "numerical"
        else:
            col_types[col] = "categorical"

    return col_types


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────

def preprocess_dataframe(df: pd.DataFrame, col_types: dict) -> pd.DataFrame:
    """
    Apply standard preprocessing steps:
      1. Remove duplicate rows.
      2. Convert detected datetime columns.
      3. Fill / drop missing values (mean for numerical, mode for categorical).

    Returns a cleaned copy of the DataFrame.
    """
    df = df.copy()

    # 1. Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    dropped_dupes = before - len(df)

    # 2. Convert datetime columns
    for col, ctype in col_types.items():
        if ctype == "datetime":
            df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")

    # 3. Handle missing values
    for col, ctype in col_types.items():
        if ctype == "numerical":
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mean())
        elif ctype == "categorical":
            if df[col].isnull().any():
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])
                else:
                    df[col] = df[col].fillna("Unknown")
        elif ctype == "datetime":
            # Drop rows where the datetime column couldn't be parsed
            df = df.dropna(subset=[col])

    return df


# ─────────────────────────────────────────────
# Summary helpers
# ─────────────────────────────────────────────

def build_schema_info(df: pd.DataFrame, col_types: dict) -> pd.DataFrame:
    """
    Return a summary DataFrame with column name, detected type,
    pandas dtype, null count, and unique value count.
    """
    records = []
    for col in df.columns:
        records.append(
            {
                "Column": col,
                "Detected Type": col_types.get(col, "unknown"),
                "Pandas dtype": str(df[col].dtype),
                "Null Count": int(df[col].isnull().sum()),
                "Unique Values": int(df[col].nunique()),
            }
        )
    return pd.DataFrame(records)


def build_summary_statistics(df: pd.DataFrame, col_types: dict) -> pd.DataFrame:
    """
    Return descriptive statistics for all numerical columns plus
    value-count summaries for top categorical columns.
    """
    num_cols = [c for c, t in col_types.items() if t == "numerical"]
    if num_cols:
        return df[num_cols].describe().T.reset_index().rename(columns={"index": "Column"})
    return pd.DataFrame({"Message": ["No numerical columns found."]})


def compute_kpis(df: pd.DataFrame, col_types: dict) -> list[dict]:
    """
    Auto-generate KPI cards for numerical columns:
      Total, Average, Min, Max.
    Returns a list of dicts ready for Streamlit metric display.
    """
    num_cols = [c for c, t in col_types.items() if t == "numerical"]
    kpis = []
    for col in num_cols[:6]:          # Cap at 6 KPIs to avoid crowding
        kpis.append(
            {
                "label": col,
                "total": round(df[col].sum(), 2),
                "average": round(df[col].mean(), 2),
                "min": round(df[col].min(), 2),
                "max": round(df[col].max(), 2),
            }
        )
    return kpis


def get_date_column(col_types: dict) -> str | None:
    """Return the first detected datetime column name, or None."""
    for col, ctype in col_types.items():
        if ctype == "datetime":
            return col
    return None


def get_categorical_columns(col_types: dict) -> list[str]:
    """Return all categorical column names."""
    return [c for c, t in col_types.items() if t == "categorical"]


def get_numerical_columns(col_types: dict) -> list[str]:
    """Return all numerical column names."""
    return [c for c, t in col_types.items() if t == "numerical"]


# ─────────────────────────────────────────────
# Caching wrapper
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_and_process(file_bytes: bytes, filename: str) -> tuple:
    """
    Cached entry point: read a CSV from bytes, detect types,
    and preprocess. Returns (raw_df, clean_df, col_types).
    """
    try:
        raw_df = pd.read_csv(StringIO(file_bytes.decode("utf-8")))
    except UnicodeDecodeError:
        raw_df = pd.read_csv(StringIO(file_bytes.decode("latin-1")))

    col_types = detect_column_types(raw_df)
    clean_df = preprocess_dataframe(raw_df.copy(), col_types)
    return raw_df, clean_df, col_types
