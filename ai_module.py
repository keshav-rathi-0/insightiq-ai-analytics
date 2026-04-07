"""
ai_module.py
------------
OpenAI-powered layer:
  - Auto-Insight Generator  (3-5 business insights from dataset summary)
  - Chat with Data          (NL → dataframe operations with short memory)
"""

import os
import json
import re
import textwrap

import pandas as pd
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

# ─────────────────────────────────────────────
# Client initialisation
# ─────────────────────────────────────────────

def _get_client() -> OpenAI | None:
    """Return an initialised OpenAI client or None if key is missing."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("your-openai"):
        return None
    return OpenAI(api_key=api_key)


# ─────────────────────────────────────────────
# Dataset summary builder (used as context)
# ─────────────────────────────────────────────

def _build_dataset_summary(df: pd.DataFrame, col_types: dict, max_rows: int = 5) -> str:
    """
    Create a compact text description of the dataset for the LLM.
    Keeps total tokens low while giving the model enough context.
    """
    lines = [
        f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns.",
        f"Columns: {', '.join(df.columns.tolist())}",
        "",
        "Column types:",
    ]
    for col, ctype in col_types.items():
        lines.append(f"  • {col} ({ctype})")

    lines.append("")
    lines.append("Numerical summary (first 6 numeric cols):")
    num_cols = [c for c, t in col_types.items() if t == "numerical"][:6]
    if num_cols:
        desc = df[num_cols].describe().round(2)
        lines.append(desc.to_string())

    lines.append("")
    lines.append(f"Sample rows (first {max_rows}):")
    lines.append(df.head(max_rows).to_string(index=False))

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Auto Insight Generator
# ─────────────────────────────────────────────

def generate_auto_insights(df: pd.DataFrame, col_types: dict) -> str:
    """
    Call OpenAI to generate 3-5 actionable business insights.
    Returns a formatted string.  Falls back to a heuristic summary
    if no API key is configured.
    """
    client = _get_client()

    # ── Heuristic fallback (no API key) ──────────────────────────────────
    if client is None:
        return _heuristic_insights(df, col_types)

    summary = _build_dataset_summary(df, col_types)
    prompt = textwrap.dedent(f"""
        You are a senior data analyst. Given the following dataset summary,
        generate exactly 3 to 5 concise, actionable business insights.
        Each insight should be one or two sentences.
        Number each insight (1., 2., …).
        Do not include code or markdown headers.

        Dataset Summary:
        {summary}
    """).strip()

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=600,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"⚠️ OpenAI error: {exc}\n\n{_heuristic_insights(df, col_types)}"


def _heuristic_insights(df: pd.DataFrame, col_types: dict) -> str:
    """Simple rule-based insights when no API key is provided."""
    num_cols = [c for c, t in col_types.items() if t == "numerical"]
    cat_cols = [c for c, t in col_types.items() if t == "categorical"]

    lines = ["**Auto-generated insights (no API key – heuristic mode):**\n"]
    idx = 1

    lines.append(
        f"{idx}. The dataset contains **{df.shape[0]:,} rows** and "
        f"**{df.shape[1]} columns**, with {len(num_cols)} numerical and "
        f"{len(cat_cols)} categorical features."
    )
    idx += 1

    for col in num_cols[:2]:
        lines.append(
            f"{idx}. **{col}** ranges from {df[col].min():.2f} to "
            f"{df[col].max():.2f} with a mean of {df[col].mean():.2f}."
        )
        idx += 1

    for col in cat_cols[:1]:
        top_val = df[col].value_counts().idxmax()
        share = df[col].value_counts(normalize=True).max() * 100
        lines.append(
            f"{idx}. The most common value in **{col}** is "
            f"'{top_val}' ({share:.1f}% of rows)."
        )
        idx += 1

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Chat with Data
# ─────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are a data analyst assistant.  The user has loaded a pandas DataFrame
    called `df`.  When the user asks a question about the data:

    1. Write a short Python expression or a sequence of pandas operations that
       answers the question (use `df` as the variable name).
    2. Wrap ONLY the executable code in a ```python ... ``` block.
    3. After the code block, give a short plain-English explanation of the answer
       based on what the code would produce.
    4. If the question is not data-related, answer conversationally.
    5. Never fabricate numbers.  Only reference columns that exist in the schema.

    The DataFrame schema will be provided at the start of every conversation.
""").strip()


def chat_with_data(
    user_query: str,
    df: pd.DataFrame,
    col_types: dict,
    history: list[dict],
) -> tuple[str, list[dict], str | None]:
    """
    Send the user query to the LLM, execute any returned code against df,
    and return (reply_text, updated_history, code_snippet | None).

    Parameters
    ----------
    user_query : str         The user's message.
    df         : DataFrame   The dataset to query.
    col_types  : dict        Column type map.
    history    : list        [{role, content}, …] – conversation memory.

    Returns
    -------
    reply_text : str         Full model response (text + code).
    history    : list        Updated history for next call.
    result_str : str | None  String output of executed code, if any.
    """
    client = _get_client()

    # ── Build schema context (only once per conversation) ───────────────
    schema_lines = ["DataFrame columns and types:"]
    for col, ctype in col_types.items():
        schema_lines.append(f"  • {col} ({ctype}, dtype={df[col].dtype})")
    schema_context = "\n".join(schema_lines)

    # If history is empty, inject schema as a system-level user message
    if not history:
        history = [
            {
                "role": "user",
                "content": f"[SCHEMA]\n{schema_context}\n[END SCHEMA]",
            },
            {
                "role": "assistant",
                "content": "Got it – I have noted the DataFrame schema and am ready to help.",
            },
        ]

    history.append({"role": "user", "content": user_query})

    if client is None:
        # Offline mode: attempt naive pandas execution
        reply = _offline_query(user_query, df)
        history.append({"role": "assistant", "content": reply})
        return reply, history, None

    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.3,
            max_tokens=800,
        )
        reply = response.choices[0].message.content.strip()
    except Exception as exc:
        reply = f"⚠️ OpenAI error: {exc}"
        history.append({"role": "assistant", "content": reply})
        return reply, history, None

    history.append({"role": "assistant", "content": reply})

    # ── Execute any code found in the reply ─────────────────────────────
    result_str = _execute_code_from_reply(reply, df)

    return reply, history, result_str


def _execute_code_from_reply(reply: str, df: pd.DataFrame) -> str | None:
    """
    Extract a ```python … ``` block from the LLM reply and execute it
    against `df`.  Returns a string representation of the result or None.
    """
    pattern = r"```python\s*(.*?)```"
    matches = re.findall(pattern, reply, re.DOTALL)
    if not matches:
        return None

    code = matches[0].strip()
    local_ns = {"df": df, "pd": pd}
    try:
        exec(code, {}, local_ns)  # noqa: S102
        # Try to get the last expression value
        lines = [l for l in code.split("\n") if l.strip()]
        if lines:
            last_line = lines[-1]
            try:
                result = eval(last_line, {}, local_ns)  # noqa: S307
                if isinstance(result, pd.DataFrame):
                    return result.to_string()
                elif isinstance(result, pd.Series):
                    return result.to_string()
                else:
                    return str(result)
            except Exception:
                pass
        return None
    except Exception as exc:
        return f"Code execution error: {exc}"


def _offline_query(query: str, df: pd.DataFrame) -> str:
    """Very simple keyword-based offline fallback."""
    q = query.lower()
    if "shape" in q or "size" in q or "how many" in q:
        return f"The dataset has **{df.shape[0]:,} rows** and **{df.shape[1]} columns**."
    if "columns" in q or "column" in q:
        return "Columns: " + ", ".join(f"`{c}`" for c in df.columns)
    if "missing" in q or "null" in q or "nan" in q:
        nulls = df.isnull().sum()
        nulls = nulls[nulls > 0]
        if nulls.empty:
            return "✅ No missing values found in the dataset."
        return "Columns with missing values:\n" + nulls.to_string()
    if "mean" in q or "average" in q:
        num_df = df.select_dtypes(include="number")
        return "Column means:\n" + num_df.mean().round(2).to_string()
    return (
        "⚠️ No OpenAI API key configured. "
        "I can answer basic questions – try asking about 'shape', 'columns', or 'missing values'."
    )
