"""
app.py
------
Main entry point for the AI-powered Analytics Dashboard.
Run with:  streamlit run app.py
"""

import os
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from ai_module import chat_with_data, generate_auto_insights
from data_processing import (
    build_schema_info,
    build_summary_statistics,
    compute_kpis,
    get_categorical_columns,
    get_date_column,
    get_numerical_columns,
    load_and_process,
)
from model import (
    forecast_timeseries,
    plot_feature_importance,
    plot_predictions,
    prepare_features,
    train_model,
)

warnings.filterwarnings("ignore")
load_dotenv(override=True)

# ═══════════════════════════════════════════════
# Page Configuration
# ═══════════════════════════════════════════════

st.set_page_config(
    page_title="AI Analytics Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════
# Custom CSS – refined dark editorial theme
# ═══════════════════════════════════════════════

st.markdown(
    """
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&display=swap');

    /* ── CSS Variables ── */
    :root {
        --bg-primary: #0C0C10;
        --bg-secondary: #111116;
        --bg-card: #16161C;
        --bg-card-hover: #1C1C24;
        --bg-sidebar: #0E0E13;
        --border: rgba(255,255,255,0.06);
        --border-accent: rgba(99,179,237,0.25);
        --accent: #63B3ED;
        --accent-warm: #F6AD55;
        --accent-green: #68D391;
        --accent-red: #FC8181;
        --text-primary: #E8E8F0;
        --text-secondary: #8B8BA0;
        --text-muted: #555568;
        --font-sans: 'DM Sans', sans-serif;
        --font-display: 'Syne', sans-serif;
        --font-mono: 'DM Mono', monospace;
        --radius-sm: 8px;
        --radius-md: 12px;
        --radius-lg: 18px;
        --shadow-sm: 0 1px 3px rgba(0,0,0,0.4);
        --shadow-md: 0 4px 16px rgba(0,0,0,0.5);
        --shadow-lg: 0 8px 32px rgba(0,0,0,0.6);
        --transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }

    /* ── Base Reset ── */
    html, body, [class*="css"], .stApp {
        font-family: var(--font-sans) !important;
        background-color: var(--bg-primary) !important;
        color: var(--text-primary);
    }

    /* ── App Background ── */
    .stApp {
        background: var(--bg-primary) !important;
    }
    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background:
            radial-gradient(ellipse 80% 40% at 20% -10%, rgba(99,179,237,0.04) 0%, transparent 60%),
            radial-gradient(ellipse 60% 30% at 80% 100%, rgba(246,173,85,0.03) 0%, transparent 60%);
        pointer-events: none;
        z-index: 0;
    }

    /* ── Sidebar ── */
    /* ── Persistent Sidebar ── */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
    [data-testid="stSidebar"] {
        background: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border) !important;
        transform: none !important;
        visibility: visible !important;
        position: relative !important;
        display: block !important;
        min-width: 16rem !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0 !important;
    }
    [data-testid="stSidebar"] .block-container {
        padding: 0 !important;
    }

    /* ── Sidebar Nav Buttons ── */
    div[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: transparent;
        border: none;
        border-radius: 0;
        color: var(--text-secondary);
        padding: 0.75rem 1.5rem;
        margin: 0;
        font-family: var(--font-sans);
        font-size: 0.875rem;
        font-weight: 500;
        text-align: left;
        letter-spacing: 0.01em;
        transition: var(--transition);
        border-left: 2px solid transparent;
        cursor: pointer;
    }
    div[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(99,179,237,0.06);
        color: var(--text-primary);
        border-left-color: rgba(99,179,237,0.4);
    }
    div[data-testid="stSidebar"] .stButton > button:focus {
        box-shadow: none;
        outline: none;
    }

    /* ── Nav Active State via custom class workaround ── */
    div[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: rgba(99,179,237,0.08) !important;
        color: var(--accent) !important;
        border-left-color: var(--accent) !important;
        font-weight: 600 !important;
    }

    /* ── Main Block ── */
    .block-container {
        padding: 2rem 2.5rem 4rem !important;
        max-width: 1380px;
    }

    /* ── Section Header ── */
    .section-header {
        font-family: var(--font-display);
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin-bottom: 0.25rem;
    }
    .section-subheader {
        font-size: 0.875rem;
        color: var(--text-secondary);
        margin-bottom: 2rem;
        font-weight: 400;
        line-height: 1.5;
    }
    .section-divider {
        height: 1px;
        background: var(--border);
        margin: 2rem 0;
    }

    /* ── Page Breadcrumb ── */
    .page-breadcrumb {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.75rem;
        color: var(--text-muted);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 1.25rem;
    }
    .page-breadcrumb span { color: var(--accent); }

    /* ── KPI Card ── */
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 1.25rem 1.5rem;
        transition: var(--transition);
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, var(--accent) 0%, transparent 100%);
        opacity: 0;
        transition: var(--transition);
    }
    .kpi-card:hover {
        background: var(--bg-card-hover);
        border-color: rgba(99,179,237,0.15);
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
    }
    .kpi-card:hover::before { opacity: 1; }
    .kpi-title {
        font-size: 0.7rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .kpi-value {
        font-family: var(--font-display);
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: var(--text-secondary);
        font-family: var(--font-mono);
    }

    /* ── Insight Card ── */
    .insight-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 1rem 1.25rem;
        margin-bottom: 0.65rem;
        font-size: 0.9rem;
        color: var(--text-primary);
        line-height: 1.65;
        transition: var(--transition);
        position: relative;
        padding-left: 1.5rem;
    }
    .insight-card::before {
        content: '';
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 3px;
        background: var(--accent);
        border-radius: 0 0 0 var(--radius-md);
        opacity: 0.6;
    }
    .insight-card:hover {
        border-color: rgba(99,179,237,0.15);
        background: var(--bg-card-hover);
    }

    /* ── Chat Bubbles ── */
    .chat-wrapper {
        display: flex;
        flex-direction: column;
        gap: 0.75rem;
        padding: 1rem 0;
    }
    .chat-row-user {
        display: flex;
        justify-content: flex-end;
        align-items: flex-end;
        gap: 0.5rem;
    }
    .chat-row-assistant {
        display: flex;
        justify-content: flex-start;
        align-items: flex-end;
        gap: 0.5rem;
    }
    .chat-avatar {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.75rem;
        flex-shrink: 0;
    }
    .chat-avatar-user {
        background: rgba(99,179,237,0.15);
        border: 1px solid rgba(99,179,237,0.2);
        color: var(--accent);
    }
    .chat-avatar-ai {
        background: rgba(246,173,85,0.1);
        border: 1px solid rgba(246,173,85,0.2);
        color: var(--accent-warm);
    }
    .chat-bubble {
        max-width: 75%;
        padding: 0.75rem 1rem;
        font-size: 0.875rem;
        line-height: 1.6;
        border-radius: var(--radius-md);
    }
    .chat-user {
        background: rgba(99,179,237,0.1);
        border: 1px solid rgba(99,179,237,0.15);
        color: var(--text-primary);
        border-bottom-right-radius: 4px;
    }
    .chat-assistant {
        background: var(--bg-card);
        border: 1px solid var(--border);
        color: var(--text-primary);
        border-bottom-left-radius: 4px;
    }

    /* ── Streamlit Metric Override ── */
    [data-testid="stMetric"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        padding: 1rem 1.25rem !important;
        transition: var(--transition);
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(99,179,237,0.15) !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.7rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted) !important;
    }
    [data-testid="stMetricValue"] {
        font-family: var(--font-display) !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: var(--text-primary) !important;
    }

    /* ── File Uploader ── */
    [data-testid="stFileUploader"] {
        border: 1.5px dashed rgba(99,179,237,0.25) !important;
        border-radius: var(--radius-lg) !important;
        background: rgba(99,179,237,0.02) !important;
        transition: var(--transition);
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(99,179,237,0.45) !important;
        background: rgba(99,179,237,0.04) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 4px;
        width: fit-content;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-secondary) !important;
        padding: 0.45rem 1.1rem !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        font-family: var(--font-sans) !important;
        transition: var(--transition);
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary) !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99,179,237,0.12) !important;
        color: var(--accent) !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        font-family: var(--font-sans) !important;
        font-weight: 500 !important;
        font-size: 0.875rem !important;
        border-radius: var(--radius-sm) !important;
        transition: var(--transition) !important;
        cursor: pointer;
    }
    .stButton > button[kind="primary"] {
        background: var(--accent) !important;
        color: #0C0C10 !important;
        border: none !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #90CDF4 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(99,179,237,0.3) !important;
    }
    .stButton > button[kind="secondary"] {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: rgba(99,179,237,0.3) !important;
        color: var(--text-primary) !important;
        background: rgba(99,179,237,0.05) !important;
    }

    /* ── Select / Input Fields ── */
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-sans) !important;
    }
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-sans) !important;
    }
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus {
        border-color: rgba(99,179,237,0.4) !important;
        box-shadow: 0 0 0 3px rgba(99,179,237,0.08) !important;
    }

    /* ── Slider ── */
    [data-testid="stSlider"] > div > div > div {
        background: rgba(99,179,237,0.2) !important;
    }
    [data-testid="stSlider"] > div > div > div > div {
        background: var(--accent) !important;
    }

    /* ── Radio ── */
    .stRadio > div {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-sm);
        padding: 0.3rem 0.5rem;
        gap: 0.25rem;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        font-family: var(--font-sans) !important;
        font-size: 0.875rem !important;
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
        padding: 0.65rem 1rem !important;
    }
    .streamlit-expanderHeader:hover {
        color: var(--text-primary) !important;
        border-color: rgba(99,179,237,0.2) !important;
    }
    .streamlit-expanderContent {
        border: 1px solid var(--border) !important;
        border-top: none !important;
        border-radius: 0 0 var(--radius-sm) var(--radius-sm) !important;
        background: var(--bg-secondary) !important;
        padding: 1rem !important;
    }

    /* ── Alerts ── */
    .stAlert {
        border-radius: var(--radius-md) !important;
        border: 1px solid !important;
        font-family: var(--font-sans) !important;
        font-size: 0.875rem !important;
    }
    [data-testid="stInfo"] {
        background: rgba(99,179,237,0.06) !important;
        border-color: rgba(99,179,237,0.2) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stSuccess"] {
        background: rgba(104,211,145,0.06) !important;
        border-color: rgba(104,211,145,0.2) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stWarning"] {
        background: rgba(246,173,85,0.06) !important;
        border-color: rgba(246,173,85,0.2) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stError"] {
        background: rgba(252,129,129,0.06) !important;
        border-color: rgba(252,129,129,0.2) !important;
        color: var(--text-primary) !important;
    }

    /* ── DataFrames ── */
    [data-testid="stDataFrame"] {
        border-radius: var(--radius-md) !important;
        border: 1px solid var(--border) !important;
        overflow: hidden;
    }
    [data-testid="stDataFrame"] > div {
        border-radius: var(--radius-md) !important;
    }

    /* ── Spinner ── */
    .stSpinner > div > div {
        border-top-color: var(--accent) !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99,179,237,0.2); }

    /* ── HR ── */
    hr { border: none; border-top: 1px solid var(--border) !important; margin: 1.5rem 0; }

    /* ── Headings ── */
    h1, h2, h3, h4 {
        font-family: var(--font-display) !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.01em;
    }
    h4 { font-size: 1rem !important; font-weight: 600 !important; }

    /* ── Status Badge ── */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 0.25rem 0.65rem;
        border-radius: 100px;
    }
    .badge-blue {
        background: rgba(99,179,237,0.1);
        color: var(--accent);
        border: 1px solid rgba(99,179,237,0.2);
    }
    .badge-green {
        background: rgba(104,211,145,0.1);
        color: var(--accent-green);
        border: 1px solid rgba(104,211,145,0.2);
    }

    /* ── Row Count Display ── */
    .row-count {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.8rem;
        color: var(--text-secondary);
        font-family: var(--font-mono);
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.35rem 0.75rem;
        margin-bottom: 1.25rem;
    }

    /* ── Chart Section Label ── */
    .chart-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin-bottom: 0.5rem;
    }
    .chart-title {
        font-family: var(--font-display);
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 1rem;
        letter-spacing: -0.01em;
    }

    /* ── Landing Page Card ── */
    .landing-feature {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 1.25rem;
        transition: var(--transition);
    }
    .landing-feature:hover {
        border-color: rgba(99,179,237,0.15);
        background: var(--bg-card-hover);
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
    }
    .landing-feature-icon {
        font-size: 1.4rem;
        margin-bottom: 0.6rem;
    }
    .landing-feature-title {
        font-weight: 600;
        font-size: 0.9rem;
        color: var(--text-primary);
        margin-bottom: 0.3rem;
    }
    .landing-feature-desc {
        font-size: 0.8rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    /* ── Upload Zone ── */
    .upload-zone {
        text-align: center;
        padding: 3.5rem 2rem;
    }
    .upload-icon {
        font-size: 2.5rem;
        margin-bottom: 0.75rem;
        opacity: 0.6;
    }
    .upload-title {
        font-family: var(--font-display);
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.4rem;
    }
    .upload-desc {
        font-size: 0.85rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    /* ── Sidebar Logo ── */
    .sidebar-logo {
        padding: 1.5rem 1.5rem 1.25rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 0.5rem;
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
    }
    .sidebar-logo-mark {
        font-size: 1.8rem;
        color: var(--accent);
        margin-bottom: 0.2rem;
    }
    .sidebar-logo-name {
        font-family: var(--font-display);
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: normal;
    }
    .sidebar-logo-tag {
        font-size: 0.75rem;
        color: var(--text-secondary);
        font-weight: 500;
        line-height: 1.5;
    }
    .sidebar-section-label {
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-muted);
        padding: 0.75rem 1.5rem 0.25rem;
    }
    .sidebar-footer {
        padding: 1rem 1.5rem;
        border-top: 1px solid var(--border);
        font-size: 0.7rem;
        color: var(--text-muted);
    }

    /* ── Chat Input Area ── */
    .chat-input-area {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.25rem;
        transition: var(--transition);
    }
    .chat-input-area:focus-within {
        border-color: rgba(99,179,237,0.3);
        box-shadow: 0 0 0 3px rgba(99,179,237,0.06);
    }

    /* ── Section Separator with Label ── */
    .sep-with-label {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 2rem 0 1.5rem;
    }
    .sep-with-label::before,
    .sep-with-label::after {
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border);
    }
    .sep-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-muted);
        white-space: nowrap;
    }

    /* ── Hide Streamlit Branding ── */
    #MainMenu, footer, header { visibility: hidden !important; }

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .kpi-card, .insight-card, .landing-feature {
        animation: fadeInUp 0.3s ease both;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════
# Session-state initialisation
# ═══════════════════════════════════════════════

defaults = {
    "page": "Upload Data",
    "raw_df": None,
    "clean_df": None,
    "col_types": None,
    "chat_history": [],
    "insights_text": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ═══════════════════════════════════════════════
# Sidebar Navigation
# ═══════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        """
        <div class='sidebar-logo'>
            <div class='sidebar-logo-mark'>⬡</div>
            <div class='sidebar-logo-name'>InsightIQ</div>
            <div class='sidebar-logo-tag'>AI-powered conversational analytics platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='sidebar-section-label'>Navigation</div>", unsafe_allow_html=True)

    pages = ["Upload Data", "Dashboard", "ML Predictions", "AI Insights"]
    icons = ["↑", "◈", "◆", "✦"]
    page_icons_unicode = ["📁", "📊", "🤖", "💡"]

    for icon, page in zip(page_icons_unicode, pages):
        active = st.session_state.page == page
        label = f"{icon}  {page}"
        btn_type = "primary" if active else "secondary"
        if st.button(label, key=f"nav_{page}", type=btn_type, use_container_width=True):
            st.session_state.page = page
            st.rerun()

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    with st.expander("⚙  Settings"):
        api_key_input = st.text_input(
            "OpenAI API Key",
            value=os.getenv("OPENAI_API_KEY", ""),
            type="password",
            help="Leave blank to use .env file",
        )
        if api_key_input:
            os.environ["OPENAI_API_KEY"] = api_key_input

    st.markdown(
        "<div class='sidebar-footer'>© 2025 InsightIQ · v1.0</div>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════

def _section(title: str, subtitle: str = "", breadcrumb: str = "") -> None:
    if breadcrumb:
        st.markdown(
            f"<div class='page-breadcrumb'>Analytics Platform &nbsp;/&nbsp; <span>{breadcrumb}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown(f"<div class='section-header'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-subheader'>{subtitle}</div>", unsafe_allow_html=True)


def _chart_header(label: str, title: str) -> None:
    st.markdown(
        f"<div class='chart-label'>{label}</div><div class='chart-title'>{title}</div>",
        unsafe_allow_html=True,
    )


def _sep(label: str = "") -> None:
    if label:
        st.markdown(
            f"<div class='sep-with-label'><span class='sep-label'>{label}</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)


# Plotly base layout
_PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#8B8BA0", size=11),
    title_font=dict(family="Syne, sans-serif", size=14, color="#E8E8F0"),
    legend=dict(
        bgcolor="rgba(22,22,28,0.8)",
        bordercolor="rgba(255,255,255,0.06)",
        borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        linecolor="rgba(255,255,255,0.06)",
        tickfont=dict(size=10),
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        linecolor="rgba(255,255,255,0.06)",
        tickfont=dict(size=10),
    ),
    margin=dict(l=8, r=8, t=40, b=8),
)

_ACCENT = "#63B3ED"
_ACCENT2 = "#F6AD55"
_PALETTE = ["#63B3ED", "#F6AD55", "#68D391", "#FC8181", "#B794F4", "#76E4F7", "#FBB6CE"]


def _apply_layout(fig, height=380):
    fig.update_layout(**_PLOTLY_LAYOUT, height=height)
    return fig


def _kpi_row(kpis: list[dict]) -> None:
    cols = st.columns(min(len(kpis), 4))
    for idx, kpi in enumerate(kpis):
        with cols[idx % 4]:
            st.markdown(
                f"""
                <div class='kpi-card'>
                    <div class='kpi-title'>{kpi['label']}</div>
                    <div class='kpi-value'>{kpi['total']:,}</div>
                    <div class='kpi-sub'>avg {kpi['average']:,} · max {kpi['max']:,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _require_data() -> bool:
    if st.session_state.clean_df is None:
        st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
        st.info("No dataset loaded. Please upload a CSV file on the **Upload Data** page first.")
        if st.button("→  Go to Upload", key="go_upload"):
            st.session_state.page = "Upload Data"
            st.rerun()
        return False
    return True


# ═══════════════════════════════════════════════
# PAGE: Upload Data
# ═══════════════════════════════════════════════

def page_upload():
    _section(
        "Upload Your Dataset",
        "Drop a CSV file to unlock the full analytics suite — charts, ML, and AI chat.",
        "Upload",
    )

    uploaded_file = st.file_uploader(
        "Drop your CSV here or click to browse",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        with st.spinner("Processing your dataset…"):
            raw_df, clean_df, col_types = load_and_process(
                uploaded_file.read(), uploaded_file.name
            )
        st.session_state.raw_df = raw_df
        st.session_state.clean_df = clean_df
        st.session_state.col_types = col_types
        st.session_state.chat_history = []
        st.session_state.insights_text = None

        st.success(f"**{uploaded_file.name}** loaded successfully.")
        _sep()

        tab1, tab2, tab3 = st.tabs(["Preview", "Schema", "Statistics"])

        with tab1:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Rows", f"{clean_df.shape[0]:,}")
            c2.metric("Total Columns", clean_df.shape[1])
            c3.metric("Rows Removed", raw_df.shape[0] - clean_df.shape[0])
            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
            st.dataframe(clean_df.head(50), use_container_width=True)

        with tab2:
            schema_df = build_schema_info(clean_df, col_types)
            st.dataframe(schema_df, use_container_width=True)

        with tab3:
            stats_df = build_summary_statistics(clean_df, col_types)
            st.dataframe(stats_df, use_container_width=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.info("Navigate to **Dashboard** to explore visualisations, or **ML Predictions** to train a model.")

    else:
        st.markdown(
            """
            <div class='upload-zone'>
                <div class='upload-icon'>◈</div>
                <div class='upload-title'>No dataset loaded</div>
                <div class='upload-desc'>
                    Upload a CSV file to begin your analysis.<br>
                    Sales data, user logs, financial records, and more — all supported.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _sep("What you'll get")

        f1, f2, f3, f4 = st.columns(4)
        features = [
            ("◈", "Smart Detection", "Auto-detects dates, numbers, and categories in your data."),
            ("◆", "Clean & Ready", "Handles nulls and duplicates so you don't have to."),
            ("⬡", "ML Models", "Trains classification or regression models automatically."),
            ("✦", "AI Chat", "Ask plain-English questions about your dataset."),
        ]
        for col, (icon, title, desc) in zip([f1, f2, f3, f4], features):
            with col:
                st.markdown(
                    f"""
                    <div class='landing-feature'>
                        <div class='landing-feature-icon'>{icon}</div>
                        <div class='landing-feature-title'>{title}</div>
                        <div class='landing-feature-desc'>{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ═══════════════════════════════════════════════
# PAGE: Dashboard
# ═══════════════════════════════════════════════

def page_dashboard():
    if not _require_data():
        return

    df = st.session_state.clean_df
    col_types = st.session_state.col_types

    date_col = get_date_column(col_types)
    cat_cols = get_categorical_columns(col_types)
    num_cols = get_numerical_columns(col_types)

    _section(
        "Analytics Dashboard",
        "Interactive charts and KPIs generated automatically from your data.",
        "Dashboard",
    )

    # ── Sidebar filters ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("<div class='sidebar-section-label'>Filters</div>", unsafe_allow_html=True)

        filtered_df = df.copy()
        if date_col:
            min_date = df[date_col].min().date()
            max_date = df[date_col].max().date()
            date_range = st.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="dash_date_range",
            )
            if len(date_range) == 2:
                start, end = date_range
                mask = (df[date_col].dt.date >= start) & (df[date_col].dt.date <= end)
                filtered_df = df[mask]

        for cat in cat_cols[:2]:
            options = ["All"] + sorted(df[cat].dropna().unique().tolist())
            selected = st.selectbox(f"Filter by {cat}", options, key=f"dash_cat_{cat}")
            if selected != "All":
                filtered_df = filtered_df[filtered_df[cat] == selected]

    st.markdown(
        f"<div class='row-count'>◈ &nbsp; Showing <strong>{len(filtered_df):,}</strong> of <strong>{len(df):,}</strong> rows</div>",
        unsafe_allow_html=True,
    )

    # ── KPI row ──────────────────────────────────────────────────────────
    kpis = compute_kpis(filtered_df, col_types)
    if kpis:
        _kpi_row(kpis)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Time-series trend ────────────────────────────────────────────────
    if date_col and num_cols:
        _sep("Time Series")
        ctrl1, ctrl2 = st.columns([3, 1])
        with ctrl1:
            ts_col = st.selectbox("Metric", num_cols, key="ts_metric")
        with ctrl2:
            freq = st.radio(
                "Frequency",
                ["D", "W", "M"],
                format_func=lambda x: {"D": "Daily", "W": "Weekly", "M": "Monthly"}[x],
                horizontal=True,
                key="ts_freq",
            )

        ts_df = (
            filtered_df.set_index(date_col)[ts_col]
            .resample(freq)
            .mean()
            .dropna()
            .reset_index()
        )
        fig_ts = px.area(
            ts_df,
            x=date_col,
            y=ts_col,
            template="plotly_dark",
            color_discrete_sequence=[_ACCENT],
        )
        fig_ts.update_traces(
            fill="tozeroy",
            line=dict(width=2, color=_ACCENT),
            fillcolor=f"rgba(99,179,237,0.08)",
        )
        _apply_layout(fig_ts, height=340)
        freq_label = {'D':'Daily', 'W':'Weekly', 'M':'Monthly'}[freq]
        fig_ts.update_layout(
            title=f"{ts_col} · {freq_label} Average",
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    # ── Two-column chart row ─────────────────────────────────────────────
    if cat_cols and num_cols:
        _sep("Distribution")
        col_a, col_b = st.columns(2)

        with col_a:
            cat_pick = st.selectbox("Categorical column", cat_cols, key="cat_pick")
            vc = filtered_df[cat_pick].value_counts().head(12).reset_index()
            vc.columns = [cat_pick, "count"]
            fig_bar = px.bar(
                vc,
                x=cat_pick,
                y="count",
                template="plotly_dark",
                color="count",
                color_continuous_scale=[[0, "rgba(99,179,237,0.2)"], [1, _ACCENT]],
            )
            fig_bar.update_layout(
                coloraxis_showscale=False,
                title=f"{cat_pick} · Value Counts",
            )
            _apply_layout(fig_bar, height=360)
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            cat_grp = st.selectbox("Group by", cat_cols, key="cat_grp")
            num_agg = st.selectbox("Metric", num_cols, key="num_agg")
            grp_df = (
                filtered_df.groupby(cat_grp)[num_agg]
                .mean()
                .sort_values(ascending=False)
                .head(12)
                .reset_index()
            )
            fig_grp = px.bar(
                grp_df,
                x=num_agg,
                y=cat_grp,
                orientation="h",
                template="plotly_dark",
                color=num_agg,
                color_continuous_scale=[[0, "rgba(246,173,85,0.2)"], [1, _ACCENT2]],
            )
            fig_grp.update_layout(
                coloraxis_showscale=False,
                title=f"Avg {num_agg} by {cat_grp}",
            )
            _apply_layout(fig_grp, height=360)
            st.plotly_chart(fig_grp, use_container_width=True)

    # ── Correlation heatmap ──────────────────────────────────────────────
    if len(num_cols) >= 2:
        _sep("Correlation")
        corr = filtered_df[num_cols].corr()
        fig_heat = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=[
                [0, "#FC8181"],
                [0.5, "rgba(22,22,28,0.8)"],
                [1, _ACCENT],
            ],
            template="plotly_dark",
        )
        fig_heat.update_layout(title="Feature Correlation Matrix")
        _apply_layout(fig_heat, height=420)
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Distribution plots ───────────────────────────────────────────────
    if num_cols:
        _sep("Distributions")
        dist_col = st.selectbox("Column", num_cols, key="dist_col")
        fig_hist = px.histogram(
            filtered_df,
            x=dist_col,
            nbins=40,
            template="plotly_dark",
            color_discrete_sequence=[_ACCENT2],
            marginal="box",
        )
        fig_hist.update_layout(title=f"Distribution · {dist_col}")
        _apply_layout(fig_hist, height=360)
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Scatter explorer ─────────────────────────────────────────────────
    if len(num_cols) >= 2:
        _sep("Scatter Explorer")
        sc1, sc2, sc3 = st.columns(3)
        x_col = sc1.selectbox("X axis", num_cols, key="sc_x")
        y_col = sc2.selectbox("Y axis", num_cols, index=min(1, len(num_cols) - 1), key="sc_y")
        color_col = sc3.selectbox("Color by", ["—"] + cat_cols, key="sc_color")

        fig_sc = px.scatter(
            filtered_df,
            x=x_col,
            y=y_col,
            color=None if color_col == "—" else color_col,
            template="plotly_dark",
            opacity=0.6,
            trendline="ols" if len(filtered_df) < 5000 else None,
            color_discrete_sequence=_PALETTE,
        )
        fig_sc.update_traces(marker=dict(size=5))
        fig_sc.update_layout(title=f"{x_col} vs {y_col}")
        _apply_layout(fig_sc, height=400)
        st.plotly_chart(fig_sc, use_container_width=True)


# ═══════════════════════════════════════════════
# PAGE: ML Predictions
# ═══════════════════════════════════════════════

def page_ml():
    if not _require_data():
        return

    df = st.session_state.clean_df
    col_types = st.session_state.col_types
    date_col = get_date_column(col_types)
    num_cols = get_numerical_columns(col_types)
    cat_cols = get_categorical_columns(col_types)

    _section(
        "ML Predictions",
        "Automatic model selection, training, and evaluation.",
        "ML Predictions",
    )

    # ── Target selection ─────────────────────────────────────────────────
    eligible_targets = num_cols + cat_cols
    if not eligible_targets:
        st.warning("No suitable target columns found.")
        return

    cfg1, cfg2 = st.columns([3, 1])
    with cfg1:
        target_col = st.selectbox(
            "Target column to predict",
            eligible_targets,
            key="ml_target",
        )
    with cfg2:
        test_size = st.slider("Test set (%)", 10, 40, 20, key="ml_test_size") / 100

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if st.button("Train Model →", key="ml_train_btn", type="primary"):
        with st.spinner("Preparing features and training…"):
            try:
                X, y, feature_names, le_target, task = prepare_features(
                    df, target_col, col_types
                )

                if len(X) < 20:
                    st.error("Need at least 20 rows to train a model.")
                    return

                model, X_train, X_test, y_train, y_test, metrics = train_model(
                    X, y, task, test_size=test_size
                )
                y_pred = model.predict(X_test)

                st.session_state["ml_model"] = model
                st.session_state["ml_task"] = task
                st.session_state["ml_metrics"] = metrics
                st.session_state["ml_feature_names"] = feature_names
                st.session_state["ml_X_test"] = X_test
                st.session_state["ml_y_test"] = y_test
                st.session_state["ml_y_pred"] = y_pred
                st.session_state["ml_le_target"] = le_target
                st.session_state["ml_target_col"] = target_col

            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return

    # ── Display results if model is trained ──────────────────────────────
    if "ml_model" not in st.session_state:
        st.info("Select a target column and click **Train Model** to begin.")
        return

    metrics = st.session_state["ml_metrics"]
    task = st.session_state["ml_task"]
    feature_names = st.session_state["ml_feature_names"]
    model = st.session_state["ml_model"]
    X_test = st.session_state["ml_X_test"]
    y_test = st.session_state["ml_y_test"]
    y_pred = st.session_state["ml_y_pred"]
    le_target = st.session_state["ml_le_target"]
    _target_col = st.session_state["ml_target_col"]

    st.success(f"Model trained · Task: **{task.capitalize()}**")

    # ── Metrics ──────────────────────────────────────────────────────────
    _sep("Model Performance")
    metric_cols = st.columns(len(metrics))
    for col, (k, v) in zip(metric_cols, metrics.items()):
        if k != "Task":
            col.metric(k, v)

    # ── Feature importance + Predictions side by side ────────────────────
    _sep("Results")
    left, right = st.columns(2)
    with left:
        fig_fi = plot_feature_importance(model, feature_names)
        fig_fi.update_layout(title="Feature Importance")
        _apply_layout(fig_fi, height=380)
        st.plotly_chart(fig_fi, use_container_width=True)

    with right:
        fig_pred = plot_predictions(y_test, y_pred, task, le_target)
        fig_pred.update_layout(title="Predictions vs Actual")
        _apply_layout(fig_pred, height=380)
        st.plotly_chart(fig_pred, use_container_width=True)

    # ── Time-series forecast ─────────────────────────────────────────────
    if date_col and task == "regression" and _target_col in num_cols:
        _sep("Forecast")
        periods = st.slider("Forecast periods", 7, 365, 30, key="fc_periods")
        with st.spinner("Generating forecast…"):
            try:
                fig_fc = forecast_timeseries(df, date_col, _target_col, periods)
                fig_fc.update_layout(title=f"{_target_col} · Future Forecast")
                _apply_layout(fig_fc, height=380)
                st.plotly_chart(fig_fc, use_container_width=True)
            except Exception as exc:
                st.warning(f"Forecast error: {exc}")

    # ── Manual prediction form ────────────────────────────────────────────
    _sep("Manual Prediction")
    with st.expander("Enter custom values to predict"):
        input_vals = {}
        fn_cols = st.columns(min(len(feature_names), 4))
        for i, feat in enumerate(feature_names):
            col_widget = fn_cols[i % 4]
            default_val = float(X_test[feat].mean()) if feat in X_test.columns else 0.0
            input_vals[feat] = col_widget.number_input(
                feat, value=round(default_val, 4), key=f"pred_input_{feat}"
            )
        if st.button("Predict →", key="ml_manual_predict", type="primary"):
            input_df = pd.DataFrame([input_vals])
            pred = model.predict(input_df)[0]
            if task == "classification" and le_target is not None:
                pred = le_target.inverse_transform([int(pred)])[0]
            st.success(f"Predicted **{_target_col}**: {pred}")


# ═══════════════════════════════════════════════
# PAGE: AI Insights
# ═══════════════════════════════════════════════

def page_ai():
    if not _require_data():
        return

    df = st.session_state.clean_df
    col_types = st.session_state.col_types

    _section(
        "AI Insights",
        "Natural language analysis powered by OpenAI GPT.",
        "AI Insights",
    )

    tab_insights, tab_chat = st.tabs(["Auto Insights", "Chat with Data"])

    # ── Auto Insights ────────────────────────────────────────────────────
    with tab_insights:
        st.markdown(
            "<div style='color:var(--text-secondary);font-size:0.875rem;margin-bottom:1.25rem;'>"
            "Click below to generate AI-powered insights from your dataset."
            "</div>",
            unsafe_allow_html=True,
        )

        if st.button("✦  Generate Insights", key="gen_insights_btn", type="primary"):
            with st.spinner("Analysing your data…"):
                insights_text = generate_auto_insights(df, col_types)
            st.session_state.insights_text = insights_text

        if st.session_state.insights_text:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            lines = st.session_state.insights_text.strip().split("\n")
            for line in lines:
                line = line.strip()
                if line:
                    st.markdown(
                        f"<div class='insight-card'>{line}</div>",
                        unsafe_allow_html=True,
                    )

    # ── Chat with Data ───────────────────────────────────────────────────
    with tab_chat:
        st.markdown(
            "<div style='color:var(--text-secondary);font-size:0.875rem;margin-bottom:1.25rem;'>"
            "Ask questions in plain English. The AI will query your DataFrame and respond."
            "</div>",
            unsafe_allow_html=True,
        )

        # Render conversation history
        st.markdown("<div class='chat-wrapper'>", unsafe_allow_html=True)
        for msg in st.session_state.chat_history:
            role = msg["role"]
            if "[SCHEMA]" in msg["content"]:
                continue
            if msg["content"] == "Got it – I have noted the DataFrame schema and am ready to help.":
                continue

            if role == "user":
                st.markdown(
                    f"""
                    <div class='chat-row-user'>
                        <div class='chat-bubble chat-user'>{msg['content']}</div>
                        <div class='chat-avatar chat-avatar-user'>you</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class='chat-row-assistant'>
                        <div class='chat-avatar chat-avatar-ai'>ai</div>
                        <div class='chat-bubble chat-assistant'>{msg['content']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

        # Input
        with st.form("chat_form", clear_on_submit=True):
            user_input = st.text_input(
                "Your question",
                placeholder="e.g. What is the average sales by region?",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send →", type="primary")

        if submitted and user_input.strip():
            with st.spinner("Thinking…"):
                reply, updated_history, result_str = chat_with_data(
                    user_input.strip(),
                    df,
                    col_types,
                    st.session_state.chat_history,
                )
            st.session_state.chat_history = updated_history

            if result_str:
                st.markdown("**Result:**")
                st.text(result_str)

            st.rerun()

        # Clear chat
        if st.session_state.chat_history:
            if st.button("Clear conversation", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()

        # Suggested questions
        with st.expander("Suggested questions"):
            suggestions = [
                "How many rows are in the dataset?",
                "Which column has the most missing values?",
                "What is the average value of each numeric column?",
                "Show the top 5 rows sorted by the first numeric column.",
                "What is the distribution of the first categorical column?",
            ]
            for s in suggestions:
                st.markdown(
                    f"<div style='font-size:0.85rem;color:var(--text-secondary);padding:0.3rem 0;cursor:pointer;'>→ {s}</div>",
                    unsafe_allow_html=True,
                )


# ═══════════════════════════════════════════════
# Router
# ═══════════════════════════════════════════════

page_map = {
    "Upload Data": page_upload,
    "Dashboard": page_dashboard,
    "ML Predictions": page_ml,
    "AI Insights": page_ai,
}

page_map[st.session_state.page]()