"""EquityLens - Quantamental Investment Research Platform.

Main Streamlit application entry point.
"""
from __future__ import annotations

import os
import sys

import streamlit as st

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(
    page_title="EquityLens",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar navigation ---------------------------------------------------
st.sidebar.title("📊 EquityLens")
st.sidebar.markdown("*Quantamental Research Platform*")

PAGES = [
    "Overview",
    "Screener",
    "Company Detail",
    "Portfolio Builder",
    "Backtest",
    "Methodology",
]

# Allow deep-links / programmatic navigation via session state
if "page" not in st.session_state:
    st.session_state.page = "Overview"

default_idx = PAGES.index(st.session_state.page) if st.session_state.page in PAGES else 0
page = st.sidebar.radio("Navigate", PAGES, index=default_idx, key="_nav")
st.session_state.page = page

# Route to pages
from app.pages import (  # noqa: E402
    overview,
    screener,
    company_detail,
    portfolio_builder,
    backtest as backtest_page,
    methodology,
)

if page == "Overview":
    overview.render()
elif page == "Screener":
    screener.render()
elif page == "Company Detail":
    company_detail.render()
elif page == "Portfolio Builder":
    portfolio_builder.render()
elif page == "Backtest":
    backtest_page.render()
elif page == "Methodology":
    methodology.render()

# Footer ---------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Data: Yahoo Finance · For educational use only · Not financial advice")
