"""Screener page - sortable table with filters."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.pages.data_loader import load_all_data


def render() -> None:
    st.title("🔍 Stock Screener")
    st.caption(
        "Filter the universe by sector, market cap and composite score. "
        "Click a column header to sort. Select a row to copy the ticker to the Company Detail page."
    )

    data = load_all_data()
    ranked = data["ranked_stocks"].copy()

    if ranked.empty:
        st.warning("No data available.")
        return

    # Sidebar filters -----------------------------------------------------
    st.sidebar.header("Screener filters")
    sectors = sorted(ranked["sector"].dropna().unique().tolist()) if "sector" in ranked.columns else []
    picked_sectors = st.sidebar.multiselect("Sectors", sectors, default=sectors)

    ratings = ["Strong Candidate", "Watchlist", "Neutral", "Caution"]
    picked_ratings = st.sidebar.multiselect("Ratings", ratings, default=ratings)

    min_score = st.sidebar.slider("Min composite score", 0, 100, 0, 5)

    mcap_col = "market_cap" if "market_cap" in ranked.columns else None
    if mcap_col:
        mcap_max = float(ranked[mcap_col].max() or 1e12)
        mcap_min = float(ranked[mcap_col].min() or 0.0)
        # log-ish slider using billions
        mcap_range = st.sidebar.slider(
            "Market cap range ($B)",
            0.0,
            max(1.0, mcap_max / 1e9),
            (0.0, max(1.0, mcap_max / 1e9)),
            step=1.0,
        )

    # Apply filters -------------------------------------------------------
    df = ranked.copy()
    if picked_sectors and "sector" in df.columns:
        df = df[df["sector"].isin(picked_sectors)]
    if picked_ratings and "rating" in df.columns:
        df = df[df["rating"].isin(picked_ratings)]
    df = df[df["composite_score"] >= min_score]
    if mcap_col:
        low, high = mcap_range
        df = df[(df[mcap_col].fillna(0) >= low * 1e9) & (df[mcap_col].fillna(0) <= high * 1e9)]

    st.markdown(f"**{len(df)} stocks match filters**")

    # Column selection ----------------------------------------------------
    display_cols = [
        c for c in [
            "ticker", "company_name", "sector", "rating", "composite_score",
            "value_score", "quality_score", "growth_score", "momentum_score", "risk_score",
            "pe_ratio", "pb_ratio", "ev_ebitda", "roe", "return_12m", "market_cap",
        ] if c in df.columns
    ]
    disp = df[display_cols].copy()

    # Formatting for display
    if "market_cap" in disp.columns:
        disp["market_cap"] = disp["market_cap"].apply(
            lambda v: f"${v/1e9:,.1f}B" if pd.notna(v) and v > 0 else "—"
        )
    for c in ["return_12m", "roe"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(
                lambda v: f"{v*100:,.1f}%" if pd.notna(v) else "—"
            )
    for c in ["pe_ratio", "pb_ratio", "ev_ebitda"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(
                lambda v: f"{v:.2f}" if pd.notna(v) else "—"
            )

    st.dataframe(
        disp,
        use_container_width=True,
        hide_index=True,
        height=600,
        column_config={
            "composite_score": st.column_config.ProgressColumn(
                "Composite", min_value=0, max_value=100, format="%.1f"
            ),
        },
    )

    # Drill-down & export -------------------------------------------------
    c1, c2 = st.columns([2, 1])
    with c1:
        ticker_choice = st.selectbox(
            "Drill into company detail:",
            [""] + df["ticker"].tolist(),
        )
        if ticker_choice:
            st.session_state["selected_ticker"] = ticker_choice
            st.session_state.page = "Company Detail"
            st.rerun()
    with c2:
        csv = df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            csv,
            file_name="equitylens_screener.csv",
            mime="text/csv",
        )
