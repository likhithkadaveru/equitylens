"""Overview page - project summary and universe snapshot."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.pages.data_loader import load_all_data, refresh_data

RATING_COLORS = {
    "Strong Candidate": "#1b7a3e",
    "Watchlist": "#2c5fa8",
    "Neutral": "#6c757d",
    "Caution": "#c0392b",
}


def render() -> None:
    st.title("📊 EquityLens")
    st.markdown("#### Quantamental Investment Research & Portfolio Analytics")

    with st.expander("About this project", expanded=False):
        st.markdown(
            """
            EquityLens is a systematic equity research platform that combines
            fundamental analysis with quantitative scoring to identify
            attractive investment opportunities across a universe of major
            publicly-listed companies.

            **What it does**
            - Ingests market data, financial statements and company metadata
            - Cleans the data through a bronze / silver / gold architecture
            - Computes valuation, quality, growth, momentum and risk metrics
            - Scores each stock across five pillars and produces a composite rating
            - Supports portfolio construction, backtesting and memo generation
            """
        )

    data = load_all_data()
    ranked = data["ranked_stocks"]

    if ranked.empty:
        st.error("No ranked stocks available. Try refreshing the data.")
        if st.button("🔄 Refresh data"):
            refresh_data()
            st.rerun()
        return

    # KPIs ---------------------------------------------------------------
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stocks analysed", f"{len(ranked):,}")
    c2.metric("Strong candidates", int((ranked["rating"] == "Strong Candidate").sum()))
    c3.metric("Watchlist", int((ranked["rating"] == "Watchlist").sum()))
    c4.metric("Avg composite", f"{ranked['composite_score'].mean():.1f}")
    c5.metric("Sectors", ranked["sector"].nunique() if "sector" in ranked.columns else 0)

    st.divider()

    # Top 10 table -------------------------------------------------------
    st.subheader("Top 10 ranked stocks")
    cols = [
        c for c in [
            "ticker", "company_name", "sector", "composite_score", "rating",
            "value_score", "quality_score", "growth_score",
            "momentum_score", "risk_score",
        ] if c in ranked.columns
    ]
    top10 = ranked.head(10)[cols]
    st.dataframe(
        top10,
        use_container_width=True,
        hide_index=True,
        column_config={
            "composite_score": st.column_config.ProgressColumn(
                "Composite", min_value=0, max_value=100, format="%.1f"
            ),
        },
    )

    # Score distribution -------------------------------------------------
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Composite score distribution")
        fig = px.histogram(
            ranked, x="composite_score", nbins=20, color="rating",
            color_discrete_map=RATING_COLORS,
            labels={"composite_score": "Composite score"},
        )
        fig.update_layout(height=380, bargap=0.05, legend_title="Rating")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Rating breakdown")
        counts = ranked["rating"].value_counts().reset_index()
        counts.columns = ["rating", "count"]
        fig2 = px.pie(counts, names="rating", values="count",
                      color="rating", color_discrete_map=RATING_COLORS, hole=0.45)
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # Sector ranking -----------------------------------------------------
    if "sector" in ranked.columns:
        st.subheader("Average composite score by sector")
        sector_avg = (
            ranked.groupby("sector")["composite_score"].mean()
            .sort_values(ascending=True).reset_index()
        )
        fig3 = px.bar(sector_avg, x="composite_score", y="sector", orientation="h",
                      labels={"composite_score": "Avg composite", "sector": ""})
        fig3.update_layout(height=max(380, 24 * len(sector_avg)))
        st.plotly_chart(fig3, use_container_width=True)

    # Data refresh -------------------------------------------------------
    with st.expander("Data refresh"):
        st.caption(
            "The data pipeline runs on first launch and caches outputs as "
            "parquet files in `data/processed/`. Click below to re-run the "
            "ingestion + scoring pipeline from scratch."
        )
        if st.button("🔄 Refresh all data"):
            with st.spinner("Refreshing..."):
                refresh_data()
            st.success("Data refreshed.")
            st.rerun()
