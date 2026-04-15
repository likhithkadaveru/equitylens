"""Company Detail page - analyst-style tear sheet."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.pages.data_loader import load_all_data
from src.memo.generator import MemoGenerator


RATING_BADGE = {
    "Strong Candidate": "🟢",
    "Watchlist": "🔵",
    "Neutral": "⚪",
    "Caution": "🔴",
}


def _fmt_pct(v):
    return f"{v*100:,.1f}%" if pd.notna(v) else "—"


def _fmt_ratio(v):
    return f"{v:,.2f}" if pd.notna(v) else "—"


def _fmt_cap(v):
    if pd.isna(v) or v == 0:
        return "—"
    if v >= 1e12:
        return f"${v/1e12:,.2f}T"
    if v >= 1e9:
        return f"${v/1e9:,.2f}B"
    if v >= 1e6:
        return f"${v/1e6:,.2f}M"
    return f"${v:,.0f}"


def render() -> None:
    st.title("🏢 Company Detail")

    data = load_all_data()
    ranked = data["ranked_stocks"]
    prices = data["fct_daily_prices"]
    company = data["dim_company"]
    metrics = data["metrics"]
    scores = data["scores"]

    if ranked.empty:
        st.warning("No data available.")
        return

    # Ticker selector -----------------------------------------------------
    all_tickers = sorted(ranked["ticker"].unique().tolist())
    default_ticker = st.session_state.get("selected_ticker", all_tickers[0])
    if default_ticker not in all_tickers:
        default_ticker = all_tickers[0]
    ticker = st.selectbox(
        "Select ticker",
        all_tickers,
        index=all_tickers.index(default_ticker),
    )
    st.session_state["selected_ticker"] = ticker

    row = ranked[ranked["ticker"] == ticker].iloc[0]

    # Header --------------------------------------------------------------
    name = row.get("company_name", ticker)
    sector = row.get("sector", "—")
    industry = row.get("industry", "—")
    rating = row.get("rating", "—")
    badge = RATING_BADGE.get(rating, "")

    st.markdown(f"## {name}  ·  `{ticker}`")
    st.markdown(f"**{sector}** · {industry} · {badge} **{rating}**")

    # KPI cards -----------------------------------------------------------
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Composite", f"{row['composite_score']:.1f}")
    c2.metric("P/E", _fmt_ratio(row.get("pe_ratio")))
    c3.metric("ROE", _fmt_pct(row.get("roe")))
    c4.metric("12M return", _fmt_pct(row.get("return_12m")))
    c5.metric("Market cap", _fmt_cap(row.get("market_cap")))

    st.divider()

    # Pillar radar + key metrics ----------------------------------------
    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.subheader("Factor pillar scores")
        pillars = ["value_score", "quality_score", "growth_score", "momentum_score", "risk_score"]
        pillar_labels = ["Value", "Quality", "Growth", "Momentum", "Risk"]
        values = [float(row.get(p) or 0) for p in pillars]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=pillar_labels + [pillar_labels[0]],
            fill="toself",
            name=ticker,
            line_color="#2c5fa8",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Key metrics")
        fields = [
            ("P/E ratio", "pe_ratio", _fmt_ratio),
            ("P/B ratio", "pb_ratio", _fmt_ratio),
            ("EV/EBITDA", "ev_ebitda", _fmt_ratio),
            ("FCF yield", "fcf_yield", _fmt_pct),
            ("ROE", "roe", _fmt_pct),
            ("ROA", "roa", _fmt_pct),
            ("Operating margin", "operating_margin", _fmt_pct),
            ("Revenue growth YoY", "revenue_growth_yoy", _fmt_pct),
            ("1M return", "return_1m", _fmt_pct),
            ("3M return", "return_3m", _fmt_pct),
            ("12M return", "return_12m", _fmt_pct),
            ("90D volatility", "volatility_90d", _fmt_pct),
            ("Max drawdown 1Y", "max_drawdown_1y", _fmt_pct),
            ("Beta", "beta", _fmt_ratio),
            ("Debt / Equity", "debt_to_equity", _fmt_ratio),
        ]
        rows = []
        for label, col, formatter in fields:
            if col in row.index:
                rows.append({"Metric": label, "Value": formatter(row.get(col))})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=360)

    # Price chart ---------------------------------------------------------
    st.subheader("Price history")
    px_df = prices[prices["ticker"] == ticker].sort_values("date")
    if not px_df.empty:
        fig = px.line(px_df, x="date", y="adj_close",
                      labels={"date": "", "adj_close": "Adj. close ($)"})
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No price history available.")

    # Investment memo -----------------------------------------------------
    st.subheader("📝 Investment research memo")
    try:
        # MemoGenerator expects 'name' column in company_info; alias company_name -> name
        ci = company.copy()
        if "company_name" in ci.columns and "name" not in ci.columns:
            ci = ci.rename(columns={"company_name": "name"})
        gen = MemoGenerator(
            ranked_stocks=ranked,
            company_info=ci,
            metrics=metrics,
            scores=scores,
        )
        memo = gen.generate_memo(ticker)
        st.markdown(memo)

        st.download_button(
            "⬇️ Download memo (Markdown)",
            memo.encode("utf-8"),
            file_name=f"{ticker}_memo.md",
            mime="text/markdown",
        )
    except Exception as exc:
        st.error(f"Memo generation failed: {exc}")

    # Business description -----------------------------------------------
    desc = row.get("description", "") if "description" in row.index else ""
    if isinstance(desc, str) and desc:
        with st.expander("Business description (Yahoo Finance)"):
            st.write(desc)
