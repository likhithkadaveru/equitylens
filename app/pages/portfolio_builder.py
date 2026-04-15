"""Portfolio Builder page - construct a long-only factor portfolio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.pages.data_loader import load_all_data
from src.config.settings import load_settings
from src.portfolio.constructor import PortfolioConstructor


def _fmt_pct(v):
    return f"{v*100:,.2f}%" if pd.notna(v) else "—"


def _fmt_ratio(v):
    return f"{v:,.2f}" if pd.notna(v) else "—"


def render() -> None:
    st.title("💼 Portfolio Builder")
    st.caption(
        "Construct a long-only factor portfolio from the ranked universe. "
        "Adjust top-N, weighting and sector constraints below."
    )

    data = load_all_data()
    settings = load_settings()

    ranked = data["ranked_stocks"]
    if ranked.empty:
        st.warning("No data available.")
        return

    # Controls ------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    top_n = c1.slider("Top N", 5, 50, settings.portfolio.top_n, 1)
    method = c2.selectbox("Weighting", ["equal", "score_weighted"], index=0)
    max_sector = c3.slider("Max sector weight", 0.10, 1.00, settings.portfolio.max_sector_weight, 0.05)
    lookback = c4.selectbox("Return lookback", [63, 126, 252, 504], index=2,
                             format_func=lambda d: f"{d} trading days")

    # Build portfolio -----------------------------------------------------
    pc = PortfolioConstructor(
        ranked_stocks=ranked,
        prices=data["fct_daily_prices"],
        benchmark=data["fct_benchmark_prices"],
        risk_free_rate=settings.risk_free_rate,
    )

    summary = pc.get_portfolio_summary(
        top_n=top_n,
        method=method,
        max_sector_weight=max_sector,
        lookback_days=lookback,
    )
    holdings = summary["holdings"]
    metrics = summary["metrics"]

    if holdings.empty:
        st.warning("No holdings selected — try relaxing the filters.")
        return

    # KPI row -------------------------------------------------------------
    port = metrics["portfolio"]
    bench = metrics["benchmark"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ann. return",
              _fmt_pct(port["annualized_return"]),
              delta=_fmt_pct(metrics["excess_return"]) + " vs bench" if pd.notna(metrics["excess_return"]) else None)
    c2.metric("Ann. vol", _fmt_pct(port["annualized_volatility"]))
    c3.metric("Sharpe", _fmt_ratio(port["sharpe_ratio"]))
    c4.metric("Max drawdown", _fmt_pct(port["max_drawdown"]))
    c5.metric("Holdings", metrics["n_holdings"])

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Avg composite", _fmt_ratio(metrics["avg_composite_score"]))
    c7.metric("Avg P/E", _fmt_ratio(metrics["avg_pe"]))
    c8.metric("Avg ROE", _fmt_pct(metrics["avg_roe"]))
    c9.metric("Top-5 concentration", _fmt_pct(metrics["top5_concentration"]))

    st.divider()

    # Holdings table ------------------------------------------------------
    st.subheader("Holdings")
    show_cols = [c for c in [
        "ticker", "company_name", "sector", "composite_score", "rating",
        "weight", "pe_ratio", "roe", "return_12m",
    ] if c in holdings.columns]
    disp = holdings[show_cols].copy()
    disp["weight"] = disp["weight"].apply(lambda v: f"{v*100:.2f}%")
    for c in ["pe_ratio"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(_fmt_ratio)
    for c in ["roe", "return_12m"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(_fmt_pct)
    st.dataframe(disp, use_container_width=True, hide_index=True)

    # Sector allocation + equity curve ----------------------------------
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Sector allocation")
        sec_df = pd.DataFrame(
            [{"sector": k, "weight": v} for k, v in metrics["sector_allocation"].items()]
        )
        fig = px.pie(sec_df, names="sector", values="weight", hole=0.45)
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader(f"Equity curve (trailing {lookback}d)")
        port_rets = metrics["portfolio_daily_returns"]
        bench_rets = metrics["benchmark_daily_returns"]
        if not port_rets.empty:
            port_eq = (1 + port_rets).cumprod()
            bench_eq = (1 + bench_rets).cumprod() if not bench_rets.empty else pd.Series(dtype=float)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=port_eq.index, y=port_eq.values, name="Portfolio", line_color="#2c5fa8"))
            if not bench_eq.empty:
                fig.add_trace(go.Scatter(x=bench_eq.index, y=bench_eq.values, name="Benchmark", line_color="#6c757d"))
            fig.update_layout(height=360, yaxis_title="Growth of $1", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Insufficient data for equity curve.")

    # Benchmark comparison table -----------------------------------------
    st.subheader("Portfolio vs benchmark (trailing window)")
    comp_df = pd.DataFrame({
        "Metric": ["Total return", "Annualised return", "Annualised volatility",
                   "Sharpe ratio", "Max drawdown"],
        "Portfolio": [_fmt_pct(port["total_return"]), _fmt_pct(port["annualized_return"]),
                      _fmt_pct(port["annualized_volatility"]), _fmt_ratio(port["sharpe_ratio"]),
                      _fmt_pct(port["max_drawdown"])],
        "Benchmark": [_fmt_pct(bench["total_return"]), _fmt_pct(bench["annualized_return"]),
                      _fmt_pct(bench["annualized_volatility"]), _fmt_ratio(bench["sharpe_ratio"]),
                      _fmt_pct(bench["max_drawdown"])],
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    # Download ------------------------------------------------------------
    st.download_button(
        "⬇️ Download holdings (CSV)",
        holdings.to_csv(index=False).encode("utf-8"),
        file_name="equitylens_portfolio.csv",
        mime="text/csv",
    )

    st.caption(
        "Returns shown are based on trailing prices using current weights (not a "
        "walk-forward backtest). For a true rebalance simulation, see the Backtest page."
    )
