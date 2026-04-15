"""Backtest page - factor strategy vs benchmark."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.pages.data_loader import load_all_data
from src.backtest.engine import BacktestEngine
from src.config.settings import load_settings


def _fmt_pct(v):
    return f"{v*100:,.2f}%" if pd.notna(v) else "—"


def _fmt_ratio(v):
    return f"{v:,.2f}" if pd.notna(v) else "—"


def render() -> None:
    st.title("📈 Backtest")
    st.caption(
        "Walk-forward simulation of the composite-score strategy. "
        "Stocks are re-scored at each rebalance using only data available "
        "at that point in time (with a configurable reporting lag)."
    )

    data = load_all_data()
    settings = load_settings()

    prices = data["fct_daily_prices"]
    if prices.empty:
        st.warning("No price data available.")
        return

    price_min = pd.to_datetime(prices["date"]).min()
    price_max = pd.to_datetime(prices["date"]).max()

    # Controls ------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    default_start = max(price_min, price_max - pd.Timedelta(days=365))
    start_date = c1.date_input("Start date", value=default_start.date(),
                                min_value=price_min.date(), max_value=price_max.date())
    end_date = c2.date_input("End date", value=price_max.date(),
                              min_value=price_min.date(), max_value=price_max.date())
    frequency = c3.selectbox("Rebalance frequency", ["monthly", "quarterly"], index=0)

    c4, c5, c6 = st.columns(3)
    top_n = c4.slider("Top N", 5, 50, settings.portfolio.top_n, 1)
    weighting = c5.selectbox("Weighting", ["equal", "score_weighted"], index=0)
    tc_bps = c6.slider("Transaction cost (bps)", 0, 50, int(settings.transaction_cost_bps), 1)

    st.caption(
        "⚠️ **Honest caveats:** uses current `market_cap` (static) and a "
        f"{settings.backtest.reporting_lag_days if hasattr(settings.backtest, 'reporting_lag_days') else 60}-day financial "
        "reporting lag. Survivorship bias is present — the universe today, not the universe then. "
        "Backtest results are hypothetical and no guarantee of future performance."
    )

    if st.button("▶️ Run backtest", type="primary"):
        with st.spinner("Running backtest..."):
            engine = BacktestEngine(
                prices=data["fct_daily_prices"],
                financials=data["fct_financial_periods"],
                company=data["dim_company"],
                benchmark=data["fct_benchmark_prices"],
                factor_weights=settings.factor_weights.as_dict(),
                risk_free_rate=settings.risk_free_rate,
            )
            try:
                result = engine.run_backtest(
                    start_date=str(start_date),
                    end_date=str(end_date),
                    top_n=top_n,
                    frequency=frequency,
                    weighting=weighting,
                    transaction_cost_bps=tc_bps,
                )
            except Exception as exc:
                st.error(f"Backtest failed: {exc}")
                return
        st.session_state["backtest_result"] = result

    result = st.session_state.get("backtest_result")
    if not result:
        st.info("Click **Run backtest** to see results.")
        return

    daily = result["daily_returns"]
    summary = result["summary"]
    yearly = result["yearly_returns"]
    meta = result["metadata"]

    # KPI row -------------------------------------------------------------
    strat = summary["strategy"]
    bench = summary["benchmark"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Strategy return",
              _fmt_pct(strat["annualized_return"]),
              delta=_fmt_pct(summary["excess_return"]))
    c2.metric("Benchmark return", _fmt_pct(bench["annualized_return"]))
    c3.metric("Strategy Sharpe", _fmt_ratio(strat["sharpe_ratio"]))
    c4.metric("Info ratio", _fmt_ratio(summary["information_ratio"]))
    c5.metric("Max drawdown", _fmt_pct(strat["max_drawdown"]))

    # Equity curve --------------------------------------------------------
    st.subheader("Cumulative return")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["strategy_cumulative"],
                             name="Strategy", line_color="#2c5fa8"))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["benchmark_cumulative"],
                             name="Benchmark", line_color="#6c757d"))
    fig.update_layout(height=420, yaxis_title="Growth of $1", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    # Summary table -------------------------------------------------------
    st.subheader("Summary statistics")
    summary_df = pd.DataFrame({
        "Metric": ["Total return", "Annualised return", "Annualised volatility",
                   "Sharpe ratio", "Max drawdown"],
        "Strategy": [_fmt_pct(strat["total_return"]), _fmt_pct(strat["annualized_return"]),
                     _fmt_pct(strat["annualized_volatility"]), _fmt_ratio(strat["sharpe_ratio"]),
                     _fmt_pct(strat["max_drawdown"])],
        "Benchmark": [_fmt_pct(bench["total_return"]), _fmt_pct(bench["annualized_return"]),
                      _fmt_pct(bench["annualized_volatility"]), _fmt_ratio(bench["sharpe_ratio"]),
                      _fmt_pct(bench["max_drawdown"])],
    })
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    # Yearly table --------------------------------------------------------
    st.subheader("Yearly returns")
    y = yearly.copy()
    for col in ["strategy_return", "benchmark_return", "excess"]:
        if col in y.columns:
            y[col] = y[col].apply(_fmt_pct)
    y = y.rename(columns={
        "strategy_return": "Strategy",
        "benchmark_return": "Benchmark",
        "excess": "Excess",
        "year": "Year",
    })
    st.dataframe(y, hide_index=True, use_container_width=True)

    with st.expander("Backtest metadata"):
        st.json(meta)
