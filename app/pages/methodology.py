"""Methodology page - transparent documentation of the scoring framework."""
from __future__ import annotations

import streamlit as st

from app.pages.data_loader import load_all_data
from src.config.settings import load_settings


def render() -> None:
    st.title("📚 Methodology")

    settings = load_settings()
    data = load_all_data()
    ranked = data["ranked_stocks"]

    st.markdown(
        """
        EquityLens is built on the principle that **transparent, rules-based
        scoring** beats discretionary gut-feel for a breadth-first screen of
        the investable universe. Every number you see in this app comes from
        the formulas documented below — no black boxes, no hidden weights.
        """
    )

    # Data ----------------------------------------------------------------
    st.header("1. Data")
    st.markdown(
        f"""
        - **Source:** Yahoo Finance (via `yfinance`)
        - **Universe:** {settings.universe.upper()} — {len(settings.get_universe_tickers())} tickers
        - **Benchmark:** `{settings.get_benchmark_ticker()}` (S&P 500)
        - **Freshness:** refreshed on first pipeline run; parquet-cached thereafter
        - **History depth:** ~2 years daily prices; 4 most recent fiscal years of financials
        """
    )
    if not ranked.empty:
        st.caption(f"Current run: {len(ranked)} stocks successfully scored.")

    # Architecture --------------------------------------------------------
    st.header("2. Data model (bronze → silver → gold)")
    st.markdown(
        """
        | Layer  | Tables | Purpose |
        |--------|--------|---------|
        | Bronze | `raw_prices`, `raw_financials`, `raw_company_metadata`, `raw_benchmark_prices` | Raw feeds, preserved as-is |
        | Silver | `dim_company`, `fct_daily_prices`, `fct_financial_periods`, `fct_benchmark_prices` | Cleaned, typed, deduped, standardised |
        | Gold   | `mart_company_factors`, `mart_company_scores`, `mart_portfolio_snapshots`, `mart_backtest_results` | Analytics-ready marts |
        """
    )

    # Metrics -------------------------------------------------------------
    st.header("3. Factor definitions")

    st.subheader("Valuation (lower is better, except yields)")
    st.markdown(
        """
        | Metric | Formula |
        |--------|---------|
        | P/E | Market Cap ÷ Net Income |
        | P/B | Market Cap ÷ Total Equity |
        | EV/EBITDA | (Market Cap + Total Debt − Cash) ÷ EBITDA |
        | EV/EBIT | (Market Cap + Total Debt − Cash) ÷ EBIT |
        | FCF Yield | Free Cash Flow ÷ Market Cap |
        | Earnings Yield | Net Income ÷ Market Cap |
        """
    )

    st.subheader("Quality (higher is better)")
    st.markdown(
        """
        | Metric | Formula |
        |--------|---------|
        | ROE | Net Income ÷ Total Equity |
        | ROA | Net Income ÷ Total Assets |
        | Operating Margin | EBIT ÷ Revenue |
        | Net Margin | Net Income ÷ Revenue |
        """
    )

    st.subheader("Growth (higher is better)")
    st.markdown(
        """
        Year-over-year change from the two most recent fiscal periods:
        Revenue, EBITDA, Net Income, EPS.
        Formula: `(latest − prior) ÷ |prior|`.
        """
    )

    st.subheader("Momentum (higher is better)")
    st.markdown(
        """
        - 1-, 3-, 6- and 12-month trailing price returns (21/63/126/252 trading days)
        - Price vs 200-day moving average: `(price − 200DMA) ÷ 200DMA`
        """
    )

    st.subheader("Risk (lower is better)")
    st.markdown(
        """
        | Metric | Formula |
        |--------|---------|
        | 30/90-day volatility | Annualised std-dev of daily returns over 30/90 days |
        | Max drawdown 1Y | Largest peak-to-trough decline over trailing 252 days |
        | Beta | Cov(stock, benchmark) ÷ Var(benchmark), 1Y daily returns |
        | Debt / Equity | Total Debt ÷ Total Equity |
        | Net Debt / EBITDA | (Total Debt − Cash) ÷ EBITDA |
        """
    )

    # Scoring -------------------------------------------------------------
    st.header("4. Scoring methodology")
    st.markdown(
        """
        1. **Percentile-rank** each metric across the universe (0–100).
        2. For lower-is-better metrics, **invert** (so 100 = best).
        3. **Pillar score** = simple average of constituent metric percentiles.
        4. **Composite score** = weighted sum of the five pillar scores.
        """
    )
    w = settings.factor_weights.as_dict()
    st.markdown(
        f"""
        **Default weights:** Value {w['value']:.0%} · Quality {w['quality']:.0%} ·
        Growth {w['growth']:.0%} · Momentum {w['momentum']:.0%} · Risk {w['risk']:.0%}
        """
    )

    st.subheader("Penalty rules")
    st.markdown(
        f"""
        - **Excess leverage:** if Debt/Equity > {settings.penalty_rules.max_debt_to_equity}
          → composite score reduced.
        - **Sparse data:** if < {settings.penalty_rules.min_data_completeness:.0%} of
          metrics are available → composite score reduced.
        - **Negative earnings:** penalises the quality pillar.
        """
    )

    st.subheader("Rating buckets")
    rb = settings.rating_buckets
    st.markdown(
        f"""
        | Composite score | Rating |
        |-----------------|--------|
        | ≥ {rb.strong_candidate} | 🟢 Strong Candidate |
        | ≥ {rb.watchlist} | 🔵 Watchlist |
        | ≥ {rb.neutral} | ⚪ Neutral |
        | < {rb.neutral} | 🔴 Caution |
        """
    )

    # Portfolio -----------------------------------------------------------
    st.header("5. Portfolio construction")
    st.markdown(
        """
        - **Universe filter:** min composite score (slider)
        - **Selection:** top-N by composite
        - **Weighting:** equal or score-weighted (proportional to composite)
        - **Sector cap:** iteratively drop lowest-scoring names in over-weight
          sectors until constraint satisfied
        - **Performance metrics:** annualised return, volatility, Sharpe, max
          drawdown computed from daily portfolio returns over the lookback window
        """
    )

    # Backtest ------------------------------------------------------------
    st.header("6. Backtesting")
    st.markdown(
        """
        - Monthly or quarterly rebalance on the first available trading day.
        - At each rebalance, stocks are **re-scored using only data available
          at that date**, plus a configurable financial reporting lag (default 60 days).
        - Equal-weight or score-weighted allocation.
        - **Transaction costs:** applied as turnover × cost (bps) drag on rebalance.
        """
    )

    # Caveats -------------------------------------------------------------
    st.header("7. Caveats & limitations")
    st.markdown(
        """
        - **Data quality:** yfinance is convenient but not audit-grade. Fundamentals
          can be restated, delayed, or missing.
        - **Survivorship bias:** the universe used in the backtest is today's
          universe. A proper research database would reconstruct the historical
          universe and include delisted names.
        - **Static market cap:** market cap used for valuation is a snapshot,
          not a point-in-time value. This biases historical P/E, P/B, etc.
        - **Reporting lag:** financials become available ~45–90 days after
          `period_end`. The backtester applies a 60-day lag by default.
        - **No dividends in price history:** `adj_close` is total-return-adjusted
          by the data provider, so returns implicitly include reinvested dividends,
          but this cannot be disaggregated.
        - **Not financial advice.** This tool is for research and education only.
        """
    )
