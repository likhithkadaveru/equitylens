-- ============================================================================
-- EquityLens — DuckDB DDL for bronze / silver / gold data model
-- ============================================================================

-- ----------------------------------------------------------------------------
-- Bronze layer (raw ingestion as-is)
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS raw_company_metadata (
    ticker          VARCHAR,
    company_name    VARCHAR,
    sector          VARCHAR,
    industry        VARCHAR,
    exchange        VARCHAR,
    market_cap      DOUBLE,
    currency        VARCHAR,
    description     VARCHAR,
    ingested_at     TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_prices (
    ticker          VARCHAR,
    date            DATE,
    open            DOUBLE,
    high            DOUBLE,
    low             DOUBLE,
    close           DOUBLE,
    adj_close       DOUBLE,
    volume          BIGINT
);

CREATE TABLE IF NOT EXISTS raw_financials (
    ticker          VARCHAR,
    period_end      DATE,
    revenue             DOUBLE,
    ebitda              DOUBLE,
    ebit                DOUBLE,
    net_income          DOUBLE,
    eps                 DOUBLE,
    total_assets        DOUBLE,
    total_equity        DOUBLE,
    total_debt          DOUBLE,
    cash                DOUBLE,
    free_cash_flow      DOUBLE,
    shares_outstanding  DOUBLE
);

CREATE TABLE IF NOT EXISTS raw_benchmark_prices (
    benchmark_ticker VARCHAR,
    date             DATE,
    open             DOUBLE,
    high             DOUBLE,
    low              DOUBLE,
    close            DOUBLE,
    adj_close        DOUBLE,
    volume           BIGINT
);

-- ----------------------------------------------------------------------------
-- Silver layer (cleaned analytical tables)
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS dim_company (
    ticker          VARCHAR PRIMARY KEY,
    company_name    VARCHAR,
    sector          VARCHAR,
    industry        VARCHAR,
    exchange        VARCHAR,
    market_cap      DOUBLE,
    currency        VARCHAR,
    description     VARCHAR
);

CREATE TABLE IF NOT EXISTS fct_daily_prices (
    ticker          VARCHAR,
    date            DATE,
    open            DOUBLE,
    high            DOUBLE,
    low             DOUBLE,
    close           DOUBLE,
    adj_close       DOUBLE,
    volume          BIGINT,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS fct_financial_periods (
    ticker              VARCHAR,
    period_end          DATE,
    fiscal_year         INTEGER,
    revenue             DOUBLE,
    ebitda              DOUBLE,
    ebit                DOUBLE,
    net_income          DOUBLE,
    eps                 DOUBLE,
    total_assets        DOUBLE,
    total_equity        DOUBLE,
    total_debt          DOUBLE,
    cash                DOUBLE,
    free_cash_flow      DOUBLE,
    shares_outstanding  DOUBLE,
    PRIMARY KEY (ticker, period_end)
);

CREATE TABLE IF NOT EXISTS fct_benchmark_prices (
    benchmark_ticker VARCHAR,
    date             DATE,
    close            DOUBLE,
    adj_close        DOUBLE,
    volume           BIGINT,
    PRIMARY KEY (benchmark_ticker, date)
);

-- ----------------------------------------------------------------------------
-- Gold layer (analytics marts)
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS mart_company_factors (
    ticker              VARCHAR PRIMARY KEY,
    -- Valuation
    pe_ratio            DOUBLE,
    pb_ratio            DOUBLE,
    ev_ebitda           DOUBLE,
    ev_ebit             DOUBLE,
    fcf_yield           DOUBLE,
    earnings_yield      DOUBLE,
    -- Quality
    roe                 DOUBLE,
    roa                 DOUBLE,
    operating_margin    DOUBLE,
    net_margin          DOUBLE,
    -- Growth
    revenue_growth_yoy  DOUBLE,
    ebitda_growth_yoy   DOUBLE,
    net_income_growth_yoy DOUBLE,
    eps_growth_yoy      DOUBLE,
    -- Momentum
    return_1m           DOUBLE,
    return_3m           DOUBLE,
    return_6m           DOUBLE,
    return_12m          DOUBLE,
    price_vs_200dma     DOUBLE,
    -- Risk
    volatility_30d      DOUBLE,
    volatility_90d      DOUBLE,
    max_drawdown_1y     DOUBLE,
    beta                DOUBLE,
    debt_to_equity      DOUBLE,
    net_debt_to_ebitda  DOUBLE,
    computed_at         TIMESTAMP
);

CREATE TABLE IF NOT EXISTS mart_company_scores (
    ticker              VARCHAR PRIMARY KEY,
    value_score         DOUBLE,
    quality_score       DOUBLE,
    growth_score        DOUBLE,
    momentum_score      DOUBLE,
    risk_score          DOUBLE,
    composite_score     DOUBLE,
    rating              VARCHAR,
    penalties_applied   DOUBLE,
    scored_at           TIMESTAMP
);

CREATE TABLE IF NOT EXISTS mart_portfolio_snapshots (
    snapshot_date       DATE,
    portfolio_name      VARCHAR,
    ticker              VARCHAR,
    weight              DOUBLE,
    composite_score     DOUBLE,
    sector              VARCHAR,
    PRIMARY KEY (snapshot_date, portfolio_name, ticker)
);

CREATE TABLE IF NOT EXISTS mart_backtest_results (
    run_id              VARCHAR,
    date                DATE,
    strategy_return     DOUBLE,
    benchmark_return    DOUBLE,
    strategy_cumulative DOUBLE,
    benchmark_cumulative DOUBLE,
    PRIMARY KEY (run_id, date)
);
