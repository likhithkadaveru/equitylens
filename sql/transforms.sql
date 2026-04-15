-- ============================================================================
-- EquityLens — sample transformation queries (DuckDB dialect, Snowflake-compatible).
-- The canonical implementation lives in the Python `src/models/transforms.py`
-- module. These queries document the logical intent of each mart in SQL.
-- ============================================================================

-- ----------------------------------------------------------------------------
-- dim_company: cleaned company master
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE dim_company AS
SELECT
    UPPER(TRIM(ticker))                           AS ticker,
    TRIM(company_name)                            AS company_name,
    COALESCE(NULLIF(TRIM(sector), ''), 'Unknown') AS sector,
    COALESCE(NULLIF(TRIM(industry), ''), 'Unknown') AS industry,
    exchange,
    market_cap,
    COALESCE(currency, 'USD')                     AS currency,
    description
FROM raw_company_metadata
QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY ingested_at DESC NULLS LAST) = 1;

-- ----------------------------------------------------------------------------
-- fct_daily_prices: cleaned OHLCV
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE fct_daily_prices AS
SELECT
    ticker,
    date,
    open, high, low, close, adj_close, volume
FROM raw_prices
WHERE adj_close IS NOT NULL
QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, date ORDER BY adj_close DESC NULLS LAST) = 1;

-- ----------------------------------------------------------------------------
-- fct_financial_periods: dedupe + derive fiscal_year
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE fct_financial_periods AS
SELECT
    ticker,
    period_end,
    EXTRACT(YEAR FROM period_end)::INTEGER AS fiscal_year,
    revenue, ebitda, ebit, net_income, eps,
    total_assets, total_equity, total_debt, cash,
    free_cash_flow, shares_outstanding
FROM raw_financials
QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, period_end ORDER BY revenue DESC NULLS LAST) = 1;

-- ----------------------------------------------------------------------------
-- mart_company_factors: valuation + quality metrics from latest financials
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE mart_company_factors AS
WITH latest_fin AS (
    SELECT *
    FROM fct_financial_periods
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1
),
prior_fin AS (
    SELECT *
    FROM fct_financial_periods
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 2
),
latest_px AS (
    SELECT ticker, adj_close AS last_price
    FROM fct_daily_prices
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
),
returns AS (
    SELECT
        ticker,
        LAST_VALUE(adj_close) OVER w / FIRST_VALUE(adj_close) OVER w - 1 AS return_12m
    FROM fct_daily_prices
    WINDOW w AS (
        PARTITION BY ticker ORDER BY date
        ROWS BETWEEN 251 PRECEDING AND CURRENT ROW
    )
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
)
SELECT
    c.ticker,
    -- Valuation
    c.market_cap / NULLIF(f.net_income, 0)                               AS pe_ratio,
    c.market_cap / NULLIF(f.total_equity, 0)                             AS pb_ratio,
    (c.market_cap + f.total_debt - f.cash) / NULLIF(f.ebitda, 0)         AS ev_ebitda,
    (c.market_cap + f.total_debt - f.cash) / NULLIF(f.ebit, 0)           AS ev_ebit,
    f.free_cash_flow / NULLIF(c.market_cap, 0)                           AS fcf_yield,
    f.net_income     / NULLIF(c.market_cap, 0)                           AS earnings_yield,
    -- Quality
    f.net_income / NULLIF(f.total_equity, 0)                             AS roe,
    f.net_income / NULLIF(f.total_assets, 0)                             AS roa,
    f.ebit       / NULLIF(f.revenue, 0)                                  AS operating_margin,
    f.net_income / NULLIF(f.revenue, 0)                                  AS net_margin,
    -- Growth (latest vs prior)
    (f.revenue     - p.revenue)    / NULLIF(ABS(p.revenue), 0)           AS revenue_growth_yoy,
    (f.ebitda      - p.ebitda)     / NULLIF(ABS(p.ebitda), 0)            AS ebitda_growth_yoy,
    (f.net_income  - p.net_income) / NULLIF(ABS(p.net_income), 0)        AS net_income_growth_yoy,
    -- Momentum (illustrative)
    r.return_12m,
    -- Risk
    f.total_debt / NULLIF(f.total_equity, 0)                             AS debt_to_equity,
    (f.total_debt - f.cash) / NULLIF(f.ebitda, 0)                        AS net_debt_to_ebitda,
    CURRENT_TIMESTAMP                                                    AS computed_at
FROM dim_company c
LEFT JOIN latest_fin f USING (ticker)
LEFT JOIN prior_fin  p USING (ticker)
LEFT JOIN returns    r USING (ticker);

-- ----------------------------------------------------------------------------
-- mart_company_scores: percentile-rank each metric, then average into pillars.
-- Illustrative; the canonical implementation lives in FactorScorer.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE mart_company_scores AS
WITH ranks AS (
    SELECT
        ticker,
        -- Invert for lower-is-better metrics so that higher rank = better
        100 * (1 - PERCENT_RANK() OVER (ORDER BY pe_ratio))    AS pe_rank,
        100 * (1 - PERCENT_RANK() OVER (ORDER BY pb_ratio))    AS pb_rank,
        100 * (1 - PERCENT_RANK() OVER (ORDER BY ev_ebitda))   AS ev_ebitda_rank,
        100 * PERCENT_RANK() OVER (ORDER BY roe)               AS roe_rank,
        100 * PERCENT_RANK() OVER (ORDER BY operating_margin)  AS op_margin_rank,
        100 * PERCENT_RANK() OVER (ORDER BY revenue_growth_yoy) AS rev_gr_rank,
        100 * PERCENT_RANK() OVER (ORDER BY return_12m)        AS ret_rank,
        100 * (1 - PERCENT_RANK() OVER (ORDER BY debt_to_equity)) AS leverage_rank
    FROM mart_company_factors
)
SELECT
    ticker,
    (pe_rank + pb_rank + ev_ebitda_rank) / 3.0                  AS value_score,
    (roe_rank + op_margin_rank) / 2.0                           AS quality_score,
    rev_gr_rank                                                 AS growth_score,
    ret_rank                                                    AS momentum_score,
    leverage_rank                                               AS risk_score,
    0.25 * ((pe_rank + pb_rank + ev_ebitda_rank) / 3.0)
    + 0.25 * ((roe_rank + op_margin_rank) / 2.0)
    + 0.20 * rev_gr_rank
    + 0.20 * ret_rank
    + 0.10 * leverage_rank                                      AS composite_score,
    CASE
        WHEN 0.25 * ((pe_rank + pb_rank + ev_ebitda_rank) / 3.0)
           + 0.25 * ((roe_rank + op_margin_rank) / 2.0)
           + 0.20 * rev_gr_rank
           + 0.20 * ret_rank
           + 0.10 * leverage_rank >= 75 THEN 'Strong Candidate'
        WHEN 0.25 * ((pe_rank + pb_rank + ev_ebitda_rank) / 3.0)
           + 0.25 * ((roe_rank + op_margin_rank) / 2.0)
           + 0.20 * rev_gr_rank
           + 0.20 * ret_rank
           + 0.10 * leverage_rank >= 55 THEN 'Watchlist'
        WHEN 0.25 * ((pe_rank + pb_rank + ev_ebitda_rank) / 3.0)
           + 0.25 * ((roe_rank + op_margin_rank) / 2.0)
           + 0.20 * rev_gr_rank
           + 0.20 * ret_rank
           + 0.10 * leverage_rank >= 35 THEN 'Neutral'
        ELSE 'Caution'
    END AS rating,
    CURRENT_TIMESTAMP AS scored_at
FROM ranks;

-- ----------------------------------------------------------------------------
-- Top-N ranked watchlist
-- ----------------------------------------------------------------------------
-- SELECT c.ticker, c.company_name, c.sector, s.composite_score, s.rating
-- FROM mart_company_scores s JOIN dim_company c USING (ticker)
-- ORDER BY s.composite_score DESC
-- LIMIT 20;
