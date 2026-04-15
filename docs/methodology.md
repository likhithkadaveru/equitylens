# EquityLens Methodology

*A transparent quantamental framework for systematic equity research.*

---

## 1. Philosophy

EquityLens sits deliberately between two worlds:

- **Pure discretionary stock-picking** — unscalable, opaque, prone to bias.
- **Pure ML prediction** — often a black box, over-fit, and disconnected from business fundamentals.

Instead, it uses a **rules-based multi-factor framework** — a *quantamental* approach that rests on the same valuation, quality and growth concepts that fundamental analysts use, but applied systematically across the universe.

Every score you see is reproducible from the formulas below. There are no hidden layers.

---

## 2. Data Sources

| Item | Source | Notes |
|------|--------|-------|
| Company metadata | `yfinance` (`.info`) | Name, sector, industry, market cap, description |
| Daily prices | `yfinance` (`download`) | Adjusted close used for all return calculations |
| Financial statements | `yfinance` (`income_stmt`, `balance_sheet`, `cashflow`) | 4 most recent annual periods |
| Benchmark prices | `^GSPC` (S&P 500) | Used for beta and excess return |

**Known data limitations:**
- yfinance is a convenience wrapper over Yahoo Finance, which is not audit-grade.
- Field names and availability vary between companies.
- Fundamentals can be restated retroactively.

---

## 3. Universe

Default: **S&P 100** (~100 large-cap US equities). The universe is configurable via `src/config/settings.yaml`; any list of yfinance tickers can be used.

---

## 4. Data Model

A three-layer architecture keeps concerns separated:

```
Bronze (raw)            Silver (cleaned)                 Gold (analytics marts)
─────────────────       ──────────────────────────       ─────────────────────
raw_company_metadata →  dim_company               →      mart_company_factors
raw_prices           →  fct_daily_prices          →      mart_company_scores
raw_financials       →  fct_financial_periods     →      mart_portfolio_snapshots
raw_benchmark_prices →  fct_benchmark_prices      →      mart_backtest_results
```

Each silver table has a clear primary key and is produced by an idempotent transform. See `src/models/transforms.py` and `sql/transforms.sql` for the authoritative definitions.

---

## 5. Factor Definitions

### 5.1 Valuation

| Metric | Formula | Direction |
|--------|---------|-----------|
| P/E | Market Cap / Net Income | Lower is better |
| P/B | Market Cap / Total Equity | Lower is better |
| EV/EBITDA | (Market Cap + Total Debt − Cash) / EBITDA | Lower is better |
| EV/EBIT | (Market Cap + Total Debt − Cash) / EBIT | Lower is better |
| FCF Yield | Free Cash Flow / Market Cap | Higher is better |
| Earnings Yield | Net Income / Market Cap | Higher is better |

### 5.2 Quality

| Metric | Formula | Direction |
|--------|---------|-----------|
| ROE | Net Income / Total Equity | Higher |
| ROA | Net Income / Total Assets | Higher |
| Operating Margin | EBIT / Revenue | Higher |
| Net Margin | Net Income / Revenue | Higher |

### 5.3 Growth

Year-over-year change from the two most recent fiscal years:

$$\text{growth} = \frac{\text{latest} - \text{prior}}{|\text{prior}|}$$

Computed for revenue, EBITDA, net income and EPS.

### 5.4 Momentum

- 1-, 3-, 6- and 12-month trailing price returns (21 / 63 / 126 / 252 trading days).
- Price vs 200-day moving average: `(price − 200DMA) / 200DMA`.

### 5.5 Risk

| Metric | Formula | Direction |
|--------|---------|-----------|
| 30-/90-day volatility | Ann. std-dev of daily returns | Lower |
| Max drawdown 1Y | Largest peak-to-trough decline over 252 days | Lower (more negative = worse) |
| Beta | Cov(stock, benchmark) / Var(benchmark), 1Y daily | Lower |
| Debt / Equity | Total Debt / Total Equity | Lower |
| Net Debt / EBITDA | (Total Debt − Cash) / EBITDA | Lower |

---

## 6. Scoring Framework

### 6.1 Percentile ranking

Within the universe, each metric is converted to a percentile (0–100) using `pandas.Series.rank(pct=True) * 100`. For lower-is-better metrics, the rank is inverted so that **100 always = best**.

### 6.2 Pillar scores

Each pillar score = equal-weighted average of its constituent metric percentiles (ignoring NaN).

### 6.3 Composite score

$$\text{composite} = \sum_{p \in \text{pillars}} w_p \cdot \text{pillar}_p$$

Default weights:

| Pillar | Weight |
|--------|--------|
| Value | 25% |
| Quality | 25% |
| Growth | 20% |
| Momentum | 20% |
| Risk | 10% |

Weights are configurable in `settings.yaml`.

### 6.4 Penalty rules

| Condition | Penalty |
|-----------|---------|
| Debt / Equity > 5.0 | Composite reduced |
| < 50% of metrics populated (sparse data) | Composite reduced |
| Negative trailing net income | Quality pillar reduced |

### 6.5 Rating buckets

| Composite | Rating |
|-----------|--------|
| ≥ 75 | Strong Candidate |
| ≥ 55 | Watchlist |
| ≥ 35 | Neutral |
| < 35 | Caution |

---

## 7. Portfolio Construction

- **Selection:** top-N by composite score, optionally filtered by a minimum score threshold.
- **Weighting:** `equal` (1/N) or `score_weighted` (proportional to composite).
- **Sector cap:** if any sector exceeds `max_sector_weight`, the lowest-scoring name in that sector is dropped and the next-best out-of-sector candidate is admitted.
- **Performance metrics:** annualised return, volatility, Sharpe, max drawdown, sector allocation, top-5 concentration.

---

## 8. Backtesting

- **Rebalance:** first available trading day of each month (or quarter).
- **Point-in-time scoring:** at each rebalance, the scorer re-runs using prices up to that date and financials whose `period_end + reporting_lag ≤ rebalance_date`. Default reporting lag is **60 days**.
- **Transaction costs:** turnover × cost-bps drag applied on rebalance days.
- **Benchmark:** S&P 500 (`^GSPC`).
- **Outputs:** daily return series, annualised stats, yearly returns, information ratio.

---

## 9. Known Limitations (Read This)

| Issue | Effect |
|-------|--------|
| Survivorship bias | Universe = today's S&P 100, not the historical one. Backtests are upward-biased. |
| Static market cap | Valuation metrics use current market cap, not point-in-time. Distorts historical P/E etc. |
| Data freshness | yfinance fundamentals can lag or be restated. |
| Simple costs model | Turnover-based drag only; no bid/ask spread or market impact modelling. |
| No dividends separation | `adj_close` is total-return-adjusted; dividends cannot be isolated. |
| Small universe | ~100 names is enough for a methodology showcase, not for alpha discovery. |

---

## 10. Disclaimers

- This is a research and education tool. **It is not financial advice.**
- Historical factor performance is not indicative of future results.
- All data is provided "as-is" with no guarantee of accuracy.
