# EquityLens

**Quantamental Investment Research & Portfolio Analytics Platform**

> Screen, score, construct and backtest long-only equity strategies across the S&P 100 using a transparent multi-factor framework.

EquityLens is an end-to-end side project that combines the discipline of systematic factor investing with the interpretability of fundamental analysis. It ingests market and financial-statement data, scores every stock across five pillars (value, quality, growth, momentum, risk) and produces ranked watchlists, analyst-style tear sheets, constructed portfolios, backtests and structured investment memos — all through a clean Streamlit interface.

---

## Why this project exists

Most "stock dashboards" are either toys that plot prices, or black-box ML predictors that nobody can interrogate. EquityLens is deliberately different:

- **Rules-based, not discretionary.** Every score is reproducible from the formulas in `docs/methodology.md`.
- **Fundamentally-grounded, not pure ML.** Inputs are valuation, quality and growth metrics that real investors use.
- **Transparent weights and penalties.** No hidden logic.
- **Honest about limitations.** Survivorship bias, static market cap, reporting lag — all documented.

It's designed to showcase a data/analytics engineer's pivot into finance: clean data modelling, factor engineering, portfolio construction and backtesting, wrapped in a production-style codebase.

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐
│   Ingestion     │ →   │   Transforms     │ →   │   Analytics       │
│  (yfinance)     │     │ (bronze → silver │     │  (factor engine + │
│                 │     │  → gold)         │     │   scoring)        │
└─────────────────┘     └──────────────────┘     └─────────┬─────────┘
                                                           │
                 ┌─────────────────────────────────────────┼─────────────────┐
                 ▼                     ▼                   ▼                 ▼
         ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
         │   Screener   │    │  Company     │    │  Portfolio   │    │   Backtest   │
         │              │    │  tear-sheet  │    │  builder     │    │   engine     │
         └──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                                    │
                                    ▼
                          ┌─────────────────────┐
                          │  Research memo      │
                          │  generator          │
                          └─────────────────────┘
```

---

## Features

- **Screener** — filter the universe by sector, rating, market cap and composite score.
- **Company tear-sheet** — pillar radar, KPI cards, price chart, metric grid.
- **Portfolio builder** — top-N + sector constraints, equal or score-weighted, vs-benchmark analytics.
- **Backtest engine** — point-in-time scoring, configurable rebalance, turnover-based costs, no look-ahead bias.
- **Research memo generation** — data-driven markdown memos with sections for overview, thesis, risks and the final view.
- **Methodology page** — the full scoring framework exposed inside the app.

---

## Tech stack

| Layer | Tool |
|-------|------|
| Data ingestion | `yfinance` |
| Storage | DuckDB + Parquet |
| Processing | Python + Pandas + NumPy |
| UI | Streamlit + Plotly |
| Config | YAML |

No external databases, no credentials required. Everything runs locally.

---

## Project structure

```
equitylens/
├── app/
│   ├── main.py                    # Streamlit entry point
│   └── pages/
│       ├── overview.py
│       ├── screener.py
│       ├── company_detail.py
│       ├── portfolio_builder.py
│       ├── backtest.py
│       ├── methodology.py
│       └── data_loader.py         # Shared pipeline + caching
├── src/
│   ├── config/                    # Settings + YAML
│   ├── data/                      # Ingestion + DuckDB storage
│   ├── models/                    # Bronze → silver transforms
│   ├── analytics/                 # Metrics + scoring engine
│   ├── portfolio/                 # Portfolio constructor
│   ├── backtest/                  # Backtesting engine
│   ├── memo/                      # Memo generator
│   └── utils/                     # Helpers
├── sql/                           # DDL and illustrative transforms
├── data/
│   ├── raw/                       # Raw ingested parquet
│   └── processed/                 # Cleaned + scored parquet
├── docs/
│   └── methodology.md
├── notebooks/                     # (empty — for exploration)
├── tests/                         # (stub — extend as needed)
├── requirements.txt
└── README.md
```

---

## Quick start

```bash
# 1. Clone & enter the project
cd equitylens

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app (first run will fetch data; ~3-5 minutes)
streamlit run app/main.py
```

Then open the link Streamlit prints (typically `http://localhost:8501`).

### Running the pipeline outside Streamlit

```python
from src.config.settings import load_settings
from src.data.ingestion import DataIngestion
from src.models.transforms import DataTransformer
from src.analytics.metrics import MetricsCalculator
from src.analytics.scoring import FactorScorer

settings = load_settings()
raw = DataIngestion(settings.get_universe_tickers(), settings.get_benchmark_ticker()).run_full_ingestion()
# ... see app/pages/data_loader.py for the full pipeline
```

---

## Configuration

Edit `src/config/settings.yaml` to change:

- universe (any list of yfinance tickers)
- factor pillar weights
- rebalance frequency, top-N, max sector weight
- transaction cost assumption
- rating bucket thresholds
- penalty rules

---

## Methodology

A full methodology document lives in [`docs/methodology.md`](docs/methodology.md). Key points:

- Each metric is percentile-ranked across the universe (0–100), with lower-is-better metrics inverted.
- Pillar scores = simple average of their metric ranks.
- Composite = weighted sum of pillar scores, with penalties for excessive leverage, sparse data or negative earnings.
- Rating buckets: Strong Candidate (≥75), Watchlist (≥55), Neutral (≥35), Caution (<35).

---

## Caveats & limitations

- **Survivorship bias.** Backtests use today's S&P 100, not the historical universe.
- **Static market cap.** Valuation uses current market cap, biasing historical P/E etc.
- **yfinance data quality.** Fundamentals can lag, be missing or be restated.
- **Simplified transaction costs.** Turnover × bps only — no bid/ask, no market impact.
- **This is not financial advice.**

---

## Future enhancements

- True point-in-time market cap reconstruction (shares × historical price)
- Alternative data signals (sentiment, earnings revisions, insider trading)
- International universe expansion (ASX 50, FTSE 100)
- Risk-parity and minimum-variance portfolio construction
- PDF export for research memos
- Scheduled refresh + email alerts for new Strong Candidates
- Paper-trading integration

---

## License

MIT

---

*Built as a quantamental research showcase — for MBA, finance, and strategy portfolios.*
