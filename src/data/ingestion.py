"""
Data ingestion module for EquityLens.

Fetches market data from yfinance including price history,
company metadata, financial statements, and benchmark prices.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Canonical field‐name mappings for yfinance financial statements.
# yfinance may return camelCase, PascalCase, or space‐separated variants
# depending on the version and ticker. We normalise to a single key.
_INCOME_STMT_FIELDS: dict[str, list[str]] = {
    "revenue": ["Total Revenue", "TotalRevenue", "totalRevenue"],
    "ebitda": ["EBITDA", "Ebitda", "ebitda"],
    "ebit": ["EBIT", "Ebit", "ebit"],
    "net_income": [
        "Net Income",
        "NetIncome",
        "netIncome",
        "Net Income Common Stockholders",
        "NetIncomeCommonStockholders",
    ],
    "eps": [
        "Basic EPS",
        "BasicEPS",
        "basicEPS",
        "Diluted EPS",
        "DilutedEPS",
    ],
}

_BALANCE_SHEET_FIELDS: dict[str, list[str]] = {
    "total_assets": ["Total Assets", "TotalAssets", "totalAssets"],
    "total_equity": [
        "Stockholders Equity",
        "StockholdersEquity",
        "stockholdersEquity",
        "Total Stockholders Equity",
        "Ordinary Shares Number",
    ],
    "total_debt": [
        "Total Debt",
        "TotalDebt",
        "totalDebt",
        "Long Term Debt",
        "LongTermDebt",
    ],
    "cash": [
        "Cash And Cash Equivalents",
        "CashAndCashEquivalents",
        "cashAndCashEquivalents",
        "Cash Cash Equivalents And Short Term Investments",
    ],
}

_CASHFLOW_FIELDS: dict[str, list[str]] = {
    "free_cash_flow": [
        "Free Cash Flow",
        "FreeCashFlow",
        "freeCashFlow",
    ],
}


def _resolve_field(
    df: pd.DataFrame, candidates: list[str]
) -> pd.Series | None:
    """Return the first matching row from *df* whose index label is in *candidates*.

    yfinance financial‐statement DataFrames have line‐item names as the
    index and reporting dates as columns.  This helper searches the index
    for the first recognised name variant.
    """
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    return None


class DataIngestion:
    """Fetches market data from yfinance for a universe of stocks."""

    def __init__(
        self,
        tickers: list[str],
        benchmark_ticker: str = "^GSPC",
        raw_data_dir: str = "data/raw",
    ) -> None:
        self.tickers = [t.upper().strip() for t in tickers]
        self.benchmark_ticker = benchmark_ticker
        self.raw_data_dir = Path(raw_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "DataIngestion initialised with %d tickers, benchmark=%s",
            len(self.tickers),
            self.benchmark_ticker,
        )

    # ------------------------------------------------------------------
    # Company metadata
    # ------------------------------------------------------------------

    def fetch_company_metadata(self) -> pd.DataFrame:
        """Fetch company info for each ticker.

        Returns a DataFrame with columns:
            ticker, name, sector, industry, exchange, market_cap,
            currency, description
        Tickers that fail to fetch are silently skipped.
        """
        records: list[dict] = []
        for ticker in self.tickers:
            logger.info("Fetching metadata for %s", ticker)
            try:
                info = yf.Ticker(ticker).info
                records.append(
                    {
                        "ticker": ticker,
                        "name": info.get("longName") or info.get("shortName", ""),
                        "sector": info.get("sector", ""),
                        "industry": info.get("industry", ""),
                        "exchange": info.get("exchange", ""),
                        "market_cap": info.get("marketCap"),
                        "currency": info.get("currency", ""),
                        "description": info.get("longBusinessSummary", ""),
                    }
                )
            except Exception:
                logger.warning(
                    "Failed to fetch metadata for %s – skipping", ticker, exc_info=True
                )

        df = pd.DataFrame(records)
        logger.info("Fetched metadata for %d / %d tickers", len(df), len(self.tickers))
        return df

    # ------------------------------------------------------------------
    # Price history
    # ------------------------------------------------------------------

    def fetch_price_history(self, period: str = "2y") -> pd.DataFrame:
        """Fetch daily OHLCV + adjusted close for all tickers (batch).

        Returns a long‐format DataFrame with columns:
            ticker, date, open, high, low, close, adj_close, volume
        """
        logger.info(
            "Batch‐fetching price history for %d tickers, period=%s",
            len(self.tickers),
            period,
        )
        try:
            raw = yf.download(
                tickers=self.tickers,
                period=period,
                group_by="ticker",
                auto_adjust=False,
                threads=True,
            )
        except Exception:
            logger.error("Batch price download failed", exc_info=True)
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []

        if len(self.tickers) == 1:
            # yf.download returns a simple DataFrame for a single ticker
            ticker = self.tickers[0]
            chunk = raw.copy()
            chunk = chunk.reset_index()
            chunk.columns = [c.lower().replace(" ", "_") for c in chunk.columns]
            chunk["ticker"] = ticker
            frames.append(chunk)
        else:
            for ticker in self.tickers:
                try:
                    chunk = raw[ticker].dropna(how="all")
                    if chunk.empty:
                        logger.warning("No price data for %s", ticker)
                        continue
                    chunk = chunk.reset_index()
                    chunk.columns = [c.lower().replace(" ", "_") for c in chunk.columns]
                    chunk["ticker"] = ticker
                    frames.append(chunk)
                except KeyError:
                    logger.warning("Ticker %s not found in download results", ticker)

        if not frames:
            logger.warning("No price data fetched for any ticker")
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)

        # Normalise column names
        col_map = {
            "adj_close": "adj_close",
            "adjclose": "adj_close",
            "adj.close": "adj_close",
        }
        df.rename(columns=col_map, inplace=True)

        desired_cols = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        existing = [c for c in desired_cols if c in df.columns]
        df = df[existing]

        logger.info("Price history: %d rows across %d tickers", len(df), df["ticker"].nunique())
        return df

    # ------------------------------------------------------------------
    # Financial statements
    # ------------------------------------------------------------------

    def fetch_financial_statements(self) -> pd.DataFrame:
        """Fetch annual financial data from yfinance for each ticker.

        Returns a wide‐format DataFrame with columns:
            ticker, period_end, revenue, ebitda, ebit, net_income, eps,
            total_assets, total_equity, total_debt, cash, free_cash_flow,
            shares_outstanding
        """
        long_records: list[dict] = []

        for ticker in self.tickers:
            logger.info("Fetching financials for %s", ticker)
            try:
                t = yf.Ticker(ticker)
                income_stmt = t.income_stmt
                balance_sheet = t.balance_sheet
                cashflow = t.cashflow

                # Each statement is a DataFrame: rows = line items, cols = dates
                # Collect data in long form first, then pivot.

                # --- Income statement ---
                if income_stmt is not None and not income_stmt.empty:
                    for col_name, candidates in _INCOME_STMT_FIELDS.items():
                        series = _resolve_field(income_stmt, candidates)
                        if series is not None:
                            for date, value in series.items():
                                long_records.append(
                                    {
                                        "ticker": ticker,
                                        "period_end": pd.Timestamp(date),
                                        "metric_name": col_name,
                                        "value": value,
                                    }
                                )

                # --- Balance sheet ---
                if balance_sheet is not None and not balance_sheet.empty:
                    for col_name, candidates in _BALANCE_SHEET_FIELDS.items():
                        series = _resolve_field(balance_sheet, candidates)
                        if series is not None:
                            for date, value in series.items():
                                long_records.append(
                                    {
                                        "ticker": ticker,
                                        "period_end": pd.Timestamp(date),
                                        "metric_name": col_name,
                                        "value": value,
                                    }
                                )

                # --- Cashflow ---
                if cashflow is not None and not cashflow.empty:
                    for col_name, candidates in _CASHFLOW_FIELDS.items():
                        series = _resolve_field(cashflow, candidates)
                        if series is not None:
                            for date, value in series.items():
                                long_records.append(
                                    {
                                        "ticker": ticker,
                                        "period_end": pd.Timestamp(date),
                                        "metric_name": col_name,
                                        "value": value,
                                    }
                                )

                # --- Shares outstanding (from .info) ---
                try:
                    info = t.info
                    shares = info.get("sharesOutstanding")
                    if shares is not None and income_stmt is not None and not income_stmt.empty:
                        # Attach to most recent reporting period
                        latest_date = income_stmt.columns.max()
                        long_records.append(
                            {
                                "ticker": ticker,
                                "period_end": pd.Timestamp(latest_date),
                                "metric_name": "shares_outstanding",
                                "value": shares,
                            }
                        )
                except Exception:
                    logger.debug(
                        "Could not fetch shares outstanding for %s", ticker, exc_info=True
                    )

            except Exception:
                logger.warning(
                    "Failed to fetch financials for %s – skipping", ticker, exc_info=True
                )

        if not long_records:
            logger.warning("No financial data fetched for any ticker")
            return pd.DataFrame()

        long_df = pd.DataFrame(long_records)

        # Pivot to wide format
        wide_df = long_df.pivot_table(
            index=["ticker", "period_end"],
            columns="metric_name",
            values="value",
            aggfunc="first",
        ).reset_index()

        # Flatten column names (pivot_table creates a MultiIndex)
        wide_df.columns.name = None

        # Ensure all expected columns exist
        expected_metrics = [
            "revenue",
            "ebitda",
            "ebit",
            "net_income",
            "eps",
            "total_assets",
            "total_equity",
            "total_debt",
            "cash",
            "free_cash_flow",
            "shares_outstanding",
        ]
        for col in expected_metrics:
            if col not in wide_df.columns:
                wide_df[col] = None

        # Reorder
        final_cols = ["ticker", "period_end"] + expected_metrics
        wide_df = wide_df[final_cols]
        wide_df = wide_df.sort_values(["ticker", "period_end"]).reset_index(drop=True)

        logger.info(
            "Financial statements: %d rows across %d tickers",
            len(wide_df),
            wide_df["ticker"].nunique(),
        )
        return wide_df

    # ------------------------------------------------------------------
    # Benchmark prices
    # ------------------------------------------------------------------

    def fetch_benchmark_prices(self, period: str = "2y") -> pd.DataFrame:
        """Fetch benchmark index prices.

        Returns a DataFrame with the same format as price history:
            ticker, date, open, high, low, close, adj_close, volume
        """
        logger.info(
            "Fetching benchmark prices for %s, period=%s",
            self.benchmark_ticker,
            period,
        )
        try:
            raw = yf.download(
                tickers=self.benchmark_ticker,
                period=period,
                auto_adjust=False,
                threads=True,
            )
        except Exception:
            logger.error("Benchmark price download failed", exc_info=True)
            return pd.DataFrame()

        if raw.empty:
            logger.warning("No benchmark price data returned")
            return pd.DataFrame()

        # yfinance may return MultiIndex columns (field, ticker); flatten.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.reset_index()
        df.columns = [
            (c[0] if isinstance(c, tuple) else c).lower().replace(" ", "_")
            for c in df.columns
        ]
        df["ticker"] = self.benchmark_ticker

        col_map = {
            "adjclose": "adj_close",
            "adj.close": "adj_close",
        }
        df.rename(columns=col_map, inplace=True)

        desired_cols = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        existing = [c for c in desired_cols if c in df.columns]
        df = df[existing]

        logger.info("Benchmark prices: %d rows", len(df))
        return df

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def run_full_ingestion(self) -> dict[str, pd.DataFrame]:
        """Run all ingestion steps.

        Returns a dict with keys:
            ``company_metadata``, ``price_history``, ``financials``,
            ``benchmark_prices``

        Each DataFrame is also persisted to *data/raw/* as a Parquet file.
        """
        logger.info("Starting full ingestion pipeline")

        results: dict[str, pd.DataFrame] = {}

        # 1. Company metadata
        meta_df = self.fetch_company_metadata()
        results["company_metadata"] = meta_df

        # 2. Price history
        price_df = self.fetch_price_history()
        results["price_history"] = price_df

        # 3. Financial statements
        fin_df = self.fetch_financial_statements()
        results["financials"] = fin_df

        # 4. Benchmark prices
        bench_df = self.fetch_benchmark_prices()
        results["benchmark_prices"] = bench_df

        # Persist to parquet
        for name, df in results.items():
            if df.empty:
                logger.warning("Skipping parquet save for empty DataFrame: %s", name)
                continue
            path = self.raw_data_dir / f"{name}.parquet"
            df.to_parquet(path, index=False)
            logger.info("Saved %s to %s (%d rows)", name, path, len(df))

        logger.info("Full ingestion pipeline complete")
        return results
