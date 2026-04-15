"""Data transformation layer for EquityLens.

Transforms raw ingested data into clean analytical models following
a medallion architecture: bronze (raw) -> silver (clean) -> gold (aggregated).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical sector name mapping to standardise common variations.
_SECTOR_ALIASES: dict[str, str] = {
    "tech": "Technology",
    "technology": "Technology",
    "information technology": "Technology",
    "it": "Technology",
    "health care": "Healthcare",
    "healthcare": "Healthcare",
    "health": "Healthcare",
    "financials": "Financials",
    "financial": "Financials",
    "financial services": "Financials",
    "consumer discretionary": "Consumer Discretionary",
    "consumer cyclical": "Consumer Discretionary",
    "consumer staples": "Consumer Staples",
    "consumer defensive": "Consumer Staples",
    "communication services": "Communication Services",
    "communication": "Communication Services",
    "telecommunications": "Communication Services",
    "telecom": "Communication Services",
    "industrials": "Industrials",
    "industrial": "Industrials",
    "energy": "Energy",
    "materials": "Materials",
    "basic materials": "Materials",
    "real estate": "Real Estate",
    "utilities": "Utilities",
}


def _standardise_sector(sector: str | None) -> str:
    """Map a raw sector string to its canonical form."""
    if sector is None or (isinstance(sector, float) and np.isnan(sector)):
        return "Unknown"
    cleaned = str(sector).strip()
    if not cleaned:
        return "Unknown"
    return _SECTOR_ALIASES.get(cleaned.lower(), cleaned.title())


def _clean_company_name(name: str | None) -> str | None:
    """Strip whitespace and normalise casing for a company name."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    cleaned = str(name).strip()
    # Collapse multiple spaces
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else None


def _ensure_columns(
    df: pd.DataFrame,
    required: list[str],
    context: str,
) -> pd.DataFrame:
    """Verify that *required* columns exist, adding missing ones as NaN.

    Logs a warning for every column that had to be synthesised.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning(
            "%s: missing columns %s -- filled with NaN",
            context,
            missing,
        )
        for col in missing:
            df[col] = np.nan
    return df


class DataTransformer:
    """Transforms raw ingested data into clean analytical models.

    Each ``build_*`` method accepts a raw :class:`~pandas.DataFrame`,
    applies cleaning / enrichment logic, and returns a new DataFrame
    conforming to the target schema.  Call :meth:`run_all_transforms`
    to execute every transformation in one shot.
    """

    # ------------------------------------------------------------------
    # dim_company
    # ------------------------------------------------------------------
    def build_dim_company(self, raw_metadata: pd.DataFrame) -> pd.DataFrame:
        """Build a clean company dimension table.

        Parameters
        ----------
        raw_metadata:
            Raw company metadata.  Expected columns include *ticker*,
            *company_name* (or *shortName* / *longName*), *sector*,
            *industry*, *exchange*, *market_cap* (or *marketCap*),
            *currency*, and *description* (or *longBusinessSummary*).

        Returns
        -------
        pd.DataFrame
            Columns: ``ticker, company_name, sector, industry, exchange,
            market_cap, currency, description``.
        """
        if raw_metadata.empty:
            logger.warning("build_dim_company: received empty DataFrame")
            return pd.DataFrame(
                columns=[
                    "ticker", "company_name", "sector", "industry",
                    "exchange", "market_cap", "currency", "description",
                ]
            )

        df = raw_metadata.copy()

        # Normalise alternative column names produced by different data sources.
        rename_map: dict[str, str] = {}
        if "shortName" in df.columns and "company_name" not in df.columns:
            rename_map["shortName"] = "company_name"
        if "longName" in df.columns and "company_name" not in df.columns:
            rename_map["longName"] = "company_name"
        if "name" in df.columns and "company_name" not in df.columns:
            rename_map["name"] = "company_name"
        if "marketCap" in df.columns and "market_cap" not in df.columns:
            rename_map["marketCap"] = "market_cap"
        if "longBusinessSummary" in df.columns and "description" not in df.columns:
            rename_map["longBusinessSummary"] = "description"
        if rename_map:
            df = df.rename(columns=rename_map)

        target_cols = [
            "ticker", "company_name", "sector", "industry",
            "exchange", "market_cap", "currency", "description",
        ]
        df = _ensure_columns(df, target_cols, "build_dim_company")

        # Clean values
        df["sector"] = df["sector"].apply(_standardise_sector)
        df["industry"] = df["industry"].fillna("Unknown").astype(str).str.strip()
        df["company_name"] = df["company_name"].apply(_clean_company_name)
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
        df["exchange"] = df["exchange"].astype(str).str.strip().str.upper()
        df["currency"] = df["currency"].astype(str).str.strip().str.upper()

        # Coerce market_cap to numeric
        df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")

        # De-duplicate by ticker, keeping the first occurrence
        before = len(df)
        df = df.drop_duplicates(subset=["ticker"], keep="first")
        after = len(df)
        if before != after:
            logger.warning(
                "build_dim_company: removed %d duplicate ticker(s)", before - after
            )

        return df[target_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    # fct_daily_prices
    # ------------------------------------------------------------------
    def build_fct_daily_prices(self, raw_prices: pd.DataFrame) -> pd.DataFrame:
        """Build a clean daily price fact table.

        Parameters
        ----------
        raw_prices:
            Raw daily OHLCV data.  Expected columns: *ticker*, *date*,
            *open*, *high*, *low*, *close*, *adj_close* (or *adjclose* /
            *Adj Close*), *volume*.

        Returns
        -------
        pd.DataFrame
            Columns: ``ticker, date, open, high, low, close, adj_close, volume``.
            Sorted by ``(ticker, date)`` with small gaps (<=5 trading days)
            forward-filled per ticker.
        """
        if raw_prices.empty:
            logger.warning("build_fct_daily_prices: received empty DataFrame")
            return pd.DataFrame(
                columns=[
                    "ticker", "date", "open", "high", "low",
                    "close", "adj_close", "volume",
                ]
            )

        df = raw_prices.copy()

        # Normalise alternative column names
        rename_map: dict[str, str] = {}
        for alt in ("adjclose", "Adj Close", "adjClose", "adjusted_close"):
            if alt in df.columns and "adj_close" not in df.columns:
                rename_map[alt] = "adj_close"
                break
        if "Date" in df.columns and "date" not in df.columns:
            rename_map["Date"] = "date"
        if "Ticker" in df.columns and "ticker" not in df.columns:
            rename_map["Ticker"] = "ticker"
        if rename_map:
            df = df.rename(columns=rename_map)

        target_cols = [
            "ticker", "date", "open", "high", "low",
            "close", "adj_close", "volume",
        ]
        df = _ensure_columns(df, target_cols, "build_fct_daily_prices")

        # Coerce types
        numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

        # Drop rows where date failed to parse
        bad_dates = df["date"].isna().sum()
        if bad_dates:
            logger.warning(
                "build_fct_daily_prices: dropping %d rows with unparseable dates",
                bad_dates,
            )
            df = df.dropna(subset=["date"])

        # Remove rows where all price columns are null
        price_cols = ["open", "high", "low", "close", "adj_close"]
        all_null_mask = df[price_cols].isna().all(axis=1)
        n_all_null = all_null_mask.sum()
        if n_all_null:
            logger.warning(
                "build_fct_daily_prices: dropping %d rows with all-null prices",
                n_all_null,
            )
            df = df[~all_null_mask]

        # De-duplicate
        before = len(df)
        df = df.drop_duplicates(subset=["ticker", "date"], keep="last")
        after = len(df)
        if before != after:
            logger.warning(
                "build_fct_daily_prices: removed %d duplicate (ticker, date) rows",
                before - after,
            )

        # Sort
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

        # Forward-fill small gaps (<=5 consecutive NaN days) per ticker
        ffill_cols = ["open", "high", "low", "close", "adj_close", "volume"]
        df[ffill_cols] = df.groupby("ticker")[ffill_cols].transform(
            lambda s: s.ffill(limit=5)
        )

        return df[target_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    # fct_financial_periods
    # ------------------------------------------------------------------
    def build_fct_financial_periods(
        self, raw_financials: pd.DataFrame
    ) -> pd.DataFrame:
        """Build a clean financial periods fact table.

        Parameters
        ----------
        raw_financials:
            Raw financial statement data.  Expected columns include
            *ticker*, *period_end* (or *date* / *asOfDate*), and various
            financial metrics.

        Returns
        -------
        pd.DataFrame
            Columns: ``ticker, period_end, fiscal_year, revenue, ebitda,
            ebit, net_income, eps, total_assets, total_equity, total_debt,
            cash, free_cash_flow, shares_outstanding``.
        """
        if raw_financials.empty:
            logger.warning("build_fct_financial_periods: received empty DataFrame")
            return pd.DataFrame(
                columns=[
                    "ticker", "period_end", "fiscal_year", "revenue",
                    "ebitda", "ebit", "net_income", "eps", "total_assets",
                    "total_equity", "total_debt", "cash", "free_cash_flow",
                    "shares_outstanding",
                ]
            )

        df = raw_financials.copy()

        # Normalise column names
        col_aliases: dict[str, str] = {
            "asOfDate": "period_end",
            "date": "period_end",
            "Date": "period_end",
            "TotalRevenue": "revenue",
            "totalRevenue": "revenue",
            "total_revenue": "revenue",
            "EBITDA": "ebitda",
            "Ebitda": "ebitda",
            "EBIT": "ebit",
            "Ebit": "ebit",
            "NetIncome": "net_income",
            "netIncome": "net_income",
            "BasicEPS": "eps",
            "basicEps": "eps",
            "dilutedEps": "eps",
            "DilutedEPS": "eps",
            "TotalAssets": "total_assets",
            "totalAssets": "total_assets",
            "StockholdersEquity": "total_equity",
            "stockholdersEquity": "total_equity",
            "total_stockholder_equity": "total_equity",
            "TotalDebt": "total_debt",
            "totalDebt": "total_debt",
            "CashAndCashEquivalents": "cash",
            "cashAndCashEquivalents": "cash",
            "cash_and_cash_equivalents": "cash",
            "FreeCashFlow": "free_cash_flow",
            "freeCashFlow": "free_cash_flow",
            "ShareIssued": "shares_outstanding",
            "sharesOutstanding": "shares_outstanding",
            "shares_outstanding": "shares_outstanding",
            "Ticker": "ticker",
        }
        rename_map = {}
        for alt, canonical in col_aliases.items():
            if alt in df.columns and canonical not in df.columns:
                rename_map[alt] = canonical
        if rename_map:
            df = df.rename(columns=rename_map)

        target_cols = [
            "ticker", "period_end", "fiscal_year", "revenue", "ebitda",
            "ebit", "net_income", "eps", "total_assets", "total_equity",
            "total_debt", "cash", "free_cash_flow", "shares_outstanding",
        ]
        df = _ensure_columns(df, target_cols, "build_fct_financial_periods")

        # Coerce types
        df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

        bad_dates = df["period_end"].isna().sum()
        if bad_dates:
            logger.warning(
                "build_fct_financial_periods: dropping %d rows with unparseable period_end",
                bad_dates,
            )
            df = df.dropna(subset=["period_end"])

        numeric_cols = [
            "revenue", "ebitda", "ebit", "net_income", "eps",
            "total_assets", "total_equity", "total_debt", "cash",
            "free_cash_flow", "shares_outstanding",
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Derive fiscal_year from period_end
        df["fiscal_year"] = df["period_end"].dt.year

        # De-duplicate by (ticker, period_end), keeping last
        before = len(df)
        df = df.drop_duplicates(subset=["ticker", "period_end"], keep="last")
        after = len(df)
        if before != after:
            logger.warning(
                "build_fct_financial_periods: removed %d duplicate (ticker, period_end) rows",
                before - after,
            )

        # Sort
        df = df.sort_values(["ticker", "period_end"]).reset_index(drop=True)

        return df[target_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    # fct_benchmark_prices
    # ------------------------------------------------------------------
    def build_fct_benchmark_prices(
        self, raw_benchmark: pd.DataFrame
    ) -> pd.DataFrame:
        """Build a clean benchmark price table.

        Parameters
        ----------
        raw_benchmark:
            Raw benchmark OHLCV data (e.g. S&P 500, Russell 2000).
            Expected columns: *date*, *benchmark_ticker* (or *ticker*),
            *close*, *adj_close*, *volume*.

        Returns
        -------
        pd.DataFrame
            Columns: ``date, benchmark_ticker, close, adj_close, volume``.
        """
        if raw_benchmark.empty:
            logger.warning("build_fct_benchmark_prices: received empty DataFrame")
            return pd.DataFrame(
                columns=["date", "benchmark_ticker", "close", "adj_close", "volume"]
            )

        df = raw_benchmark.copy()

        # Normalise column names
        rename_map: dict[str, str] = {}
        if "ticker" in df.columns and "benchmark_ticker" not in df.columns:
            rename_map["ticker"] = "benchmark_ticker"
        if "Ticker" in df.columns and "benchmark_ticker" not in df.columns:
            rename_map["Ticker"] = "benchmark_ticker"
        if "Date" in df.columns and "date" not in df.columns:
            rename_map["Date"] = "date"
        for alt in ("adjclose", "Adj Close", "adjClose", "adjusted_close"):
            if alt in df.columns and "adj_close" not in df.columns:
                rename_map[alt] = "adj_close"
                break
        if rename_map:
            df = df.rename(columns=rename_map)

        target_cols = ["date", "benchmark_ticker", "close", "adj_close", "volume"]
        df = _ensure_columns(df, target_cols, "build_fct_benchmark_prices")

        # Coerce types
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ("close", "adj_close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["benchmark_ticker"] = (
            df["benchmark_ticker"].astype(str).str.strip().str.upper()
        )

        bad_dates = df["date"].isna().sum()
        if bad_dates:
            logger.warning(
                "build_fct_benchmark_prices: dropping %d rows with unparseable dates",
                bad_dates,
            )
            df = df.dropna(subset=["date"])

        # De-duplicate
        before = len(df)
        df = df.drop_duplicates(subset=["date", "benchmark_ticker"], keep="last")
        after = len(df)
        if before != after:
            logger.warning(
                "build_fct_benchmark_prices: removed %d duplicate rows",
                before - after,
            )

        df = df.sort_values(["benchmark_ticker", "date"]).reset_index(drop=True)

        return df[target_cols].reset_index(drop=True)

    # ------------------------------------------------------------------
    # run_all_transforms
    # ------------------------------------------------------------------
    def run_all_transforms(
        self, raw_data: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Execute every transformation and return cleaned tables.

        Parameters
        ----------
        raw_data:
            Dictionary with raw DataFrames.  Expected keys (all optional):
            ``"metadata"``, ``"prices"``, ``"financials"``, ``"benchmark"``.
            Missing keys are silently skipped and an empty DataFrame with the
            correct schema is produced for that table.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys: ``dim_company``, ``fct_daily_prices``,
            ``fct_financial_periods``, ``fct_benchmark_prices``.
        """
        results: dict[str, pd.DataFrame] = {}

        metadata = raw_data.get("metadata", pd.DataFrame())
        results["dim_company"] = self.build_dim_company(metadata)
        logger.info(
            "dim_company: %d rows", len(results["dim_company"])
        )

        prices = raw_data.get("prices", pd.DataFrame())
        results["fct_daily_prices"] = self.build_fct_daily_prices(prices)
        logger.info(
            "fct_daily_prices: %d rows", len(results["fct_daily_prices"])
        )

        financials = raw_data.get("financials", pd.DataFrame())
        results["fct_financial_periods"] = self.build_fct_financial_periods(financials)
        logger.info(
            "fct_financial_periods: %d rows", len(results["fct_financial_periods"])
        )

        benchmark = raw_data.get("benchmark", pd.DataFrame())
        results["fct_benchmark_prices"] = self.build_fct_benchmark_prices(benchmark)
        logger.info(
            "fct_benchmark_prices: %d rows", len(results["fct_benchmark_prices"])
        )

        return results
