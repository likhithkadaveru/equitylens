"""Compute valuation, quality, growth, momentum, and risk metrics for equity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MetricsCalculator:
    """Calculates valuation, quality, growth, momentum, and risk metrics for each stock.

    All computations guard against division-by-zero and propagate ``NaN`` for
    missing or nonsensical values (e.g. negative P/E).
    """

    # Trading-day constants used for annualization / look-back windows.
    _TRADING_DAYS_PER_YEAR: int = 252
    _DAYS_1M: int = 21
    _DAYS_3M: int = 63
    _DAYS_6M: int = 126
    _DAYS_12M: int = 252
    _DMA_WINDOW: int = 200

    def __init__(
        self,
        prices: pd.DataFrame,
        financials: pd.DataFrame,
        company: pd.DataFrame,
        benchmark: pd.DataFrame,
    ) -> None:
        """Initialise the calculator with raw data tables.

        Parameters
        ----------
        prices:
            ``fct_daily_prices`` – must contain *ticker*, *date*, *adj_close*.
        financials:
            ``fct_financial_periods`` – must contain *ticker*, *period_end*,
            *revenue*, *ebitda*, *ebit*, *net_income*, *eps*,
            *total_assets*, *total_equity*, *total_debt*, *cash*,
            *free_cash_flow*.  Optional: *cost_of_revenue*.
        company:
            ``dim_company`` – must contain *ticker*, *market_cap*.
            Optional: *company_name*, *sector*.
        benchmark:
            ``fct_benchmark_prices`` – must contain *date*, *adj_close*.
        """
        self.prices = prices.copy()
        self.financials = financials.copy()
        self.company = company.copy()
        self.benchmark = benchmark.copy()

        # Ensure date columns are datetime.
        self.prices["date"] = pd.to_datetime(self.prices["date"])
        self.benchmark["date"] = pd.to_datetime(self.benchmark["date"])
        if "period_end" in self.financials.columns:
            self.financials["period_end"] = pd.to_datetime(self.financials["period_end"])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _latest_financials(self) -> pd.DataFrame:
        """Return the most recent financial row per ticker."""
        return (
            self.financials.sort_values("period_end")
            .groupby("ticker", as_index=False)
            .last()
        )

    def _two_latest_financials(self) -> pd.DataFrame:
        """Return the two most recent financial rows per ticker, tagged as
        ``rank`` 1 (latest) and 2 (prior)."""
        df = self.financials.sort_values("period_end", ascending=False)
        df["_rank"] = df.groupby("ticker").cumcount() + 1
        return df[df["_rank"] <= 2].copy()

    @staticmethod
    def _safe_divide(
        numerator: pd.Series,
        denominator: pd.Series,
        *,
        positive_denominator_only: bool = False,
    ) -> pd.Series:
        """Element-wise division that returns ``NaN`` where the denominator is
        zero or (optionally) negative."""
        mask = denominator == 0
        if positive_denominator_only:
            mask = mask | (denominator < 0)
        result = numerator / denominator.where(~mask, np.nan)
        return result

    # ------------------------------------------------------------------
    # Valuation
    # ------------------------------------------------------------------

    def compute_valuation_metrics(self) -> pd.DataFrame:
        """Compute valuation ratios for each ticker.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *pe_ratio*, *pb_ratio*, *ev_ebitda*, *ev_ebit*,
            *fcf_yield*, *earnings_yield*.
        """
        fin = self._latest_financials()
        merged = fin.merge(self.company[["ticker", "market_cap"]], on="ticker", how="left")

        mcap = merged["market_cap"]
        net_income = merged.get("net_income", pd.Series(np.nan, index=merged.index))
        total_equity = merged.get("total_equity", pd.Series(np.nan, index=merged.index))
        total_debt = merged.get("total_debt", pd.Series(0.0, index=merged.index)).fillna(0.0)
        cash = merged.get("cash", pd.Series(0.0, index=merged.index)).fillna(0.0)
        ebitda = merged.get("ebitda", pd.Series(np.nan, index=merged.index))
        ebit = merged.get("ebit", pd.Series(np.nan, index=merged.index))
        fcf = merged.get("free_cash_flow", pd.Series(np.nan, index=merged.index))

        ev = mcap + total_debt - cash

        pe_ratio = self._safe_divide(mcap, net_income, positive_denominator_only=True)
        pb_ratio = self._safe_divide(mcap, total_equity, positive_denominator_only=True)
        ev_ebitda = self._safe_divide(ev, ebitda, positive_denominator_only=True)
        ev_ebit = self._safe_divide(ev, ebit, positive_denominator_only=True)
        fcf_yield = self._safe_divide(fcf, mcap)
        earnings_yield = self._safe_divide(net_income, mcap)

        return pd.DataFrame(
            {
                "ticker": merged["ticker"],
                "pe_ratio": pe_ratio,
                "pb_ratio": pb_ratio,
                "ev_ebitda": ev_ebitda,
                "ev_ebit": ev_ebit,
                "fcf_yield": fcf_yield,
                "earnings_yield": earnings_yield,
            }
        ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Quality
    # ------------------------------------------------------------------

    def compute_quality_metrics(self) -> pd.DataFrame:
        """Compute profitability / quality ratios for each ticker.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *roe*, *roa*, *gross_margin*, *operating_margin*,
            *net_margin*.
        """
        fin = self._latest_financials()

        net_income = fin.get("net_income", pd.Series(np.nan, index=fin.index))
        total_equity = fin.get("total_equity", pd.Series(np.nan, index=fin.index))
        total_assets = fin.get("total_assets", pd.Series(np.nan, index=fin.index))
        revenue = fin.get("revenue", pd.Series(np.nan, index=fin.index))
        ebit = fin.get("ebit", pd.Series(np.nan, index=fin.index))

        roe = self._safe_divide(net_income, total_equity)
        roa = self._safe_divide(net_income, total_assets)
        operating_margin = self._safe_divide(ebit, revenue)
        net_margin = self._safe_divide(net_income, revenue)

        if "cost_of_revenue" in fin.columns:
            gross_profit = revenue - fin["cost_of_revenue"]
            gross_margin = self._safe_divide(gross_profit, revenue)
        else:
            gross_margin = pd.Series(np.nan, index=fin.index)

        return pd.DataFrame(
            {
                "ticker": fin["ticker"],
                "roe": roe,
                "roa": roa,
                "gross_margin": gross_margin,
                "operating_margin": operating_margin,
                "net_margin": net_margin,
            }
        ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Growth
    # ------------------------------------------------------------------

    def compute_growth_metrics(self) -> pd.DataFrame:
        """Compute year-over-year growth rates using the two most recent periods.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *revenue_growth_yoy*, *ebitda_growth_yoy*,
            *net_income_growth_yoy*, *eps_growth_yoy*.
        """
        two = self._two_latest_financials()
        latest = two[two["_rank"] == 1].set_index("ticker")
        prior = two[two["_rank"] == 2].set_index("ticker")

        # Align on the same set of tickers that have both periods.
        common = latest.index.intersection(prior.index)
        latest = latest.loc[common]
        prior = prior.loc[common]

        def _yoy(col: str) -> pd.Series:
            if col not in latest.columns or col not in prior.columns:
                return pd.Series(np.nan, index=common)
            num = latest[col].values - prior[col].values
            denom = np.abs(prior[col].values)
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.where(denom == 0, np.nan, num / denom)
            return pd.Series(result, index=common)

        growth = pd.DataFrame(
            {
                "ticker": common,
                "revenue_growth_yoy": _yoy("revenue").values,
                "ebitda_growth_yoy": _yoy("ebitda").values,
                "net_income_growth_yoy": _yoy("net_income").values,
                "eps_growth_yoy": _yoy("eps").values,
            }
        ).reset_index(drop=True)

        # Include tickers present in only one period (all growth = NaN).
        all_tickers = self.financials["ticker"].unique()
        missing = set(all_tickers) - set(common)
        if missing:
            missing_df = pd.DataFrame({"ticker": list(missing)})
            growth = pd.concat([growth, missing_df], ignore_index=True)

        return growth

    # ------------------------------------------------------------------
    # Momentum
    # ------------------------------------------------------------------

    def compute_momentum_metrics(self) -> pd.DataFrame:
        """Compute price-momentum signals for each ticker.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *return_1m*, *return_3m*, *return_6m*,
            *return_12m*, *price_vs_200dma*.
        """
        prices = self.prices.sort_values(["ticker", "date"])
        results: list[dict] = []

        for ticker, grp in prices.groupby("ticker"):
            grp = grp.sort_values("date").reset_index(drop=True)
            adj = grp["adj_close"]

            if adj.empty:
                results.append({"ticker": ticker})
                continue

            latest_price = adj.iloc[-1]
            n = len(adj)

            def _period_return(lookback: int) -> float | None:
                if n <= lookback:
                    return np.nan
                old_price = adj.iloc[-(lookback + 1)]
                if old_price == 0 or np.isnan(old_price):
                    return np.nan
                return (latest_price - old_price) / old_price

            dma_200 = adj.iloc[-self._DMA_WINDOW:].mean() if n >= self._DMA_WINDOW else np.nan
            price_vs_200dma = (
                (latest_price - dma_200) / dma_200 if dma_200 and dma_200 != 0 else np.nan
            )

            results.append(
                {
                    "ticker": ticker,
                    "return_1m": _period_return(self._DAYS_1M),
                    "return_3m": _period_return(self._DAYS_3M),
                    "return_6m": _period_return(self._DAYS_6M),
                    "return_12m": _period_return(self._DAYS_12M),
                    "price_vs_200dma": price_vs_200dma,
                }
            )

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Risk
    # ------------------------------------------------------------------

    def compute_risk_metrics(self) -> pd.DataFrame:
        """Compute risk and leverage metrics for each ticker.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *volatility_30d*, *volatility_90d*,
            *max_drawdown_1y*, *beta*, *debt_to_equity*, *net_debt_to_ebitda*.
        """
        prices = self.prices.sort_values(["ticker", "date"])
        benchmark = self.benchmark.sort_values("date")
        bm_returns = benchmark["adj_close"].pct_change().dropna()
        bm_returns_1y = bm_returns.iloc[-self._DAYS_12M:] if len(bm_returns) >= self._DAYS_12M else bm_returns

        price_results: list[dict] = []

        for ticker, grp in prices.groupby("ticker"):
            grp = grp.sort_values("date").reset_index(drop=True)
            daily_ret = grp["adj_close"].pct_change().dropna()
            n = len(daily_ret)
            sqrt_252 = np.sqrt(self._TRADING_DAYS_PER_YEAR)

            # Volatility
            vol_30d = daily_ret.iloc[-30:].std() * sqrt_252 if n >= 30 else np.nan
            vol_90d = daily_ret.iloc[-90:].std() * sqrt_252 if n >= 90 else np.nan

            # Max drawdown (1-year)
            if n >= self._DAYS_12M:
                prices_1y = grp["adj_close"].iloc[-self._DAYS_12M:]
            else:
                prices_1y = grp["adj_close"]
            cum_max = prices_1y.cummax()
            drawdowns = (prices_1y - cum_max) / cum_max.where(cum_max != 0, np.nan)
            max_dd = drawdowns.min() if not drawdowns.empty else np.nan

            # Beta vs benchmark (1-year daily returns)
            stock_ret_1y = daily_ret.iloc[-self._DAYS_12M:] if n >= self._DAYS_12M else daily_ret
            # Align lengths
            min_len = min(len(stock_ret_1y), len(bm_returns_1y))
            if min_len >= 30:
                s = stock_ret_1y.iloc[-min_len:].values
                b = bm_returns_1y.iloc[-min_len:].values
                # Remove pairs with NaN
                valid = ~(np.isnan(s) | np.isnan(b))
                s, b = s[valid], b[valid]
                if len(b) >= 30 and np.var(b, ddof=1) > 0:
                    cov = np.cov(s, b, ddof=1)[0, 1]
                    var = np.var(b, ddof=1)
                    beta = cov / var
                else:
                    beta = np.nan
            else:
                beta = np.nan

            price_results.append(
                {
                    "ticker": ticker,
                    "volatility_30d": vol_30d,
                    "volatility_90d": vol_90d,
                    "max_drawdown_1y": max_dd,
                    "beta": beta,
                }
            )

        risk_prices = pd.DataFrame(price_results)

        # Leverage metrics from financials.
        fin = self._latest_financials()
        total_debt = fin.get("total_debt", pd.Series(np.nan, index=fin.index)).fillna(0.0)
        cash = fin.get("cash", pd.Series(0.0, index=fin.index)).fillna(0.0)
        total_equity = fin.get("total_equity", pd.Series(np.nan, index=fin.index))
        ebitda = fin.get("ebitda", pd.Series(np.nan, index=fin.index))

        leverage = pd.DataFrame(
            {
                "ticker": fin["ticker"],
                "debt_to_equity": self._safe_divide(total_debt, total_equity),
                "net_debt_to_ebitda": self._safe_divide(total_debt - cash, ebitda),
            }
        ).reset_index(drop=True)

        return risk_prices.merge(leverage, on="ticker", how="outer")

    # ------------------------------------------------------------------
    # All-in-one
    # ------------------------------------------------------------------

    def compute_all_metrics(self) -> pd.DataFrame:
        """Merge all metric DataFrames on *ticker* into one wide table.

        Returns
        -------
        pd.DataFrame
            One row per ticker with every computed metric.
        """
        valuation = self.compute_valuation_metrics()
        quality = self.compute_quality_metrics()
        growth = self.compute_growth_metrics()
        momentum = self.compute_momentum_metrics()
        risk = self.compute_risk_metrics()

        merged = valuation
        for df in [quality, growth, momentum, risk]:
            merged = merged.merge(df, on="ticker", how="outer")

        return merged
