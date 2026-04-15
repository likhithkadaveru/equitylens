"""Portfolio construction and analytics for EquityLens.

Builds long-only equity portfolios from ranked stocks and computes
portfolio-level analytics (return, volatility, drawdown, Sharpe, sector mix).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PortfolioConstructor:
    """Builds and analyzes long-only equity portfolios."""

    def __init__(
        self,
        ranked_stocks: pd.DataFrame,
        prices: pd.DataFrame,
        benchmark: pd.DataFrame,
        risk_free_rate: float = 0.04,
    ) -> None:
        """Initialise the portfolio constructor.

        Parameters
        ----------
        ranked_stocks
            Output of :meth:`FactorScorer.get_ranked_stocks`. Must contain
            ``ticker``, ``composite_score``, ``sector`` and ideally
            ``company_name`` plus key metrics.
        prices
            Cleaned daily prices fact table (``fct_daily_prices``) with
            ``ticker``, ``date`` and ``adj_close``.
        benchmark
            Cleaned benchmark price table (``fct_benchmark_prices``) with
            ``date`` and ``adj_close``.
        risk_free_rate
            Annualised risk-free rate used for the Sharpe ratio.
        """
        self.ranked = ranked_stocks.copy()
        self.prices = prices.copy()
        self.benchmark = benchmark.copy()
        self.risk_free_rate = float(risk_free_rate)

        if "date" in self.prices.columns:
            self.prices["date"] = pd.to_datetime(self.prices["date"])
        if not self.benchmark.empty and "date" in self.benchmark.columns:
            self.benchmark["date"] = pd.to_datetime(self.benchmark["date"])

    # ------------------------------------------------------------------
    # Selection & weighting
    # ------------------------------------------------------------------
    def select_holdings(
        self,
        top_n: int = 20,
        min_score: float = 0.0,
        max_sector_weight: float = 0.30,
    ) -> pd.DataFrame:
        """Select top-N stocks by composite score with a sector-weight cap.

        The cap is enforced in equal-weight space (each stock = 1/N). If any
        sector exceeds ``max_sector_weight``, the lowest-scoring stock in
        that sector is dropped and the next-best candidate is admitted.
        """
        pool = (
            self.ranked[self.ranked["composite_score"] >= min_score]
            .sort_values("composite_score", ascending=False)
            .reset_index(drop=True)
        )
        if pool.empty:
            return pool

        selected = pool.head(top_n).copy()
        remaining = pool.iloc[top_n:].copy()

        def _sector_ok(df: pd.DataFrame) -> bool:
            if df.empty or "sector" not in df.columns:
                return True
            shares = df["sector"].fillna("Unknown").value_counts(normalize=True)
            return bool((shares <= max_sector_weight + 1e-9).all())

        # Iteratively fix sector breaches
        guard = 0
        while not _sector_ok(selected) and not remaining.empty and guard < 200:
            shares = selected["sector"].fillna("Unknown").value_counts(normalize=True)
            worst_sector = shares.idxmax()
            in_sector = selected[selected["sector"].fillna("Unknown") == worst_sector]
            drop_idx = in_sector["composite_score"].idxmin()
            selected = selected.drop(index=drop_idx)

            # Add next best candidate NOT in the over-weight sector if possible
            alt = remaining[
                remaining["sector"].fillna("Unknown") != worst_sector
            ]
            if alt.empty:
                alt = remaining  # fallback, accept sector breach
            pick = alt.iloc[[0]]
            selected = pd.concat([selected, pick], ignore_index=True)
            remaining = remaining.drop(index=pick.index)
            guard += 1

        selected = selected.sort_values(
            "composite_score", ascending=False
        ).reset_index(drop=True)

        cols = [
            c
            for c in [
                "ticker",
                "company_name",
                "sector",
                "industry",
                "composite_score",
                "rating",
                "value_score",
                "quality_score",
                "growth_score",
                "momentum_score",
                "risk_score",
                "market_cap",
                "pe_ratio",
                "roe",
                "return_12m",
            ]
            if c in selected.columns
        ]
        return selected[cols]

    def assign_weights(
        self, holdings: pd.DataFrame, method: str = "equal"
    ) -> pd.DataFrame:
        """Attach a ``weight`` column to the holdings DataFrame."""
        out = holdings.copy()
        n = len(out)
        if n == 0:
            out["weight"] = []
            return out

        if method == "equal":
            out["weight"] = 1.0 / n
        elif method == "score_weighted":
            scores = out["composite_score"].clip(lower=0).fillna(0).to_numpy()
            total = scores.sum()
            out["weight"] = scores / total if total > 0 else 1.0 / n
        else:
            raise ValueError(f"Unknown weighting method: {method}")
        return out

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------
    def _portfolio_daily_returns(
        self, holdings: pd.DataFrame, lookback_days: int = 252
    ) -> pd.Series:
        """Compute daily portfolio returns over the trailing lookback window."""
        if holdings.empty or self.prices.empty:
            return pd.Series(dtype=float)

        tickers = holdings["ticker"].tolist()
        weights = dict(zip(holdings["ticker"], holdings["weight"]))

        px = (
            self.prices[self.prices["ticker"].isin(tickers)][
                ["ticker", "date", "adj_close"]
            ]
            .pivot(index="date", columns="ticker", values="adj_close")
            .sort_index()
        )
        if px.empty:
            return pd.Series(dtype=float)

        px = px.tail(lookback_days + 1)
        rets = px.pct_change().dropna(how="all")

        # Align weights to columns we actually have prices for
        w = pd.Series({t: weights.get(t, 0.0) for t in rets.columns})
        if w.sum() > 0:
            w = w / w.sum()
        port_rets = (rets * w).sum(axis=1)
        return port_rets

    def _benchmark_daily_returns(self, lookback_days: int = 252) -> pd.Series:
        if self.benchmark.empty:
            return pd.Series(dtype=float)
        bench = (
            self.benchmark.sort_values("date")
            .set_index("date")["adj_close"]
            .tail(lookback_days + 1)
        )
        return bench.pct_change().dropna()

    @staticmethod
    def _max_drawdown(returns: pd.Series) -> float:
        if returns.empty:
            return float("nan")
        equity = (1 + returns).cumprod()
        peak = equity.cummax()
        dd = (equity / peak) - 1.0
        return float(dd.min())

    def compute_portfolio_metrics(
        self, holdings: pd.DataFrame, lookback_days: int = 252
    ) -> Dict[str, Any]:
        """Compute headline portfolio analytics."""
        port = self._portfolio_daily_returns(holdings, lookback_days)
        bench = self._benchmark_daily_returns(lookback_days)

        def _summary(returns: pd.Series) -> Dict[str, float]:
            if returns.empty:
                return {
                    "total_return": float("nan"),
                    "annualized_return": float("nan"),
                    "annualized_volatility": float("nan"),
                    "sharpe_ratio": float("nan"),
                    "max_drawdown": float("nan"),
                }
            total = float((1 + returns).prod() - 1)
            ann_ret = float((1 + returns.mean()) ** 252 - 1)
            ann_vol = float(returns.std() * np.sqrt(252))
            sharpe = (
                (ann_ret - self.risk_free_rate) / ann_vol
                if ann_vol > 0
                else float("nan")
            )
            return {
                "total_return": total,
                "annualized_return": ann_ret,
                "annualized_volatility": ann_vol,
                "sharpe_ratio": sharpe,
                "max_drawdown": self._max_drawdown(returns),
            }

        port_stats = _summary(port)
        bench_stats = _summary(bench)

        # Weighted-average fundamentals
        def _wavg(col: str) -> float:
            if col not in holdings.columns:
                return float("nan")
            vals = holdings[col].astype(float)
            w = holdings["weight"].astype(float)
            mask = vals.notna() & w.notna()
            if mask.sum() == 0 or w[mask].sum() == 0:
                return float("nan")
            return float((vals[mask] * w[mask]).sum() / w[mask].sum())

        sector_alloc = (
            holdings.groupby(holdings["sector"].fillna("Unknown"))["weight"]
            .sum()
            .sort_values(ascending=False)
            .to_dict()
        )

        top5 = (
            holdings.nlargest(min(5, len(holdings)), "weight")["weight"].sum()
            if len(holdings) > 0
            else 0.0
        )

        return {
            "portfolio": port_stats,
            "benchmark": bench_stats,
            "excess_return": (
                port_stats["annualized_return"] - bench_stats["annualized_return"]
            )
            if not np.isnan(port_stats["annualized_return"])
            and not np.isnan(bench_stats["annualized_return"])
            else float("nan"),
            "avg_composite_score": _wavg("composite_score"),
            "avg_pe": _wavg("pe_ratio"),
            "avg_roe": _wavg("roe"),
            "avg_return_12m": _wavg("return_12m"),
            "sector_allocation": sector_alloc,
            "top5_concentration": float(top5),
            "n_holdings": int(len(holdings)),
            "portfolio_daily_returns": port,
            "benchmark_daily_returns": bench,
        }

    def get_portfolio_summary(
        self,
        top_n: int = 20,
        method: str = "equal",
        max_sector_weight: float = 0.30,
        lookback_days: int = 252,
    ) -> Dict[str, Any]:
        """End-to-end: select, weight, and analyse."""
        holdings = self.select_holdings(
            top_n=top_n, max_sector_weight=max_sector_weight
        )
        holdings = self.assign_weights(holdings, method=method)
        metrics = self.compute_portfolio_metrics(holdings, lookback_days=lookback_days)
        return {"holdings": holdings, "metrics": metrics}
