"""Backtesting engine for factor-based long-only strategies.

This implementation deliberately favours clarity over sophistication.
Key simplifications are documented below and in the README.

Limitations / simplifications
-----------------------------
* Monthly (or quarterly) rebalances on the first available trading day.
* Equal-weight or score-weighted allocation.
* Transaction costs applied as a flat turnover-based drag on the
  rebalance day.
* Survivorship bias: uses whatever tickers are present in the price
  history today — i.e. it does not reconstruct the historical universe.
* Market cap used for valuation is the *current* market cap from
  ``dim_company``.  A fully rigorous backtest would reconstruct historical
  market cap using historical shares * historical price.
* Financial statements are taken "as-of" their ``period_end`` date, which
  understates reporting lag (typically 45-90 days).  A conservative
  ``reporting_lag_days`` parameter can be passed to mitigate this.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analytics.metrics import MetricsCalculator
from src.analytics.scoring import FactorScorer

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simple, honest factor backtester."""

    def __init__(
        self,
        prices: pd.DataFrame,
        financials: pd.DataFrame,
        company: pd.DataFrame,
        benchmark: pd.DataFrame,
        factor_weights: Optional[Dict[str, float]] = None,
        risk_free_rate: float = 0.04,
        reporting_lag_days: int = 60,
    ) -> None:
        self.prices = prices.copy()
        self.financials = financials.copy()
        self.company = company.copy()
        self.benchmark = benchmark.copy()
        self.factor_weights = factor_weights
        self.risk_free_rate = float(risk_free_rate)
        self.reporting_lag_days = int(reporting_lag_days)

        self.prices["date"] = pd.to_datetime(self.prices["date"])
        if not self.benchmark.empty:
            self.benchmark["date"] = pd.to_datetime(self.benchmark["date"])
        if "period_end" in self.financials.columns:
            self.financials["period_end"] = pd.to_datetime(
                self.financials["period_end"]
            )

        # Pre-compute a pivoted adjusted close panel for speed.
        self._price_panel = (
            self.prices[["ticker", "date", "adj_close"]]
            .pivot(index="date", columns="ticker", values="adj_close")
            .sort_index()
        )

    # ------------------------------------------------------------------
    # Date & data helpers
    # ------------------------------------------------------------------
    def get_rebalance_dates(
        self, start_date: str, end_date: str, frequency: str = "monthly"
    ) -> List[pd.Timestamp]:
        """Generate rebalance dates: first trading day of each period."""
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        trading_days = self._price_panel.index
        trading_days = trading_days[(trading_days >= start) & (trading_days <= end)]
        if len(trading_days) == 0:
            return []

        period = {"monthly": "M", "quarterly": "Q"}.get(frequency, "M")
        df = pd.DataFrame({"date": trading_days})
        df["period"] = df["date"].dt.to_period(period)
        first_per_period = df.groupby("period", as_index=False)["date"].min()
        return first_per_period["date"].tolist()

    def score_stocks_at_date(self, as_of_date: pd.Timestamp) -> pd.DataFrame:
        """Score stocks using only data available at ``as_of_date`` (no look-ahead)."""
        px = self.prices[self.prices["date"] <= as_of_date]
        if px.empty:
            return pd.DataFrame()

        # Apply reporting lag: only use financials whose period_end + lag <= as_of_date
        fin = self.financials.copy()
        if not fin.empty and "period_end" in fin.columns:
            cutoff = as_of_date - pd.Timedelta(days=self.reporting_lag_days)
            fin = fin[fin["period_end"] <= cutoff]

        bench = self.benchmark[self.benchmark["date"] <= as_of_date]

        try:
            calc = MetricsCalculator(
                prices=px,
                financials=fin,
                company=self.company,
                benchmark=bench,
            )
            metrics = calc.compute_all_metrics()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Metrics computation failed at %s: %s", as_of_date, exc)
            return pd.DataFrame()

        if metrics.empty:
            return pd.DataFrame()

        scorer = FactorScorer(metrics, self.factor_weights)
        ranked = scorer.get_ranked_stocks()
        if "sector" not in ranked.columns and "sector" in self.company.columns:
            ranked = ranked.merge(
                self.company[["ticker", "sector"]], on="ticker", how="left"
            )
        return ranked

    # ------------------------------------------------------------------
    # Core backtest
    # ------------------------------------------------------------------
    def run_backtest(
        self,
        start_date: str = "2021-01-01",
        end_date: str = "2025-12-31",
        top_n: int = 20,
        frequency: str = "monthly",
        weighting: str = "equal",
        transaction_cost_bps: float = 10.0,
    ) -> Dict[str, Any]:
        """Run the backtest and return cumulative returns + summary."""
        rebal_dates = self.get_rebalance_dates(start_date, end_date, frequency)
        if not rebal_dates:
            raise ValueError("No rebalance dates available in the requested window.")

        tc = transaction_cost_bps / 10000.0
        panel = self._price_panel

        # Daily return panel
        ret_panel = panel.pct_change().fillna(0.0)

        # Active date range = first rebalance -> end_date (bounded by data)
        end_ts = min(pd.Timestamp(end_date), panel.index.max())
        start_ts = rebal_dates[0]
        active_dates = panel.index[(panel.index >= start_ts) & (panel.index <= end_ts)]

        weights_now: pd.Series = pd.Series(dtype=float)  # keyed by ticker
        prev_weights: pd.Series = pd.Series(dtype=float)
        rebalance_history: List[Dict[str, Any]] = []

        daily_records: List[Dict[str, Any]] = []
        rebal_iter = iter(rebal_dates)
        next_rebal = next(rebal_iter, None)

        for d in active_dates:
            # Rebalance if date matches
            if next_rebal is not None and d >= next_rebal:
                ranked = self.score_stocks_at_date(d)
                if not ranked.empty:
                    picks = ranked.head(top_n).copy()
                    if weighting == "equal" or "composite_score" not in picks.columns:
                        picks["weight"] = 1.0 / len(picks)
                    else:
                        s = picks["composite_score"].clip(lower=0).fillna(0)
                        total = s.sum()
                        picks["weight"] = (
                            s / total if total > 0 else 1.0 / len(picks)
                        )
                    prev_weights = weights_now.copy()
                    weights_now = pd.Series(
                        picks["weight"].to_numpy(),
                        index=picks["ticker"].to_numpy(),
                    )
                    # Turnover = sum(abs(new - old)) treating missing as 0
                    all_idx = prev_weights.index.union(weights_now.index)
                    turnover = float(
                        (
                            weights_now.reindex(all_idx, fill_value=0.0)
                            - prev_weights.reindex(all_idx, fill_value=0.0)
                        )
                        .abs()
                        .sum()
                    )
                    rebalance_history.append(
                        {
                            "date": d,
                            "holdings": picks["ticker"].tolist(),
                            "turnover": turnover,
                        }
                    )
                    tc_drag = tc * turnover
                else:
                    tc_drag = 0.0

                # Advance to next rebal
                while next_rebal is not None and d >= next_rebal:
                    next_rebal = next(rebal_iter, None)
            else:
                tc_drag = 0.0

            # Compute day's portfolio return using weights held going into the day
            if not weights_now.empty:
                day_rets = ret_panel.loc[d].reindex(weights_now.index).fillna(0.0)
                port_ret = float((weights_now * day_rets).sum()) - tc_drag
            else:
                port_ret = 0.0

            daily_records.append({"date": d, "strategy_return": port_ret})

        daily = pd.DataFrame(daily_records).set_index("date")

        # Benchmark alignment
        if not self.benchmark.empty:
            bench = (
                self.benchmark.set_index("date")["adj_close"]
                .reindex(daily.index)
                .ffill()
            )
            daily["benchmark_return"] = bench.pct_change().fillna(0.0)
        else:
            daily["benchmark_return"] = 0.0

        daily["strategy_cumulative"] = (1 + daily["strategy_return"]).cumprod()
        daily["benchmark_cumulative"] = (1 + daily["benchmark_return"]).cumprod()

        summary = {
            "strategy": self._summary_stats(daily["strategy_return"]),
            "benchmark": self._summary_stats(daily["benchmark_return"]),
        }
        summary["excess_return"] = (
            summary["strategy"]["annualized_return"]
            - summary["benchmark"]["annualized_return"]
        )
        tracking_error = float(
            (daily["strategy_return"] - daily["benchmark_return"]).std()
            * np.sqrt(252)
        )
        summary["tracking_error"] = tracking_error
        summary["information_ratio"] = (
            summary["excess_return"] / tracking_error if tracking_error > 0 else float("nan")
        )

        # Yearly returns
        yearly = (
            daily[["strategy_return", "benchmark_return"]]
            .groupby(daily.index.year)
            .apply(lambda x: (1 + x).prod() - 1)
        )
        yearly["excess"] = yearly["strategy_return"] - yearly["benchmark_return"]
        yearly = yearly.reset_index().rename(columns={"index": "year"})
        if "date" in yearly.columns:
            yearly = yearly.rename(columns={"date": "year"})

        return {
            "daily_returns": daily.reset_index(),
            "summary": summary,
            "yearly_returns": yearly,
            "rebalance_history": rebalance_history,
            "metadata": {
                "start_date": start_date,
                "end_date": end_date,
                "top_n": top_n,
                "frequency": frequency,
                "weighting": weighting,
                "transaction_cost_bps": transaction_cost_bps,
                "reporting_lag_days": self.reporting_lag_days,
                "n_rebalances": len(rebalance_history),
            },
        }

    # ------------------------------------------------------------------
    def _summary_stats(self, returns: pd.Series) -> Dict[str, float]:
        if returns.empty:
            return {k: float("nan") for k in [
                "total_return",
                "annualized_return",
                "annualized_volatility",
                "sharpe_ratio",
                "max_drawdown",
            ]}
        total = float((1 + returns).prod() - 1)
        ann_ret = float((1 + returns.mean()) ** 252 - 1)
        ann_vol = float(returns.std() * np.sqrt(252))
        sharpe = (
            (ann_ret - self.risk_free_rate) / ann_vol if ann_vol > 0 else float("nan")
        )
        equity = (1 + returns).cumprod()
        dd = (equity / equity.cummax() - 1.0).min()
        return {
            "total_return": total,
            "annualized_return": ann_ret,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": float(dd),
        }
