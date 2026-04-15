"""Factor scoring and composite ranking engine for equity analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class FactorScorer:
    """Scores stocks on five investment pillars and produces composite rankings.

    The five pillars are **value**, **quality**, **growth**, **momentum**, and
    **risk**.  Each pillar is composed of one or more underlying metrics that
    are percentile-ranked across the universe.  The pillar score is the
    equal-weighted average of its constituent metric ranks.  A weighted
    composite score is then derived, with optional penalty adjustments.
    """

    # ------------------------------------------------------------------
    # Pillar definitions: metric -> direction
    # ------------------------------------------------------------------

    PILLAR_METRICS: dict[str, dict[str, str]] = {
        "value": {
            "pe_ratio": "lower_is_better",
            "pb_ratio": "lower_is_better",
            "ev_ebitda": "lower_is_better",
            "ev_ebit": "lower_is_better",
            "fcf_yield": "higher_is_better",
            "earnings_yield": "higher_is_better",
        },
        "quality": {
            "roe": "higher_is_better",
            "roa": "higher_is_better",
            "operating_margin": "higher_is_better",
            "net_margin": "higher_is_better",
        },
        "growth": {
            "revenue_growth_yoy": "higher_is_better",
            "ebitda_growth_yoy": "higher_is_better",
            "net_income_growth_yoy": "higher_is_better",
        },
        "momentum": {
            "return_1m": "higher_is_better",
            "return_3m": "higher_is_better",
            "return_6m": "higher_is_better",
            "return_12m": "higher_is_better",
            "price_vs_200dma": "higher_is_better",
        },
        "risk": {
            "volatility_30d": "lower_is_better",
            "volatility_90d": "lower_is_better",
            "max_drawdown_1y": "lower_is_better",
            "beta": "lower_is_better",
            "debt_to_equity": "lower_is_better",
            "net_debt_to_ebitda": "lower_is_better",
        },
    }

    DEFAULT_WEIGHTS: dict[str, float] = {
        "value": 0.25,
        "quality": 0.25,
        "growth": 0.20,
        "momentum": 0.20,
        "risk": 0.10,
    }

    # Rating buckets (inclusive lower bound).
    _RATING_THRESHOLDS: list[tuple[float, str]] = [
        (75, "Strong Candidate"),
        (55, "Watchlist"),
        (35, "Neutral"),
        (0, "Caution"),
    ]

    def __init__(
        self,
        metrics_df: pd.DataFrame,
        weights: dict[str, float] | None = None,
    ) -> None:
        """Initialise the scorer.

        Parameters
        ----------
        metrics_df:
            Output of ``MetricsCalculator.compute_all_metrics()``.
        weights:
            Pillar weights summing to 1.0.  Falls back to ``DEFAULT_WEIGHTS``
            when *None*.
        """
        self.metrics_df = metrics_df.copy()
        self.weights = weights if weights is not None else self.DEFAULT_WEIGHTS.copy()

        # Validate weights.
        weight_sum = sum(self.weights.values())
        if not np.isclose(weight_sum, 1.0):
            raise ValueError(
                f"Pillar weights must sum to 1.0, got {weight_sum:.4f}"
            )

    # ------------------------------------------------------------------
    # Percentile ranking
    # ------------------------------------------------------------------

    @staticmethod
    def _percentile_rank(series: pd.Series, direction: str) -> pd.Series:
        """Rank values as percentiles in the range 0--100.

        Parameters
        ----------
        series:
            Raw metric values (may contain ``NaN``).
        direction:
            ``'higher_is_better'`` or ``'lower_is_better'``.

        Returns
        -------
        pd.Series
            Percentile scores where a *higher* value always indicates a more
            favourable outcome.  ``NaN`` inputs remain ``NaN``.
        """
        ranked = series.rank(pct=True, na_option="keep") * 100

        if direction == "lower_is_better":
            ranked = 100 - ranked

        return ranked

    # ------------------------------------------------------------------
    # Pillar scores
    # ------------------------------------------------------------------

    def compute_pillar_scores(self) -> pd.DataFrame:
        """Percentile-rank each metric within its pillar and average into a
        pillar score.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *value_score*, *quality_score*, *growth_score*,
            *momentum_score*, *risk_score*.
        """
        result = self.metrics_df[["ticker"]].copy()

        for pillar, metric_directions in self.PILLAR_METRICS.items():
            ranked_cols: list[pd.Series] = []

            for metric, direction in metric_directions.items():
                if metric not in self.metrics_df.columns:
                    continue  # metric not available -- skip gracefully
                ranked = self._percentile_rank(self.metrics_df[metric], direction)
                ranked_cols.append(ranked)

            if ranked_cols:
                stacked = pd.concat(ranked_cols, axis=1)
                pillar_score = stacked.mean(axis=1, skipna=True)
            else:
                pillar_score = pd.Series(np.nan, index=self.metrics_df.index)

            result[f"{pillar}_score"] = pillar_score

        return result

    # ------------------------------------------------------------------
    # Penalties
    # ------------------------------------------------------------------

    def apply_penalties(self, scores_df: pd.DataFrame) -> pd.DataFrame:
        """Apply rule-based penalties to pillar and composite scores.

        Penalties
        ---------
        1. **High leverage**: ``debt_to_equity > 5`` -- composite reduced by 10.
        2. **Low data completeness**: more than 50 % of all scored metrics are
           ``NaN`` -- composite reduced by 15.
        3. **Negative earnings**: latest ``net_income < 0`` -- quality score
           reduced by 10.

        Parameters
        ----------
        scores_df:
            DataFrame that must contain at minimum *ticker* and the five
            pillar score columns.

        Returns
        -------
        pd.DataFrame
            Copy of *scores_df* with adjusted scores and a
            *penalties_applied* column (semicolon-delimited list).
        """
        df = scores_df.copy()
        penalties: list[list[str]] = [[] for _ in range(len(df))]

        # 1. High leverage penalty on composite.
        if "debt_to_equity" in self.metrics_df.columns:
            dte = self.metrics_df.set_index("ticker")["debt_to_equity"]
            mapped = df["ticker"].map(dte)
            high_leverage = mapped > 5
            df.loc[high_leverage, "composite_score"] = (
                df.loc[high_leverage, "composite_score"] - 10
            )
            for idx in df.index[high_leverage]:
                penalties[idx].append("high_leverage")

        # 2. Data completeness penalty.
        all_metric_cols = []
        for metric_directions in self.PILLAR_METRICS.values():
            for metric in metric_directions:
                if metric in self.metrics_df.columns:
                    all_metric_cols.append(metric)
        if all_metric_cols:
            completeness = self.metrics_df[all_metric_cols].notna().sum(axis=1) / len(
                all_metric_cols
            )
            low_data = completeness < 0.5
            # Map back by position (same index alignment).
            df.loc[low_data.values, "composite_score"] = (
                df.loc[low_data.values, "composite_score"] - 15
            )
            for idx in df.index[low_data.values]:
                penalties[idx].append("low_data_completeness")

        # 3. Negative net-income penalty on quality score.
        if "net_income" in self.metrics_df.columns:
            ni = self.metrics_df.set_index("ticker")["net_income"]
            mapped_ni = df["ticker"].map(ni)
            neg_ni = mapped_ni < 0
            df.loc[neg_ni, "quality_score"] = df.loc[neg_ni, "quality_score"] - 10
            for idx in df.index[neg_ni]:
                penalties[idx].append("negative_earnings")

        # Clamp scores to [0, 100].
        score_cols = [c for c in df.columns if c.endswith("_score")]
        df[score_cols] = df[score_cols].clip(lower=0, upper=100)

        df["penalties_applied"] = ["; ".join(p) if p else "" for p in penalties]
        return df

    # ------------------------------------------------------------------
    # Rating assignment
    # ------------------------------------------------------------------

    @classmethod
    def _assign_rating(cls, score: float) -> str:
        """Map a composite score to a human-readable rating bucket."""
        if np.isnan(score):
            return "N/A"
        for threshold, label in cls._RATING_THRESHOLDS:
            if score >= threshold:
                return label
        return "Strong Sell"

    # ------------------------------------------------------------------
    # Composite score
    # ------------------------------------------------------------------

    def compute_composite_score(self) -> pd.DataFrame:
        """Compute the weighted composite score, apply penalties, and assign
        a rating bucket.

        Returns
        -------
        pd.DataFrame
            Columns: *ticker*, *value_score*, *quality_score*, *growth_score*,
            *momentum_score*, *risk_score*, *composite_score*, *rating*,
            *penalties_applied*.
        """
        pillar_scores = self.compute_pillar_scores()

        # Weighted composite.
        composite = pd.Series(0.0, index=pillar_scores.index)
        total_weight = 0.0
        for pillar, weight in self.weights.items():
            col = f"{pillar}_score"
            if col in pillar_scores.columns:
                # Use nanmean-style: only accumulate where data exists.
                valid = pillar_scores[col].notna()
                composite = composite + pillar_scores[col].fillna(0) * weight
                total_weight_series = valid.astype(float) * weight
                # We'll normalise below if any pillars are entirely NaN.
            else:
                total_weight_series = pd.Series(0.0, index=pillar_scores.index)

        # Re-compute properly: weighted average ignoring NaN pillars.
        weighted_parts: list[pd.Series] = []
        weight_parts: list[pd.Series] = []
        for pillar, weight in self.weights.items():
            col = f"{pillar}_score"
            if col in pillar_scores.columns:
                valid = pillar_scores[col].notna()
                weighted_parts.append(pillar_scores[col].fillna(0) * weight * valid.astype(float))
                weight_parts.append(valid.astype(float) * weight)

        if weighted_parts:
            total_weighted = sum(weighted_parts)
            total_w = sum(weight_parts)
            # Avoid division by zero when all pillars are NaN for a ticker.
            composite = total_weighted / total_w.where(total_w > 0, np.nan)
        else:
            composite = pd.Series(np.nan, index=pillar_scores.index)

        pillar_scores["composite_score"] = composite

        # Apply penalties.
        scored = self.apply_penalties(pillar_scores)

        # Assign rating.
        scored["rating"] = scored["composite_score"].apply(self._assign_rating)

        return scored

    # ------------------------------------------------------------------
    # Ranked output
    # ------------------------------------------------------------------

    def get_ranked_stocks(self) -> pd.DataFrame:
        """Return scored stocks merged with key metrics, sorted by composite
        score descending.

        Returns
        -------
        pd.DataFrame
            Contains *ticker*, *composite_score*, *rating*, all pillar scores,
            *penalties_applied*, and the underlying metric values.  If
            *company_name* and *sector* are present in the metrics data they
            are included as well.
        """
        scored = self.compute_composite_score()

        # Merge back with raw metrics for reference.
        merged = scored.merge(self.metrics_df, on="ticker", how="left")

        # Reorder key columns first.
        leading_cols = ["ticker"]
        # Include company info if present.
        for col in ("company_name", "sector"):
            if col in merged.columns:
                leading_cols.append(col)
        leading_cols += [
            "composite_score",
            "rating",
            "value_score",
            "quality_score",
            "growth_score",
            "momentum_score",
            "risk_score",
            "penalties_applied",
        ]
        remaining = [c for c in merged.columns if c not in leading_cols]
        merged = merged[leading_cols + remaining]

        return merged.sort_values("composite_score", ascending=False).reset_index(drop=True)
