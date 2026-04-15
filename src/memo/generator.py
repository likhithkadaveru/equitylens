"""
Research Memo Generator for EquityLens.

Produces structured, data-driven investment research memos from
computed metrics, pillar scores, and composite rankings.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Metric display names used in the Key Metrics Snapshot table.
_METRIC_DISPLAY_NAMES: dict[str, str] = {
    "pe_ratio": "P/E Ratio",
    "pb_ratio": "P/B Ratio",
    "ev_ebitda": "EV/EBITDA",
    "fcf_yield": "FCF Yield",
    "dividend_yield": "Dividend Yield",
    "roe": "ROE",
    "roa": "ROA",
    "operating_margin": "Operating Margin",
    "net_margin": "Net Margin",
    "debt_to_equity": "Debt/Equity",
    "current_ratio": "Current Ratio",
    "revenue_growth": "Revenue Growth",
    "earnings_growth": "Earnings Growth",
    "eps_growth": "EPS Growth",
    "return_12m": "12-Month Return",
    "return_6m": "6-Month Return",
    "return_3m": "3-Month Return",
    "return_1m": "1-Month Return",
    "volatility": "Volatility (Ann.)",
    "beta": "Beta",
    "max_drawdown": "Max Drawdown",
    "sharpe_ratio": "Sharpe Ratio",
    "market_cap": "Market Cap",
}

# Which metrics are naturally expressed as percentages (stored as decimals).
_PCT_METRICS: set[str] = {
    "fcf_yield", "dividend_yield", "roe", "roa",
    "operating_margin", "net_margin",
    "revenue_growth", "earnings_growth", "eps_growth",
    "return_12m", "return_6m", "return_3m", "return_1m",
    "volatility", "max_drawdown",
}

# Which metrics should be formatted as currency with B/M suffix.
_CURRENCY_METRICS: set[str] = {"market_cap"}

# Key metrics to include in the snapshot table, in display order.
_SNAPSHOT_METRICS: list[str] = [
    "market_cap", "pe_ratio", "pb_ratio", "ev_ebitda", "fcf_yield",
    "dividend_yield", "roe", "operating_margin", "debt_to_equity",
    "revenue_growth", "return_12m", "volatility", "beta", "sharpe_ratio",
]

# Pillar column names expected in the scores DataFrame.
_PILLAR_COLUMNS: list[str] = [
    "value_score", "quality_score", "growth_score",
    "momentum_score", "risk_score",
]

_PILLAR_DISPLAY_NAMES: dict[str, str] = {
    "value_score": "Value",
    "quality_score": "Quality",
    "growth_score": "Growth",
    "momentum_score": "Momentum",
    "risk_score": "Risk",
}

# Metrics that feed into each pillar, used for strength/risk identification.
_PILLAR_METRIC_MAP: dict[str, list[str]] = {
    "value_score": ["pe_ratio", "pb_ratio", "ev_ebitda", "fcf_yield", "dividend_yield"],
    "quality_score": ["roe", "roa", "operating_margin", "net_margin", "debt_to_equity", "current_ratio"],
    "growth_score": ["revenue_growth", "earnings_growth", "eps_growth"],
    "momentum_score": ["return_12m", "return_6m", "return_3m", "return_1m"],
    "risk_score": ["volatility", "beta", "max_drawdown", "sharpe_ratio"],
}


class MemoGenerator:
    """Generates structured investment research memos from computed metrics."""

    def __init__(
        self,
        ranked_stocks: pd.DataFrame,
        company_info: pd.DataFrame,
        metrics: pd.DataFrame,
        scores: pd.DataFrame,
    ) -> None:
        """
        Parameters
        ----------
        ranked_stocks : pd.DataFrame
            Full ranked output with composite scores and rank columns.
            Must contain at least ``ticker`` and ``composite_score``.
        company_info : pd.DataFrame
            Company metadata with columns: ``ticker``, ``name``, ``sector``,
            ``industry``, ``description``.
        metrics : pd.DataFrame
            All raw computed metrics, one row per ticker.
            Must contain ``ticker`` and various metric columns.
        scores : pd.DataFrame
            Pillar and composite scores, one row per ticker.
            Must contain ``ticker``, ``composite_score``, and pillar score columns.
        """
        self.ranked_stocks = ranked_stocks.copy()
        self.company_info = company_info.copy()
        self.metrics = metrics.copy()
        self.scores = scores.copy()

        # Build lookup indices for fast per-ticker access.
        self._ranked_idx = self._build_index(self.ranked_stocks, "ticker")
        self._company_idx = self._build_index(self.company_info, "ticker")
        self._metrics_idx = self._build_index(self.metrics, "ticker")
        self._scores_idx = self._build_index(self.scores, "ticker")

        self._total_stocks = len(self.ranked_stocks)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_index(df: pd.DataFrame, key: str) -> dict[str, pd.Series]:
        """Create a dict mapping key values to their row as a Series."""
        idx: dict[str, pd.Series] = {}
        if key not in df.columns:
            return idx
        for _, row in df.iterrows():
            k = row[key]
            if pd.notna(k):
                idx[str(k)] = row
        return idx

    def _get_metric(self, ticker: str, metric: str) -> Optional[float]:
        """Retrieve a single metric value for a ticker, or None if missing."""
        row = self._metrics_idx.get(ticker)
        if row is None:
            return None
        val = row.get(metric)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _get_score(self, ticker: str, score_col: str) -> Optional[float]:
        """Retrieve a score value for a ticker, or None if missing."""
        row = self._scores_idx.get(ticker)
        if row is None:
            return None
        val = row.get(score_col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _get_rank(self, ticker: str) -> Optional[int]:
        """Retrieve the overall rank for a ticker."""
        row = self._ranked_idx.get(ticker)
        if row is None:
            return None
        for col in ("rank", "overall_rank", "composite_rank"):
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                try:
                    return int(val)
                except (TypeError, ValueError):
                    continue
        return None

    def _get_percentile(self, ticker: str) -> Optional[float]:
        """Compute the percentile rank from the stock's position."""
        rank = self._get_rank(ticker)
        if rank is None or self._total_stocks == 0:
            return None
        # Rank 1 = best => highest percentile
        return round((1.0 - (rank - 1) / self._total_stocks) * 100, 1)

    def _get_company_field(self, ticker: str, field: str) -> str:
        """Retrieve a company info field, returning empty string if missing."""
        row = self._company_idx.get(ticker)
        if row is None:
            return ""
        val = row.get(field, "")
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        return str(val)

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def _format_metric(self, value: float, metric_type: str = "ratio") -> str:
        """Format a metric value for display.

        Parameters
        ----------
        value : float
            The raw numeric value.
        metric_type : str
            One of ``'ratio'`` (2 decimals), ``'pct'`` (multiply by 100,
            1 decimal, add %), ``'currency'`` ($ with B/M suffix),
            ``'score'`` (0 decimals).

        Returns
        -------
        str
            Formatted string representation.
        """
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "data unavailable"

        if metric_type == "pct":
            return f"{value * 100:.1f}%"
        elif metric_type == "currency":
            abs_val = abs(value)
            sign = "-" if value < 0 else ""
            if abs_val >= 1e12:
                return f"{sign}${abs_val / 1e12:.1f}T"
            if abs_val >= 1e9:
                return f"{sign}${abs_val / 1e9:.1f}B"
            if abs_val >= 1e6:
                return f"{sign}${abs_val / 1e6:.1f}M"
            if abs_val >= 1e3:
                return f"{sign}${abs_val / 1e3:.1f}K"
            return f"{sign}${abs_val:,.2f}"
        elif metric_type == "score":
            return f"{value:.0f}"
        else:  # ratio
            return f"{value:.2f}"

    def _format_metric_auto(self, metric_name: str, value: Optional[float]) -> str:
        """Automatically choose the right format based on the metric name."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "data unavailable"
        if metric_name in _PCT_METRICS:
            return self._format_metric(value, "pct")
        if metric_name in _CURRENCY_METRICS:
            return self._format_metric(value, "currency")
        return self._format_metric(value, "ratio")

    def _describe_score_level(self, score: float) -> str:
        """Convert a 0-100 score to a qualitative descriptor.

        Parameters
        ----------
        score : float
            Score on a 0-100 scale.

        Returns
        -------
        str
            Qualitative label.
        """
        if score is None or (isinstance(score, float) and np.isnan(score)):
            return "N/A"
        if score >= 90:
            return "Exceptional"
        if score >= 75:
            return "Strong"
        if score >= 55:
            return "Above Average"
        if score >= 35:
            return "Average"
        if score >= 20:
            return "Below Average"
        return "Weak"

    def _rating_label(self, composite: float) -> str:
        """Map a composite score to the EquityLens rating label."""
        if composite is None or (isinstance(composite, float) and np.isnan(composite)):
            return "Unrated"
        if composite >= 75:
            return "Strong Candidate"
        if composite >= 55:
            return "Watchlist"
        if composite >= 35:
            return "Neutral"
        return "Caution"

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def _get_top_strengths(self, ticker: str, n: int = 3) -> list[str]:
        """Identify the top N strengths based on highest-scoring pillars and metrics.

        Parameters
        ----------
        ticker : str
            Stock ticker symbol.
        n : int
            Number of strengths to return.

        Returns
        -------
        list[str]
            Human-readable strength descriptions.
        """
        strengths: list[tuple[float, str]] = []

        # Evaluate pillar scores
        for pillar_col, display_name in _PILLAR_DISPLAY_NAMES.items():
            score = self._get_score(ticker, pillar_col)
            if score is not None:
                descriptor = self._describe_score_level(score)
                # Build a detail string from the pillar's underlying metrics
                details = []
                for metric in _PILLAR_METRIC_MAP.get(pillar_col, []):
                    val = self._get_metric(ticker, metric)
                    if val is not None:
                        display = _METRIC_DISPLAY_NAMES.get(metric, metric)
                        formatted = self._format_metric_auto(metric, val)
                        details.append(f"{display} of {formatted}")

                detail_str = ""
                if details:
                    detail_str = f" ({', '.join(details[:3])})"
                strengths.append(
                    (score, f"{descriptor} {display_name} score ({score:.0f}/100){detail_str}")
                )

        # Sort descending by score and take top N
        strengths.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in strengths[:n]]

    def _get_key_risks(self, ticker: str) -> list[str]:
        """Identify key risks based on low-scoring factors and adverse metrics.

        Parameters
        ----------
        ticker : str
            Stock ticker symbol.

        Returns
        -------
        list[str]
            Human-readable risk descriptions.
        """
        risks: list[str] = []

        # Check for weak pillar scores
        for pillar_col, display_name in _PILLAR_DISPLAY_NAMES.items():
            score = self._get_score(ticker, pillar_col)
            if score is not None and score < 35:
                risks.append(
                    f"{self._describe_score_level(score)} {display_name} score "
                    f"({score:.0f}/100) suggests caution in this area"
                )

        # High leverage
        dte = self._get_metric(ticker, "debt_to_equity")
        if dte is not None and dte > 3.0:
            risks.append(
                f"Elevated leverage with Debt/Equity of {self._format_metric(dte, 'ratio')}x"
            )

        # High volatility
        vol = self._get_metric(ticker, "volatility")
        if vol is not None and vol > 0.35:
            risks.append(
                f"Above-average annualized volatility of {self._format_metric(vol, 'pct')}"
            )

        # High beta
        beta = self._get_metric(ticker, "beta")
        if beta is not None and beta > 1.5:
            risks.append(
                f"Elevated market sensitivity with beta of {self._format_metric(beta, 'ratio')}"
            )

        # Significant drawdown
        mdd = self._get_metric(ticker, "max_drawdown")
        if mdd is not None and mdd < -0.30:
            risks.append(
                f"Notable max drawdown of {self._format_metric(abs(mdd), 'pct')} "
                f"over the observation period"
            )

        # Negative recent returns
        ret_12m = self._get_metric(ticker, "return_12m")
        if ret_12m is not None and ret_12m < -0.10:
            risks.append(
                f"Negative 12-month return of {self._format_metric(ret_12m, 'pct')}"
            )

        # Negative earnings growth
        eg = self._get_metric(ticker, "earnings_growth")
        if eg is not None and eg < -0.10:
            risks.append(
                f"Declining earnings with growth of {self._format_metric(eg, 'pct')}"
            )

        if not risks:
            risks.append("No significant risk flags identified based on current data")

        return risks

    # ------------------------------------------------------------------
    # Memo section builders
    # ------------------------------------------------------------------

    def _section_business_overview(self, ticker: str) -> str:
        """Build the Business Overview section."""
        name = self._get_company_field(ticker, "name") or ticker
        sector = self._get_company_field(ticker, "sector") or "N/A"
        industry = self._get_company_field(ticker, "industry") or "N/A"
        description = self._get_company_field(ticker, "description")
        mcap = self._get_metric(ticker, "market_cap")
        mcap_str = self._format_metric_auto("market_cap", mcap) if mcap else "data unavailable"

        lines = [
            f"## Business Overview\n",
            f"**{name}** ({ticker}) operates in the **{sector}** sector",
            f"within the **{industry}** industry.",
            f"Market capitalization: {mcap_str}.\n",
        ]

        if description:
            # Truncate overly long descriptions to keep the memo focused.
            if len(description) > 500:
                description = description[:497] + "..."
            lines.append(f"{description}\n")

        return "\n".join(lines)

    def _section_why_it_screens_well(self, ticker: str) -> str:
        """Build the Why It Screens Well section."""
        composite = self._get_score(ticker, "composite_score")
        percentile = self._get_percentile(ticker)
        rank = self._get_rank(ticker)

        lines = [f"## Why It Screens Well\n"]

        # Opening sentence with composite score context
        if percentile is not None:
            lines.append(
                f"{ticker} ranks in the **{percentile:.0f}th percentile** overall"
            )
            if rank is not None:
                lines.append(
                    f"(#{rank} out of {self._total_stocks} stocks in the universe)"
                )
            if composite is not None:
                lines.append(
                    f"with a composite score of **{composite:.1f}**/100.\n"
                )
            else:
                lines.append(".\n")
        elif composite is not None:
            lines.append(
                f"{ticker} has a composite score of **{composite:.1f}**/100.\n"
            )
        else:
            lines.append(f"Composite score data is unavailable for {ticker}.\n")

        # Pillar breakdown
        pillar_lines: list[str] = []
        for pillar_col, display_name in _PILLAR_DISPLAY_NAMES.items():
            score = self._get_score(ticker, pillar_col)
            if score is not None:
                desc = self._describe_score_level(score)
                pillar_lines.append(f"- **{display_name}**: {score:.0f}/100 ({desc})")

        if pillar_lines:
            lines.append("**Pillar Breakdown:**\n")
            lines.extend(pillar_lines)
            lines.append("")

        # Top strengths narrative
        strengths = self._get_top_strengths(ticker, n=3)
        if strengths:
            lines.append("**Key Drivers:**\n")
            for s in strengths:
                lines.append(f"- {s}")
            lines.append("")

        return "\n".join(lines)

    def _section_key_metrics_snapshot(self, ticker: str) -> str:
        """Build the Key Metrics Snapshot section as a markdown table."""
        lines = [
            f"## Key Metrics Snapshot\n",
            "| Metric | Value |",
            "|--------|-------|",
        ]

        for metric in _SNAPSHOT_METRICS:
            display_name = _METRIC_DISPLAY_NAMES.get(metric, metric)
            val = self._get_metric(ticker, metric)
            formatted = self._format_metric_auto(metric, val)
            lines.append(f"| {display_name} | {formatted} |")

        lines.append("")
        return "\n".join(lines)

    def _section_valuation_view(self, ticker: str) -> str:
        """Build the Valuation View section."""
        lines = [f"## Valuation View\n"]

        val_metrics = {
            "pe_ratio": ("P/E", "x"),
            "pb_ratio": ("P/B", "x"),
            "ev_ebitda": ("EV/EBITDA", "x"),
            "fcf_yield": ("FCF Yield", None),
        }

        entries: list[str] = []
        for metric, (label, suffix) in val_metrics.items():
            val = self._get_metric(ticker, metric)
            if val is None:
                entries.append(f"- **{label}**: data unavailable")
            elif metric in _PCT_METRICS:
                entries.append(f"- **{label}**: {self._format_metric(val, 'pct')}")
            else:
                suffix_str = suffix if suffix else ""
                entries.append(f"- **{label}**: {self._format_metric(val, 'ratio')}{suffix_str}")

        lines.extend(entries)
        lines.append("")

        # Add value score context
        value_score = self._get_score(ticker, "value_score")
        if value_score is not None:
            desc = self._describe_score_level(value_score)
            lines.append(
                f"Overall Value score: **{value_score:.0f}**/100 ({desc}). "
                f"{'Lower multiples relative to peers suggest attractive valuation.' if value_score >= 55 else 'Valuation multiples are in line with or above peer averages.'}\n"
            )

        return "\n".join(lines)

    def _section_quality_growth_momentum(self, ticker: str) -> str:
        """Build the Quality / Growth / Momentum Summary section."""
        lines = [f"## Quality / Growth / Momentum Summary\n"]

        # Quality
        quality_score = self._get_score(ticker, "quality_score")
        roe = self._get_metric(ticker, "roe")
        op_margin = self._get_metric(ticker, "operating_margin")
        dte = self._get_metric(ticker, "debt_to_equity")

        lines.append("### Quality\n")
        if quality_score is not None:
            lines.append(
                f"Quality score: **{quality_score:.0f}**/100 "
                f"({self._describe_score_level(quality_score)})."
            )

        quality_details: list[str] = []
        if roe is not None:
            quality_details.append(f"ROE of {self._format_metric(roe, 'pct')}")
        if op_margin is not None:
            quality_details.append(f"operating margin of {self._format_metric(op_margin, 'pct')}")
        if dte is not None:
            quality_details.append(f"debt-to-equity of {self._format_metric(dte, 'ratio')}x")
        if quality_details:
            lines.append(f"Key indicators: {', '.join(quality_details)}.\n")
        else:
            lines.append("")

        # Growth
        growth_score = self._get_score(ticker, "growth_score")
        rev_growth = self._get_metric(ticker, "revenue_growth")
        earn_growth = self._get_metric(ticker, "earnings_growth")

        lines.append("### Growth\n")
        if growth_score is not None:
            lines.append(
                f"Growth score: **{growth_score:.0f}**/100 "
                f"({self._describe_score_level(growth_score)})."
            )

        growth_details: list[str] = []
        if rev_growth is not None:
            growth_details.append(f"revenue growth of {self._format_metric(rev_growth, 'pct')}")
        if earn_growth is not None:
            growth_details.append(f"earnings growth of {self._format_metric(earn_growth, 'pct')}")
        if growth_details:
            lines.append(f"Key indicators: {', '.join(growth_details)}.\n")
        else:
            lines.append("")

        # Momentum
        momentum_score = self._get_score(ticker, "momentum_score")
        ret_12m = self._get_metric(ticker, "return_12m")
        ret_3m = self._get_metric(ticker, "return_3m")

        lines.append("### Momentum\n")
        if momentum_score is not None:
            lines.append(
                f"Momentum score: **{momentum_score:.0f}**/100 "
                f"({self._describe_score_level(momentum_score)})."
            )

        mom_details: list[str] = []
        if ret_12m is not None:
            mom_details.append(f"12-month return of {self._format_metric(ret_12m, 'pct')}")
        if ret_3m is not None:
            mom_details.append(f"3-month return of {self._format_metric(ret_3m, 'pct')}")
        if mom_details:
            lines.append(f"Key indicators: {', '.join(mom_details)}.\n")
        else:
            lines.append("")

        return "\n".join(lines)

    def _section_risk_considerations(self, ticker: str) -> str:
        """Build the Risk Considerations section."""
        lines = [f"## Risk Considerations\n"]

        risk_score = self._get_score(ticker, "risk_score")
        if risk_score is not None:
            lines.append(
                f"Risk score: **{risk_score:.0f}**/100 "
                f"({self._describe_score_level(risk_score)}). "
                f"{'Lower scores in this pillar indicate higher risk exposure.' if risk_score < 50 else 'This stock shows moderate to low risk characteristics relative to peers.'}\n"
            )

        risks = self._get_key_risks(ticker)
        for r in risks:
            lines.append(f"- {r}")
        lines.append("")

        return "\n".join(lines)

    def _section_thesis_changers(self, ticker: str) -> str:
        """Build the What Would Change the Thesis section."""
        lines = [f"## What Would Change the Thesis\n"]

        lines.append("**Upside catalysts:**\n")

        # Dynamically suggest catalysts based on weak areas that could improve
        catalysts: list[str] = []
        value_score = self._get_score(ticker, "value_score")
        growth_score = self._get_score(ticker, "growth_score")
        quality_score = self._get_score(ticker, "quality_score")
        momentum_score = self._get_score(ticker, "momentum_score")

        if growth_score is not None and growth_score < 50:
            catalysts.append(
                "Acceleration in revenue or earnings growth could significantly "
                "improve the composite score"
            )
        if value_score is not None and value_score >= 60:
            catalysts.append(
                "Continued earnings expansion at current valuation levels "
                "would reinforce the value case"
            )
        if momentum_score is not None and momentum_score >= 60:
            catalysts.append(
                "Sustained price momentum could attract additional flow-driven demand"
            )

        # Generic catalysts
        catalysts.append("Sector tailwinds or favorable macro developments")
        catalysts.append("Positive earnings surprises or guidance revisions")

        for c in catalysts[:4]:
            lines.append(f"- {c}")

        lines.append("\n**Downside risks:**\n")

        downside: list[str] = []
        if quality_score is not None and quality_score < 50:
            downside.append(
                "Further deterioration in profitability or balance sheet quality"
            )
        if momentum_score is not None and momentum_score < 40:
            downside.append(
                "Continued negative price action could trigger further selling pressure"
            )

        downside.append("Broad market correction or rising rate environment")
        downside.append("Competitive disruption or regulatory headwinds in the sector")

        for d in downside[:4]:
            lines.append(f"- {d}")
        lines.append("")

        return "\n".join(lines)

    def _section_final_view(self, ticker: str) -> str:
        """Build the Final View section."""
        composite = self._get_score(ticker, "composite_score")
        rating = self._rating_label(composite)
        rank = self._get_rank(ticker)
        percentile = self._get_percentile(ticker)
        name = self._get_company_field(ticker, "name") or ticker

        lines = [f"## Final View\n"]

        # Rating badge
        lines.append(f"**Rating: {rating}**\n")

        if composite is not None:
            lines.append(f"- Composite Score: **{composite:.1f}**/100")
        if rank is not None:
            lines.append(f"- Rank: #{rank} of {self._total_stocks}")
        if percentile is not None:
            lines.append(f"- Percentile: {percentile:.0f}th")

        lines.append("")

        # Summary narrative
        if composite is not None:
            if composite >= 75:
                lines.append(
                    f"{name} screens as a **Strong Candidate** within the current universe. "
                    f"The stock exhibits a favorable combination of factor exposures that "
                    f"place it among the top-ranked names. Consider for inclusion in a "
                    f"diversified portfolio, subject to position sizing and sector constraints."
                )
            elif composite >= 55:
                lines.append(
                    f"{name} earns a **Watchlist** designation. The stock shows above-average "
                    f"characteristics across several factors but does not yet reach the "
                    f"threshold for a strong conviction position. Monitor for improvement in "
                    f"weaker pillars."
                )
            elif composite >= 35:
                lines.append(
                    f"{name} is rated **Neutral**. The stock's factor profile is mixed, "
                    f"with no compelling edge across the scoring framework. It is neither "
                    f"a strong buy nor a clear avoid at current levels."
                )
            else:
                lines.append(
                    f"{name} falls into the **Caution** category. Multiple factor scores "
                    f"are below average, suggesting the risk-reward profile is unfavorable "
                    f"relative to peers. Avoid or underweight unless there is a strong "
                    f"contrarian thesis."
                )
        else:
            lines.append(
                f"Insufficient data to produce a definitive rating for {name}."
            )

        lines.append("")
        lines.append(
            f"*This memo is generated from quantitative screening data and does not "
            f"constitute investment advice. All metrics reflect the most recent "
            f"available data as of the analysis date.*"
        )
        lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_memo(self, ticker: str) -> str:
        """Generate a full investment research memo for a single stock.

        The memo contains the following sections:

        1. **Business Overview** -- company name, sector, industry, description
        2. **Why It Screens Well** -- factor drivers and composite score context
        3. **Key Metrics Snapshot** -- table of key metrics with values
        4. **Valuation View** -- PE, PB, EV/EBITDA, FCF yield with context
        5. **Quality / Growth / Momentum Summary** -- narrative for each pillar
        6. **Risk Considerations** -- leverage, volatility, drawdown, beta
        7. **What Would Change the Thesis** -- catalysts and downside risks
        8. **Final View** -- rating, composite score, summary recommendation

        All values are data-driven; missing metrics are reported as
        "data unavailable" rather than fabricated.

        Parameters
        ----------
        ticker : str
            Stock ticker symbol (case-insensitive, will be uppercased).

        Returns
        -------
        str
            Complete memo formatted as markdown.
        """
        ticker = ticker.upper().strip()
        name = self._get_company_field(ticker, "name") or ticker
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

        header = (
            f"# Investment Research Memo: {name} ({ticker})\n\n"
            f"*Generated: {generated_at} | EquityLens Quantitative Screening*\n\n"
            f"---\n"
        )

        sections = [
            header,
            self._section_business_overview(ticker),
            self._section_why_it_screens_well(ticker),
            self._section_key_metrics_snapshot(ticker),
            self._section_valuation_view(ticker),
            self._section_quality_growth_momentum(ticker),
            self._section_risk_considerations(ticker),
            self._section_thesis_changers(ticker),
            self._section_final_view(ticker),
        ]

        memo = "\n".join(sections)
        logger.info("Generated memo for %s (%d characters)", ticker, len(memo))
        return memo

    def generate_batch_memos(self, tickers: list[str]) -> dict[str, str]:
        """Generate memos for multiple tickers.

        Parameters
        ----------
        tickers : list[str]
            List of ticker symbols.

        Returns
        -------
        dict[str, str]
            Mapping of ticker -> memo markdown string.
        """
        results: dict[str, str] = {}
        for ticker in tickers:
            try:
                results[ticker.upper().strip()] = self.generate_memo(ticker)
            except Exception:
                logger.warning(
                    "Failed to generate memo for %s", ticker, exc_info=True
                )
        logger.info("Generated batch memos: %d / %d succeeded", len(results), len(tickers))
        return results

    def generate_watchlist_summary(self, top_n: int = 10) -> str:
        """Generate a summary table of the top N stocks with key metrics and ratings.

        Parameters
        ----------
        top_n : int
            Number of top-ranked stocks to include (default 10).

        Returns
        -------
        str
            Markdown-formatted summary table with header and commentary.
        """
        # Sort by composite score descending
        sorted_df = self.ranked_stocks.copy()
        if "composite_score" in sorted_df.columns:
            sorted_df = sorted_df.sort_values("composite_score", ascending=False)
        elif "rank" in sorted_df.columns:
            sorted_df = sorted_df.sort_values("rank", ascending=True)

        top = sorted_df.head(top_n)

        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [
            f"# EquityLens Watchlist Summary (Top {top_n})\n",
            f"*Generated: {generated_at}*\n",
            "---\n",
            "| Rank | Ticker | Name | Sector | Composite | Rating | P/E | ROE | 12M Ret | Vol |",
            "|------|--------|------|--------|-----------|--------|-----|-----|---------|-----|",
        ]

        for i, (_, row) in enumerate(top.iterrows(), start=1):
            tkr = str(row.get("ticker", ""))
            name = self._get_company_field(tkr, "name") or tkr
            if len(name) > 20:
                name = name[:17] + "..."
            sector = self._get_company_field(tkr, "sector") or "N/A"
            if len(sector) > 15:
                sector = sector[:12] + "..."

            composite = self._get_score(tkr, "composite_score")
            rating = self._rating_label(composite)
            composite_str = f"{composite:.1f}" if composite is not None else "N/A"

            pe = self._get_metric(tkr, "pe_ratio")
            pe_str = f"{pe:.1f}x" if pe is not None else "N/A"

            roe = self._get_metric(tkr, "roe")
            roe_str = self._format_metric(roe, "pct") if roe is not None else "N/A"

            ret = self._get_metric(tkr, "return_12m")
            ret_str = self._format_metric(ret, "pct") if ret is not None else "N/A"

            vol = self._get_metric(tkr, "volatility")
            vol_str = self._format_metric(vol, "pct") if vol is not None else "N/A"

            lines.append(
                f"| {i} | {tkr} | {name} | {sector} | {composite_str} | "
                f"{rating} | {pe_str} | {roe_str} | {ret_str} | {vol_str} |"
            )

        lines.append("")
        lines.append("---\n")
        lines.append(
            f"*Universe: {self._total_stocks} stocks | "
            f"Scoring factors: Value (25%), Quality (25%), Growth (20%), "
            f"Momentum (20%), Risk (10%)*\n"
        )
        lines.append(
            "*This summary is generated from quantitative screening data "
            "and does not constitute investment advice.*"
        )
        lines.append("")

        summary = "\n".join(lines)
        logger.info("Generated watchlist summary for top %d stocks", top_n)
        return summary
