"""
EquityLens Settings Module
--------------------------
Loads configuration from settings.yaml and provides typed access
to all project parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(__file__).resolve().parent
_SETTINGS_PATH = _CONFIG_DIR / "settings.yaml"


# ── SP 100 universe (hard-coded reference list) ─────────────────────────────

SP100_TICKERS: List[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "MA", "DIS", "ADBE", "CRM", "NFLX", "COST", "PEP", "KO",
    "AVGO", "CSCO", "TMO", "ABT", "MRK", "PFE", "LLY", "DHR", "ACN", "TXN",
    "QCOM", "MDT", "NEE", "LIN", "UNP", "HON", "LOW", "PM", "RTX", "AMGN",
    "IBM", "CAT", "DE", "BA", "GE", "AXP", "GS", "BLK", "MS", "MMM",
    "CVX", "XOM", "COP", "SLB", "BRK-B", "WMT", "MCD", "NKE", "SBUX", "TGT",
    "F", "GM", "T", "VZ", "CMCSA", "INTC", "AMD", "MU", "AMAT", "LRCX",
    "KLAC", "NOW", "INTU", "ISRG", "GILD", "REGN", "VRTX", "CI", "ELV", "SYK",
    "ZTS", "BDX", "SPGI", "MCO", "ICE", "CME", "AON", "MMC", "CB", "PLD",
    "AMT", "CCI", "EQIX", "PSA", "O", "SPG", "WM", "RSG", "ECL", "SHW", "APD",
]

BENCHMARK_TICKER: str = "^GSPC"


# ── Data-classes for typed settings ──────────────────────────────────────────

@dataclass(frozen=True)
class FactorWeights:
    """Weights assigned to each scoring factor (must sum to 1.0)."""

    value: float = 0.25
    quality: float = 0.25
    growth: float = 0.20
    momentum: float = 0.20
    risk: float = 0.10

    def as_dict(self) -> Dict[str, float]:
        """Return weights as a plain dictionary."""
        return {
            "value": self.value,
            "quality": self.quality,
            "growth": self.growth,
            "momentum": self.momentum,
            "risk": self.risk,
        }


@dataclass(frozen=True)
class BacktestConfig:
    """Date range for back-testing."""

    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"


@dataclass(frozen=True)
class PortfolioConfig:
    """Portfolio construction parameters."""

    top_n: int = 20
    weighting: str = "equal"
    max_sector_weight: float = 0.30


@dataclass(frozen=True)
class RatingBuckets:
    """Score thresholds for the composite-rating labels."""

    strong_candidate: int = 75
    watchlist: int = 55
    neutral: int = 35
    caution: int = 0


@dataclass(frozen=True)
class PenaltyRules:
    """Hard limits that trigger score penalties."""

    max_debt_to_equity: float = 5.0
    min_data_completeness: float = 0.5


@dataclass(frozen=True)
class Settings:
    """Top-level, immutable configuration for the EquityLens pipeline."""

    universe: str = "sp100"
    factor_weights: FactorWeights = field(default_factory=FactorWeights)
    rebalance_frequency: str = "monthly"
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    transaction_cost_bps: int = 10
    risk_free_rate: float = 0.04
    rating_buckets: RatingBuckets = field(default_factory=RatingBuckets)
    penalty_rules: PenaltyRules = field(default_factory=PenaltyRules)

    # ── convenience helpers ──────────────────────────────────────────────

    def get_universe_tickers(self) -> List[str]:
        """Return the list of tickers for the configured universe.

        Currently only ``sp100`` is supported.  Extend this method to add
        additional universes (e.g. sp500, russell1000).
        """
        if self.universe == "sp100":
            return list(SP100_TICKERS)
        raise ValueError(f"Unknown universe: {self.universe!r}")

    @staticmethod
    def get_benchmark_ticker() -> str:
        """Return the benchmark index ticker symbol."""
        return BENCHMARK_TICKER

    def get_transaction_cost(self) -> float:
        """Return the one-way transaction cost as a decimal fraction."""
        return self.transaction_cost_bps / 10_000


# ── YAML loader ──────────────────────────────────────────────────────────────

def _load_yaml(path: Path) -> dict:
    """Read and parse a YAML file, returning an empty dict on failure."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        logger.warning("Settings file not found at %s; using defaults.", path)
        return {}
    except yaml.YAMLError as exc:
        logger.error("Failed to parse %s: %s", path, exc)
        return {}


def load_settings(path: Path | None = None) -> Settings:
    """Load configuration from *path* (defaults to the bundled settings.yaml).

    Parameters
    ----------
    path : Path, optional
        Override path to a YAML configuration file.

    Returns
    -------
    Settings
        A frozen dataclass containing all project configuration.
    """
    raw = _load_yaml(path or _SETTINGS_PATH)
    if not raw:
        return Settings()

    factor_weights = FactorWeights(**raw["factor_weights"]) if "factor_weights" in raw else FactorWeights()
    backtest = BacktestConfig(**raw["backtest"]) if "backtest" in raw else BacktestConfig()
    portfolio = PortfolioConfig(**raw["portfolio"]) if "portfolio" in raw else PortfolioConfig()
    rating_buckets = RatingBuckets(**raw["rating_buckets"]) if "rating_buckets" in raw else RatingBuckets()
    penalty_rules = PenaltyRules(**raw["penalty_rules"]) if "penalty_rules" in raw else PenaltyRules()

    return Settings(
        universe=raw.get("universe", "sp100"),
        factor_weights=factor_weights,
        rebalance_frequency=raw.get("rebalance_frequency", "monthly"),
        backtest=backtest,
        portfolio=portfolio,
        transaction_cost_bps=raw.get("transaction_cost_bps", 10),
        risk_free_rate=raw.get("risk_free_rate", 0.04),
        rating_buckets=rating_buckets,
        penalty_rules=penalty_rules,
    )


# Module-level singleton for convenient imports:
#   from src.config.settings import settings
settings: Settings = load_settings()
