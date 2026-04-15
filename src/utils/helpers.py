"""
EquityLens Utility Helpers
--------------------------
General-purpose functions used across the pipeline: safe arithmetic,
formatting, validation, and logging setup.
"""

from __future__ import annotations

import logging
import sys
from typing import List, Optional

import numpy as np
import pandas as pd


# ── Arithmetic helpers ───────────────────────────────────────────────────────

def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """Divide *a* by *b*, returning *default* when *b* is zero or NaN.

    Parameters
    ----------
    a : float
        Numerator.
    b : float
        Denominator.
    default : float, optional
        Value returned when division is undefined (default ``0.0``).

    Returns
    -------
    float
    """
    try:
        if b == 0 or np.isnan(b) or np.isnan(a):
            return default
        return a / b
    except (TypeError, ValueError):
        return default


def pct_change_safe(
    current: float,
    previous: float,
    default: float = 0.0,
) -> float:
    """Compute percentage change from *previous* to *current*.

    Returns *default* when *previous* is zero, NaN, or the computation
    is otherwise undefined.

    Parameters
    ----------
    current : float
        The more recent value.
    previous : float
        The earlier value.
    default : float, optional
        Fallback value (default ``0.0``).

    Returns
    -------
    float
        Percentage change as a decimal (e.g. 0.05 for 5 %).
    """
    return safe_divide(current - previous, previous, default=default)


def percentile_rank(series: pd.Series) -> pd.Series:
    """Rank values in *series* on a 0 -- 100 percentile scale.

    NaN values in the input are preserved as NaN in the output.

    Parameters
    ----------
    series : pd.Series
        Numeric series to rank.

    Returns
    -------
    pd.Series
        Percentile ranks (0 = lowest, 100 = highest).
    """
    if series.dropna().empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    ranked = series.rank(pct=True, method="average") * 100
    return ranked


# ── Formatting helpers ───────────────────────────────────────────────────────

def format_currency(value: Optional[float]) -> str:
    """Format a numeric value as a human-readable currency string.

    * Values >= 1 billion  -> ``$X.XB``
    * Values >= 1 million  -> ``$X.XM``
    * Values >= 1 thousand -> ``$X.XK``
    * Smaller values       -> ``$X.XX``
    * ``None`` / ``NaN``   -> ``"N/A"``

    Parameters
    ----------
    value : float or None
        The monetary amount.

    Returns
    -------
    str
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1e9:
        return f"{sign}${abs_val / 1e9:.1f}B"
    if abs_val >= 1e6:
        return f"{sign}${abs_val / 1e6:.1f}M"
    if abs_val >= 1e3:
        return f"{sign}${abs_val / 1e3:.1f}K"
    return f"{sign}${abs_val:,.2f}"


def format_pct(value: Optional[float], decimals: int = 1) -> str:
    """Format a decimal fraction as a percentage string.

    Parameters
    ----------
    value : float or None
        The value to format (e.g. ``0.054`` becomes ``"5.4%"``).
    decimals : int, optional
        Number of decimal places (default ``1``).

    Returns
    -------
    str
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


# ── Validation ───────────────────────────────────────────────────────────────

def validate_dataframe(
    df: pd.DataFrame,
    required_cols: List[str],
    name: str = "DataFrame",
) -> None:
    """Raise ``ValueError`` if *df* is missing any of *required_cols*.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to check.
    required_cols : list[str]
        Column names that must be present.
    name : str, optional
        Label used in the error message for easier debugging.

    Raises
    ------
    ValueError
        When one or more required columns are absent.
    """
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logger(
    name: str = "equitylens",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Configure and return a logger with console (and optional file) output.

    Repeated calls with the same *name* return the same logger instance
    without adding duplicate handlers.

    Parameters
    ----------
    name : str
        Logger name (default ``"equitylens"``).
    level : int
        Logging level (default ``logging.INFO``).
    log_file : str, optional
        If provided, log output is also written to this file path.

    Returns
    -------
    logging.Logger
    """
    log = logging.getLogger(name)

    # Avoid adding handlers twice when the function is called multiple times.
    if log.handlers:
        return log

    log.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    log.addHandler(console_handler)

    # Optional file handler
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        log.addHandler(file_handler)

    return log
