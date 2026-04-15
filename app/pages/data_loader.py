"""Shared data loading utilities for Streamlit pages.

Runs the full pipeline (ingestion -> transforms -> metrics -> scoring)
on first call, persists outputs to ``data/processed/`` as parquet, and
caches for subsequent calls in the Streamlit session.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.analytics.metrics import MetricsCalculator
from src.analytics.scoring import FactorScorer
from src.config.settings import load_settings
from src.data.ingestion import DataIngestion
from src.models.transforms import DataTransformer

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

REQUIRED_FILES = [
    "dim_company",
    "fct_daily_prices",
    "fct_financial_periods",
    "fct_benchmark_prices",
    "metrics",
    "scores",
    "ranked_stocks",
]


def _processed_path(name: str) -> str:
    return os.path.join(PROCESSED_DIR, f"{name}.parquet")


def _all_processed_exist() -> bool:
    return all(os.path.exists(_processed_path(n)) for n in REQUIRED_FILES)


def _load_from_cache() -> Dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(_processed_path(name)) for name in REQUIRED_FILES}


def _run_pipeline(progress=None) -> Dict[str, pd.DataFrame]:
    """Run ingestion -> transform -> metrics -> scoring and persist."""
    settings = load_settings()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)

    tickers = settings.get_universe_tickers()
    benchmark = settings.get_benchmark_ticker()

    if progress:
        progress.progress(5, text="Ingesting data from Yahoo Finance...")

    ingestion = DataIngestion(tickers, benchmark, raw_data_dir=RAW_DIR)
    raw = ingestion.run_full_ingestion()

    # Bridge key naming: ingestion -> transforms
    raw_for_transforms = {
        "metadata": raw.get("company_metadata", pd.DataFrame()),
        "prices": raw.get("price_history", pd.DataFrame()),
        "financials": raw.get("financials", pd.DataFrame()),
        "benchmark": raw.get("benchmark_prices", pd.DataFrame()),
    }

    if progress:
        progress.progress(55, text="Transforming raw data into clean models...")

    transformer = DataTransformer()
    clean = transformer.run_all_transforms(raw_for_transforms)

    if progress:
        progress.progress(75, text="Computing metrics...")

    calc = MetricsCalculator(
        prices=clean["fct_daily_prices"],
        financials=clean["fct_financial_periods"],
        company=clean["dim_company"],
        benchmark=clean["fct_benchmark_prices"],
    )
    metrics = calc.compute_all_metrics()

    if progress:
        progress.progress(90, text="Scoring and ranking stocks...")

    scorer = FactorScorer(metrics, settings.factor_weights.as_dict())
    scores = scorer.compute_composite_score()
    ranked = scorer.get_ranked_stocks()

    # Merge company info into ranked
    comp_cols = [
        c
        for c in ["ticker", "company_name", "sector", "industry", "market_cap", "description"]
        if c in clean["dim_company"].columns
    ]
    ranked = ranked.merge(
        clean["dim_company"][comp_cols],
        on="ticker",
        how="left",
        suffixes=("", "_from_company"),
    )
    # Drop duplicates
    ranked = ranked.loc[:, ~ranked.columns.str.endswith("_from_company")]

    result = {
        "dim_company": clean["dim_company"],
        "fct_daily_prices": clean["fct_daily_prices"],
        "fct_financial_periods": clean["fct_financial_periods"],
        "fct_benchmark_prices": clean["fct_benchmark_prices"],
        "metrics": metrics,
        "scores": scores,
        "ranked_stocks": ranked,
    }

    for name, df in result.items():
        try:
            df.to_parquet(_processed_path(name), index=False)
        except Exception as exc:
            st.warning(f"Could not save {name}.parquet: {exc}")

    if progress:
        progress.progress(100, text="Done.")
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_data() -> Dict[str, pd.DataFrame]:
    """Load all processed data (running the pipeline on first call)."""
    if _all_processed_exist():
        return _load_from_cache()

    st.info("First-time run: fetching data from Yahoo Finance (this may take 3–5 minutes)...")
    progress = st.progress(0, text="Starting pipeline...")
    try:
        result = _run_pipeline(progress)
    finally:
        progress.empty()
    return result


def refresh_data() -> Dict[str, pd.DataFrame]:
    """Force a full pipeline re-run (bypassing parquet cache)."""
    # Remove parquet files
    for name in REQUIRED_FILES:
        path = _processed_path(name)
        if os.path.exists(path):
            os.remove(path)
    # Clear Streamlit cache
    load_all_data.clear()
    return load_all_data()
