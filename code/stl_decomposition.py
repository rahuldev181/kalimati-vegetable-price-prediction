"""STL (Seasonal-Trend decomposition using Loess) for price series.

STL decomposes a time series into:
- trend: long-term progression
- seasonal: repeating pattern (yearly for vegetables)
- residual: remaining noise

Based on STL-ATTLSTM paper (MDPI Agriculture 2020) and KVPI paper (arXiv 2605.30720).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import STL_PERIOD, STL_SEASONAL_WINDOW, STL_TREND_WINDOW


def stl_decompose(series: pd.Series, period: int = STL_PERIOD) -> pd.DataFrame:
    """Decompose a time series using STL.

    Args:
        series: Time series with datetime index
        period: Seasonal period (365 for yearly, 7 for weekly)

    Returns:
        DataFrame with columns: series, trend, seasonal, residual
    """
    try:
        from statsmodels.tsa.seasonal import STL
    except ImportError:
        print("  statsmodels not available, skipping STL decomposition")
        return pd.DataFrame()

    # Fill missing values for STL (it requires complete series)
    s = series.copy().sort_index()
    s_filled = s.ffill(limit=7).bfill(limit=7).interpolate(method="linear", limit=7)
    s_filled = s_filled.fillna(s_filled.mean() if s_filled.notna().any() else 0)

    if len(s_filled) < period * 2:
        print(f"  Series too short for STL (need {period * 2}+ days, got {len(s_filled)})")
        return pd.DataFrame()

    try:
        stl = STL(
            s_filled.values,
            period=period,
            trend=STL_TREND_WINDOW,
            seasonal=STL_SEASONAL_WINDOW,
            robust=True,
        )
        result = stl.fit()
        out = pd.DataFrame(
            {
                "series": s_filled.values,
                "stl_trend": result.trend,
                "stl_seasonal": result.seasonal,
                "stl_residual": result.resid,
            },
            index=s_filled.index,
        )
        return out
    except Exception as e:
        print(f"  STL decomposition failed: {e}")
        return pd.DataFrame()


def add_stl_features(panel: pd.DataFrame, commodity_col: str = "commodity", date_col: str = "Date", value_col: str = "y") -> pd.DataFrame:
    """Add STL trend, seasonal, residual features to a panel.

    Args:
        panel: DataFrame with commodity, date, and value columns
        commodity_col: Name of commodity column
        date_col: Name of date column
        value_col: Name of value column

    Returns:
        DataFrame with STL features added
    """
    results = []
    for commodity, group in panel.groupby(commodity_col):
        group = group.sort_values(date_col).copy()
        group = group.set_index(date_col)
        series = group[value_col]
        stl_df = stl_decompose(series)
        if not stl_df.empty:
            stl_df[commodity_col] = commodity
            stl_df = stl_df.reset_index().rename(columns={"index": date_col})
            results.append(stl_df)
    if results:
        return pd.concat(results, ignore_index=True)
    return pd.DataFrame()


def get_stl_summary(stl_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize STL decomposition statistics per commodity."""
    if stl_df.empty:
        return pd.DataFrame()
    summary = []
    for commodity, group in stl_df.groupby("commodity"):
        summary.append(
            {
                "commodity": commodity,
                "trend_start": group["stl_trend"].iloc[0],
                "trend_end": group["stl_trend"].iloc[-1],
                "trend_change": group["stl_trend"].iloc[-1] - group["stl_trend"].iloc[0],
                "seasonal_amplitude": group["stl_seasonal"].max() - group["stl_seasonal"].min(),
                "residual_std": group["stl_residual"].std(),
                "n_obs": len(group),
            }
        )
    return pd.DataFrame(summary)
