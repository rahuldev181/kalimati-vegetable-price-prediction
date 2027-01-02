"""Causal feature engineering for the five-vegetable seven-day forecast."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from statsmodels.tsa.seasonal import STL
from sklearn.feature_selection import mutual_info_regression


LOGGER = logging.getLogger(__name__)


class FeatureEngineer:
    """Create training-safe features without future actual prices."""

    def __init__(self, config_path: str | Path) -> None:
        self.project_root = Path(config_path).resolve().parent
        self.config_path = Path(config_path).resolve()
        with self.config_path.open("r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.output_root = self.project_root / self.config["paths"]["output_root"]

    @staticmethod
    def add_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        dates = result["Date"]
        result["year"] = dates.dt.year
        result["month"] = dates.dt.month
        result["day"] = dates.dt.day
        result["day_of_year"] = dates.dt.dayofyear
        result["week_of_year"] = dates.dt.isocalendar().week.astype(int)
        result["quarter"] = dates.dt.quarter
        result["day_of_week"] = dates.dt.dayofweek
        result["weekend"] = (dates.dt.dayofweek >= 5).astype("int8")
        result["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
        result["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
        result["weekday_sin"] = np.sin(2 * np.pi * dates.dt.dayofweek / 7)
        result["weekday_cos"] = np.cos(2 * np.pi * dates.dt.dayofweek / 7)
        result["annual_sin"] = np.sin(2 * np.pi * dates.dt.dayofyear / 365.25)
        result["annual_cos"] = np.cos(2 * np.pi * dates.dt.dayofyear / 365.25)
        return result

    def add_lag_and_rolling_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        pieces = []
        lags = self.config["features"]["lags"]
        windows = self.config["features"]["rolling_windows"]
        for vegetable, group in frame.groupby("Vegetable", sort=False):
            series = group.sort_values("Date").copy()
            price = series["model_AvgPrice"]
            # These describe the row's own day, which is not known yet when forecasting it.
            for flag in ("missing_indicator", "forward_fill_indicator"):
                if flag in series:
                    series[flag] = series[flag].shift(1)
            for lag in lags:
                series[f"lag_{lag}"] = price.shift(lag)
            previous = price.shift(1)
            for window in windows:
                series[f"rolling_mean_{window}"] = previous.rolling(window, min_periods=window).mean()
                series[f"rolling_median_{window}"] = previous.rolling(window, min_periods=window).median()
                series[f"rolling_std_{window}"] = previous.rolling(window, min_periods=window).std()
                series[f"rolling_min_{window}"] = previous.rolling(window, min_periods=window).min()
                series[f"rolling_max_{window}"] = previous.rolling(window, min_periods=window).max()
                rolling_range = (
                    previous.rolling(window, min_periods=window).max()
                    - previous.rolling(window, min_periods=window).min()
                )
                rolling_mean = previous.rolling(window, min_periods=window).mean()
                series[f"rolling_range_{window}"] = rolling_range
                series[f"rolling_cv_{window}"] = series[f"rolling_std_{window}"].divide(
                    rolling_mean.abs().replace(0, np.nan)
                )
                series[f"ewma_{window}"] = previous.ewm(span=window, adjust=False).mean()

            series["price_difference_1"] = previous.diff(1)
            for lag in (7, 14, 30):
                series[f"price_change_pct_{lag}"] = previous.pct_change(lag, fill_method=None)
                series[f"momentum_{lag}"] = previous.diff(lag)
            series["historical_volatility_7"] = previous.pct_change(fill_method=None).rolling(
                7, min_periods=7
            ).std()
            if {"model_AvgPrice"}.issubset(series.columns):
                series["ma_difference_7_30"] = (
                    previous.rolling(7, min_periods=7).mean()
                    - previous.rolling(30, min_periods=30).mean()
                )
            pieces.append(series)
        return pd.concat(pieces, ignore_index=True)

    def add_causal_stl(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.config["features"]["stl"]["enabled"]:
            return frame
        period = int(self.config["features"]["stl"]["weekly_period"])
        window = max(period * 5, 30)
        pieces = []
        for vegetable, group in frame.groupby("Vegetable", sort=False):
            series = group.sort_values("Date").copy()
            trend = np.full(len(series), np.nan)
            seasonal = np.full(len(series), np.nan)
            residual = np.full(len(series), np.nan)
            values = series["model_AvgPrice"].to_numpy(dtype=float)
            for index in range(window, len(series)):
                block = values[index - window:index]
                if not np.isfinite(block).all():
                    continue
                if np.ptp(block) < 1e-8:
                    trend[index] = block[-1]
                    seasonal[index] = 0.0
                    residual[index] = 0.0
                    continue
                try:
                    result = STL(
                        block,
                        period=period,
                        robust=bool(self.config["features"]["stl"]["robust"]),
                    ).fit()
                    trend[index] = result.trend[-1]
                    seasonal[index] = result.seasonal[-1]
                    residual[index] = result.resid[-1]
                except ValueError:
                    LOGGER.warning("STL could not fit %s at row %d", vegetable, index)
            series["stl_trend"] = trend
            series["stl_seasonal"] = seasonal
            series["stl_residual"] = residual
            series["stl_trend_change"] = np.nan_to_num(
                np.diff(trend, prepend=np.nan), nan=0.0
            )
            series["stl_residual_magnitude"] = np.abs(residual)
            pieces.append(series)
        return pd.concat(pieces, ignore_index=True)

    def add_cross_vegetable_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.config["features"]["cross_vegetable"]["enabled"]:
            return frame
        lag = int(self.config["features"]["cross_vegetable"]["lag"])
        pivot = frame.pivot(index="Date", columns="Vegetable", values="model_AvgPrice")
        pivot = pivot.shift(lag)
        vegetables = self.config["dataset"]["vegetables"]

        result = frame.copy()
        own = pd.Series(np.nan, index=result.index)
        for vegetable in pivot.columns:
            rows = result["Vegetable"] == vegetable
            own.loc[rows] = result.loc[rows, "Date"].map(pivot[vegetable])
        settings = self.config["features"]["cross_vegetable"]
        columns = {}
        for other in vegetables:
            if other not in pivot.columns:
                continue
            token = self.safe_name(other)
            values = result["Date"].map(pivot[other])
            columns[f"cross_lag_{token}_price"] = values
            if settings["include_ratio"]:
                columns[f"cross_lag_{token}_ratio"] = values.divide(own.replace(0, np.nan))
            if settings["include_difference"]:
                columns[f"cross_lag_{token}_difference"] = own - values
        return pd.concat([result, pd.DataFrame(columns, index=result.index)], axis=1)

    def add_external_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add festival and fuel columns only when their files exist."""
        result = frame.copy()
        external = self.config["features"]["external"]
        paths = self.config["paths"]

        if external["festivals"]:
            path = self.project_root / paths["festival_dataset"]
            if path.exists():
                festivals = pd.read_csv(path)
                column = "Date" if "Date" in festivals else "date"
                festivals["Date"] = pd.to_datetime(festivals[column], errors="coerce")
                marked = festivals.dropna(subset=["Date"])
                if "Is Festival" in marked:
                    # A full calendar lists every day; only "Yes" rows are festivals.
                    marked = marked[marked["Is Festival"].astype(str).str.strip().str.lower() == "yes"]
                elif "Festival" in marked:
                    marked = marked[marked["Festival"].notna()]
                dates = pd.DatetimeIndex(marked["Date"].unique()).sort_values()
                if len(dates):
                    origin = pd.DatetimeIndex(result["Date"])
                    position = dates.searchsorted(origin)
                    upcoming = dates[np.minimum(position, len(dates) - 1)]
                    days = np.asarray((upcoming - origin).days, dtype=float)
                    days[position >= len(dates)] = 365
                    result["days_to_festival"] = days
                    result["is_festival"] = origin.isin(dates).astype("int8")
            else:
                LOGGER.warning("Festival file not found, skipping: %s", path)

        if external["fuel"]:
            path = self.project_root / paths["fuel_dataset"]
            if path.exists():
                fuel = pd.read_csv(path)
                column = "Date" if "Date" in fuel else "date"
                diesel = "diesel" if "diesel" in fuel else "Diesel_Price (NPR/L)"
                fuel["Date"] = pd.to_datetime(fuel[column], errors="coerce")
                if diesel in fuel:
                    known = (
                        fuel.dropna(subset=["Date"])
                        .drop_duplicates("Date", keep="last")
                        .set_index("Date")[diesel]
                        .pipe(pd.to_numeric, errors="coerce")
                        .sort_index()
                    )
                    # Last price published before the row's date.
                    result["diesel_price"] = known.reindex(
                        pd.DatetimeIndex(result["Date"]) - pd.Timedelta(days=1), method="ffill"
                    ).to_numpy()
            else:
                LOGGER.warning("Fuel file not found, skipping: %s", path)
        return result

    def build_feature_frame(self, daily: pd.DataFrame) -> pd.DataFrame:
        result = self.add_temporal_features(daily)
        result = self.add_lag_and_rolling_features(result)
        result = self.add_causal_stl(result)
        result = self.add_cross_vegetable_features(result)
        result = self.add_external_features(result)
        return result.sort_values(["Vegetable", "Date"]).reset_index(drop=True)

    def remove_redundant_features(
        self,
        frame: pd.DataFrame,
        training_mask: pd.Series,
        target: str = "observed_AvgPrice",
    ) -> tuple[pd.DataFrame, list[str], dict]:
        exclude = {
            "Date",
            "Vegetable",
            "MinPrice",
            "MaxPrice",
            "AvgPrice",
            "observed_AvgPrice",
            "model_AvgPrice",
        }
        feature_columns = [
            column
            for column in frame.select_dtypes(include=[np.number]).columns
            if column not in exclude
        ]
        training = frame.loc[training_mask, feature_columns].replace(
            [np.inf, -np.inf], np.nan
        )
        training = training.fillna(training.median()).fillna(0)
        # lag_1 is the reference price for every forecast, so it is always kept first.
        feature_columns = sorted(feature_columns, key=lambda name: name != "lag_1")
        training = training[feature_columns]

        correlations = training.corr().abs()
        upper = correlations.where(np.triu(np.ones(correlations.shape), k=1).astype(bool))
        threshold = float(self.config["features"]["selection"]["correlation_threshold"])
        redundant = [
            column
            for column in upper.columns
            if (upper[column] > threshold).any()
        ]
        retained = [column for column in feature_columns if column not in redundant]

        observed = frame.loc[training_mask, target].notna()
        target_values = frame.loc[training_mask, target][observed].to_numpy()
        mi = mutual_info_regression(
            training.loc[observed, retained],
            target_values,
            random_state=int(self.config["project"]["random_seed"]),
        ) if len(retained) else np.array([])
        importance = {
            column: float(score)
            for column, score in zip(retained, mi)
        }
        metadata = {
            "feature_columns": retained,
            "redundant_columns": redundant,
            "mutual_information": dict(sorted(importance.items(), key=lambda item: item[1], reverse=True)),
        }
        return frame, retained, metadata

    @staticmethod
    def safe_name(value: str) -> str:
        return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")

    def save_feature_metadata(self, metadata: dict) -> None:
        metadata_dir = self.project_root / "artifacts" / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        (metadata_dir / "feature_columns.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
