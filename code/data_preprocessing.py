"""Data loading, auditing, preprocessing, scaling, and chronological splitting.

This module contains no automatic execution. Call DatasetPreprocessor.run() only
from an explicit application entry point.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


LOGGER = logging.getLogger(__name__)
SOURCE_COLUMNS = ["Date", "Commodity", "Unit", "MinPrice", "MaxPrice", "AvgPrice"]


@dataclass(frozen=True)
class SplitPeriod:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


class DatasetPreprocessor:
    """Audit and preprocess the five target vegetable series."""

    def __init__(self, config_path: str | Path) -> None:
        self.project_root = Path(config_path).resolve().parent
        self.config_path = Path(config_path).resolve()
        self.config = self._load_config()
        self.results_root = self.project_root / self.config["paths"]["output_root"]
        self.artifact_root = self.project_root / self.config["paths"]["artifact_root"]

    def _load_config(self) -> dict:
        with self.config_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def _resolve(self, configured_path: str) -> Path:
        candidate = self.project_root / configured_path
        return candidate.resolve()

    @staticmethod
    def parse_prices(values: pd.Series) -> pd.Series:
        cleaned = (
            values.astype("string")
            .str.strip()
            .str.replace(r"(?i)^(?:rs\.?|npr)\s*", "", regex=True)
            .str.replace(",", "", regex=False)
        )
        numeric = pd.to_numeric(cleaned, errors="coerce")
        return numeric.astype("float64").replace([np.inf, -np.inf], np.nan)

    def parse_dates(self, values: pd.Series) -> pd.Series:
        formats = self.config["preprocessing"]["date_formats"]
        result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
        remaining = pd.Series(True, index=values.index)
        for date_format in formats:
            mask = remaining & values.notna()
            parsed = pd.to_datetime(
                values.loc[mask].astype("string").str.strip(),
                format=date_format,
                errors="coerce",
            )
            accepted = mask & parsed.notna()
            result.loc[accepted] = parsed
            remaining.loc[accepted] = False
        return result

    def load_and_validate(self) -> pd.DataFrame:
        raw_path = self._resolve(self.config["paths"]["raw_dataset"])
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

        raw = pd.read_csv(raw_path, dtype="string", keep_default_na=False)
        missing_columns = sorted(set(SOURCE_COLUMNS) - set(raw.columns))
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        frame = raw[SOURCE_COLUMNS].copy()
        frame["Date"] = self.parse_dates(frame["Date"])
        frame["Commodity"] = frame["Commodity"].astype("string").str.strip().str.replace(
            r"\s+", " ", regex=True
        )
        frame["Unit"] = frame["Unit"].astype("string").str.strip().str.replace(
            r"\s+", " ", regex=True
        )
        for column in ("MinPrice", "MaxPrice", "AvgPrice"):
            frame[column] = self.parse_prices(frame[column])

        invalid_date_rows = frame["Date"].isna()
        if invalid_date_rows.any():
            LOGGER.warning("Ignoring %d rows with unparseable dates", int(invalid_date_rows.sum()))
            (self.results_root / "preprocessing").mkdir(parents=True, exist_ok=True)
            frame.loc[invalid_date_rows].to_csv(
                self.results_root / "preprocessing" / "invalid_dates.csv",
                index=False,
            )
        return frame.loc[~invalid_date_rows].copy()

    def audit(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        vegetables = self.config["dataset"]["vegetables"]
        audit_rows = []
        missing_value_stats = frame.isna().sum().rename("missing_count").to_frame()
        missing_value_stats["missing_percent"] = (
            missing_value_stats["missing_count"] / len(frame) * 100
        )

        market_dates = frame["Date"].dropna().sort_values().unique()
        for vegetable in vegetables:
            series = frame.loc[frame["Commodity"] == vegetable].copy()
            exact_duplicates = int(series.duplicated().sum())
            duplicate_dates = int(series.duplicated("Date", keep=False).sum())
            conflicting = (
                series.groupby("Date", dropna=False)["AvgPrice"].nunique(dropna=True).gt(1)
            )
            avg = pd.to_numeric(series["AvgPrice"], errors="coerce")
            unique_dates = pd.DatetimeIndex(sorted(series["Date"].dropna().unique()))

            if len(unique_dates):
                start = unique_dates.min()
                end = unique_dates.max()
                full_calendar = pd.date_range(start, end, freq="D")
                missing_calendar = int(full_calendar.difference(unique_dates).size)
                missing_dates = full_calendar.difference(unique_dates)
            else:
                start = end = pd.NaT
                missing_calendar = 0
                missing_dates = pd.DatetimeIndex([])

            q1 = avg.quantile(0.25)
            q3 = avg.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.config["preprocessing"]["outliers"]["iqr_multiplier"] * iqr
            upper = q3 + self.config["preprocessing"]["outliers"]["iqr_multiplier"] * iqr
            iqr_flags = ((avg < lower) | (avg > upper)).fillna(False)

            median = avg.median()
            mad = (avg - median).abs().median()
            robust_z = (0.6745 * (avg - median) / mad) if mad and mad > 0 else pd.Series(0, index=avg.index)
            robust_flags = robust_z.abs() > self.config["preprocessing"]["outliers"]["robust_z_threshold"]

            audit_rows.append(
                {
                    "vegetable": vegetable,
                    "rows": len(series),
                    "start": None if pd.isna(start) else start.date().isoformat(),
                    "end": None if pd.isna(end) else end.date().isoformat(),
                    "missing_values": int(avg.isna().sum()),
                    "missing_percent": round(float(avg.isna().mean() * 100), 6),
                    "exact_duplicate_rows": exact_duplicates,
                    "duplicate_date_rows": duplicate_dates,
                    "conflicting_duplicate_dates": int(conflicting.sum()),
                    "zero_values": int((avg == 0).sum()),
                    "negative_values": int((avg < 0).sum()),
                    "missing_calendar_days": missing_calendar,
                    "iqr_outlier_count": int(iqr_flags.sum()),
                    "robust_z_outlier_count": int(robust_flags.fillna(False).sum()),
                    "q1": float(q1) if pd.notna(q1) else None,
                    "q3": float(q3) if pd.notna(q3) else None,
                    "iqr_lower": float(lower) if pd.notna(lower) else None,
                    "iqr_upper": float(upper) if pd.notna(upper) else None,
                }
            )

        audit = pd.DataFrame(audit_rows)
        audit_payload = {
            "market_date_start": iso_or_none(market_dates.min() if len(market_dates) else pd.NaT),
            "market_date_end": iso_or_none(market_dates.max() if len(market_dates) else pd.NaT),
            "missing_value_stats": missing_value_stats.reset_index().rename(
                columns={"index": "column"}
            ).to_dict(orient="records"),
            "vegetables": audit_rows,
        }
        return audit, audit_payload

    def create_daily_observations(
        self, frame: pd.DataFrame, cap_to_study_period: bool = True
    ) -> pd.DataFrame:
        vegetables = self.config["dataset"]["vegetables"]
        start = pd.Timestamp(self.config["dataset"]["historical_period"]["start"])
        end = pd.Timestamp(self.config["dataset"]["historical_period"]["end"])
        market_start = frame["Date"].min()
        market_end = frame["Date"].max()
        start = max(start, market_start)
        end = min(end, market_end) if cap_to_study_period else market_end
        calendar = pd.date_range(start, end, freq="D")

        pieces = []
        for vegetable in vegetables:
            series = frame.loc[frame["Commodity"] == vegetable].copy()
            # Exact repeats collapse silently; differing prices on one date are logged for review.
            prices = ["MinPrice", "MaxPrice", "AvgPrice"]
            series = series.drop_duplicates(["Date", *prices])
            conflicts = series[series.duplicated("Date", keep=False)]
            if len(conflicts):
                review_dir = self.results_root / "preprocessing"
                review_dir.mkdir(parents=True, exist_ok=True)
                conflicts.to_csv(
                    review_dir / f"{safe_name(vegetable)}_duplicate_dates.csv", index=False
                )
                LOGGER.warning("%s has conflicting prices on some dates; their mean is used", vegetable)
            series = series.groupby("Date", as_index=False)[prices].mean()

            series = series.set_index("Date").reindex(calendar)
            series.index.name = "Date"
            series["observed_AvgPrice"] = series["AvgPrice"]
            series["Vegetable"] = vegetable
            observed = series["AvgPrice"].copy()

            strategy = self.config["preprocessing"]["missing"]["strategy"]
            limit = int(self.config["preprocessing"]["missing"]["limit_days"])
            if strategy == "forward_fill":
                model_values = observed.ffill(limit=limit)
            elif strategy == "time_interpolation":
                model_values = observed.interpolate(method="time", limit=limit, limit_area="inside")
            elif strategy == "linear_interpolation":
                model_values = observed.interpolate(method="linear", limit=limit, limit_area="inside")
            elif strategy == "median":
                model_values = observed.fillna(observed.expanding().median())
            elif strategy == "seasonal":
                model_values = observed.fillna(observed.shift(7))
            else:
                raise ValueError(f"Unsupported missing-value strategy: {strategy}")

            series["model_AvgPrice"] = model_values
            series["missing_indicator"] = observed.isna().astype("int8")
            series["forward_fill_indicator"] = (
                observed.isna() & model_values.notna()
            ).astype("int8")
            pieces.append(series.reset_index())
        return pd.concat(pieces, ignore_index=True)

    def chronological_split(self, frame: pd.DataFrame) -> dict[str, SplitPeriod]:
        dates = pd.DatetimeIndex(sorted(frame["Date"].dropna().unique()))
        train_ratio = float(self.config["splitting"]["train_ratio"])
        validation_ratio = float(self.config["splitting"]["validation_ratio"])
        train_count = int(len(dates) * train_ratio)
        validation_count = int(len(dates) * (train_ratio + validation_ratio))
        periods = {
            "train": SplitPeriod("train", dates[0], dates[min(train_count - 1, len(dates) - 1)]),
            "validation": SplitPeriod(
                "validation",
                dates[train_count],
                dates[min(validation_count - 1, len(dates) - 1)],
            ),
            "test": SplitPeriod("test", dates[validation_count], dates[-1]),
        }
        return periods

    def fit_scalers(self, training_frame: pd.DataFrame) -> tuple[object, object, dict]:
        method = self.config["preprocessing"]["scaling"]["method"]
        scaler_type = {
            "StandardScaler": StandardScaler,
            "MinMaxScaler": MinMaxScaler,
            "RobustScaler": RobustScaler,
        }.get(method)
        if scaler_type is None:
            raise ValueError(f"Unsupported scaler: {method}")

        price_values = training_frame["model_AvgPrice"].dropna().to_numpy().reshape(-1, 1)
        feature_columns = training_frame.select_dtypes(include=[np.number]).columns
        feature_values = training_frame[feature_columns].replace([np.inf, -np.inf], np.nan)
        feature_values = feature_values.fillna(feature_values.median()).fillna(0)

        price_scaler = scaler_type()
        feature_scaler = scaler_type()
        price_scaler.fit(price_values)
        feature_scaler.fit(feature_values)
        metadata = {
            "method": method,
            "fit_on": "training_only",
            "price_scaler_type": price_scaler.__class__.__name__,
            "feature_scaler_type": feature_scaler.__class__.__name__,
            "feature_columns": feature_columns.tolist(),
        }
        return price_scaler, feature_scaler, metadata

    def save_outputs(
        self,
        audit: pd.DataFrame,
        audit_payload: dict,
        daily: pd.DataFrame,
        periods: dict[str, SplitPeriod],
    ) -> None:
        preprocessing_dir = self.results_root / "preprocessing"
        dataset_dir = self.results_root / "dataset_analysis"
        preprocessing_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        daily.to_csv(preprocessing_dir / "cleaned_daily_prices.csv", index=False)
        audit.to_csv(preprocessing_dir / "dataset_audit.csv", index=False)
        (preprocessing_dir / "dataset_audit.json").write_text(
            json.dumps(audit_payload, indent=2),
            encoding="utf-8",
        )
        split_payload = {
            name: {"start": period.start.date().isoformat(), "end": period.end.date().isoformat()}
            for name, period in periods.items()
        }
        (self.artifact_root / "metadata").mkdir(parents=True, exist_ok=True)
        (self.artifact_root / "metadata" / "split_info.json").write_text(
            json.dumps(split_payload, indent=2),
            encoding="utf-8",
        )
        self.generate_audit_charts(daily)

    def generate_audit_charts(self, daily: pd.DataFrame) -> None:
        output = self.results_root / "dataset_analysis"
        output.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

        plt.figure(figsize=(12, 7))
        for vegetable, series in daily.groupby("Vegetable"):
            plt.plot(series["Date"], series["observed_AvgPrice"], label=vegetable, linewidth=1)
        plt.title("Historical Observed Average Vegetable Prices")
        plt.xlabel("Date")
        plt.ylabel("Average price")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / "historical_price_trends.png", dpi=200)
        plt.savefig(output / "historical_price_trends.pdf")
        plt.close()

    def run(self) -> dict:
        raw = self.load_and_validate()
        audit, payload = self.audit(raw)
        daily = self.create_daily_observations(raw)
        periods = self.chronological_split(daily)
        training = daily[
            (daily["Date"] >= periods["train"].start)
            & (daily["Date"] <= periods["train"].end)
        ].copy()
        price_scaler, feature_scaler, scaler_metadata = self.fit_scalers(training)
        self.save_outputs(audit, payload, daily, periods)
        return {
            "raw": raw,
            "audit": audit,
            "daily": daily,
            "periods": periods,
            "price_scaler": price_scaler,
            "feature_scaler": feature_scaler,
            "scaler_metadata": scaler_metadata,
        }


def safe_name(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def iso_or_none(value: object) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
