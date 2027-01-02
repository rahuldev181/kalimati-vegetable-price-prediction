"""Saved-artifact seven-day forecasting. Importing this module loads no models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from data_preprocessing import DatasetPreprocessor
from feature_engineering import FeatureEngineer
from model_training import ChronologicalSampleBuilder, TemporalStackingEnsemble


def append_next_day(daily: pd.DataFrame) -> pd.DataFrame:
    """Add an empty row for the first forecast date of every vegetable."""
    blank = pd.DataFrame(
        {
            "Date": daily["Date"].max() + pd.Timedelta(days=1),
            "Vegetable": daily["Vegetable"].unique(),
        }
    )
    return pd.concat([daily, blank], ignore_index=True).astype(
        {column: "float64" for column in ("model_AvgPrice", "observed_AvgPrice")}
    )


def to_prices(changes: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Turn predicted relative changes back into prices."""
    return base[:, None] * (1 + np.asarray(changes, dtype=float))


class SevenDayForecastEngine:
    """Load saved artifacts and forecast without retraining."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()
        self.project_root = self.config_path.parent
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.gru_model = None

    def load_artifacts(self) -> None:
        artifacts = self.project_root / self.config["paths"]["artifact_root"]
        required = [
            artifacts / "models" / "gru_model.keras",
            artifacts / "models" / "xgboost_model.json",
            artifacts / "models" / "stacking_model.joblib",
            artifacts / "metadata" / "feature_columns.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Run 'train' first. Missing: " + ", ".join(missing))

        import tensorflow as tf
        from xgboost import XGBRegressor

        self.gru_model = tf.keras.models.load_model(required[0])
        self.xgboost_model = XGBRegressor()
        self.xgboost_model.load_model(str(required[1]))
        # Pickle-based file: only load artifacts you created yourself.
        self.stacking = TemporalStackingEnsemble()
        self.stacking.models = joblib.load(required[2])
        self.info = json.loads(required[3].read_text(encoding="utf-8"))

    def predict(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Forecast from daily observations (output of create_daily_observations)."""
        if self.gru_model is None:
            raise RuntimeError("Artifacts have not been loaded")
        features = FeatureEngineer(self.config_path).build_feature_frame(append_next_day(daily))
        columns = self.info["feature_columns"]
        missing = sorted(set(columns) - set(features.columns))
        if missing:
            raise ValueError(f"Features used in training are unavailable (missing file?): {missing}")

        builder = ChronologicalSampleBuilder(
            self.info["horizon"], self.info["sequence_length"], self.info["vegetables"]
        )
        tabular, sequences, _, meta = builder.build(features, columns, latest_only=True)
        scaled = (sequences - np.asarray(self.info["mean"])) / np.asarray(self.info["std"])
        base = meta["base_price"].to_numpy()
        gru = to_prices(self.gru_model.predict(scaled, verbose=0), base)
        xgb = to_prices(self.xgboost_model.predict(tabular), base)
        # The stacker works on relative changes, the same units it was fitted on.
        stacked = to_prices(self.stacking.predict(gru / base[:, None] - 1, xgb / base[:, None] - 1), base)

        records = []
        for row, item in meta.iterrows():
            for day in range(self.info["horizon"]):
                records.append(
                    {
                        "Date": item["first_date"] + pd.Timedelta(days=day),
                        "Vegetable": item["vegetable"],
                        "GRU": float(gru[row, day]),
                        "XGBoost": float(xgb[row, day]),
                        "Stacking": float(stacked[row, day]),
                    }
                )
        return pd.DataFrame(records)

    def forecast_latest(self) -> pd.DataFrame:
        """Forecast the seven days after the newest row of the raw dataset."""
        preprocessor = DatasetPreprocessor(self.config_path)
        daily = preprocessor.create_daily_observations(
            preprocessor.load_and_validate(), cap_to_study_period=False
        )
        self.load_artifacts()
        forecasts = self.predict(daily)
        self.save_forecasts(forecasts)
        return forecasts

    def save_forecasts(self, forecasts: pd.DataFrame) -> Path:
        output = self.project_root / self.config["paths"]["output_root"] / "predictions"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "seven_day_forecasts.csv"
        forecasts.to_csv(path, index=False)
        return path
