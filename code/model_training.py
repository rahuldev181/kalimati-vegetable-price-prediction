"""Training implementations for baselines, GRU, XGBoost, and temporal stacking."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)


@dataclass
class ForecastSample:
    origin_date: pd.Timestamp
    target_dates: pd.DatetimeIndex
    vegetable: str
    features: np.ndarray
    sequence: np.ndarray | None
    target: np.ndarray


class BaselineForecaster:
    """Naive, seasonal-naive, and moving-average baselines."""

    def __init__(self, horizon: int = 7) -> None:
        self.horizon = horizon

    @staticmethod
    def naive(series: pd.Series) -> np.ndarray:
        value = series.dropna().iloc[-1]
        return np.repeat(float(value), 7)

    @staticmethod
    def last_observation(series: pd.Series) -> np.ndarray:
        value = series.iloc[-1] if len(series) else np.nan
        return np.repeat(float(value), 7)

    def seasonal_naive(self, series: pd.Series, period: int = 7) -> np.ndarray:
        values = series.dropna()
        if len(values) < period:
            return self.naive(series)
        return np.asarray(values.iloc[-period:].to_numpy(), dtype=float)[-self.horizon:]

    def moving_average(self, series: pd.Series, window: int) -> np.ndarray:
        values = series.dropna().tail(window)
        if not len(values):
            return np.full(self.horizon, np.nan)
        return np.repeat(float(values.mean()), self.horizon)


class ChronologicalSampleBuilder:
    """Build model inputs. Training and forecasting both use this class.

    A row dated d holds only information known before d, so the sample at row d
    forecasts d .. d+horizon-1.
    """

    def __init__(self, horizon: int, sequence_length: int, vegetables: Iterable[str]) -> None:
        self.horizon = horizon
        self.sequence_length = sequence_length
        self.vegetables = list(vegetables)

    def build(
        self,
        frame: pd.DataFrame,
        feature_columns: Iterable[str],
        latest_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Return tabular rows, sequences, actual prices and metadata.

        With latest_only, build one sample per vegetable from its last row.
        """
        feature_columns = list(feature_columns)
        tabular, sequences, targets, metadata = [], [], [], []
        length, horizon = self.sequence_length, self.horizon
        for index, vegetable in enumerate(self.vegetables):
            series = frame[frame["Vegetable"] == vegetable].sort_values("Date")
            values = series[feature_columns].to_numpy(dtype=float)
            prices = series["observed_AvgPrice"].to_numpy(dtype=float)
            dates = series["Date"].to_numpy()
            one_hot = np.eye(len(self.vegetables))[index]
            if latest_only:
                origins = [len(series) - 1]
            else:
                origins = range(length - 1, len(series) - horizon + 1)
            for origin in origins:
                window = values[origin - length + 1 : origin + 1] if origin >= length - 1 else None
                usable = window is not None and np.isfinite(window).all()
                if latest_only and not usable:
                    raise ValueError(f"Not enough recent, complete history for {vegetable}")
                if not usable:
                    continue
                target = np.full(horizon, np.nan) if latest_only else prices[origin : origin + horizon]
                if not latest_only and not np.isfinite(target).all():
                    continue
                first = pd.Timestamp(dates[origin])
                tabular.append(np.r_[values[origin], one_hot])
                sequences.append(np.column_stack([window, np.tile(one_hot, (length, 1))]))
                targets.append(target)
                metadata.append(
                    {
                        "first_date": first,
                        "last_date": first + pd.Timedelta(days=horizon - 1),
                        "vegetable": vegetable,
                        "base_price": values[origin][feature_columns.index("lag_1")],
                    }
                )
        if not tabular:
            raise ValueError("No complete forecast samples were created")
        return (
            np.asarray(tabular, dtype=float),
            np.asarray(sequences, dtype=float),
            np.asarray(targets, dtype=float),
            pd.DataFrame(metadata),
        )


class GRUForecaster:
    """Configurable shared multi-vegetable multi-output GRU."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.model = None
        self.history = None

    def build(self, sequence_shape: tuple[int, int]) -> object:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import callbacks, layers

        tf.keras.utils.set_random_seed(
            int(self.config["project"]["random_seed"])
        )
        settings = self.config["modeling"]["gru"]
        inputs = keras.Input(shape=sequence_shape, name="historical_sequence")
        x = inputs
        units = settings["hidden_units"]
        for index, hidden_units in enumerate(units):
            x = layers.GRU(
                int(hidden_units),
                return_sequences=index < len(units) - 1,
                name=f"gru_{index + 1}",
            )(x)
            x = layers.Dropout(float(settings["dropout"]))(
                x
            )
        x = layers.Dense(int(settings["dense_units"]), activation="relu")(x)
        outputs = layers.Dense(
            int(self.config["forecasting"]["horizon"]),
            name="price_change_output",
        )(x)
        model = keras.Model(inputs=inputs, outputs=outputs, name="global_gru")
        optimizer = keras.optimizers.Adam(
            learning_rate=float(settings["learning_rate"])
        )
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
        self.model = model
        return model

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        checkpoint_path: str | Path,
    ) -> dict:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import callbacks

        settings = self.config["modeling"]["gru"]
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        training_callbacks = [
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=int(settings["early_stopping_patience"]),
                restore_best_weights=True,
            ),
            callbacks.ModelCheckpoint(
                str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(5, int(settings["early_stopping_patience"]) // 2),
            ),
        ]
        started = time.perf_counter()
        history = self.model.fit(
            x_train,
            y_train,
            validation_data=(x_validation, y_validation),
            epochs=int(settings["epochs"]),
            batch_size=int(settings["batch_size"]),
            callbacks=training_callbacks,
            shuffle=False,
            verbose=2,
        )
        elapsed = time.perf_counter() - started
        self.history = history
        return {"training_seconds": elapsed, "history": history.history}

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GRU model has not been built or loaded")
        return np.asarray(self.model.predict(sequences, verbose=0), dtype=float)


class XGBoostForecaster:
    """Direct-horizon unified XGBoost forecaster."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.models: list[object] = []

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> dict:
        from xgboost import XGBRegressor

        settings = self.config["modeling"]["xgboost"]
        started = time.perf_counter()
        model = XGBRegressor(
            n_estimators=int(settings["n_estimators"]),
            max_depth=int(settings["max_depth"]),
            learning_rate=float(settings["learning_rate"]),
            subsample=float(settings["subsample"]),
            colsample_bytree=float(settings["colsample_bytree"]),
            min_child_weight=float(settings["min_child_weight"]),
            reg_alpha=float(settings["reg_alpha"]),
            reg_lambda=float(settings["reg_lambda"]),
            early_stopping_rounds=int(settings["early_stopping_rounds"]),
            random_state=int(self.config["project"]["random_seed"]),
            objective="reg:squarederror",
        )
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_validation, y_validation)],
            verbose=False,
        )
        self.models = [model]
        elapsed = time.perf_counter() - started
        return {
            "training_seconds": elapsed,
            "model_count": 1,
            "multi_output": True,
        }

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not self.models:
            raise RuntimeError("XGBoost models have not been trained or loaded")
        return np.asarray(self.models[0].predict(features), dtype=float)

    def save(self, path: str | Path) -> None:
        if not self.models:
            raise RuntimeError("XGBoost model has not been trained")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.models[0].save_model(str(path))

    def load(self, path: str | Path) -> None:
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(str(path))
        self.models = [model]


class TemporalStackingEnsemble:
    """Ridge stacking trained only on temporally valid out-of-fold predictions."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.models: list[object] = []

    def fit(
        self,
        gru_oof: np.ndarray,
        xgb_oof: np.ndarray,
        actual: np.ndarray,
    ) -> dict:
        from sklearn.linear_model import Ridge

        horizon = actual.shape[1]
        self.models = []
        for day in range(horizon):
            base_predictions = np.column_stack([gru_oof[:, day], xgb_oof[:, day]])
            model = Ridge(alpha=self.alpha)
            model.fit(base_predictions, actual[:, day])
            self.models.append(model)
        return {"model_count": horizon, "meta_model": "Ridge"}

    def predict(self, gru_predictions: np.ndarray, xgb_predictions: np.ndarray) -> np.ndarray:
        if not self.models:
            raise RuntimeError("Stacking meta-model has not been fitted or loaded")
        columns = []
        for day, model in enumerate(self.models):
            columns.append(
                model.predict(
                    np.column_stack([gru_predictions[:, day], xgb_predictions[:, day]])
                )
            )
        return np.column_stack(columns)


class ModelArtifactManager:
    """Save and load the complete model artifact layout."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.models = self.project_root / "artifacts" / "models"
        self.scalers = self.project_root / "artifacts" / "scalers"
        self.metadata = self.project_root / "artifacts" / "metadata"

    def save_training_info(self, payload: dict) -> None:
        self.metadata.mkdir(parents=True, exist_ok=True)
        (self.metadata / "training_info.json").write_text(
            json.dumps(payload, indent=2, default=self._json_default),
            encoding="utf-8",
        )

    @staticmethod
    def _json_default(value: object) -> str:
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if hasattr(value, "tolist"):
            return value.tolist()
        return str(value)

    def save_scalers(self, price_scaler: object, feature_scaler: object) -> None:
        self.scalers.mkdir(parents=True, exist_ok=True)
        joblib.dump(price_scaler, self.scalers / "price_scaler.pkl")
        joblib.dump(feature_scaler, self.scalers / "feature_scaler.pkl")


