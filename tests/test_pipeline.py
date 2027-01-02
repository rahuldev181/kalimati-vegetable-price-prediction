"""Self-check on synthetic data: python tests/test_pipeline.py"""

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]

import numpy as np
import pandas as pd
import yaml

import pipeline
from data_preprocessing import DatasetPreprocessor
from feature_engineering import FeatureEngineer
from forecasting import SevenDayForecastEngine, append_next_day
from model_training import ChronologicalSampleBuilder


def make_project(folder: Path) -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    names = config["dataset"]["vegetables"]
    dates = pd.date_range("2024-01-01", "2026-03-31")
    rng = np.random.default_rng(0)
    frames = []
    for i, name in enumerate(names):
        price = np.abs(60 + 20 * i + np.cumsum(rng.normal(0, 1, len(dates)))) + 5
        frame = pd.DataFrame(
            {"Date": dates.strftime("%Y-%m-%d"), "Commodity": name, "Unit": "KG",
             "MinPrice": price - 2, "MaxPrice": price + 2, "AvgPrice": price}
        )
        frames.append(frame.drop(index=[100 + i, 101 + i]))  # gaps
    raw = pd.concat(frames)
    raw = pd.concat([raw, raw.iloc[:1].assign(AvgPrice=999), raw.iloc[:1].assign(Date="bad")])
    raw.to_csv(folder / "raw.csv", index=False)
    calendar = pd.DataFrame({"Date": dates, "Is Festival": np.where(dates.day == 1, "Yes", "No")})
    calendar.to_csv(folder / "festivals.csv", index=False)
    pd.DataFrame({"Date": dates, "diesel": 150}).to_csv(folder / "fuel.csv", index=False)
    config["paths"].update(raw_dataset="raw.csv", festival_dataset="festivals.csv", fuel_dataset="fuel.csv")
    config["modeling"]["gru"].update(epochs=2)
    config["modeling"]["xgboost"].update(n_estimators=20)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def main() -> None:
    folder = Path(tempfile.mkdtemp())
    config_path = make_project(folder)
    preprocessor = DatasetPreprocessor(config_path)
    names = preprocessor.config["dataset"]["vegetables"]
    daily = preprocessor.create_daily_observations(preprocessor.load_and_validate(), False)
    engineer = FeatureEngineer(config_path)
    full = engineer.build_feature_frame(daily)
    columns = [c for c in full.select_dtypes("number").columns
               if c not in ("MinPrice", "MaxPrice", "AvgPrice", "observed_AvgPrice", "model_AvgPrice")]

    # No leakage, and training matches serving: the row for date d is identical
    # whether or not anything from d onwards exists.
    cut = pd.Timestamp("2025-06-01")
    live = engineer.build_feature_frame(append_next_day(daily[daily["Date"] < cut]))
    a = full[full["Date"] == cut].set_index("Vegetable")[columns]
    b = live[live["Date"] == cut].set_index("Vegetable")[columns]
    assert np.allclose(a, b, equal_nan=True), (a - b).abs().max().sort_values().tail()

    # Cross-vegetable differences use each row's own price.
    token = engineer.safe_name(names[0])
    own = full[f"cross_lag_{token}_price"] + full[f"cross_lag_{token}_difference"]
    assert np.allclose(own.dropna(), full["lag_1"][own.notna()])

    assert full["is_festival"].sum() == len(names) * (full["Date"].drop_duplicates().dt.day == 1).sum()

    # Samples contain no missing values.
    tabular, sequences, target, _ = ChronologicalSampleBuilder(7, 30, names).build(full, columns)
    assert np.isfinite(tabular).all() and np.isfinite(sequences).all() and np.isfinite(target).all()

    # Train, reload from disk, forecast.
    table = pipeline.train(str(config_path))
    assert np.isfinite(table["MAE"]).all()
    forecasts = SevenDayForecastEngine(config_path).forecast_latest()
    assert len(forecasts) == 35
    assert forecasts["Date"].min() == pd.Timestamp("2026-04-01")  # past the configured study end
    assert np.isfinite(forecasts[["GRU", "XGBoost", "Stacking"]]).all().all()
    print(table.to_string(index=False))
    shutil.rmtree(folder)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
