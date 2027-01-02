"""Command-line entry point: python pipeline.py train | predict"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from data_preprocessing import DatasetPreprocessor, configure_logging
from evaluation_visualization import (
    EvaluationMetrics,
    EvaluationReportWriter,
    ResearchVisualizer,
)
from feature_engineering import FeatureEngineer
from forecasting import SevenDayForecastEngine, to_prices
from model_training import (
    ChronologicalSampleBuilder,
    GRUForecaster,
    ModelArtifactManager,
    TemporalStackingEnsemble,
    XGBoostForecaster,
)


def split_masks(meta: pd.DataFrame, periods: dict, gap_days: int) -> dict[str, np.ndarray]:
    """A sample belongs to a split only if its whole forecast window is inside it."""
    gap = pd.Timedelta(days=gap_days)
    masks = {}
    for name, period in periods.items():
        start = period.start if name == "train" else period.start + gap
        masks[name] = ((meta["first_date"] >= start) & (meta["last_date"] <= period.end)).to_numpy()
        if not masks[name].any():
            raise ValueError(f"No samples in the {name} split; use more history")
    return masks


def fit_pair(config, tabular, sequences, changes, fit, stop, checkpoint):
    """Train GRU and XGBoost on `fit`, early-stopping on `stop`."""
    mean = sequences[fit].mean(axis=(0, 1))
    std = sequences[fit].std(axis=(0, 1))
    std[std < 1e-8] = 1.0
    scaled = (sequences - mean) / std
    gru = GRUForecaster(config)
    gru.build(scaled.shape[1:])
    history = gru.fit(scaled[fit], changes[fit], scaled[stop], changes[stop], checkpoint)
    xgb = XGBoostForecaster(config)
    xgb.fit(tabular[fit], changes[fit], tabular[stop], changes[stop])
    return gru, xgb, scaled, mean, std, history


def out_of_fold(config, tabular, sequences, changes, meta, train, folds, workdir):
    """Walk forward through the training period so Ridge never sees in-sample predictions."""
    dates = np.sort(meta.loc[train, "first_date"].unique())
    edges = [dates[int(len(dates) * i / (folds + 1))] for i in range(1, folds + 1)] + [None]
    gru_oof, xgb_oof, used = [], [], []
    for number, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        past = train & (meta["last_date"] < start).to_numpy()
        hold = train & (meta["first_date"] >= start).to_numpy()
        if end is not None:
            hold &= (meta["last_date"] < end).to_numpy()
        past_dates = np.sort(meta.loc[past, "first_date"].unique())
        cut = past_dates[int(len(past_dates) * 0.9)]
        fit = past & (meta["last_date"] < cut).to_numpy()
        stop = past & (meta["first_date"] >= cut).to_numpy()
        gru, xgb, scaled, *_ = fit_pair(
            config, tabular, sequences, changes, fit, stop, workdir / f"fold{number}.keras"
        )
        gru_oof.append(gru.predict(scaled[hold]))
        xgb_oof.append(xgb.predict(tabular[hold]))
        used.append(changes[hold])
    return np.vstack(gru_oof), np.vstack(xgb_oof), np.vstack(used)


def train(config_path: str) -> pd.DataFrame:
    preprocessor = DatasetPreprocessor(config_path)
    config, root = preprocessor.config, preprocessor.project_root
    prepared = preprocessor.run()
    daily, periods = prepared["daily"], prepared["periods"]

    engineer = FeatureEngineer(config_path)
    frame = engineer.build_feature_frame(daily)
    _, columns, feature_info = engineer.remove_redundant_features(
        frame, frame["Date"] <= periods["train"].end
    )

    horizon = int(config["forecasting"]["horizon"])
    length = int(config["modeling"]["gru"]["sequence_length"])
    vegetables = config["dataset"]["vegetables"]
    builder = ChronologicalSampleBuilder(horizon, length, vegetables)
    tabular, sequences, actual, meta = builder.build(frame, columns)
    base = meta["base_price"].to_numpy()
    changes = actual / base[:, None] - 1
    masks = split_masks(meta, periods, int(config["splitting"]["gap_days"]))

    artifacts = root / config["paths"]["artifact_root"]
    (artifacts / "models").mkdir(parents=True, exist_ok=True)
    folds = int(config["modeling"]["stacking"].get("folds", 3))
    with tempfile.TemporaryDirectory() as temporary:
        oof = out_of_fold(
            config, tabular, sequences, changes, meta, masks["train"], folds, Path(temporary)
        )
    stacking = TemporalStackingEnsemble(float(config["modeling"]["stacking"]["ridge_alpha"]))
    stacking.fit(*oof)

    gru, xgb, scaled, mean, std, history = fit_pair(
        config, tabular, sequences, changes, masks["train"], masks["validation"],
        artifacts / "models" / "gru_model.keras",
    )
    gru.model.save(artifacts / "models" / "gru_model.keras")
    xgb.save(artifacts / "models" / "xgboost_model.json")
    joblib.dump(stacking.models, artifacts / "models" / "stacking_model.joblib")
    engineer.save_feature_metadata(
        {
            **feature_info,
            "feature_columns": columns,
            "vegetables": vegetables,
            "horizon": horizon,
            "sequence_length": length,
            "mean": mean.tolist(),
            "std": std.tolist(),
        }
    )
    ModelArtifactManager(root).save_training_info(
        {"samples": {name: int(mask.sum()) for name, mask in masks.items()},
         "gru_seconds": history["training_seconds"]}
    )

    test = masks["test"]
    gru_change, xgb_change = gru.predict(scaled[test]), xgb.predict(tabular[test])
    predictions = {
        "Naive (last price)": to_prices(np.zeros_like(changes[test]), base[test]),
        "GRU": to_prices(gru_change, base[test]),
        "XGBoost": to_prices(xgb_change, base[test]),
        "Stacking": to_prices(stacking.predict(gru_change, xgb_change), base[test]),
    }
    rows = evaluation_rows(meta[test], actual[test], predictions)
    overall = report(config_path, rows, daily, frame, columns, history["history"], vegetables)
    (root / config["paths"]["output_root"] / "predictions").mkdir(parents=True, exist_ok=True)
    rows.to_csv(root / config["paths"]["output_root"] / "predictions" / "test_predictions.csv", index=False)
    return overall


def evaluation_rows(meta, actual, predictions) -> pd.DataFrame:
    pieces = []
    horizon = actual.shape[1]
    for model, values in predictions.items():
        for day in range(horizon):
            pieces.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "vegetable": meta["vegetable"].to_numpy(),
                        "horizon": day + 1,
                        "target_date": meta["first_date"].to_numpy() + np.timedelta64(day, "D"),
                        "actual": actual[:, day],
                        "predicted": values[:, day],
                    }
                )
            )
    return pd.concat(pieces, ignore_index=True)


def report(config_path, rows, daily, frame, columns, history, vegetables) -> pd.DataFrame:
    writer = EvaluationReportWriter(Path(config_path).resolve().parent)
    overall = EvaluationMetrics.evaluation_table(rows)
    writer.write_tables(
        overall, EvaluationMetrics.vegetable_table(rows), EvaluationMetrics.horizon_table(rows)
    )
    writer.write_report(overall)
    charts = ResearchVisualizer(config_path)
    charts.plot_historical_trends(daily)
    charts.plot_missing_heatmap(daily)
    charts.plot_feature_correlation(frame, columns)
    charts.plot_gru_history(history)
    for model in rows["model"].unique():
        charts.mae_heatmap(rows, model)
    for vegetable in vegetables:
        charts.plot_stl(frame, vegetable)
        charts.plot_acf_pacf(daily.loc[daily["Vegetable"] == vegetable, "model_AvgPrice"], f"ACF {vegetable}")
        charts.save_test_comparison(rows, vegetable)
        charts.save_residual_charts(rows, vegetable, "Stacking")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Seven-day vegetable price forecasting")
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()
    configure_logging()
    if args.command == "train":
        print(train(args.config).to_string(index=False))
    else:
        print(SevenDayForecastEngine(args.config).forecast_latest().to_string(index=False))


if __name__ == "__main__":
    main()
