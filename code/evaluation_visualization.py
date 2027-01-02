"""Evaluation metrics and publication-quality visualization helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


LOGGER = logging.getLogger(__name__)


def safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual)
    valid = denominator > 1e-8
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(actual[valid] - predicted[valid]) / denominator[valid]) * 100)


def safe_smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    denominator = np.abs(actual) + np.abs(predicted)
    valid = denominator > 1e-8
    if not valid.any():
        return float("nan")
    return float(
        np.mean(
            200 * np.abs(actual[valid] - predicted[valid]) / denominator[valid]
        )
    )


def safe_wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    valid = np.isfinite(actual) & np.isfinite(predicted)
    denominator = np.abs(actual[valid]).sum()
    if denominator <= 1e-8:
        return float("nan")
    return float(np.abs(actual[valid] - predicted[valid]).sum() / denominator * 100)


class EvaluationMetrics:
    """Calculate complete real-data metrics without placeholder values."""

    @staticmethod
    def calculate(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        actual = np.asarray(actual, dtype=float).ravel()
        predicted = np.asarray(predicted, dtype=float).ravel()
        valid = np.isfinite(actual) & np.isfinite(predicted)
        actual = actual[valid]
        predicted = predicted[valid]
        if not len(actual):
            raise ValueError("No finite actual/predicted values available for evaluation")
        rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
        r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan")
        return {
            "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": rmse,
            "MAPE": safe_mape(actual, predicted),
            "sMAPE": safe_smape(actual, predicted),
            "WAPE": safe_wape(actual, predicted),
            "R2": r2,
        }

    @classmethod
    def evaluation_table(
        cls,
        evaluation_rows: pd.DataFrame,
        model_column: str = "model",
    ) -> pd.DataFrame:
        records = []
        for model, subset in evaluation_rows.groupby(model_column):
            metrics = cls.calculate(
                subset["actual"].to_numpy(),
                subset["predicted"].to_numpy(),
            )
            records.append({"model": model, **metrics})
        return pd.DataFrame(records)

    @classmethod
    def vegetable_table(
        cls,
        evaluation_rows: pd.DataFrame,
        model_column: str = "model",
        vegetable_column: str = "vegetable",
    ) -> pd.DataFrame:
        records = []
        for (model, vegetable), subset in evaluation_rows.groupby(
            [model_column, vegetable_column]
        ):
            records.append(
                {
                    "model": model,
                    "vegetable": vegetable,
                    **cls.calculate(
                        subset["actual"].to_numpy(),
                        subset["predicted"].to_numpy(),
                    ),
                }
            )
        return pd.DataFrame(records)

    @classmethod
    def horizon_table(
        cls,
        evaluation_rows: pd.DataFrame,
        model_column: str = "model",
    ) -> pd.DataFrame:
        records = []
        for (model, horizon), subset in evaluation_rows.groupby(
            [model_column, "horizon"]
        ):
            records.append(
                {
                    "model": model,
                    "horizon": int(horizon),
                    **cls.calculate(
                        subset["actual"].to_numpy(),
                        subset["predicted"].to_numpy(),
                    ),
                }
            )
        return pd.DataFrame(records)


class ResearchVisualizer:
    """Generate only charts derived from real inputs."""

    def __init__(self, config_path: str | Path) -> None:
        self.project_root = Path(config_path).resolve().parent
        self.config_path = Path(config_path).resolve()
        with self.config_path.open("r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.output_root = self.project_root / self.config["paths"]["output_root"]
        sns.set_theme(style="whitegrid")

    def save_pair(self, output: Path, stem: str) -> None:
        output.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.savefig(output / f"{stem}.pdf", bbox_inches="tight")
        plt.close()

    def plot_historical_trends(self, daily: pd.DataFrame) -> None:
        output = self.output_root / "dataset_analysis"
        output.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(14, 8))
        for vegetable, series in daily.groupby("Vegetable"):
            plt.plot(
                series["Date"],
                series["observed_AvgPrice"],
                linewidth=1,
                label=vegetable,
            )
        plt.title("Historical Observed Vegetable Prices")
        plt.xlabel("Date")
        plt.ylabel("Average price")
        plt.legend(ncol=2)
        self.save_pair(output, "historical_price_trends")

    def plot_missing_heatmap(self, frame: pd.DataFrame) -> None:
        output = self.output_root / "dataset_analysis"
        data = (
            frame.assign(is_missing=frame["observed_AvgPrice"].isna())
            .pivot(index="Vegetable", columns="Date", values="is_missing")
            .fillna(True)
        )
        plt.figure(figsize=(18, 5))
        sns.heatmap(data, cmap="Reds", cbar_kws={"label": "Missing"})
        plt.title("Missing-Value Heatmap")
        plt.xlabel("Date")
        plt.ylabel("Vegetable")
        self.save_pair(output, "missing_value_heatmap")

    def plot_feature_correlation(
        self,
        frame: pd.DataFrame,
        retained_columns: Iterable[str],
    ) -> None:
        columns = list(retained_columns)
        numeric = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0)
        correlation = numeric.corr()
        plt.figure(figsize=(min(20, max(8, len(columns) * 0.35)), 12))
        sns.heatmap(correlation, cmap="coolwarm", center=0)
        plt.title("Feature Correlation Heatmap")
        self.save_pair(self.output_root / "feature_analysis", "feature_correlation")

    def plot_stl(self, frame: pd.DataFrame, vegetable: str) -> None:
        series = frame.loc[frame["Vegetable"] == vegetable].sort_values("Date")
        if not {"stl_trend", "stl_seasonal", "stl_residual"}.issubset(series):
            raise ValueError("STL columns are missing")
        figure, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        axes[0].plot(series["Date"], series["model_AvgPrice"], label="Observed/continuity")
        axes[1].plot(series["Date"], series["stl_trend"], label="Trend")
        axes[2].plot(series["Date"], series["stl_seasonal"], label="Seasonal")
        axes[3].plot(series["Date"], series["stl_residual"], label="Residual")
        axes[0].set_ylabel("Price")
        axes[1].set_ylabel("Trend")
        axes[2].set_ylabel("Seasonal")
        axes[3].set_ylabel("Residual")
        axes[3].set_xlabel("Date")
        figure.suptitle(f"Causal STL Components - {vegetable}")
        for axis in axes:
            axis.legend(loc="upper left")
        self.save_pair(self.output_root / "feature_analysis", f"stl_{safe_name(vegetable)}")

    def plot_acf_pacf(self, series: pd.Series, title: str) -> None:
        values = series.dropna().to_numpy(dtype=float)
        if len(values) < 20:
            raise ValueError("Not enough observations for ACF/PACF")
        figure, axes = plt.subplots(1, 2, figsize=(14, 5))
        plot_acf(values, ax=axes[0], lags=min(40, len(values) // 3))
        plot_pacf(values, ax=axes[1], lags=min(40, len(values) // 3))
        figure.suptitle(title)
        self.save_pair(self.output_root / "feature_analysis", safe_name(title))

    def plot_gru_history(self, history: Mapping[str, list[float]]) -> None:
        output = self.output_root / "training"
        output.mkdir(parents=True, exist_ok=True)
        epochs = np.arange(1, len(history["loss"]) + 1)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history["loss"], label="Training loss")
        if "val_loss" in history:
            plt.plot(epochs, history["val_loss"], label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("GRU Training and Validation Loss")
        plt.legend()
        self.save_pair(output, "gru_loss")

    def mae_heatmap(
        self,
        evaluation_rows: pd.DataFrame,
        model_name: str,
    ) -> None:
        grouped = []
        for (vegetable, horizon), subset in evaluation_rows.groupby(
            ["vegetable", "horizon"]
        ):
            grouped.append(
                {
                    "vegetable": vegetable,
                    "horizon": int(horizon),
                    "MAE": EvaluationMetrics.calculate(
                        subset["actual"].to_numpy(),
                        subset["predicted"].to_numpy(),
                    )["MAE"],
                }
            )
        table = pd.DataFrame(grouped).pivot(
            index="vegetable",
            columns="horizon",
            values="MAE",
        )
        output = self.output_root / "heatmaps"
        output.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        sns.heatmap(table, annot=True, fmt=".2f", cmap="magma")
        plt.title(f"{model_name} - Seven-Day MAE")
        plt.xlabel("Forecast Day")
        plt.ylabel("Vegetable")
        self.save_pair(output, f"{safe_name(model_name)}_mae_heatmap")

    def save_test_comparison(
        self,
        evaluation_rows: pd.DataFrame,
        vegetable: str,
    ) -> None:
        subset = evaluation_rows.loc[
            evaluation_rows["vegetable"] == vegetable
        ].copy()
        if subset.empty:
            raise ValueError(f"No test comparison rows for {vegetable}")
        output = self.output_root / "test_charts"
        output.mkdir(parents=True, exist_ok=True)
        # One prediction per date: compare the next-day forecasts.
        if "horizon" in subset:
            subset = subset[subset["horizon"] == 1]
        pivot_actual = subset.drop_duplicates(["target_date"])[
            ["target_date", "actual"]
        ].sort_values("target_date")

        plt.figure(figsize=(14, 7))
        plt.plot(
            pivot_actual["target_date"],
            pivot_actual["actual"],
            label="Actual",
            linewidth=2,
        )
        for model, model_rows in subset.groupby("model"):
            model_rows = model_rows.sort_values("target_date")
            plt.plot(
                model_rows["target_date"],
                model_rows["predicted"],
                label=model,
                linewidth=1,
            )
        plt.title(f"Full Test-Period Comparison - {vegetable}")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend(ncol=2)
        self.save_pair(output, f"{safe_name(vegetable)}_test_comparison")

    def save_residual_charts(
        self,
        evaluation_rows: pd.DataFrame,
        vegetable: str,
        model_name: str,
    ) -> None:
        subset = evaluation_rows.loc[
            (evaluation_rows["vegetable"] == vegetable)
            & (evaluation_rows["model"] == model_name)
        ].copy()
        if subset.empty:
            return
        subset = subset.sort_values(["horizon", "target_date"]) if "horizon" in subset else subset
        residuals = subset["actual"] - subset["predicted"]
        output = self.output_root / "test_charts"
        figure, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(residuals, kde=True, ax=axes[0])
        axes[0].set_title("Residual Distribution")
        axes[0].set_xlabel("Residual")
        first = subset["horizon"] == 1 if "horizon" in subset else slice(None)
        axes[1].plot(subset.loc[first, "target_date"], residuals[first])
        axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("Residual Time Series")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Residual")
        figure.suptitle(f"{vegetable} - {model_name}")
        self.save_pair(output, f"{safe_name(vegetable)}_{safe_name(model_name)}_residuals")


class EvaluationReportWriter:
    """Write real evaluation tables and a Markdown report."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)

    def write_tables(
        self,
        overall: pd.DataFrame,
        vegetable: pd.DataFrame,
        horizon: pd.DataFrame,
    ) -> None:
        output = self.project_root / "results" / "metrics"
        output.mkdir(parents=True, exist_ok=True)
        overall.to_csv(output / "model_comparison.csv", index=False)
        vegetable.to_csv(output / "vegetable_metrics.csv", index=False)
        horizon.to_csv(output / "horizon_metrics.csv", index=False)

    def write_report(self, overall: pd.DataFrame) -> None:
        output = self.project_root / "results" / "reports"
        output.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Model Evaluation Report",
            "",
            "This report contains generated metrics only. It contains no fabricated results.",
            "",
            "## Model Comparison",
            "",
            overall.to_markdown(index=False),
        ]
        (output / "model_evaluation_report.md").write_text(
            "\n".join(lines),
            encoding="utf-8",
        )


def safe_name(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")
