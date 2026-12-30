"""Teacher-facing charts. Reads the Excel workbooks, writes PNGs to presentation_charts/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    FIVE_CROPS,
    PLOT_STYLE,
    PREPROCESS_DIR,
    PRESENTATION_DIR,
    PRODUCT_A_DIR,
    PRODUCT_B_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VALID_END,
    VALID_START,
    ensure_train_dirs,
)
from utils import banner, substep


def _apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor": PLOT_STYLE["bg"],
        "axes.facecolor": PLOT_STYLE["panel"],
        "axes.edgecolor": PLOT_STYLE["grid"],
        "axes.labelcolor": PLOT_STYLE["text"],
        "xtick.color": PLOT_STYLE["text"],
        "ytick.color": PLOT_STYLE["text"],
        "text.color": PLOT_STYLE["text"],
        "grid.color": PLOT_STYLE["grid"],
        "grid.linewidth": 0.6,
        "legend.facecolor": PLOT_STYLE["panel"],
        "legend.edgecolor": PLOT_STYLE["grid"],
        "font.family": "DejaVu Sans",
        "font.size": 9,
    })


def _save(fig, name: str) -> None:
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PRESENTATION_DIR / name, dpi=130, bbox_inches="tight", facecolor=PLOT_STYLE["bg"])
    plt.close(fig)
    substep(f"chart {name}")


def _splits(ax):
    ax.axvspan(pd.Timestamp(TRAIN_START), pd.Timestamp(TRAIN_END), color=PLOT_STYLE["green"], alpha=0.15, label="train")
    ax.axvspan(pd.Timestamp(VALID_START), pd.Timestamp(VALID_END), color=PLOT_STYLE["orange"], alpha=0.15, label="valid")
    ax.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END), color=PLOT_STYLE["red"], alpha=0.15, label="test")


def main() -> None:
    ensure_train_dirs()
    _apply_dark_style()
    S = PLOT_STYLE
    banner("PRESENTATION CHARTS")

    # 1. Five crop prices with splits
    five_path = PREPROCESS_DIR / "02_five_crops_daily.xlsx"
    if five_path.exists():
        wide = pd.read_excel(five_path, sheet_name="Wide_daily_NPR_kg", parse_dates=["Date"])
        fig, axes = plt.subplots(len(FIVE_CROPS), 1, figsize=(14, 12), sharex=True)
        fig.patch.set_facecolor(S["bg"])
        fig.suptitle("Five Vegetables — Observed Average Price (NPR/kg) | Split: 80/10/10",
                     color=S["accent"], fontsize=12, fontweight="bold", y=1.01)
        palette = [S["accent"], S["green"], S["orange"], S["purple"], S["red"]]
        for ax, crop, color in zip(axes, FIVE_CROPS, palette):
            ax.set_facecolor(S["panel"])
            _splits(ax)
            if crop in wide.columns:
                ax.plot(wide["Date"], wide[crop], lw=0.9, color=color)
            ax.set_ylabel("NPR/kg")
            ax.set_title(crop, fontsize=9, color=S["text"], pad=3)
            ax.tick_params(labelsize=7)
        axes[0].legend(loc="upper left", fontsize=8, ncol=3)
        _save(fig, "01_five_crop_prices.png")

    # 2. Coverage
    audit = PREPROCESS_DIR / "01_data_audit.xlsx"
    if audit.exists():
        cov = pd.read_excel(audit, sheet_name="Five_crop_coverage")
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor(S["bg"])
        ax.set_facecolor(S["panel"])
        sns.barplot(data=cov, x="commodity", y="coverage_pct", hue="split", ax=ax,
                    palette={"train": S["green"], "valid": S["orange"], "test": S["red"]})
        ax.set_ylim(70, 100)
        ax.set_ylabel("Observed days (%)", color=S["text"])
        ax.set_title("Coverage of all five vegetables by split (80/10/10)",
                     color=S["accent"], fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        _save(fig, "02_coverage_five_crops.png")

    # 3. KVPI
    kvpi_path = PREPROCESS_DIR / "03_kvpi.xlsx"
    if kvpi_path.exists():
        kv = pd.read_excel(kvpi_path, sheet_name="Daily_index", parse_dates=["Date"])
        fig, ax1 = plt.subplots(figsize=(14, 4))
        fig.patch.set_facecolor(S["bg"])
        ax1.set_facecolor(S["panel"])
        _splits(ax1)
        ax1.plot(kv["Date"], kv["kvpi"], lw=1.0, color=S["accent"])
        ax1.set_ylabel("Index", color=S["text"])
        ax2 = ax1.twinx()
        ax2.plot(kv["Date"], 100 * kv["coverage"], lw=0.5, color=S["text"], alpha=0.5)
        ax2.axhline(90, ls="--", color=S["orange"], lw=0.8)
        ax2.set_ylabel("Coverage %", color=S["text"])
        ax1.set_title("KVPI (blank when coverage < 90%) | Split: 80/10/10",
                      color=S["accent"], fontsize=11, fontweight="bold")
        ax1.grid(alpha=0.2)
        _save(fig, "03_kvpi.png")

    # 4. STL Decomposition charts
    stl_path = PREPROCESS_DIR / "05_stl_decomposition.xlsx"
    if stl_path.exists():
        stl = pd.read_excel(stl_path, sheet_name="STL_daily", parse_dates=["Date"])
        for crop in FIVE_CROPS:
            sub = stl.loc[stl["commodity"].eq(crop)]
            if sub.empty:
                continue
            fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
            fig.patch.set_facecolor(S["bg"])
            fig.suptitle(f"STL Decomposition — {crop}",
                         color=S["accent"], fontsize=12, fontweight="bold", y=1.01)
            _splits(axes[0])
            axes[0].set_facecolor(S["panel"])
            axes[0].plot(sub["Date"], sub["series"], lw=0.8, color=S["accent"], label="Observed")
            axes[0].plot(sub["Date"], sub["stl_trend"], lw=1.5, color=S["red"], label="Trend")
            axes[0].set_ylabel("NPR/kg", color=S["text"])
            axes[0].set_title("Observed & Trend", fontsize=9, color=S["text"])
            axes[0].legend(loc="upper left", fontsize=8)
            axes[1].set_facecolor(S["panel"])
            axes[1].plot(sub["Date"], sub["stl_trend"], lw=1.2, color=S["red"])
            axes[1].set_ylabel("Trend", color=S["text"])
            axes[1].set_title("Trend Component", fontsize=9, color=S["text"])
            axes[2].set_facecolor(S["panel"])
            axes[2].plot(sub["Date"], sub["stl_seasonal"], lw=1.2, color=S["green"])
            axes[2].set_ylabel("Seasonal", color=S["text"])
            axes[2].set_title("Seasonal Component", fontsize=9, color=S["text"])
            axes[3].set_facecolor(S["panel"])
            axes[3].plot(sub["Date"], sub["stl_residual"], lw=0.6, color=S["orange"])
            axes[3].set_ylabel("Residual", color=S["text"])
            axes[3].set_title("Residual Component", fontsize=9, color=S["text"])
            axes[3].set_xlabel("Date", color=S["text"])
            for ax in axes:
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.2)
            _save(fig, f"04_stl_{crop.replace(' ', '_').replace('(', '').replace(')', '')}.png")

        # STL summary
        if "STL_summary" in pd.ExcelFile(audit).sheet_names:
            stl_sum = pd.read_excel(audit, sheet_name="STL_summary")
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.patch.set_facecolor(S["bg"])
            for ax in axes:
                ax.set_facecolor(S["panel"])
            sns.barplot(data=stl_sum, x="commodity", y="trend_change", ax=axes[0], color=S["red"])
            axes[0].set_title("STL Trend Change", color=S["text"], fontsize=10)
            axes[0].tick_params(axis="x", rotation=15, labelsize=7)
            sns.barplot(data=stl_sum, x="commodity", y="seasonal_amplitude", ax=axes[1], color=S["green"])
            axes[1].set_title("STL Seasonal Amplitude", color=S["text"], fontsize=10)
            axes[1].tick_params(axis="x", rotation=15, labelsize=7)
            sns.barplot(data=stl_sum, x="commodity", y="residual_std", ax=axes[2], color=S["orange"])
            axes[2].set_title("STL Residual Std", color=S["text"], fontsize=10)
            axes[2].tick_params(axis="x", rotation=15, labelsize=7)
            fig.suptitle("STL Decomposition Summary", color=S["accent"], fontsize=11, fontweight="bold", y=1.02)
            _save(fig, "05_stl_summary.png")

    # 5. MAE comparison by split
    a_xlsx = PRODUCT_A_DIR / "five_vegetables_results.xlsx"
    if a_xlsx.exists():
        m = pd.read_excel(a_xlsx, sheet_name="Metrics")
        model_colors = {
            "persistence": S["red"], "seasonal_naive": S["orange"], "drift": S["purple"],
            "xgboost": S["accent"], "gru": S["green"],
            "ensemble_equal": S["text"], "ensemble_invmae": S["text"], "ensemble_opt": S["text"],
        }
        for split in ["train", "valid", "test"]:
            valid = m.loc[m["split"].eq(split)]
            if valid.empty:
                continue
            fig, ax = plt.subplots(figsize=(12, 5))
            fig.patch.set_facecolor(S["bg"])
            ax.set_facecolor(S["panel"])
            sns.barplot(data=valid, x="horizon", y="MAE", hue="model", ax=ax,
                        palette=model_colors)
            ax.set_ylabel("MAE (NPR/kg)", color=S["text"])
            ax.set_title(f"Product A — {split.upper()} MAE by day ahead",
                         color=S["accent"], fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=7, ncol=4)
            _save(fig, f"06_mae_five_vegetables_{split}.png")

        h1 = m.loc[m["horizon"].eq(1)]
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor(S["bg"])
        ax.set_facecolor(S["panel"])
        sns.barplot(data=h1, x="commodity", y="MAE", hue="split", ax=ax,
                    palette={"train": S["green"], "valid": S["orange"], "test": S["red"]})
        ax.set_ylabel("MAE (NPR/kg)", color=S["text"])
        ax.set_title("Day-ahead MAE for each vegetable (all splits)",
                     color=S["accent"], fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        _save(fig, "07_mae_day1_each_crop.png")

        # MAPE by split
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor(S["bg"])
        ax.set_facecolor(S["panel"])
        sns.barplot(data=h1, x="commodity", y="MAPE", hue="split", ax=ax,
                    palette={"train": S["green"], "valid": S["orange"], "test": S["red"]})
        ax.set_ylabel("Error % (MAPE)", color=S["text"])
        ax.set_title("Day-ahead error percentage — all splits",
                     color=S["accent"], fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        _save(fig, "08_error_percent_day1.png")

        # MASE comparison
        if "MASE" in m.columns:
            fig, ax = plt.subplots(figsize=(12, 5))
            fig.patch.set_facecolor(S["bg"])
            ax.set_facecolor(S["panel"])
            sns.barplot(data=h1, x="model", y="MASE", hue="split", ax=ax,
                        palette={"train": S["green"], "valid": S["orange"], "test": S["red"]})
            ax.set_ylabel("MASE", color=S["text"])
            ax.axhline(1.0, ls="--", color=S["red"], lw=1.5, label="Naive baseline")
            ax.set_title("Day-ahead MASE — all models (MASE < 1 is better than naive)",
                         color=S["accent"], fontsize=11, fontweight="bold")
            ax.tick_params(axis="x", rotation=15, labelsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
            _save(fig, "09_mase_comparison.png")

        # Actual vs predicted
        try:
            fc = pd.read_excel(a_xlsx, sheet_name="Test_forecasts")
            sub = fc.loc[fc["horizon"].eq(1) & fc["commodity"].ne("KVPI")]
            if not sub.empty and "xgboost" in sub.columns:
                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                fig.patch.set_facecolor(S["bg"])
                for ax, model, color in zip(axes, ["xgboost", "gru", "ensemble_opt"],
                                             [S["accent"], S["green"], S["orange"]]):
                    ax.set_facecolor(S["panel"])
                    if model in sub.columns:
                        ax.scatter(sub["actual"], sub[model], s=8, alpha=0.35, color=color)
                        lo = np.nanmin([sub["actual"].min(), sub[model].min()])
                        hi = np.nanmax([sub["actual"].max(), sub[model].max()])
                        ax.plot([lo, hi], [lo, hi], color=S["text"], lw=0.8, ls="--")
                        ax.set_xlabel("Actual NPR/kg", color=S["text"])
                        ax.set_ylabel(f"{model} NPR/kg", color=S["text"])
                        ax.set_title(f"Test — day 1 — {model}", color=S["text"], fontsize=10)
                        ax.grid(alpha=0.2)
                _save(fig, "10_actual_vs_predicted.png")
        except Exception:
            pass

        # Feature importance
        try:
            imp = pd.read_excel(a_xlsx, sheet_name="Feature_importance").head(20)
            fig, ax = plt.subplots(figsize=(10, 7))
            fig.patch.set_facecolor(S["bg"])
            ax.set_facecolor(S["panel"])
            sns.barplot(data=imp, y="feature", x="importance", ax=ax, color=S["accent"])
            ax.set_title("XGBoost feature importance (Product A)",
                         color=S["accent"], fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=7)
            ax.grid(axis="x", alpha=0.25)
            _save(fig, "11_xgb_importance.png")
        except Exception:
            pass

        # GRU loss
        try:
            loss = pd.read_excel(a_xlsx, sheet_name="GRU_loss")
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor(S["bg"])
            ax.set_facecolor(S["panel"])
            palette = [S["accent"], S["green"], S["orange"], S["purple"], S["red"]]
            for crop, color in zip(loss["commodity"].unique(), palette):
                g = loss[loss["commodity"] == crop]
                ax.plot(g["epoch"], g["valid_loss"], label=crop, color=color, lw=1.5)
            ax.set_xlabel("Epoch", color=S["text"])
            ax.set_ylabel("Validation loss", color=S["text"])
            ax.set_title("GRU validation loss — one line per vegetable",
                         color=S["accent"], fontsize=11, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            _save(fig, "12_gru_loss.png")
        except Exception:
            pass

        # Ensemble weights
        try:
            ew = pd.read_excel(a_xlsx, sheet_name="Ensemble_weights")
            if not ew.empty and "w_xgb_opt" in ew.columns:
                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                fig.patch.set_facecolor(S["bg"])
                for ax in axes:
                    ax.set_facecolor(S["panel"])
                sns.barplot(data=ew, x="commodity", y="w_xgb_invmae", ax=axes[0], color=S["accent"])
                axes[0].set_title("Inverse-MAE Ensemble: XGBoost Weight",
                                  color=S["text"], fontsize=10)
                axes[0].tick_params(axis="x", rotation=15, labelsize=7)
                sns.barplot(data=ew, x="commodity", y="w_xgb_opt", ax=axes[1], color=S["green"])
                axes[1].set_title("Optuna-Optimized Ensemble: XGBoost Weight",
                                  color=S["text"], fontsize=10)
                axes[1].tick_params(axis="x", rotation=15, labelsize=7)
                fig.suptitle("Ensemble Weights Comparison", color=S["accent"],
                             fontsize=11, fontweight="bold", y=1.02)
                _save(fig, "13_ensemble_weights.png")
        except Exception:
            pass

    # 6. KVPI results
    b_xlsx = PRODUCT_B_DIR / "kvpi_results.xlsx"
    if b_xlsx.exists():
        m = pd.read_excel(b_xlsx, sheet_name="Metrics")
        model_colors = {
            "persistence": S["red"], "seasonal_naive": S["orange"], "drift": S["purple"],
            "xgboost": S["accent"], "gru": S["green"],
            "ensemble_equal": S["text"], "ensemble_invmae": S["text"], "ensemble_opt": S["text"],
        }
        for split in ["train", "valid", "test"]:
            valid = m.loc[m["split"].eq(split)]
            if valid.empty:
                continue
            fig, ax = plt.subplots(figsize=(12, 5))
            fig.patch.set_facecolor(S["bg"])
            ax.set_facecolor(S["panel"])
            sns.barplot(data=valid, x="horizon", y="MAE", hue="model", ax=ax,
                        palette=model_colors)
            ax.set_ylabel("MAE (index points)", color=S["text"])
            ax.set_title(f"Product B KVPI — {split.upper()} MAE",
                         color=S["accent"], fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=7, ncol=4)
            _save(fig, f"14_mae_kvpi_{split}.png")

    banner("CHARTS COMPLETE")
    substep(f"Open {PRESENTATION_DIR} and the two Excel workbooks.")


if __name__ == "__main__":
    main()
