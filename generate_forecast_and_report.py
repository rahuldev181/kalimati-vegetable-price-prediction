#!/usr/bin/env python3
"""
BazaarBhau 7-Day Live Forecast & Comprehensive Reporting Engine
================================================================
Loads models from:
  - `models/xgboost/`
  - `models/gru/`
  - `models/ensemble/`

Generates live 7-day ahead price forecasts for all eligible vegetables
using the enhanced feature set including STL decomposition.

Produces complete visual and tabular reports in `reports/`.
"""

import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import xgboost as xgb
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Dark chart style ───────────────────────────────────────────────────────
PLOT_STYLE = {
    "bg": "#0D1117", "panel": "#161B22", "accent": "#58A6FF",
    "green": "#3FB950", "orange": "#E3B341", "red": "#F85149",
    "purple": "#BC8CFF", "text": "#C9D1D9", "grid": "#21262D",
}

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

BASE_DIR = Path(__file__).resolve().parent
PREPROCESSED_DIR = BASE_DIR / "preprocessed_output"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

XGB_DIR = MODELS_DIR / "xgboost"
GRU_DIR = MODELS_DIR / "gru"
ENS_DIR = MODELS_DIR / "ensemble"

HORIZON = 7
MAX_STALE_DAYS = 14

FEATURE_COLS = [
    "price_t", "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_std_28",
    "pct_1", "pct_7",
    "stl_trend", "stl_seasonal", "stl_residual",
    "petrol", "diesel", "petrol_chg_7", "diesel_chg_7",
    "petrol_chg_30", "diesel_chg_30", "fuel_age_days",
    "wx_temp", "wx_rain", "wx_hum",
    "rain_mean_7", "rain_mean_14", "temp_mean_7", "temp_mean_14", "hum_mean_7",
    "is_festival", "festival_next_1d", "festival_next_3d", "festival_next_7d",
    "days_to_next_festival", "festival_past_3d", "festival_past_7d", "festival_past_14d",
    "fest_Dashain", "fest_Tihar", "fest_Chhath", "fest_Holi",
    "fest_Maghe_Sankranti", "fest_Nepali_New_Year",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_saturday",
]


class GRUForecaster(nn.Module):
    def __init__(self, num_commodities, emb_dim=16, num_features=len(FEATURE_COLS), hidden_dim=64, num_layers=2, horizon=7):
        super().__init__()
        self.comm_emb = nn.Embedding(num_commodities, emb_dim)
        self.gru = nn.GRU(
            input_size=num_features + emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, horizon),
        )

    def forward(self, x_seq, comm_id):
        emb = self.comm_emb(comm_id)
        emb_expanded = emb.unsqueeze(1).repeat(1, x_seq.size(1), 1)
        inp = torch.cat([x_seq, emb_expanded], dim=-1)
        out, _ = self.gru(inp)
        last_out = out[:, -1, :]
        pred = self.fc(last_out)
        return pred


def generate_forecasts():
    print("=" * 70)
    print(" GENERATING 7-DAY FORECASTS")
    print("=" * 70)

    panel_file = PREPROCESSED_DIR / "master_feature_panel.parquet"
    if not panel_file.exists():
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file)
    else:
        df = pd.read_parquet(panel_file)
    df["Date"] = pd.to_datetime(df["Date"])

    with open(PREPROCESSED_DIR / "eligible_commodities.json") as f:
        commodities = json.load(f)
    comm_to_id = {c: i for i, c in enumerate(commodities)}
    df["Commodity_Cat"] = df["Commodity"].astype("category")

    as_of = df["Date"].max()
    print(f"Forecast Origin Date: {as_of.date()} across {len(commodities)} commodities")

    # Load Models
    xgb_config = json.load(open(XGB_DIR / "xgb_config.json")) if (XGB_DIR / "xgb_config.json").exists() else {}
    XGB_FEATURE_COLS = xgb_config.get("features", FEATURE_COLS)

    xgb_models = {}
    for h in range(1, HORIZON + 1):
        p = XGB_DIR / f"xgb_horizon_{h}.joblib"
        if p.exists():
            xgb_models[h] = joblib.load(p)

    gru_config = json.load(open(GRU_DIR / "gru_config.json"))
    gru_scalers = joblib.load(GRU_DIR / "gru_scalers.joblib")
    GRU_FEATURE_COLS = gru_config.get("features", FEATURE_COLS)
    device = torch.device("cpu")
    gru_model = GRUForecaster(
        num_commodities=len(commodities),
        emb_dim=gru_config["emb_dim"],
        num_features=len(GRU_FEATURE_COLS),
        hidden_dim=gru_config["hidden_dim"],
        num_layers=gru_config["num_layers"],
        horizon=HORIZON,
    ).to(device)
    gru_model.load_state_dict(torch.load(GRU_DIR / "gru_model.pt", map_location=device, weights_only=True))
    gru_model.eval()

    ridge_models = {}
    for h in range(1, HORIZON + 1):
        p = ENS_DIR / f"ridge_horizon_{h}.joblib"
        if p.exists():
            ridge_models[h] = joblib.load(p)

    ens_cfg_path = ENS_DIR / "ensemble_weights.json"
    ens_cfg = json.load(open(ens_cfg_path)) if ens_cfg_path.exists() else {}
    interval_q = {int(k): v for k, v in ens_cfg.get("interval_rel_q80", {}).items()}
    gru_medians = gru_scalers.get("medians")

    forecast_rows = []
    LOOKBACK = gru_config["lookback"]
    feat_means, feat_stds = gru_scalers["means"], gru_scalers["stds"]

    for comm in commodities:
        c_sub = df[df["Commodity"] == comm].sort_values("Date")
        if len(c_sub) == 0:
            continue
        last_row = c_sub.iloc[-1]
        last_price = float(last_row["price_t"])
        last_date = last_row["Date"]
        unit = last_row.get("Unit", "KG")

        # XGBoost Predictions
        xgb_feats_available = [c for c in XGB_FEATURE_COLS if c in c_sub.columns]
        x_row = c_sub.iloc[[-1]][xgb_feats_available + ["Commodity_Cat"]]
        xgb_preds = []
        for h in range(1, HORIZON + 1):
            if h in xgb_models and len(xgb_feats_available) == len(XGB_FEATURE_COLS):
                try:
                    diff = float(xgb_models[h].predict(x_row)[0])
                    xgb_preds.append(max(last_price + diff, 0.0))
                except Exception:
                    xgb_preds.append(last_price)
            else:
                xgb_preds.append(last_price)

        # GRU Predictions
        gru_preds = []
        gru_feats_available = [c for c in GRU_FEATURE_COLS if c in c_sub.columns]
        if len(c_sub) >= LOOKBACK and len(gru_feats_available) == len(GRU_FEATURE_COLS):
            raw_feats = c_sub.iloc[-LOOKBACK:][GRU_FEATURE_COLS]
            if gru_medians is not None:
                raw_feats = raw_feats.fillna(gru_medians.reindex(GRU_FEATURE_COLS))
            sub_feats = (raw_feats - feat_means.reindex(GRU_FEATURE_COLS).fillna(0)) / feat_stds.reindex(GRU_FEATURE_COLS).replace(0, 1.0)
            sub_feats = sub_feats.fillna(0.0)
            seq_t = torch.tensor(sub_feats.values[None, :, :], dtype=torch.float32)
            cid_t = torch.tensor([comm_to_id[comm]], dtype=torch.long)
            with torch.no_grad():
                diffs = gru_model(seq_t, cid_t).cpu().numpy()[0]
                for d in diffs:
                    val = last_price + float(d) if np.isfinite(d) else last_price
                    gru_preds.append(max(val, 0.0))
        else:
            gru_preds = [last_price] * HORIZON

        # Ensemble Predictions
        ens_preds = []
        for h in range(1, HORIZON + 1):
            px = xgb_preds[h - 1] if (h - 1 < len(xgb_preds) and np.isfinite(xgb_preds[h - 1])) else last_price
            pg = gru_preds[h - 1] if (h - 1 < len(gru_preds) and np.isfinite(gru_preds[h - 1])) else last_price
            if h in ridge_models and np.isfinite(px) and np.isfinite(pg):
                if getattr(ridge_models[h], "n_features_in_", 2) == 3:
                    feats_in = np.array([[px, pg, last_price]])
                    lo_b, hi_b = min(px, pg, last_price), max(px, pg, last_price)
                else:
                    feats_in = np.array([[px, pg]])
                    lo_b, hi_b = min(px, pg), max(px, pg)
                pred_ens = float(ridge_models[h].predict(feats_in)[0])
                pred_ens = min(max(pred_ens, lo_b), hi_b)
                ens_preds.append(max(pred_ens, 0.0))
            else:
                ens_preds.append(0.7 * px + 0.3 * pg)

        days_stale = int((as_of - last_date).days)
        row = {
            "Commodity": comm,
            "Unit": unit,
            "AsOfDate": str(last_date.date()),
            "DaysStale": days_stale,
            "IsStale": days_stale > MAX_STALE_DAYS,
            "CurrentPrice": round(last_price, 2),
        }
        for h in range(1, 8):
            fut_date = str((last_date + pd.Timedelta(days=h)).date())
            row[f"ForecastDate_Day+{h}"] = fut_date
            row[f"XGB_Day+{h}"] = round(xgb_preds[h - 1], 2)
            row[f"GRU_Day+{h}"] = round(gru_preds[h - 1], 2)
            row[f"Ensemble_Day+{h}"] = round(ens_preds[h - 1], 2)
            if h in interval_q:
                q_lo, q_hi = interval_q[h]
                row[f"Ensemble_Lo80_Day+{h}"] = round(max(ens_preds[h - 1] + q_lo * last_price, 0.0), 2)
                row[f"Ensemble_Hi80_Day+{h}"] = round(ens_preds[h - 1] + q_hi * last_price, 2)
        forecast_rows.append(row)

    df_fc = pd.DataFrame(forecast_rows)
    n_stale = int(df_fc["IsStale"].sum())
    if n_stale:
        print(f"[WARNING] {n_stale} commodities have no quote in the last {MAX_STALE_DAYS} days")
    df_fc.to_csv(REPORTS_DIR / "next_7_day_forecasts_all_commodities.csv", index=False)
    print(f"Saved: {REPORTS_DIR / 'next_7_day_forecasts_all_commodities.csv'} ({len(df_fc)} commodities)")

    summary_rows = []
    for r in forecast_rows:
        s_row = {
            "Commodity": r["Commodity"],
            "Unit": r["Unit"],
            "CurrentPrice": r["CurrentPrice"],
        }
        for h in range(1, 8):
            s_row[f"Day+{h}"] = r[f"Ensemble_Day+{h}"]
        summary_rows.append(s_row)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(REPORTS_DIR / "ensemble_7day_forecast_summary.csv", index=False)
    print(f"Saved: {REPORTS_DIR / 'ensemble_7day_forecast_summary.csv'}")

    plot_forecast_charts(
        df_fc=df_fc,
        df_summary=df_sum,
        df_panel=df,
        commodities=commodities,
        charts_dir=REPORTS_DIR / "charts",
    )


def plot_forecast_charts(
    df_fc: pd.DataFrame,
    df_summary: pd.DataFrame,
    df_panel: pd.DataFrame,
    commodities: list,
    charts_dir: Path,
) -> None:
    """Generate and save all live forecast visualisation charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    _apply_dark_style()
    S = PLOT_STYLE
    print("\n[CHARTS] Generating forecast charts...")

    as_of_date = pd.to_datetime(df_fc["AsOfDate"].iloc[0])
    horizons = list(range(1, 8))
    ens_cols = [c for c in df_summary.columns if c.startswith("Day+")]

    # ── 1. All Commodities: 7-Day Forecast Ribbons ──────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(16, 14))
    fig.patch.set_facecolor(S["bg"])
    fig.suptitle(f"7-Day Price Forecasts — As of {as_of_date.date()} (Ensemble Model)",
                 color=S["accent"], fontsize=12, fontweight="bold", y=1.01)
    palette = [S["accent"], S["green"], S["orange"], S["purple"], S["red"]]
    for ax, comm, color in zip(axes.flat, commodities, palette * 2):
        ax.set_facecolor(S["panel"])
        hist = df_panel[df_panel["Commodity"] == comm].sort_values("Date").tail(60)
        if len(hist) > 0:
            ax.plot(hist["Date"], hist["price_t"], color=color, lw=1.2, alpha=0.8, label="Historical")
        fc_row = df_fc[df_fc["Commodity"] == comm]
        if len(fc_row) > 0:
            fc_row = fc_row.iloc[0]
            cur_price = fc_row["CurrentPrice"]
            xgb_cols = sorted([c for c in df_fc.columns if c.startswith("XGB_Day")])[:7]
            gru_cols = sorted([c for c in df_fc.columns if c.startswith("GRU_Day")])[:7]
            ens_cols_row = sorted([c for c in df_fc.columns if c.startswith("Ensemble_Day")])[:7]
            xgb_vals = [float(fc_row[c]) for c in xgb_cols]
            gru_vals = [float(fc_row[c]) for c in gru_cols]
            ens_vals = [float(fc_row[c]) for c in ens_cols_row]
            fut_dates = [as_of_date + pd.Timedelta(days=h) for h in horizons]
            ax.plot([as_of_date] + fut_dates, [cur_price] + ens_vals,
                    color=color, lw=2, marker="o", markersize=4, label="Ensemble")
            if xgb_vals and gru_vals:
                lo = [min(x, g) for x, g in zip(xgb_vals, gru_vals)]
                hi = [max(x, g) for x, g in zip(xgb_vals, gru_vals)]
                ax.fill_between(fut_dates, lo, hi, alpha=0.18, color=color)
        ax.axvline(as_of_date, color=S["grid"], lw=1, linestyle=":")
        ax.set_title(comm, fontsize=9, color=S["text"], pad=3)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(charts_dir / "01_forecast_ribbons.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 01_forecast_ribbons.png")

    # ── 2. Forecast Price Change Heatmap ────────────────────────────────────
    pct_change = df_summary[ens_cols].div(df_summary["CurrentPrice"].values, axis=0).subtract(1).mul(100)
    pct_change.index = df_summary["Commodity"].values
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(S["bg"])
    cmap = sns.diverging_palette(10, 133, as_cmap=True)
    sns.heatmap(
        pct_change, ax=ax, cmap=cmap, center=0,
        annot=True, fmt=".1f", linewidths=0.4, linecolor=S["bg"],
        cbar_kws={"shrink": 0.7, "label": "% Change from Current Price"},
        annot_kws={"size": 7},
    )
    ax.set_title("7-Day Forecast % Change from Current Price",
                 color=S["accent"], fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Forecast Day")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    fig.savefig(charts_dir / "02_forecast_pct_change_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 02_forecast_pct_change_heatmap.png")

    # ── 3. Model Comparison Trajectories ────────────────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(16, 14))
    fig.patch.set_facecolor(S["bg"])
    fig.suptitle("7-Day Forecast Trajectory — XGBoost vs GRU vs Ensemble",
                 color=S["accent"], fontsize=11, fontweight="bold", y=1.01)
    fut_dates = [as_of_date + pd.Timedelta(days=h) for h in horizons]
    for ax, comm in zip(axes.flat, commodities):
        ax.set_facecolor(S["panel"])
        fc_row = df_fc[df_fc["Commodity"] == comm]
        if len(fc_row) == 0:
            continue
        fc_row = fc_row.iloc[0]
        cur_price = fc_row["CurrentPrice"]
        xgb_cols = sorted([c for c in df_fc.columns if c.startswith("XGB_Day")])[:7]
        gru_cols = sorted([c for c in df_fc.columns if c.startswith("GRU_Day")])[:7]
        ens_cols_row = sorted([c for c in df_fc.columns if c.startswith("Ensemble_Day")])[:7]
        xgb_vals = [float(fc_row[c]) for c in xgb_cols]
        gru_vals = [float(fc_row[c]) for c in gru_cols]
        ens_vals = [float(fc_row[c]) for c in ens_cols_row]
        all_dates = [as_of_date] + fut_dates
        ax.plot(all_dates, [cur_price] + xgb_vals, color=S["orange"], lw=1.5,
                marker="^", markersize=5, label="XGBoost")
        ax.plot(all_dates, [cur_price] + gru_vals, color=S["accent"], lw=1.5,
                marker="s", markersize=5, label="GRU")
        ax.plot(all_dates, [cur_price] + ens_vals, color=S["green"], lw=2.2,
                marker="o", markersize=6, label="Ensemble")
        ax.axvline(as_of_date, color=S["grid"], lw=1, linestyle=":")
        ax.set_title(comm, fontsize=9, color=S["text"], pad=3)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(charts_dir / "03_model_comparison_trajectories.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 03_model_comparison_trajectories.png")

    # ── 4. Price Level Distribution ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor(S["bg"])
    ax.set_facecolor(S["panel"])
    plot_data = []
    for col, label in [("CurrentPrice", "Current"), ("Day+1", "Day +1"),
                       ("Day+3", "Day +3"), ("Day+5", "Day +5"), ("Day+7", "Day +7")]:
        vals = df_summary[col].dropna().values
        vals = vals[np.isfinite(vals) & (vals > 0)]
        plot_data.append({"label": label, "values": vals})
    bp = ax.boxplot(
        [d["values"] for d in plot_data],
        tick_labels=[d["label"] for d in plot_data],
        patch_artist=True,
        medianprops={"color": S["orange"], "linewidth": 2},
        boxprops={"facecolor": S["accent"] + "40", "edgecolor": S["accent"]},
        whiskerprops={"color": S["text"]},
        capprops={"color": S["text"]},
        flierprops={"marker": ".", "markerfacecolor": S["red"], "markersize": 3, "alpha": 0.4},
    )
    ax.set_title("Price Level Distribution Across Commodities — Current vs Forecast Horizons",
                 color=S["accent"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Price (NPR)")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(charts_dir / "04_price_distribution_horizons.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 04_price_distribution_horizons.png")

    print(f"[CHARTS] All forecast charts saved to: {charts_dir}")


if __name__ == "__main__":
    generate_forecasts()
