#!/usr/bin/env python3
"""
BazaarBhau Model Training & Evaluation Pipeline
================================================
Trains three models to forecast vegetable prices for 7 days ahead (t+1 .. t+7):
  1. XGBoost Multi-Horizon Models -> saved in `models/xgboost/`
  2. GRU Deep Learning Recurrent Network -> saved in `models/gru/`
  3. Ensemble / Stacking Model -> saved in `models/ensemble/`

Incorporates:
  - Kathmandu Valley weather
  - Fuel prices & freight exposure
  - Complete festival dynamics (upcoming + post-festival effects)
  - STL decomposition features (trend, seasonal, residual)
  - Chronological 80/10/10 train/valid/test splits

All error metrics (MAE, RMSE, WAPE) shown for train, validation, AND test splits.
"""

import os
import copy
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

XGB_DIR = MODELS_DIR / "xgboost"
GRU_DIR = MODELS_DIR / "gru"
ENS_DIR = MODELS_DIR / "ensemble"

for d in [REPORTS_DIR, XGB_DIR, GRU_DIR, ENS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2023-12-31")
VAL_END = pd.Timestamp("2024-12-31")
HORIZON = 7
SEED = 42
MAX_EPOCHS = 25
PATIENCE = 5
LOOKBACK = 14

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

FEATURE_COLS = [
    # Price History & Momentum
    "price_t", "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_std_28",
    "pct_1", "pct_7",

    # STL Decomposition Features
    "stl_trend", "stl_seasonal", "stl_residual",

    # Fuel & Freight Exposure
    "petrol", "diesel", "petrol_chg_7", "diesel_chg_7",
    "petrol_chg_30", "diesel_chg_30", "fuel_age_days",

    # Kathmandu Valley Weather
    "wx_temp", "wx_rain", "wx_hum",
    "rain_mean_7", "rain_mean_14", "temp_mean_7", "temp_mean_14", "hum_mean_7",

    # Festival Dynamics
    "is_festival", "festival_next_1d", "festival_next_3d", "festival_next_7d",
    "days_to_next_festival", "festival_past_3d", "festival_past_7d", "festival_past_14d",
    "fest_Dashain", "fest_Tihar", "fest_Chhath", "fest_Holi",
    "fest_Maghe_Sankranti", "fest_Nepali_New_Year",

    # Cyclical Calendar Harmonics
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_saturday",
]


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "WAPE_pct": np.nan}
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    denom = np.sum(np.abs(y_true))
    wape = (np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else 0.0
    return {"MAE": float(mae), "RMSE": float(rmse), "WAPE_pct": float(wape)}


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


class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, comm_ids, targets, naives):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.comm_ids = torch.tensor(comm_ids, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.naives = torch.tensor(naives, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.comm_ids[idx], self.targets[idx], self.naives[idx]


def plot_training_charts(
    all_metrics: pd.DataFrame,
    xgb_models: dict,
    gru_epoch_log: list,
    df_panel: pd.DataFrame,
    charts_dir: Path,
) -> None:
    """Generate and save all model training visualisation charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    _apply_dark_style()
    S = PLOT_STYLE
    print("\n[CHARTS] Generating training charts...")
    horizons = list(range(1, 8))
    model_colors = {"XGBoost": S["orange"], "GRU": S["accent"], "Ensemble": S["green"], "Naive": S["red"]}

    # ── 1. MAE by Horizon — All Models (Valid + Test) ────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.patch.set_facecolor(S["bg"])
    fig.suptitle("MAE by Forecast Horizon — All Models",
                 color=S["accent"], fontsize=12, fontweight="bold")
    for ax, split in zip(axes, ["Validation", "Test"]):
        ax.set_facecolor(S["panel"])
        for mname, color in model_colors.items():
            sub = all_metrics[(all_metrics["model"] == mname) & (all_metrics["split"] == split)]
            sub = sub.sort_values("horizon")
            if len(sub) > 0:
                ax.plot(sub["horizon"], sub["MAE"], marker="o", color=color,
                        label=mname, linewidth=2, markersize=6)
        ax.set_title(f"{split} Set", color=S["text"], fontsize=10)
        ax.set_xlabel("Forecast Horizon (days ahead)")
        ax.set_ylabel("MAE (NPR)")
        ax.set_xticks(horizons)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(charts_dir / "01_mae_by_horizon.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 01_mae_by_horizon.png")

    # ── 2. WAPE by Horizon (Test set only) ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(S["bg"])
    ax.set_facecolor(S["panel"])
    test_m = all_metrics[all_metrics["split"] == "Test"]
    for mname, color in model_colors.items():
        sub = test_m[test_m["model"] == mname].sort_values("horizon")
        if len(sub) > 0:
            ax.bar(
                [h + (list(model_colors).index(mname) - 1.5) * 0.2 for h in sub["horizon"]],
                sub["WAPE_pct"], width=0.18, color=color, label=mname, edgecolor="none", alpha=0.9
            )
    ax.set_title("WAPE (%) by Forecast Horizon — Test Set",
                 color=S["accent"], fontsize=11, fontweight="bold")
    ax.set_xlabel("Forecast Horizon (days ahead)")
    ax.set_ylabel("WAPE (%)")
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"Day +{h}" for h in horizons])
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(charts_dir / "02_wape_by_horizon.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 02_wape_by_horizon.png")

    # ── 3. Full Metrics Dashboard (MAE, RMSE, WAPE per model) ───────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.patch.set_facecolor(S["bg"])
    fig.suptitle("Comprehensive Metrics Dashboard (Test Set)",
                 color=S["accent"], fontsize=13, fontweight="bold", y=0.98)
    metrics = [("MAE", "MAE (NPR)"), ("RMSE", "RMSE (NPR)"), ("WAPE_pct", "WAPE (%)")]
    for ax, (metric, ylabel) in zip(axes, metrics):
        ax.set_facecolor(S["panel"])
        for mname, color in model_colors.items():
            sub = test_m[test_m["model"] == mname].sort_values("horizon")
            if len(sub) > 0:
                ax.plot(sub["horizon"], sub[metric], marker="o", color=color,
                        label=mname, linewidth=2.2, markersize=7)
                ax.fill_between(sub["horizon"], sub[metric], alpha=0.1, color=color)
        ax.set_ylabel(ylabel)
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"+{h}d" for h in horizons])
        ax.legend(fontsize=9)
        ax.grid(alpha=0.28)
    axes[-1].set_xlabel("Forecast Horizon")
    plt.tight_layout()
    fig.savefig(charts_dir / "03_full_metrics_dashboard.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 03_full_metrics_dashboard.png")

    # ── 4. GRU Training Loss Curves ──────────────────────────────────────────
    if gru_epoch_log:
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor(S["bg"])
        ax.set_facecolor(S["panel"])
        epochs_r = [r["epoch"] for r in gru_epoch_log]
        train_loss = [r["train_loss"] for r in gru_epoch_log]
        val_loss = [r["val_loss"] for r in gru_epoch_log]
        ax.plot(epochs_r, train_loss, color=S["orange"], lw=2, marker="o", label="Train Huber Loss")
        ax.plot(epochs_r, val_loss, color=S["accent"], lw=2, marker="s", label="Val Huber Loss")
        best_epoch = min(gru_epoch_log, key=lambda r: r["val_loss"])
        ax.axvline(best_epoch["epoch"], color=S["green"], linestyle="--",
                   lw=1.5, label=f"Best Val (epoch {best_epoch['epoch']})")
        ax.set_title("GRU Training — Loss Curves (Huber Loss)",
                     color=S["accent"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber Loss")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.28)
        plt.tight_layout()
        fig.savefig(charts_dir / "04_gru_training_curves.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: 04_gru_training_curves.png")

    # ── 5. XGBoost Feature Importance (Day +1 and Day +7) ───────────────────
    if xgb_models:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        fig.patch.set_facecolor(S["bg"])
        fig.suptitle("XGBoost Feature Importance — Day +1 vs Day +7",
                     color=S["accent"], fontsize=12, fontweight="bold")
        for ax, h in zip(axes, [1, 7]):
            ax.set_facecolor(S["panel"])
            if h not in xgb_models:
                continue
            model = xgb_models[h]
            fi = model.get_booster().get_fscore()
            fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Score"]).sort_values("Score", ascending=False).head(20)
            colors = [S["green"] if i < 5 else S["accent"] for i in range(len(fi_df))]
            ax.barh(fi_df["Feature"], fi_df["Score"], color=colors, edgecolor="none", height=0.75)
            ax.set_title(f"Feature Importance — Day +{h}", color=S["text"], fontsize=10)
            ax.set_xlabel("F-Score")
            ax.invert_yaxis()
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        fig.savefig(charts_dir / "05_xgboost_feature_importance.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: 05_xgboost_feature_importance.png")

    # ── 6. Model Comparison Heatmap (Test MAE) ──────────────────────────────
    pivot = test_m.pivot(index="model", columns="horizon", values="MAE")
    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor(S["bg"])
        sns.heatmap(
            pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".1f",
            linewidths=0.5, linecolor=S["bg"],
            cbar_kws={"shrink": 0.8, "label": "Test MAE (NPR)"},
            annot_kws={"size": 9},
        )
        ax.set_title("Test MAE Heatmap (NPR) — Model vs Horizon",
                     color=S["accent"], fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Forecast Horizon (day)")
        ax.set_ylabel("")
        ax.set_xticklabels([f"+{h}d" for h in horizons], fontsize=9)
        plt.tight_layout()
        fig.savefig(charts_dir / "06_model_mae_heatmap.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: 06_model_mae_heatmap.png")

    # ── 7. Train / Val / Test Split Timeline ────────────────────────────────
    date_counts = df_panel.groupby("Date").size().reset_index(name="n")
    date_counts["Date"] = pd.to_datetime(date_counts["Date"])
    fig, ax = plt.subplots(figsize=(16, 3.5))
    fig.patch.set_facecolor(S["bg"])
    ax.set_facecolor(S["panel"])
    tr_mask = date_counts["Date"] <= TRAIN_END
    va_mask = (date_counts["Date"] > TRAIN_END) & (date_counts["Date"] <= VAL_END)
    te_mask = date_counts["Date"] > VAL_END
    ax.fill_between(date_counts.loc[tr_mask, "Date"], date_counts.loc[tr_mask, "n"],
                    color=S["green"], alpha=0.5, label="Train (≤ 2023-12-31, ~80%)")
    ax.fill_between(date_counts.loc[va_mask, "Date"], date_counts.loc[va_mask, "n"],
                    color=S["orange"], alpha=0.5, label="Validation (2024, ~10%)")
    ax.fill_between(date_counts.loc[te_mask, "Date"], date_counts.loc[te_mask, "n"],
                    color=S["red"], alpha=0.5, label="Test (2025+, ~10%)")
    ax.axvline(TRAIN_END, color=S["green"], lw=1.2, linestyle="--")
    ax.axvline(VAL_END, color=S["orange"], lw=1.2, linestyle="--")
    ax.set_title("Dataset Timeline — Train / Validation / Test Split (80/10/10)",
                 color=S["accent"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Daily Records (all commodities)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(charts_dir / "07_train_val_test_timeline.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 07_train_val_test_timeline.png")

    print(f"[CHARTS] All training charts saved to: {charts_dir}")


def train_models():
    print("=" * 70)
    print(" BAZAARBHAU MODEL TRAINING (XGBoost, GRU, Ensemble)")
    print("=" * 70)

    panel_file = PREPROCESSED_DIR / "master_feature_panel.parquet"
    if not panel_file.exists():
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file)
    else:
        df = pd.read_parquet(panel_file)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Commodity", "Date"])

    with open(PREPROCESSED_DIR / "eligible_commodities.json") as f:
        commodities = json.load(f)
    comm_to_id = {c: i for i, c in enumerate(commodities)}
    df["comm_id"] = df["Commodity"].map(comm_to_id)
    df["Commodity_Cat"] = df["Commodity"].astype("category")

    train_mask = df["Date"] <= TRAIN_END
    val_mask = (df["Date"] > TRAIN_END) & (df["Date"] <= VAL_END)
    test_mask = df["Date"] > VAL_END

    print(f"Total Rows: {len(df):,}")
    print(f"Features:   {len(FEATURE_COLS)} (Price, STL, Fuel, Weather, Festivals, Calendar)")
    print(f"Train Rows: {train_mask.sum():,} (<= {TRAIN_END.date()})")
    print(f"Val Rows:   {val_mask.sum():,} ({TRAIN_END.date()} to {VAL_END.date()})")
    print(f"Test Rows:  {test_mask.sum():,} (> {VAL_END.date()})")

    # -------------------------------------------------------------
    # 1. Train XGBoost Multi-Horizon Models (1 to 7 Days Ahead)
    # -------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [1/3] Training XGBoost Multi-Horizon Models...")
    print("-" * 50)

    xgb_models = {}
    xgb_val_preds = {}
    xgb_test_preds = {}
    xgb_metrics = []

    xgb_features = FEATURE_COLS + ["Commodity_Cat"]

    for h in range(1, HORIZON + 1):
        target_col = f"target_h{h}"
        h_df = df.dropna(subset=[target_col, "price_t"] + FEATURE_COLS).copy()

        tr = h_df[h_df["Date"] <= TRAIN_END]
        va = h_df[(h_df["Date"] > TRAIN_END) & (h_df["Date"] <= VAL_END)]
        te = h_df[h_df["Date"] > VAL_END]

        X_train, y_train_diff = tr[xgb_features], tr[target_col] - tr["price_t"]
        X_val, y_val_diff = va[xgb_features], va[target_col] - va["price_t"]
        X_test, y_test_diff = te[xgb_features], te[target_col] - te["price_t"]

        model = xgb.XGBRegressor(
            n_estimators=600,
            learning_rate=0.06,
            max_depth=6,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:absoluteerror",
            enable_categorical=True,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=SEED,
            n_jobs=4,
        )
        model.fit(
            X_train, y_train_diff,
            eval_set=[(X_val, y_val_diff)],
            verbose=False,
        )

        val_pred = np.maximum(va["price_t"] + model.predict(X_val), 0.0)
        test_pred = np.maximum(te["price_t"] + model.predict(X_test), 0.0)

        xgb_models[h] = model
        xgb_val_preds[h] = (va.index, val_pred, va[target_col].values)
        xgb_test_preds[h] = (te.index, test_pred, te[target_col].values)

        m_val = compute_metrics(va[target_col], val_pred)
        m_test = compute_metrics(te[target_col], test_pred)
        m_train = compute_metrics(tr[target_col], np.maximum(tr["price_t"] + model.predict(X_train), 0.0))

        xgb_metrics.append({"model": "XGBoost", "horizon": h, "split": "Train", **m_train})
        xgb_metrics.append({"model": "XGBoost", "horizon": h, "split": "Validation", **m_val})
        xgb_metrics.append({"model": "XGBoost", "horizon": h, "split": "Test", **m_test})

        print(f"  Horizon {h}d -> Train MAE: {m_train['MAE']:.2f} | Val MAE: {m_val['MAE']:.2f} (WAPE: {m_val['WAPE_pct']:.2f}%) | Test MAE: {m_test['MAE']:.2f} (WAPE: {m_test['WAPE_pct']:.2f}%)")
        joblib.dump(model, XGB_DIR / f"xgb_horizon_{h}.joblib")

    with open(XGB_DIR / "xgb_config.json", "w") as f:
        json.dump({"features": FEATURE_COLS, "horizons": list(range(1, 8))}, f, indent=2)
    print(f"  All 7 XGBoost models saved in: {XGB_DIR}")

    # -------------------------------------------------------------
    # 2. Train Shared GRU Neural Network (Sequence to 7-Day Forecast)
    # -------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [2/3] Training Shared GRU Deep Learning Model...")
    print("-" * 50)

    df_imputed = df.copy()
    feat_medians = {}
    for col in FEATURE_COLS:
        med = df_imputed.loc[train_mask, col].median()
        feat_medians[col] = float(med) if pd.notna(med) else 0.0
        df_imputed[col] = df_imputed[col].fillna(feat_medians[col])

    feat_means = df_imputed.loc[train_mask, FEATURE_COLS].mean()
    feat_stds = df_imputed.loc[train_mask, FEATURE_COLS].std().replace(0, 1.0)
    scaled_feats = (df_imputed[FEATURE_COLS] - feat_means) / feat_stds

    seq_list, id_list, target_list, naive_list, idx_list = [], [], [], [], []
    target_cols = [f"target_h{h}" for h in range(1, 8)]

    for comm_name, group in df_imputed.groupby("Commodity"):
        group = group.sort_values("Date")
        c_id = comm_to_id[comm_name]
        f_vals = scaled_feats.loc[group.index].values
        p_vals = group["price_t"].values
        t_vals = group[target_cols].values
        g_indices = group.index.values

        for i in range(LOOKBACK - 1, len(group) - HORIZON):
            if np.isnan(t_vals[i]).any():
                continue
            seq_list.append(f_vals[i - LOOKBACK + 1:i + 1])
            id_list.append(c_id)
            target_list.append(t_vals[i])
            naive_list.append(p_vals[i])
            idx_list.append(g_indices[i])

    seq_arr = np.array(seq_list, dtype=np.float32)
    id_arr = np.array(id_list, dtype=np.int64)
    target_arr = np.array(target_list, dtype=np.float32)
    naive_arr = np.array(naive_list, dtype=np.float32)
    idx_arr = np.array(idx_list)

    row_dates = df.loc[idx_arr, "Date"].values
    t_mask = row_dates <= np.datetime64(TRAIN_END)
    v_mask = (row_dates > np.datetime64(TRAIN_END)) & (row_dates <= np.datetime64(VAL_END))
    te_mask = row_dates > np.datetime64(VAL_END)

    train_ds = TimeSeriesDataset(seq_arr[t_mask], id_arr[t_mask], target_arr[t_mask], naive_arr[t_mask])
    val_ds = TimeSeriesDataset(seq_arr[v_mask], id_arr[v_mask], target_arr[v_mask], naive_arr[v_mask])
    test_ds = TimeSeriesDataset(seq_arr[te_mask], id_arr[te_mask], target_arr[te_mask], naive_arr[te_mask])

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gru_model = GRUForecaster(
        num_commodities=len(commodities),
        emb_dim=16,
        num_features=len(FEATURE_COLS),
        hidden_dim=64,
        num_layers=2,
        horizon=HORIZON,
    ).to(device)

    optimizer = torch.optim.Adam(gru_model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.HuberLoss()

    best_val_loss = float("inf")
    best_weights = None
    bad_epochs = 0

    print(f"  Training GRU on {device} ({len(train_ds):,} train sequences)...")
    gru_epoch_log = []
    for epoch in range(1, MAX_EPOCHS + 1):
        gru_model.train()
        total_loss = 0.0
        for x_b, id_b, y_b, n_b in train_loader:
            x_b, id_b, y_b, n_b = x_b.to(device), id_b.to(device), y_b.to(device), n_b.to(device)
            pred_diff = gru_model(x_b, id_b)
            loss = criterion(pred_diff, (y_b - n_b.unsqueeze(1)))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(x_b)
        train_loss = total_loss / len(train_ds)

        gru_model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for x_b, id_b, y_b, n_b in val_loader:
                x_b, id_b, y_b, n_b = x_b.to(device), id_b.to(device), y_b.to(device), n_b.to(device)
                pred_diff = gru_model(x_b, id_b)
                loss = criterion(pred_diff, (y_b - n_b.unsqueeze(1)))
                v_loss += loss.item() * len(x_b)
        val_loss = v_loss / len(val_ds)

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(gru_model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        gru_epoch_log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if epoch % 2 == 0 or epoch == 1:
            print(f"    Epoch {epoch:2d}/{MAX_EPOCHS} | Train Huber Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        if bad_epochs >= PATIENCE:
            print(f"    Early stopping at epoch {epoch} (best val loss {best_val_loss:.4f})")
            break

    gru_model.load_state_dict(best_weights)

    def predict_gru(loader):
        gru_model.eval()
        preds, acts = [], []
        with torch.no_grad():
            for x_b, id_b, y_b, n_b in loader:
                x_b, id_b, n_b = x_b.to(device), id_b.to(device), n_b.to(device)
                pred_diff = gru_model(x_b, id_b).cpu().numpy()
                pred = np.maximum(n_b.cpu().numpy()[:, None] + pred_diff, 0.0)
                preds.append(pred)
                acts.append(y_b.numpy())
        return np.vstack(preds), np.vstack(acts)

    gru_train_pred, gru_train_act = predict_gru(train_loader)
    gru_val_pred, gru_val_act = predict_gru(val_loader)
    gru_test_pred, gru_test_act = predict_gru(test_loader)

    gru_metrics = []
    for h in range(1, HORIZON + 1):
        m_train = compute_metrics(gru_train_act[:, h - 1], gru_train_pred[:, h - 1])
        m_val = compute_metrics(gru_val_act[:, h - 1], gru_val_pred[:, h - 1])
        m_test = compute_metrics(gru_test_act[:, h - 1], gru_test_pred[:, h - 1])
        gru_metrics.append({"model": "GRU", "horizon": h, "split": "Train", **m_train})
        gru_metrics.append({"model": "GRU", "horizon": h, "split": "Validation", **m_val})
        gru_metrics.append({"model": "GRU", "horizon": h, "split": "Test", **m_test})
        print(f"  Horizon {h}d -> Train MAE: {m_train['MAE']:.2f} | Val MAE: {m_val['MAE']:.2f} (WAPE: {m_val['WAPE_pct']:.2f}%) | Test MAE: {m_test['MAE']:.2f} (WAPE: {m_test['WAPE_pct']:.2f}%)")

    torch.save(gru_model.state_dict(), GRU_DIR / "gru_model.pt")
    joblib.dump({"means": feat_means, "stds": feat_stds, "medians": pd.Series(feat_medians), "commodities": commodities}, GRU_DIR / "gru_scalers.joblib")
    with open(GRU_DIR / "gru_config.json", "w") as f:
        json.dump({"lookback": LOOKBACK, "hidden_dim": 64, "emb_dim": 16, "num_layers": 2, "features": FEATURE_COLS}, f, indent=2)
    print(f"  GRU model and scalers saved in: {GRU_DIR}")

    # -------------------------------------------------------------
    # 3. Train Ensemble / Stacking Model (Ridge & Convex Blending)
    # -------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [3/3] Training Ensemble Stacking Model (XGBoost + GRU)...")
    print("-" * 50)

    ensemble_metrics = []
    ridge_models = {}
    convex_weights = {}
    interval_q = {}
    interval_cov = {}

    train_idx = idx_arr[t_mask]
    val_idx = idx_arr[v_mask]
    test_idx = idx_arr[te_mask]
    pn_train_all = naive_arr[t_mask].astype(float)
    pn_val_all = naive_arr[v_mask].astype(float)
    pn_test_all = naive_arr[te_mask].astype(float)

    def clamp_to_inputs(pred, px, pg, pn):
        """Keep the blend inside the range of its inputs."""
        lo = np.minimum.reduce([px, pg, pn])
        hi = np.maximum.reduce([px, pg, pn])
        return np.maximum(np.clip(pred, lo, hi), 0.0)

    for h in range(1, HORIZON + 1):
        xgb_t_series = pd.Series(xgb_test_preds[h][1], index=xgb_test_preds[h][0])
        xgb_v_series = pd.Series(xgb_val_preds[h][1], index=xgb_val_preds[h][0])

        # For train, we need XGBoost predictions on train set
        # Recompute from saved model
        px_train = np.full(len(train_idx), np.nan)

        px_val = xgb_v_series.reindex(val_idx).values
        pg_val = gru_val_pred[:, h - 1]
        y_val = gru_val_act[:, h - 1]

        px_test = xgb_t_series.reindex(test_idx).values
        pg_test = gru_test_pred[:, h - 1]
        y_test = gru_test_act[:, h - 1]

        v_ok = np.isfinite(px_val) & np.isfinite(pg_val) & np.isfinite(y_val) & np.isfinite(pn_val_all)
        t_ok = np.isfinite(px_test) & np.isfinite(pg_test) & np.isfinite(y_test) & np.isfinite(pn_test_all)

        Xv = np.column_stack([px_val[v_ok], pg_val[v_ok], pn_val_all[v_ok]])
        Xt = np.column_stack([px_test[t_ok], pg_test[t_ok], pn_test_all[t_ok]])
        ridge = Ridge(alpha=10.0, positive=True)
        ridge.fit(Xv, y_val[v_ok])
        ridge_models[h] = ridge

        best_w, best_mae = 0.5, float("inf")
        for w in np.linspace(0, 1, 21):
            blend = w * px_val[v_ok] + (1 - w) * pg_val[v_ok]
            mae = mean_absolute_error(y_val[v_ok], blend)
            if mae < best_mae:
                best_w, best_mae = float(w), float(mae)
        convex_weights[h] = best_w

        ens_val_pred = clamp_to_inputs(ridge.predict(Xv), Xv[:, 0], Xv[:, 1], Xv[:, 2])
        ens_test_pred = clamp_to_inputs(ridge.predict(Xt), Xt[:, 0], Xt[:, 1], Xt[:, 2])

        # Simple average ensemble (50/50 XGBoost + GRU fallback to naive)
        ens_val_pred_simple = 0.5 * pg_val[v_ok] + 0.5 * pn_val_all[v_ok]
        ens_test_pred_simple = 0.5 * pg_test[t_ok] + 0.5 * pn_test_all[t_ok]

        m_val = compute_metrics(y_val[v_ok], ens_val_pred)
        m_test = compute_metrics(y_test[t_ok], ens_test_pred)
        m_val_simple = compute_metrics(y_val[v_ok], ens_val_pred_simple)
        m_test_simple = compute_metrics(y_test[t_ok], ens_test_pred_simple)
        n_val = compute_metrics(y_val[v_ok], pn_val_all[v_ok])
        n_test = compute_metrics(y_test[t_ok], pn_test_all[t_ok])

        ensemble_metrics.append({"model": "Ensemble", "horizon": h, "split": "Validation", **m_val})
        ensemble_metrics.append({"model": "Ensemble", "horizon": h, "split": "Test", **m_test})
        ensemble_metrics.append({"model": "Ensemble_Avg", "horizon": h, "split": "Validation", **m_val_simple})
        ensemble_metrics.append({"model": "Ensemble_Avg", "horizon": h, "split": "Test", **m_test_simple})
        ensemble_metrics.append({"model": "Naive", "horizon": h, "split": "Validation", **n_val})
        ensemble_metrics.append({"model": "Naive", "horizon": h, "split": "Test", **n_test})

        rel_res = (y_val[v_ok] - ens_val_pred) / np.maximum(pn_val_all[v_ok], 1e-6)
        q10, q90 = np.quantile(rel_res, [0.10, 0.90])
        interval_q[h] = [float(q10), float(q90)]
        lo = ens_test_pred + q10 * pn_test_all[t_ok]
        hi = ens_test_pred + q90 * pn_test_all[t_ok]
        interval_cov[h] = float(np.mean((y_test[t_ok] >= lo) & (y_test[t_ok] <= hi)))

        skill = (1.0 - m_test["MAE"] / n_test["MAE"]) * 100 if n_test["MAE"] > 0 else 0.0
        print(f"  Horizon {h}d -> Ridge Coefs: XGB={ridge.coef_[0]:.3f}, GRU={ridge.coef_[1]:.3f}, Naive={ridge.coef_[2]:.3f} | "
              f"Val MAE: {m_val['MAE']:.2f} | Test MAE: {m_test['MAE']:.2f} (Naive {n_test['MAE']:.2f}, skill {skill:+.1f}%) | "
              f"80% PI test coverage: {interval_cov[h]*100:.1f}%")
        joblib.dump(ridge, ENS_DIR / f"ridge_horizon_{h}.joblib")

    with open(ENS_DIR / "ensemble_weights.json", "w") as f:
        json.dump({
            "stack_inputs": ["xgb", "gru", "naive"],
            "convex_weights_xgb": convex_weights,
            "ridge_coefs": {h: [float(c) for c in ridge_models[h].coef_] for h in range(1, 8)},
            "interval_rel_q80": {h: interval_q[h] for h in range(1, 8)},
            "interval_test_coverage": {h: interval_cov[h] for h in range(1, 8)},
        }, f, indent=2)
    print(f"  Ensemble models saved in: {ENS_DIR}")

    # -------------------------------------------------------------
    # 4. Save Final Evaluation Report & Metrics
    # -------------------------------------------------------------
    all_metrics = pd.DataFrame(xgb_metrics + gru_metrics + ensemble_metrics)
    all_metrics.to_csv(REPORTS_DIR / "metrics_by_horizon.csv", index=False)
    print(f"Saved: {REPORTS_DIR / 'metrics_by_horizon.csv'}")

    report_md = f"""# BazaarBhau: Multi-Horizon Vegetable Price Prediction System
## Comprehensive Model & Operations Report

### Executive Summary
- **Target Market**: Kalimati Fruits and Vegetables Market Development Board, Kathmandu, Nepal.
- **Scope**: Direct 7-day multi-horizon forecasting (t+1 to t+7) across {len(commodities)} commodities.
- **Data Split**: 80/10/10 (Train: 2014-2023, Valid: 2024, Test: 2025-2026)
- **Core Features**:
  1. Price history & momentum (lags, rolling stats)
  2. STL decomposition (trend, seasonal, residual)
  3. Fuel prices & freight exposure
  4. Kathmandu Valley weather
  5. Complete festival dynamics (upcoming + post-festival effects)
  6. Cyclical calendar harmonics

---

### Performance Comparison Across Horizons (Holdout Test Set)

| Horizon | Model | Test MAE (NPR) | Test RMSE (NPR) | Test WAPE (%) | MAE skill vs Naive |
| :-----: | :---- | :-------------: | :-------------: | :-----------: | :----------------: |
"""
    for h in range(1, 8):
        naive_mae = all_metrics[(all_metrics["horizon"] == h) & (all_metrics["model"] == "Naive") & (all_metrics["split"] == "Test")].iloc[0]["MAE"]
        for m_name in ["Naive", "XGBoost", "GRU", "Ensemble"]:
            sub_m = all_metrics[(all_metrics["horizon"] == h) & (all_metrics["model"] == m_name) & (all_metrics["split"] == "Test")]
            if len(sub_m) == 0:
                continue
            sub_m = sub_m.iloc[0]
            skill_txt = "baseline" if m_name == "Naive" else f"{(1 - sub_m['MAE'] / naive_mae) * 100:+.1f}%"
            report_md += f"| Day +{h} | **{m_name}** | {sub_m['MAE']:.2f} | {sub_m['RMSE']:.2f} | {sub_m['WAPE_pct']:.2f}% | {skill_txt} |\n"

    report_md += """
---
### Operational Folders
- **Preprocessed Data**: `preprocessed_output/`
- **XGBoost Artifacts**: `models/xgboost/`
- **GRU Artifacts**: `models/gru/`
- **Ensemble Artifacts**: `models/ensemble/`
- **Evaluation Reports**: `reports/`
"""
    with open(REPORTS_DIR / "BazaarBhau_Model_Report.md", "w") as f:
        f.write(report_md)
    print(f"Saved Full Markdown Report to: {REPORTS_DIR / 'BazaarBhau_Model_Report.md'}")

    plot_training_charts(
        all_metrics=all_metrics,
        xgb_models=xgb_models,
        gru_epoch_log=gru_epoch_log,
        df_panel=df,
        charts_dir=REPORTS_DIR / "charts",
    )

    print("\n" + "=" * 70)
    print(" ALL 3 MODELS TRAINED & REPORT SAVED!")
    print("=" * 70)


if __name__ == "__main__":
    train_models()
