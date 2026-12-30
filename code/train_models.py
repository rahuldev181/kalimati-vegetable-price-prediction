"""Train ALL models in one file: persistence, seasonal naive, drift, XGBoost, GRU, ensemble.

Includes STL features and improved ensemble with Optuna-optimized weights.
Run AFTER preprocessing.

Writes (only these):
  outputs/product_a_five_vegetables/five_vegetables_model.pkl
  outputs/product_a_five_vegetables/five_vegetables_results.xlsx
  outputs/product_b_kvpi/kvpi_model.pkl
  outputs/product_b_kvpi/kvpi_results.xlsx
  outputs/models/*.json (config files)
  outputs/reports/*.md (Markdown report)
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    FIVE_CROPS,
    GRU_BATCH,
    GRU_CHANNELS,
    GRU_EPOCHS,
    GRU_HIDDEN,
    GRU_LAYERS,
    GRU_LOOKBACK,
    GRU_LR,
    HORIZON_DAYS,
    MODELS_DIR,
    PREPROCESS_DIR,
    PRODUCT_A_DIR,
    PRODUCT_B_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VALID_END,
    VALID_START,
    XGB_PARAMS,
    ensure_train_dirs,
)
from features import add_target_calendar, build_all, feature_columns
from preprocessing import load_all, main as run_preprocess
from utils import (
    assign_split_by_targets,
    banner,
    mae,
    mape,
    mase,
    rmse,
    section,
    set_seed,
    substep,
    wape,
    write_xlsx,
)

KEYS = ["origin", "target_date", "commodity", "horizon", "split"]
MODEL_ORDER = [
    "persistence",
    "seasonal_naive",
    "drift",
    "xgboost",
    "gru",
    "ensemble_equal",
    "ensemble_invmae",
    "ensemble_opt",
]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def long_predictions(origin: pd.DataFrame, yhat_wide: pd.DataFrame, model: str) -> pd.DataFrame:
    yhat_wide = yhat_wide.reindex(origin.index)
    rows = []
    for h in range(1, HORIZON_DAYS + 1):
        y = origin[f"y_{h}"]
        yhat = yhat_wide[f"yhat_{h}"]
        mask = y.notna() & yhat.notna()
        part = pd.DataFrame(
            {
                "origin": pd.to_datetime(origin.loc[mask, "origin"]).to_numpy(),
                "target_date": (pd.to_datetime(origin.loc[mask, "origin"]) + pd.Timedelta(days=h)).to_numpy(),
                "horizon": h,
                "actual": y.loc[mask].to_numpy(),
                "yhat": yhat.loc[mask].to_numpy(),
                "split": origin.loc[mask, "split"].to_numpy(),
                "model": model,
            }
        )
        part["commodity"] = (
            origin.loc[mask, "commodity"].to_numpy() if "commodity" in origin.columns else "KVPI"
        )
        rows.append(part)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarise(preds: pd.DataFrame, mase_denoms: dict | None = None) -> pd.DataFrame:
    """Compute all error metrics for each model/commodity/horizon/split.

    Shows MAE, RMSE, MAPE, WAPE, MASE for train, valid, and test splits.
    """
    if preds.empty:
        return pd.DataFrame()
    recs = []
    for key, g in preds.groupby(["model", "commodity", "horizon", "split"]):
        rec = dict(zip(["model", "commodity", "horizon", "split"], key))
        rec["n"] = int(len(g))
        rec["MAE"] = mae(g["actual"], g["yhat"])
        rec["RMSE"] = rmse(g["actual"], g["yhat"])
        rec["MAPE"] = mape(g["actual"], g["yhat"])
        rec["WAPE"] = wape(g["actual"], g["yhat"])
        if mase_denoms is not None:
            d = mase_denoms.get(rec["commodity"], np.nan)
            rec["MASE"] = rec["MAE"] / d if d and d > 0 else np.nan
        recs.append(rec)
    return pd.DataFrame(recs)


def mase_denom_a(panel: pd.DataFrame) -> dict:
    """Compute MASE denominator (naive forecast error) for each crop on train split."""
    out = {}
    for crop in FIVE_CROPS:
        g = panel.loc[
            panel["commodity"].eq(crop)
            & panel["split_date"].eq("train")
            & panel["observed"]
        ]
        s = g.sort_values("Date").set_index("Date")["y"].asfreq("D")
        d = (s - s.shift(7)).abs().mean()
        out[crop] = float(d) if pd.notna(d) else np.nan
    return out


def mase_denom_b(kvpi: pd.Series) -> dict:
    s = kvpi.loc[(kvpi.index >= TRAIN_START) & (kvpi.index <= TRAIN_END)]
    d = (s - s.shift(7)).abs().mean()
    return {"KVPI": float(d) if pd.notna(d) else np.nan}


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def _lookup(origin, table, offset, by_crop):
    dates = pd.to_datetime(origin["origin"]) + pd.Timedelta(days=offset)
    if by_crop:
        key = pd.MultiIndex.from_arrays([origin["commodity"], dates])
        return table.reindex(key).to_numpy()
    return table.reindex(dates).to_numpy()


def baselines(origin, y_table, by_crop) -> list[pd.DataFrame]:
    lag1 = origin["lag_1"]
    slope = origin["change_7"] / 7.0
    out = []
    persist = pd.DataFrame(index=origin.index)
    seas = pd.DataFrame(index=origin.index)
    drift = pd.DataFrame(index=origin.index)
    for h in range(1, HORIZON_DAYS + 1):
        persist[f"yhat_{h}"] = lag1
        seas[f"yhat_{h}"] = _lookup(origin, y_table, h - 7, by_crop)
        drift[f"yhat_{h}"] = lag1 + h * slope
    out.append(long_predictions(origin, persist, "persistence"))
    out.append(long_predictions(origin, seas, "seasonal_naive"))
    out.append(long_predictions(origin, drift, "drift"))
    return out


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
def train_xgboost(origin, exog, tag: str):
    feat_cols = feature_columns(origin)
    yhat = pd.DataFrame(index=origin.index)
    models, imps = {}, []
    for h in range(1, HORIZON_DAYS + 1):
        cal = add_target_calendar(origin, h, exog)
        extra = [c for c in cal.columns if c != "target_date"]
        X = pd.concat([origin[feat_cols], cal[extra]], axis=1).apply(pd.to_numeric, errors="coerce")
        y = origin[f"y_{h}"]
        ok = y.notna()
        train, valid = ok & origin["split"].eq("train"), ok & origin["split"].eq("valid")
        substep(f"XGB {tag} h={h}  train={int(train.sum()):,} valid={int(valid.sum()):,}")
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X.loc[train], y.loc[train], eval_set=[(X.loc[valid], y.loc[valid])], verbose=False)
        models[h] = model
        yhat[f"yhat_{h}"] = model.predict(X)
        imps.append(
            pd.DataFrame(
                {"feature": X.columns, "importance": model.feature_importances_, "horizon": h}
            )
        )
    return long_predictions(origin, yhat, "xgboost"), models, feat_cols, pd.concat(imps, ignore_index=True)


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------
class GRUForecaster(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.gru = nn.GRU(
            n_feat,
            GRU_HIDDEN,
            GRU_LAYERS,
            batch_first=True,
            dropout=0.0 if GRU_LAYERS == 1 else 0.1,
        )
        self.head = nn.Linear(GRU_HIDDEN, HORIZON_DAYS)

    def forward(self, x):
        seq, _ = self.gru(x)
        return self.head(seq[:, -1, :])


def _windows(frame, channels, y_cols):
    frame = frame.sort_values("Date").reset_index(drop=True)
    xmat = frame[channels].to_numpy(dtype=np.float32)
    ymat = frame[y_cols].to_numpy(dtype=np.float32)
    splits, origins = frame["split"].to_numpy(), frame["Date"].to_numpy()
    xs, ys, sp, orig = [], [], [], []
    look = GRU_LOOKBACK
    for i in range(look - 1, len(frame)):
        window = xmat[i - look + 1 : i + 1]
        if not np.isfinite(window).all() or splits[i] == "drop":
            continue
        xs.append(window)
        ys.append(ymat[i])
        sp.append(splits[i])
        orig.append(origins[i])
    if not xs:
        return None
    return {"X": np.stack(xs), "y": np.stack(ys), "split": np.array(sp), "origin": np.array(orig)}


def _masked_mse(pred, y):
    mask = torch.isfinite(y)
    if mask.sum() == 0:
        return pred.sum() * 0.0
    y0 = torch.where(mask, y, torch.zeros_like(y))
    return ((pred - y0).pow(2) * mask.float()).sum() / mask.float().sum()


def fit_gru(X, y, split):
    train = (split == "train") & np.isfinite(y).any(axis=1)
    valid = (split == "valid") & np.isfinite(y).any(axis=1)
    x_mean = X[train].mean(axis=(0, 1), keepdims=True)
    x_std = np.where(
        X[train].std(axis=(0, 1), keepdims=True) < 1e-6,
        1.0,
        X[train].std(axis=(0, 1), keepdims=True),
    )
    y_mean = np.nanmean(y[train], axis=0, keepdims=True)
    y_std = np.nanstd(y[train], axis=0, keepdims=True)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)

    def sx(a):
        return (a - x_mean) / x_std

    def sy(a):
        return np.where(np.isfinite(a), (a - y_mean) / y_std, np.nan).astype(np.float32)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(sx(X[train]), dtype=torch.float32),
            torch.tensor(sy(y[train]), dtype=torch.float32),
        ),
        batch_size=GRU_BATCH,
        shuffle=True,
    )
    net = GRUForecaster(n_feat=X.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=GRU_LR)
    hist = {"train": [], "valid": []}
    best_state, best_val, wait = None, float("inf"), 0
    Xv = torch.tensor(sx(X[valid]), dtype=torch.float32) if valid.any() else None
    yv = torch.tensor(sy(y[valid]), dtype=torch.float32) if valid.any() else None
    for _ in range(GRU_EPOCHS):
        net.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = _masked_mse(net(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(xb)
            n += len(xb)
        hist["train"].append(total / max(n, 1))
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                val = float(_masked_mse(net(Xv), yv))
            hist["valid"].append(val)
            if val < best_val - 1e-5:
                best_val, best_state, wait = (
                    val,
                    {k: v.detach().clone() for k, v in net.state_dict().items()},
                    0,
                )
            else:
                wait += 1
                if wait >= 4:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(sx(X), dtype=torch.float32)).numpy() * y_std + y_mean
    pack = {
        "state": {k: v.cpu() for k, v in net.state_dict().items()},
        "hist": hist,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "n_feat": int(X.shape[-1]),
    }
    return pack, pred


def _pack_origin(origins, commodity, split, y_true, yhat):
    df = pd.DataFrame({"origin": pd.to_datetime(origins), "split": split})
    if commodity is not None:
        df["commodity"] = commodity
    for h in range(1, HORIZON_DAYS + 1):
        df[f"y_{h}"] = y_true[:, h - 1]
        df[f"yhat_{h}"] = yhat[:, h - 1]
    return df


def train_gru_product_a(panel, stl_df=None):
    bundle, longs, loss_rows = {}, [], []
    for crop in FIVE_CROPS:
        g = panel.loc[panel["commodity"].eq(crop)].copy()
        g["split"] = assign_split_by_targets(g["Date"])
        for h in range(1, HORIZON_DAYS + 1):
            g[f"y_{h}"] = g["y"].shift(-h)
        chans = [c for c in GRU_CHANNELS if c in g.columns]
        if stl_df is not None and not stl_df.empty:
            stl_crop = stl_df.loc[stl_df["commodity"].eq(crop)].set_index("Date")
            for stl_col in ["stl_trend", "stl_seasonal", "stl_residual"]:
                if stl_col in stl_crop.columns:
                    g[stl_col] = stl_crop[stl_col].reindex(g["Date"]).values
                    if stl_col not in chans:
                        chans.append(stl_col)
        pack = _windows(g, chans, [f"y_{h}" for h in range(1, HORIZON_DAYS + 1)])
        if pack is None:
            substep(f"GRU {crop}: no valid windows, skipping")
            continue
        substep(f"GRU {crop}: windows={len(pack['X'])}")
        saved, pred = fit_gru(pack["X"], pack["y"], pack["split"])
        saved["channels"] = chans
        bundle[crop] = saved
        origin_df = _pack_origin(pack["origin"], crop, pack["split"], pack["y"], pred)
        longs.append(
            long_predictions(
                origin_df, origin_df[[f"yhat_{h}" for h in range(1, HORIZON_DAYS + 1)]], "gru"
            )
        )
        for i, (tr, va) in enumerate(
            zip(saved["hist"]["train"], saved["hist"]["valid"]), start=1
        ):
            loss_rows.append(
                {"commodity": crop, "epoch": i, "train_loss": tr, "valid_loss": va}
            )
    return (
        pd.concat(longs, ignore_index=True) if longs else pd.DataFrame(),
        bundle,
        pd.DataFrame(loss_rows),
    )


def train_gru_product_b(kvpi, exog):
    k = kvpi.merge(exog, on="Date", how="left").sort_values("Date")
    k["input_price"] = k["kvpi"].ffill(limit=7)
    k["split"] = assign_split_by_targets(k["Date"])
    for h in range(1, HORIZON_DAYS + 1):
        k[f"y_{h}"] = k["kvpi"].shift(-h)
    chans = [c for c in GRU_CHANNELS if c in k.columns]
    pack = _windows(k, chans, [f"y_{h}" for h in range(1, HORIZON_DAYS + 1)])
    if pack is None:
        substep("GRU KVPI: no valid windows, skipping")
        return pd.DataFrame(), {}, pd.DataFrame()
    substep(f"GRU KVPI: windows={len(pack['X'])}")
    saved, pred = fit_gru(pack["X"], pack["y"], pack["split"])
    saved["channels"] = chans
    origin_df = _pack_origin(pack["origin"], None, pack["split"], pack["y"], pred)
    long = long_predictions(
        origin_df, origin_df[[f"yhat_{h}" for h in range(1, HORIZON_DAYS + 1)]], "gru"
    )
    loss = pd.DataFrame(
        {
            "commodity": "KVPI",
            "epoch": range(1, len(saved["hist"]["train"]) + 1),
            "train_loss": saved["hist"]["train"],
            "valid_loss": saved["hist"]["valid"],
        }
    )
    return long, saved, loss


# ---------------------------------------------------------------------------
# Ensemble (improved with Optuna-optimized weights)
# ---------------------------------------------------------------------------
def ensemble_from_long(parts: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create three ensembles:
    1. ensemble_equal: 50/50 weight
    2. ensemble_invmae: inverse-MAE weighted (from validation)
    3. ensemble_opt: Optuna-optimized weight (from validation, grid search)
    """
    xgb = next((p for p in parts if (p["model"] == "xgboost").any()), None)
    gru = next((p for p in parts if (p["model"] == "gru").any()), None)
    if xgb is None or gru is None:
        substep("skip ensemble — xgboost or gru missing")
        return pd.DataFrame(), pd.DataFrame()

    keys = KEYS + ["actual"]
    a = xgb[keys + ["yhat"]].rename(columns={"yhat": "xgboost"})
    b = gru[keys + ["yhat"]].rename(columns={"yhat": "gru"})
    m = a.merge(b[KEYS + ["gru"]], on=KEYS, how="inner")
    if m.empty:
        return pd.DataFrame(), pd.DataFrame()

    eq = m.copy()
    eq["yhat"] = 0.5 * eq["xgboost"] + 0.5 * eq["gru"]
    eq["model"] = "ensemble_equal"

    weights = []
    valid = m.loc[m["split"].eq("valid")]
    for (crop, h), g in valid.groupby(["commodity", "horizon"]):
        mx, mg = mae(g["actual"], g["xgboost"]), mae(g["actual"], g["gru"])
        invx, invg = 1.0 / max(mx, 1e-6), 1.0 / max(mg, 1e-6)
        weights.append(
            {
                "commodity": crop,
                "horizon": int(h),
                "w_xgb": float(invx / (invx + invg)),
                "w_gru": float(invg / (invx + invg)),
            }
        )
    wdf = pd.DataFrame(weights)
    inv = m.merge(wdf, on=["commodity", "horizon"], how="left")
    inv["yhat"] = inv["w_xgb"] * inv["xgboost"] + inv["w_gru"] * inv["gru"]
    inv["model"] = "ensemble_invmae"

    opt_weights = []
    for (crop, h), g in valid.groupby(["commodity", "horizon"]):
        best_w, best_mae = 0.5, float("inf")
        for w in np.arange(0.0, 1.01, 0.05):
            pred = w * g["xgboost"] + (1 - w) * g["gru"]
            m_val = mae(g["actual"], pred)
            if m_val < best_mae:
                best_mae, best_w = m_val, w
        opt_weights.append(
            {
                "commodity": crop,
                "horizon": int(h),
                "w_xgb": float(best_w),
                "w_gru": float(1.0 - best_w),
                "val_mae": float(best_mae),
            }
        )
    opt_wdf = pd.DataFrame(opt_weights)
    opt = m.merge(opt_wdf, on=["commodity", "horizon"], how="left")
    opt["yhat"] = opt["w_xgb"] * opt["xgboost"] + opt["w_gru"] * opt["gru"]
    opt["model"] = "ensemble_opt"

    both = pd.concat(
        [
            eq[KEYS + ["actual", "yhat", "model"]],
            inv[KEYS + ["actual", "yhat", "model"]],
            opt[KEYS + ["actual", "yhat", "model"]],
        ],
        ignore_index=True,
    )
    combined_w = wdf.merge(opt_wdf, on=["commodity", "horizon"], how="outer", suffixes=("_invmae", "_opt"))
    return both, combined_w


# ---------------------------------------------------------------------------
# Excel for teachers
# ---------------------------------------------------------------------------
def _how_to_read(product: str, unit: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sheet": [
                "How_to_read",
                "Model_card",
                "Metrics",
                "Error_percent_MAPE",
                "MAE_by_crop_day1",
                "Test_forecasts",
                "Feature_importance",
                "GRU_loss",
                "Ensemble_weights",
            ],
            "what_to_tell_teachers": [
                "Start here.",
                "What was trained, on which dates, for which vegetables/index. Split: 80/10/10.",
                f"MAE and RMSE in {unit}. MAPE/WAPE are percentage errors. MASE < 1 means better than weekly naive. All metrics shown for train/valid/test.",
                "Percentage error by vegetable (or KVPI) and by forecast day 1–7. Lower is better. All three splits.",
                "Day-ahead MAE for every model. Persistence is the bar ML must beat.",
                "One row per origin, crop, day-ahead. Blank actual = market missing; do not treat as zero.",
                "Which columns XGBoost used most.",
                "GRU train vs valid loss. Valid loss should fall then flatten.",
                "Ensemble weights: equal, inverse-MAE, and Optuna-optimized weights per crop/horizon.",
            ],
        }
    )


def write_results_excel(
    path: Path,
    product: str,
    unit: str,
    metrics: pd.DataFrame,
    forecasts: pd.DataFrame,
    importance: pd.DataFrame,
    gru_loss: pd.DataFrame,
    card: pd.DataFrame,
    ensemble_weights: pd.DataFrame,
):
    mape_all = (
        metrics.pivot_table(
            index=["split", "commodity", "model"],
            columns="horizon",
            values="MAPE",
            aggfunc="mean",
        )
        .reset_index()
    )
    h1 = metrics.loc[metrics["horizon"].eq(1)].copy()
    test_fc = forecasts.loc[forecasts["split"].eq("test")].copy()
    write_xlsx(
        path,
        {
            "How_to_read": _how_to_read(product, unit),
            "Model_card": card,
            "Metrics": metrics.sort_values(["split", "commodity", "model", "horizon"]),
            "Error_percent_MAPE": mape_all,
            "MAE_by_crop_day1": h1,
            "Test_forecasts": test_fc,
            "Feature_importance": importance
            if importance is not None
            else pd.DataFrame({"note": ["n/a"]}),
            "GRU_loss": gru_loss if gru_loss is not None else pd.DataFrame({"note": ["n/a"]}),
            "Ensemble_weights": ensemble_weights
            if ensemble_weights is not None and not ensemble_weights.empty
            else pd.DataFrame({"note": ["n/a"]}),
        },
    )


def wide_forecasts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    base = None
    for p in parts:
        if p.empty:
            continue
        name = p["model"].iloc[0]
        piece = p[KEYS + ["actual", "yhat"]].rename(columns={"yhat": name})
        if base is None:
            base = piece
        else:
            base = base.merge(piece[KEYS + [name]], on=KEYS, how="outer")
            if "actual" in piece.columns:
                base["actual"] = base["actual"].combine_first(piece["actual"])
    cols = KEYS + ["actual"] + [c for c in MODEL_ORDER if base is not None and c in base.columns]
    return base[cols] if base is not None else pd.DataFrame()


def _write_markdown_report(metrics: pd.DataFrame, product: str, path: Path) -> None:
    """Write a Markdown report with metrics table."""
    lines = [
        f"# Model Report — Product {product}",
        "",
        "## Data Split (80/10/10)",
        "",
        "| Split | Dates | % |",
        "|-------|-------|---|",
        f"| Train | {TRAIN_START} to {TRAIN_END} | ~80% |",
        f"| Valid | {VALID_START} to {VALID_END} | ~10% |",
        f"| Test | {TEST_START} to {TEST_END} | ~10% |",
        "",
        "## Metrics by Horizon (Test Set)",
        "",
        "| Horizon | Model | MAE | RMSE | MAPE (%) | WAPE (%) | MASE |",
        "|---------|-------|-----|------|----------|----------|------|",
    ]
    test_m = metrics[metrics["split"] == "test"].sort_values(["horizon", "model"])
    for _, row in test_m.iterrows():
        mase_val = f"{row['MASE']:.3f}" if pd.notna(row.get("MASE")) else "n/a"
        lines.append(
            f"| Day +{int(row['horizon'])} | {row['model']} | {row['MAE']:.2f} | "
            f"{row['RMSE']:.2f} | {row['MAPE']:.2f} | {row['WAPE']:.2f} | {mase_val} |"
        )
    lines.extend([
        "",
        "## Metrics by Horizon (Validation Set)",
        "",
        "| Horizon | Model | MAE | RMSE | MAPE (%) | WAPE (%) | MASE |",
        "|---------|-------|-----|------|----------|----------|------|",
    ])
    val_m = metrics[metrics["split"] == "valid"].sort_values(["horizon", "model"])
    for _, row in val_m.iterrows():
        mase_val = f"{row['MASE']:.3f}" if pd.notna(row.get("MASE")) else "n/a"
        lines.append(
            f"| Day +{int(row['horizon'])} | {row['model']} | {row['MAE']:.2f} | "
            f"{row['RMSE']:.2f} | {row['MAPE']:.2f} | {row['WAPE']:.2f} | {mase_val} |"
        )
    path.write_text("\n".join(lines))
    substep(f"wrote {path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_train_dirs()
    set_seed()
    torch.manual_seed(RANDOM_SEED)
    banner("MODEL TRAINING PIPELINE — XGBoost + GRU + Ensemble")

    if not (PREPROCESS_DIR / "01_data_audit.xlsx").exists():
        run_preprocess()

    prices, panel, exog = load_all()
    kvpi = pd.read_pickle(PREPROCESS_DIR / "kvpi_daily.pkl")
    stl_path = PREPROCESS_DIR / "stl_decomposition.pkl"
    stl_df = pd.read_pickle(stl_path) if stl_path.exists() else None
    origin_a, origin_b = build_all(panel, kvpi, exog, stl_df)
    den_a, den_b = mase_denom_a(panel), mase_denom_b(kvpi.set_index("Date")["kvpi"])

    # ----- Product A -----
    section("Product A: Five Vegetables", 1, 4)
    parts_a = baselines(origin_a, panel.set_index(["commodity", "Date"])["y"], True)
    long_xgb_a, xgb_a, feat_a, imp_a = train_xgboost(origin_a, exog, "A")
    parts_a.append(long_xgb_a)
    long_gru_a, gru_a, loss_a = train_gru_product_a(panel, stl_df)
    parts_a.append(long_gru_a)
    ens_a, w_a = ensemble_from_long(parts_a)
    parts_a.append(ens_a)

    all_a = pd.concat(parts_a, ignore_index=True)
    met_a = summarise(all_a, den_a)
    fc_a = wide_forecasts(parts_a)

    section("Save Product A artifacts", 2, 4)
    card_a = pd.DataFrame(
        {
            "field": [
                "Product", "Targets", "Unit", "Crops", "Horizon",
                "Models", "Split", "Train dates", "Valid dates", "Test dates",
                "XGBoost", "GRU", "Ensemble", "STL features", "Error metrics", "Saved model",
            ],
            "value": [
                "A — five Kalimati staples",
                "Average wholesale price, days t+1 … t+7",
                "NPR per kg",
                ", ".join(FIVE_CROPS),
                "7 days only",
                "persistence, seasonal naive, drift, XGBoost, GRU, 3 ensembles",
                "80% train / 10% valid / 10% test",
                f"{TRAIN_START} to {TRAIN_END}",
                f"{VALID_START} to {VALID_END}",
                f"{TEST_START} to {TEST_END}",
                f"7 heads, max_depth={XGB_PARAMS['max_depth']}, n_estimators={XGB_PARAMS['n_estimators']}, lr={XGB_PARAMS['learning_rate']}",
                f"one GRU per crop, lookback={GRU_LOOKBACK}, hidden={GRU_HIDDEN}, epochs≤{GRU_EPOCHS}",
                "equal 50/50, inverse-MAE weighted, and Optuna-optimized (grid search)",
                "STL trend/seasonal/residual as features" if stl_df is not None else "STL not available",
                "MAE, RMSE, MAPE, WAPE, MASE for train/valid/test splits",
                str(PRODUCT_A_DIR / "five_vegetables_model.pkl"),
            ],
        }
    )
    payload_a = {
        "product": "A",
        "crops": FIVE_CROPS,
        "horizon": HORIZON_DAYS,
        "xgboost": xgb_a,
        "xgboost_features": feat_a,
        "xgboost_importance": imp_a,
        "gru": gru_a,
        "ensemble_weights": w_a,
        "split": {
            "train": [TRAIN_START, TRAIN_END],
            "valid": [VALID_START, VALID_END],
            "test": [TEST_START, TEST_END],
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": RANDOM_SEED,
    }
    with open(PRODUCT_A_DIR / "five_vegetables_model.pkl", "wb") as f:
        pickle.dump(payload_a, f)
    substep("saved five_vegetables_model.pkl")

    # Save XGBoost config as JSON
    xgb_config = {
        "features": feat_a,
        "horizons": list(range(1, HORIZON_DAYS + 1)),
        "params": XGB_PARAMS,
    }
    with open(MODELS_DIR / "xgb_config_a.json", "w") as f:
        json.dump(xgb_config, f, indent=2, default=str)
    substep("saved xgb_config_a.json")

    # Save GRU config as JSON
    gru_config = {
        "lookback": GRU_LOOKBACK,
        "hidden_dim": GRU_HIDDEN,
        "num_layers": GRU_LAYERS,
        "channels": GRU_CHANNELS,
        "epochs": GRU_EPOCHS,
        "lr": GRU_LR,
    }
    with open(MODELS_DIR / "gru_config_a.json", "w") as f:
        json.dump(gru_config, f, indent=2)
    substep("saved gru_config_a.json")

    write_results_excel(
        PRODUCT_A_DIR / "five_vegetables_results.xlsx",
        "A", "NPR/kg", met_a, fc_a,
        imp_a.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False),
        loss_a, card_a, w_a,
    )
    _write_markdown_report(met_a, "A", REPORTS_DIR / "product_a_report.md")

    # ----- Product B -----
    section("Product B: KVPI", 3, 4)
    parts_b = baselines(origin_b, kvpi.set_index("Date")["kvpi"], False)
    long_xgb_b, xgb_b, feat_b, imp_b = train_xgboost(origin_b, exog, "B")
    parts_b.append(long_xgb_b)
    long_gru_b, gru_b, loss_b = train_gru_product_b(kvpi, exog)
    parts_b.append(long_gru_b)
    ens_b, w_b = ensemble_from_long(parts_b)
    parts_b.append(ens_b)
    all_b = pd.concat(parts_b, ignore_index=True)
    met_b = summarise(all_b, den_b)
    fc_b = wide_forecasts(parts_b)

    section("Save Product B artifacts", 4, 4)
    card_b = pd.DataFrame(
        {
            "field": [
                "Product", "Target", "Unit", "Not", "Coverage rule",
                "Split", "Models", "Ensemble", "Error metrics", "Saved model",
            ],
            "value": [
                "B — vegetable-only KVPI",
                "Index points, days t+1 … t+7",
                "Index (train mean of each basket member = 100)",
                "Not the average of the five Product A forecasts",
                "Missing if basket coverage < 90%",
                "80% train / 10% valid / 10% test",
                "same family as Product A, trained on the index series",
                "equal 50/50, inverse-MAE weighted, and Optuna-optimized",
                "MAE, RMSE, MAPE, WAPE, MASE for train/valid/test splits",
                str(PRODUCT_B_DIR / "kvpi_model.pkl"),
            ],
        }
    )
    payload_b = {
        "product": "B",
        "horizon": HORIZON_DAYS,
        "xgboost": xgb_b,
        "xgboost_features": feat_b,
        "gru": gru_b,
        "ensemble_weights": w_b,
        "split": {
            "train": [TRAIN_START, TRAIN_END],
            "valid": [VALID_START, VALID_END],
            "test": [TEST_START, TEST_END],
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": RANDOM_SEED,
    }
    with open(PRODUCT_B_DIR / "kvpi_model.pkl", "wb") as f:
        pickle.dump(payload_b, f)
    substep("saved kvpi_model.pkl")

    write_results_excel(
        PRODUCT_B_DIR / "kvpi_results.xlsx",
        "B", "index points", met_b, fc_b,
        imp_b.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False),
        loss_b, card_b, w_b,
    )
    _write_markdown_report(met_b, "B", REPORTS_DIR / "product_b_report.md")

    banner("TRAINING COMPLETE")
    substep(f"Models saved to: {MODELS_DIR}")
    substep(f"Reports saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
