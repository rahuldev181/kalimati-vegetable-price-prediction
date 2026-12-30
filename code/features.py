"""Origin features. lag_1 = value on day t, not tomorrow.

Targets y_1 ... y_7 are observed prices/index only — never filled.
Nothing after day t goes into the feature row (calendar of t+h is allowed).
Includes STL trend/seasonal/residual features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FESTIVAL_NAMES, FIVE_CROPS, HORIZON_DAYS
from utils import assign_split_by_targets

LAGS = [1, 2, 3, 7, 14, 21, 30]
ROLL_WINDOWS = [7, 14, 30]
EWMA_SPANS = [7, 14, 30]
ORIGIN_EXOG = [
    "Temp_Mean",
    "Humidity_Mean",
    "Rain_mm",
    "Precipitation_mm",
    "rain_mean_7",
    "rain_mean_14",
    "temp_mean_7",
    "temp_mean_14",
    "hum_mean_7",
    "petrol",
    "diesel",
    "fuel_age_days",
    "petrol_change_7",
    "diesel_change_7",
    "petrol_change_30",
    "diesel_change_30",
    "is_saturday",
    "weekday",
    "month",
    "fest_any",
]
# STL features to include
STL_FEATURES = ["stl_trend", "stl_seasonal", "stl_residual"]


def _series_features(s: pd.Series) -> pd.DataFrame:
    s = s.sort_index()
    feat = pd.DataFrame(index=s.index)
    for k in LAGS:
        feat[f"lag_{k}"] = s.shift(k - 1)
    for w in ROLL_WINDOWS:
        r = s.rolling(w, min_periods=w)
        feat[f"roll_mean_{w}"] = r.mean()
        feat[f"roll_std_{w}"] = r.std(ddof=0)
        feat[f"roll_min_{w}"] = r.min()
        feat[f"roll_max_{w}"] = r.max()
        feat[f"roll_med_{w}"] = r.median()
    for sp in EWMA_SPANS:
        feat[f"ewma_{sp}"] = s.ewm(span=sp, min_periods=sp, adjust=False).mean()
    feat["change_1"] = s.diff(1)
    feat["change_7"] = s.diff(7)
    feat["momentum_7"] = s / s.shift(7) - 1.0
    feat["accel"] = s.diff(1).diff(1)
    return feat


def add_target_calendar(origins: pd.DataFrame, h: int, exog: pd.DataFrame) -> pd.DataFrame:
    """Known-in-advance calendar of the target date t+h."""
    ex = exog.set_index("Date")
    target = pd.to_datetime(origins["origin"]) + pd.Timedelta(days=h)
    cal = pd.DataFrame({"target_date": target.to_numpy()}, index=origins.index)
    cal["tgt_weekday"] = target.dt.dayofweek.to_numpy()
    cal["tgt_month"] = target.dt.month.to_numpy()
    cal["tgt_is_saturday"] = (cal["tgt_weekday"] == 5).astype(int)
    cal["tgt_month_sin"] = np.sin(2 * np.pi * cal["tgt_month"] / 12.0)
    cal["tgt_month_cos"] = np.cos(2 * np.pi * cal["tgt_month"] / 12.0)

    def take(col: str) -> np.ndarray:
        if col not in ex.columns:
            return np.zeros(len(target), dtype=float)
        return pd.Series(target.to_numpy()).map(ex[col]).to_numpy()

    for c in ["fest_any"] + [f"fest_{n}" for n in FESTIVAL_NAMES]:
        cal[f"tgt_{c}"] = take(c)

    n_rows = len(cal)
    for n in FESTIVAL_NAMES:
        series = ex.get(f"fest_{n}", pd.Series(0, index=ex.index))
        lead = np.zeros(n_rows, dtype=int)
        post = np.zeros(n_rows, dtype=int)
        for k in range(1, 8):
            vals = pd.Series((target + pd.Timedelta(days=k)).to_numpy()).map(series).fillna(0)
            lead = np.maximum(lead, vals.astype(int).to_numpy())
        for k in range(1, 4):
            vals = pd.Series((target - pd.Timedelta(days=k)).to_numpy()).map(series).fillna(0)
            post = np.maximum(post, vals.astype(int).to_numpy())
        cal[f"tgt_fest_{n}_lead7"] = lead
        cal[f"tgt_fest_{n}_post3"] = post

    fest_dates = pd.DatetimeIndex(ex.index[ex.get("fest_any", 0) == 1])

    def days_to_next(ts):
        pos = fest_dates.searchsorted(ts)
        return np.nan if pos >= len(fest_dates) else (fest_dates[pos] - ts).days

    def days_since(ts):
        pos = fest_dates.searchsorted(ts, side="right") - 1
        return np.nan if pos < 0 else (ts - fest_dates[pos]).days

    cal["tgt_days_to_fest"] = [days_to_next(d) for d in target]
    cal["tgt_days_since_fest"] = [days_since(d) for d in target]
    return cal


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"origin", "split", "commodity", "Date"} | {c for c in df.columns if c.startswith("y_")}
    return [c for c in df.columns if c not in drop]


def build_product_a(
    panel: pd.DataFrame,
    kvpi: pd.DataFrame,
    stl_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    kv = kvpi.set_index("Date")
    stl_idx = None
    if stl_df is not None and not stl_df.empty:
        stl_idx = stl_df.set_index(["commodity", "Date"])
    parts = []
    for crop, g in panel.groupby("commodity", sort=False):
        g = g.sort_values("Date").set_index("Date")
        feat = _series_features(g["input_price"])
        feat["range_day"] = g["max_n"] - g["min_n"]
        feat["range_mean_7"] = feat["range_day"].rolling(7, min_periods=3).mean()
        feat["days_since_observed"] = g["days_since_observed"]
        feat["input_filled"] = g["input_filled"].astype(int)
        feat["is_spike"] = g["is_spike"].fillna(False).astype(int)
        feat["observed_t"] = g["observed"].astype(int)
        feat["lagged_kvpi"] = kv["kvpi"].reindex(g.index)
        feat["kvpi_coverage"] = kv["coverage"].reindex(g.index)
        for c in ORIGIN_EXOG:
            if c in g.columns:
                feat[c] = g[c]
        # Add STL features if available
        if stl_idx is not None:
            for stl_col in STL_FEATURES:
                if stl_col in stl_idx.columns:
                    try:
                        vals = stl_idx.loc[crop, stl_col]
                        feat[stl_col] = vals.reindex(g.index)
                    except KeyError:
                        feat[stl_col] = np.nan
        feat["commodity"] = crop
        feat["origin"] = g.index
        y = g["y"]
        for h in range(1, HORIZON_DAYS + 1):
            feat[f"y_{h}"] = y.shift(-h)
        parts.append(feat.reset_index(drop=True))
    out = pd.concat(parts, ignore_index=True)
    out["split"] = assign_split_by_targets(out["origin"])
    out["commodity_id"] = out["commodity"].map({c: i for i, c in enumerate(FIVE_CROPS)})
    return out


def build_product_b(
    kvpi: pd.DataFrame,
    exog: pd.DataFrame,
    stl_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    k = kvpi.sort_values("Date").set_index("Date")
    raw = k["kvpi"]
    filled = raw.ffill(limit=7)
    feat = _series_features(filled)
    pub = raw.notna()
    idx = np.arange(len(pub))
    last = np.where(pub.to_numpy(), idx, np.nan)
    last = pd.Series(last).ffill().to_numpy()
    feat["days_since_observed"] = idx - last
    feat["input_filled"] = (raw.isna() & filled.notna()).astype(int)
    feat["coverage"] = k["coverage"]
    feat["stale_weight_share"] = k["stale_weight_share"]
    feat["n_crops"] = k["n_crops"]
    ex = exog.set_index("Date")
    for c in ORIGIN_EXOG:
        if c in ex.columns:
            feat[c] = ex[c].reindex(feat.index)
    # For KVPI, compute STL on the index itself
    if stl_df is None or stl_df.empty:
        from stl_decomposition import stl_decompose

        stl_kvpi = stl_decompose(raw)
        if not stl_kvpi.empty:
            for stl_col in STL_FEATURES:
                if stl_col in stl_kvpi.columns:
                    feat[stl_col] = stl_kvpi[stl_col].reindex(feat.index)
    feat["origin"] = feat.index
    for h in range(1, HORIZON_DAYS + 1):
        feat[f"y_{h}"] = raw.shift(-h)
    out = feat.reset_index(drop=True)
    out["split"] = assign_split_by_targets(out["origin"])
    return out


def leakage_checks(origin_a: pd.DataFrame, panel: pd.DataFrame) -> None:
    panel_idx = panel.set_index(["commodity", "Date"])
    sample = origin_a.dropna(subset=["lag_1"]).head(80)
    for _, row in sample.iterrows():
        try:
            today = panel_idx.loc[(row["commodity"], row["origin"]), "input_price"]
        except KeyError:
            continue
        if pd.notna(today) and abs(today - row["lag_1"]) > 1e-6:
            raise AssertionError("lag_1 is not the price on day t")
    print("  leakage check passed: lag_1 is today's price.")


def build_all(
    panel: pd.DataFrame,
    kvpi: pd.DataFrame,
    exog: pd.DataFrame,
    stl_df: pd.DataFrame | None = None,
):
    origin_a = build_product_a(panel, kvpi, stl_df)
    origin_b = build_product_b(kvpi, exog, stl_df)
    leakage_checks(origin_a, panel)
    print(f"  Product A rows {len(origin_a):,}  features {len(feature_columns(origin_a))}")
    print(f"  Product B rows {len(origin_b):,}  features {len(feature_columns(origin_b))}")
    return origin_a, origin_b
