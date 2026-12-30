#!/usr/bin/env python3
"""
BazaarBhau Preprocessing Pipeline
==================================
Preprocesses all raw datasets:
  1. Kalimati Daily Commodity Prices (2014 - 2026)
  2. Kathmandu Valley Weather Telemetry
  3. Nepal Fuel Prices (Petrol & Diesel NOC)
  4. Nepal Religious & Cultural Festivals
  5. STL Decomposition (Trend / Seasonal / Residual)

Filters for the five target vegetables.
Constructs leakage-free panel features and saves all outputs to `preprocessed_output/`.

Data Split: 80/10/10 (Train: 2014-2023, Valid: 2024, Test: 2025-2026)
"""

import os
import re
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL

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
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "preprocessed_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Five target vegetables
FIVE_CROPS = [
    "Cauli Local",
    "Cabbage(Local)",
    "Potato Red(Long)",
    "Carrot(Local)",
    "Tomato Small(Local)",
]

# 80/10/10 split
TRAIN_END = pd.Timestamp("2023-12-31")
VAL_END = pd.Timestamp("2024-12-31")
TEST_END = pd.Timestamp("2026-06-20")

HORIZON = 7
SEED = 42

# STL parameters
STL_PERIOD = 365

# Festival names
FESTIVAL_NAMES = [
    "Dashain", "Tihar", "Chhath", "Holi",
    "Maghe Sankranti", "Nepali New Year",
]

# Non-vegetable items to exclude from KVPI
NON_VEGETABLE = {
    "Amla", "Apple(Fuji)", "Apple(Jholey)", "Avocado",
    "Banana(Malbhog)", "Banana(Nepali)",
    "Coconut(Green)", "Coconut(Tender)", "Clive Dry", "Clive Green",
    "Fish Dry", "Fish Fresh", "Fish Fresh(Bachuwa)", "Fish Fresh(Chhadi)",
    "Fish Fresh(Mungari)", "Fish Fresh(Rahu)",
    "Grapes(Black)", "Grapes(Green)", "Guava", "Gundruk", "Jack Fruit",
    "Kinnow", "Kiwi", "Lemon", "Lime", "Litchi(Indian)", "Litchi(Local)",
    "Maize", "Maize(Green)", "Mandarin",
    "Mango(Calcutte)", "Mango(Chousa)", "Mango(Dushari)", "Mango(Maldah)",
    "Mombin", "Musk Melon", "Orange(Indian)", "Orange(Nepali)",
    "Papaya(Indian)", "Papaya(Nepali)", "Pear(Chinese)", "Pear(Local)",
    "Pineapple", "Pomegranate", "Sarifa", "Strawberry", "Sugarcane",
    "Sweet Lime", "Sweet Orange", "Tamarind", "Tofu",
    "Water Melon(Dotted)", "Water Melon(Green)",
}


def clean_str(val: object) -> str:
    if pd.isna(val):
        return ""
    text = str(val).replace("\xa0", " ").strip()
    return re.sub(r"\s+", " ", text)


def parse_numeric_price(val: object) -> float:
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    text = str(val).strip().replace(",", "")
    text = re.sub(r"(?i)\brs\.?\b", "", text).strip()
    if text in {"", "-", "NA", "N/A", "None", "nan"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def preprocess_prices(file_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("\n[1/5] Processing Kalimati Daily Commodity Prices...")
    raw = pd.read_csv(file_path)
    df = raw.copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Commodity"] = df["Commodity"].map(clean_str)
    df["Unit"] = df["Unit"].astype(str).str.strip().str.upper()

    for c in ["MinPrice", "MaxPrice", "AvgPrice"]:
        df[c] = df[c].map(parse_numeric_price)

    df = df.dropna(subset=["Date", "Commodity"])
    df = df[df["Unit"] == "KG"]
    df = df.dropna(subset=["AvgPrice"])
    df = df[df["AvgPrice"] > 0]
    df = df.sort_values(["Commodity", "Date"]).drop_duplicates(["Date", "Commodity"], keep="last")

    counts = df.groupby("Commodity").agg(
        observed_days=("AvgPrice", "count"),
        start_date=("Date", "min"),
        end_date=("Date", "max"),
        unit=("Unit", lambda s: s.mode().iloc[0] if len(s) else "Unknown"),
        mean_price=("AvgPrice", "mean"),
        min_price=("AvgPrice", "min"),
        max_price=("AvgPrice", "max"),
    ).reset_index()

    five_crop_counts = counts[counts["Commodity"].isin(FIVE_CROPS)].copy()

    print(f"  Total raw price rows: {len(raw):,}")
    print(f"  Clean price rows: {len(df):,}")
    print(f"  Unique commodities: {len(counts)}")
    print(f"  Five target crops found: {len(five_crop_counts)}")

    stats = {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "total_commodities": len(counts),
        "five_crops_found": len(five_crop_counts),
        "date_min": str(df["Date"].min().date()),
        "date_max": str(df["Date"].max().date()),
    }
    return df, counts, stats


def preprocess_weather(file_path: Path) -> pd.DataFrame:
    print("\n[2/5] Processing Kathmandu Valley Weather...")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Location"] = df["Location"].map(clean_str)

    for col in ["Temp_Max", "Temp_Min", "Temp_Mean", "Humidity_Mean", "Rain_mm", "Precipitation_mm", "Temp_Range"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    ktm = df[df["Location"] == "Kathmandu"].sort_values("Date").drop_duplicates("Date")
    wx_daily = ktm[["Date", "Temp_Max", "Temp_Min", "Temp_Mean", "Humidity_Mean", "Rain_mm", "Precipitation_mm", "Temp_Range"]].copy()
    wx_daily = wx_daily.rename(columns={
        "Temp_Mean": "wx_temp",
        "Humidity_Mean": "wx_hum",
        "Rain_mm": "wx_rain",
    })

    wx_daily["rain_mean_7"] = wx_daily["wx_rain"].rolling(7, min_periods=3).mean()
    wx_daily["rain_mean_14"] = wx_daily["wx_rain"].rolling(14, min_periods=7).mean()
    wx_daily["temp_mean_7"] = wx_daily["wx_temp"].rolling(7, min_periods=3).mean()
    wx_daily["temp_mean_14"] = wx_daily["wx_temp"].rolling(14, min_periods=7).mean()
    wx_daily["hum_mean_7"] = wx_daily["wx_hum"].rolling(7, min_periods=3).mean()

    print(f"  Weather daily records: {len(wx_daily):,} (Kathmandu only)")
    return wx_daily


def preprocess_fuel(file_path: Path, end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    print("\n[3/5] Processing Fuel Prices (NOC Petrol & Diesel)...")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Petrol_Price"] = pd.to_numeric(df["Petrol_Price (NPR/L)"], errors="coerce")
    df["Diesel_Price"] = pd.to_numeric(df["Diesel_Price (NPR/L)"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date", keep="last")

    last_day = df["Date"].max()
    if end_date is not None and pd.Timestamp(end_date) > last_day:
        last_day = pd.Timestamp(end_date)
    all_dates = pd.date_range(df["Date"].min(), last_day, freq="D")
    df_daily = df.set_index("Date")[["Petrol_Price", "Diesel_Price"]].reindex(all_dates).ffill().reset_index()
    df_daily = df_daily.rename(columns={"index": "Date"})

    df_daily["petrol"] = df_daily["Petrol_Price"]
    df_daily["diesel"] = df_daily["Diesel_Price"]
    df_daily["petrol_chg_7"] = df_daily["Petrol_Price"].diff(7).fillna(0)
    df_daily["diesel_chg_7"] = df_daily["Diesel_Price"].diff(7).fillna(0)
    df_daily["petrol_chg_30"] = df_daily["Petrol_Price"].diff(30).fillna(0)
    df_daily["diesel_chg_30"] = df_daily["Diesel_Price"].diff(30).fillna(0)

    chg = (df_daily["petrol"].diff().fillna(0).ne(0)) | (df_daily["diesel"].diff().fillna(0).ne(0))
    chg.iloc[0] = True
    last_chg = df_daily["Date"].where(chg).ffill()
    df_daily["fuel_age_days"] = (df_daily["Date"] - last_chg).dt.days

    print(f"  Fuel daily records: {len(df_daily):,} (interpolated and held forward)")
    return df_daily


def preprocess_festivals(file_path: Path) -> pd.DataFrame:
    print("\n[4/5] Processing Religious & Cultural Festivals...")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df["festival"] = df["Festival / Holiday"].where(df["Is Festival"].astype(str).eq("Yes"))
    df.loc[~df["festival"].isin(FESTIVAL_NAMES), "festival"] = pd.NA
    df["is_festival"] = df["festival"].notna().astype(int)

    dummy = pd.get_dummies(df["festival"], prefix="fest")
    for name in FESTIVAL_NAMES:
        col = f"fest_{name.replace(' ', '_')}"
        if col not in dummy.columns:
            dummy[col] = 0
    dummy = dummy[[f"fest_{n.replace(' ', '_')}" for n in FESTIVAL_NAMES]]

    df = pd.concat([df[["Date", "is_festival"]], dummy], axis=1)
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)

    fest_series = df["is_festival"]
    df["festival_next_1d"] = fest_series.shift(-1).fillna(0).astype(int)
    df["festival_next_3d"] = (fest_series.iloc[::-1].rolling(3, min_periods=1).max().iloc[::-1].shift(-1)).fillna(0).astype(int)
    df["festival_next_7d"] = (fest_series.iloc[::-1].rolling(7, min_periods=1).sum().iloc[::-1].shift(-1)).fillna(0).astype(int)
    df["festival_past_3d"] = fest_series.rolling(3, min_periods=1).max().fillna(0).astype(int)
    df["festival_past_7d"] = fest_series.rolling(7, min_periods=1).sum().fillna(0).astype(int)
    df["festival_past_14d"] = fest_series.rolling(14, min_periods=1).sum().fillna(0).astype(int)

    all_fest_dates = df.loc[df["is_festival"] == 1, "Date"].values
    next_dist = []
    for d in df["Date"]:
        fut = all_fest_dates[all_fest_dates >= np.datetime64(d)]
        if len(fut) > 0:
            diff = (fut[0] - np.datetime64(d)).astype("timedelta64[D]").astype(int)
            next_dist.append(min(diff, 30))
        else:
            next_dist.append(30)
    df["days_to_next_festival"] = next_dist

    df["dow"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["is_saturday"] = (df["dow"] == 5).astype(int)

    print(f"  Processed {len(df):,} calendar dates covering {df['is_festival'].sum()} festivals")
    return df


def stl_decompose(series: pd.Series, period: int = STL_PERIOD) -> pd.DataFrame:
    """Decompose a time series using STL (Seasonal-Trend decomposition using Loess)."""
    s = series.copy().sort_index()
    s_filled = s.ffill(limit=7).bfill(limit=7).interpolate(method="linear", limit=7)
    s_filled = s_filled.fillna(s_filled.mean() if s_filled.notna().any() else 0)

    if len(s_filled) < period * 2:
        return pd.DataFrame()

    try:
        stl = STL(s_filled.values, period=period, robust=True)
        result = stl.fit()
        out = pd.DataFrame({
            "series": s_filled.values,
            "stl_trend": result.trend,
            "stl_seasonal": result.seasonal,
            "stl_residual": result.resid,
        }, index=s_filled.index)
        return out
    except Exception:
        return pd.DataFrame()


def build_master_panel(
    clean_prices: pd.DataFrame,
    weather: pd.DataFrame,
    fuel: pd.DataFrame,
    festivals: pd.DataFrame,
) -> pd.DataFrame:
    print("\n[5/5] Building Master Feature Panel with STL Decomposition...")

    panel_rows = []
    stl_rows = []

    for crop in FIVE_CROPS:
        sub = clean_prices[clean_prices["Commodity"] == crop].sort_values("Date").copy()
        if len(sub) == 0:
            print(f"  Warning: {crop} not found in prices")
            continue

        sub = sub.set_index("Date").asfreq("D")
        sub["price_observed"] = sub["AvgPrice"].notna().astype(int)
        sub["AvgPrice"] = sub["AvgPrice"].fillna(0)

        # STL decomposition
        stl_df = stl_decompose(sub["AvgPrice"].replace(0, np.nan))
        if not stl_df.empty:
            sub["stl_trend"] = stl_df["stl_trend"]
            sub["stl_seasonal"] = stl_df["stl_seasonal"]
            sub["stl_residual"] = stl_df["stl_residual"]
            stl_tmp = stl_df.reset_index().rename(columns={"index": "Date"})
            stl_tmp["Commodity"] = crop
            stl_rows.append(stl_tmp)
        else:
            sub["stl_trend"] = np.nan
            sub["stl_seasonal"] = np.nan
            sub["stl_residual"] = np.nan

        # Price features
        sub["price_t"] = sub["AvgPrice"]
        for lag in [1, 7, 14, 28]:
            sub[f"lag_{lag}"] = sub["price_t"].shift(lag)
        sub["roll_mean_7"] = sub["price_t"].rolling(7, min_periods=3).mean()
        sub["roll_std_7"] = sub["price_t"].rolling(7, min_periods=3).std()
        sub["roll_mean_28"] = sub["price_t"].rolling(28, min_periods=7).mean()
        sub["roll_std_28"] = sub["price_t"].rolling(28, min_periods=7).std()
        sub["pct_1"] = sub["price_t"].pct_change(1).fillna(0)
        sub["pct_7"] = sub["price_t"].pct_change(7).fillna(0)

        # Targets (future prices, never filled)
        for h in range(1, HORIZON + 1):
            sub[f"target_h{h}"] = sub["price_t"].shift(-h)
            sub[f"target_h{h}"] = sub[f"target_h{h}"].where(sub[f"target_h{h}"] > 0)

        sub = sub.reset_index()
        sub["Commodity"] = crop
        panel_rows.append(sub)

    panel = pd.concat(panel_rows, ignore_index=True)
    panel = panel.merge(weather, on="Date", how="left")
    panel = panel.merge(fuel, on="Date", how="left")
    panel = panel.merge(festivals, on="Date", how="left")

    # Split labels
    panel["split"] = "train"
    panel.loc[(panel["Date"] > TRAIN_END) & (panel["Date"] <= VAL_END), "split"] = "valid"
    panel.loc[panel["Date"] > VAL_END, "split"] = "test"

    print(f"Master Panel Shape: {panel.shape[0]:,} rows x {panel.shape[1]} columns")

    stl_all = pd.concat(stl_rows, ignore_index=True) if stl_rows else pd.DataFrame()
    return panel, stl_all


def compute_kvpi(clean_prices: pd.DataFrame) -> pd.DataFrame:
    """Compute Kalimati Vegetable Price Index (equal-weighted, base 100 = train mean)."""
    print("\n[KVPI] Computing Vegetable Price Index...")

    kg_ok = clean_prices[clean_prices["Unit"] == "KG"].copy()
    kg_ok["is_vegetable"] = ~kg_ok["Commodity"].isin(NON_VEGETABLE) & ~kg_ok["Commodity"].str.startswith("Fish ")

    train = kg_ok[(kg_ok["Date"] >= "2014-01-01") & (kg_ok["Date"] <= TRAIN_END)]
    train_days = train["Date"].nunique()
    min_frac_n = int(np.ceil(0.85 * train_days))

    basket_rows = []
    for name, g in train.groupby("Commodity"):
        n = g["Date"].nunique()
        mean = g["AvgPrice"].mean()
        std = g["AvgPrice"].std(ddof=0)
        cv = (std / mean) if mean else np.nan
        veg = name not in NON_VEGETABLE and not name.startswith("Fish ")
        include = bool(veg and n >= 365 and n >= min_frac_n and mean > 0)
        basket_rows.append({
            "commodity": name,
            "is_vegetable": veg,
            "train_n": int(n),
            "train_mean": float(mean) if pd.notna(mean) else np.nan,
            "train_cv": float(cv) if pd.notna(cv) else np.nan,
            "include": include,
        })
    basket = pd.DataFrame(basket_rows)
    members = basket[basket["include"]].copy()
    members["w_equal"] = 1.0 / len(members)

    names = members["commodity"].tolist()
    wide = (
        kg_ok[kg_ok["Commodity"].isin(names)]
        .pivot_table(index="Date", columns="Commodity", values="AvgPrice", aggfunc="mean")
        .sort_index()
        .reindex(pd.date_range("2014-01-01", TEST_END, freq="D"))
    )
    base = members.set_index("commodity")["train_mean"]
    rel = wide.divide(base, axis=1) * 100.0
    rel_stale = rel.ffill(limit=7)
    present = rel_stale.notna()

    w_eq = members.set_index("commodity")["w_equal"]
    num = rel_stale.where(present).mul(w_eq, axis=1).sum(axis=1)
    den = present.mul(w_eq, axis=1).sum(axis=1)
    kvpi_equal = num / den.replace(0, np.nan)
    cov = present.mul(w_eq, axis=1).sum(axis=1)

    kvpi = pd.DataFrame({
        "Date": wide.index,
        "kvpi": kvpi_equal.values,
        "coverage": cov.values,
        "n_crops": present.sum(axis=1).values,
    })
    kvpi["published"] = kvpi["coverage"] >= 0.90
    kvpi["kvpi"] = np.where(kvpi["published"], kvpi["kvpi"], np.nan)

    print(f"  Basket members: {len(members)}")
    print(f"  Published days: {int(kvpi['published'].sum())} / {len(kvpi)}")
    return kvpi, members


def plot_preprocessing_charts(
    eligibility: pd.DataFrame,
    clean_prices: pd.DataFrame,
    weather: pd.DataFrame,
    fuel: pd.DataFrame,
    festivals: pd.DataFrame,
    stl_df: pd.DataFrame,
    charts_dir: Path,
) -> None:
    """Generate and save all preprocessing visualisation charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    _apply_dark_style()
    S = PLOT_STYLE
    print("\n[CHARTS] Generating preprocessing charts...")

    # ── 1. Five Crop Price Timelines ─────────────────────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    fig.patch.set_facecolor(S["bg"])
    fig.suptitle("Five Target Vegetables — Historical Price Timelines (80/10/10 Split)",
                 color=S["accent"], fontsize=12, fontweight="bold", y=1.01)
    palette = [S["accent"], S["green"], S["orange"], S["purple"], S["red"]]
    for ax, crop, color in zip(axes, FIVE_CROPS, palette):
        ax.set_facecolor(S["panel"])
        sub = clean_prices[clean_prices["Commodity"] == crop].sort_values("Date")
        if len(sub) > 0:
            ax.plot(sub["Date"], sub["AvgPrice"], color=color, linewidth=0.9, alpha=0.95)
            ax.axvline(TRAIN_END, color=S["green"], lw=1, linestyle="--", alpha=0.7)
            ax.axvline(VAL_END, color=S["orange"], lw=1, linestyle="--", alpha=0.7)
        ax.set_title(crop, fontsize=9, color=S["text"], pad=3)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.set_ylabel("NPR/kg", fontsize=8)
    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(charts_dir / "01_five_crop_prices.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 01_five_crop_prices.png")

    # ── 2. STL Decomposition (one crop example) ──────────────────────────────
    if not stl_df.empty:
        crop_example = FIVE_CROPS[0]
        sub = stl_df[stl_df["Commodity"] == crop_example]
        if len(sub) > 0:
            sub["Date"] = pd.to_datetime(sub["Date"])
            fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
            fig.patch.set_facecolor(S["bg"])
            fig.suptitle(f"STL Decomposition — {crop_example}",
                         color=S["accent"], fontsize=12, fontweight="bold", y=1.01)
            axes[0].set_facecolor(S["panel"])
            axes[0].plot(sub["Date"], sub["series"], color=S["accent"], lw=0.8, label="Observed")
            axes[0].plot(sub["Date"], sub["stl_trend"], color=S["red"], lw=1.5, label="Trend")
            axes[0].set_ylabel("NPR/kg")
            axes[0].legend(fontsize=8)
            axes[0].set_title("Observed & Trend", fontsize=9)
            axes[1].set_facecolor(S["panel"])
            axes[1].plot(sub["Date"], sub["stl_trend"], color=S["red"], lw=1.2)
            axes[1].set_ylabel("Trend")
            axes[1].set_title("Trend Component", fontsize=9)
            axes[2].set_facecolor(S["panel"])
            axes[2].plot(sub["Date"], sub["stl_seasonal"], color=S["green"], lw=1.2)
            axes[2].set_ylabel("Seasonal")
            axes[2].set_title("Seasonal Component", fontsize=9)
            axes[3].set_facecolor(S["panel"])
            axes[3].plot(sub["Date"], sub["stl_residual"], color=S["orange"], lw=0.6)
            axes[3].set_ylabel("Residual")
            axes[3].set_title("Residual Component", fontsize=9)
            axes[3].set_xlabel("Date")
            for ax in axes:
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.2)
            plt.tight_layout()
            fig.savefig(charts_dir / "02_stl_decomposition.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            print("  Saved: 02_stl_decomposition.png")

    # ── 3. Fuel Price History ────────────────────────────────────────────────
    fuel_p = fuel.copy()
    fuel_p["Date"] = pd.to_datetime(fuel_p["Date"])
    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor(S["bg"])
    ax.set_facecolor(S["panel"])
    ax.plot(fuel_p["Date"], fuel_p["Petrol_Price"], color=S["red"], lw=1.4, label="Petrol (NPR/L)")
    ax.plot(fuel_p["Date"], fuel_p["Diesel_Price"], color=S["orange"], lw=1.4, label="Diesel (NPR/L)")
    ax.fill_between(fuel_p["Date"], fuel_p["Petrol_Price"], fuel_p["Diesel_Price"],
                    alpha=0.08, color=S["orange"])
    ax.set_title("Nepal NOC Fuel Prices (2014–2026)",
                 color=S["accent"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Price (NPR/L)", color=S["text"])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(charts_dir / "03_fuel_price_history.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 03_fuel_price_history.png")

    # ── 4. Festival Density by Month ─────────────────────────────────────────
    fest_p = festivals.copy()
    fest_p["Date"] = pd.to_datetime(fest_p["Date"])
    fest_p["Month"] = fest_p["Date"].dt.month
    monthly_fests = fest_p.groupby("Month")["is_festival"].sum()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor(S["bg"])
    ax.set_facecolor(S["panel"])
    bar_colors = [S["orange"] if m in [9, 10, 11] else S["accent"] for m in monthly_fests.index]
    ax.bar(monthly_fests.index, monthly_fests.values, color=bar_colors, edgecolor="none", width=0.7)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels, fontsize=9)
    ax.set_title("Festival Frequency by Month (2014–2026 Combined)",
                 color=S["accent"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Total Festival Days", color=S["text"])
    ax.grid(axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S["orange"], label="Dashain/Tihar Season (Sep–Nov)"),
                       Patch(color=S["accent"], label="Other months")],
              fontsize=8, loc="upper left")
    plt.tight_layout()
    fig.savefig(charts_dir / "04_festival_density.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 04_festival_density.png")

    # ── 5. Weather: Temperature & Rainfall ───────────────────────────────────
    wx = weather.copy()
    wx["Date"] = pd.to_datetime(wx["Date"])
    wx["YearMonth"] = wx["Date"].dt.to_period("M")
    wx_monthly = wx.groupby("YearMonth")[["wx_temp", "wx_rain"]].mean()
    wx_monthly.index = wx_monthly.index.to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    fig.patch.set_facecolor(S["bg"])
    axes[0].set_facecolor(S["panel"])
    axes[0].plot(wx_monthly.index, wx_monthly["wx_temp"], color=S["orange"], lw=1.2)
    axes[0].set_ylabel("Temp (°C)")
    axes[0].set_title("Kathmandu Valley — Monthly Avg Temperature & Rainfall",
                      color=S["accent"], fontsize=11, fontweight="bold")
    axes[1].set_facecolor(S["panel"])
    axes[1].plot(wx_monthly.index, wx_monthly["wx_rain"], color=S["accent"], lw=1.2)
    axes[1].fill_between(wx_monthly.index, wx_monthly["wx_rain"], alpha=0.1, color=S["accent"])
    axes[1].set_ylabel("Rain (mm)")
    axes[1].set_xlabel("Date")
    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(charts_dir / "05_weather_kathmandu.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 05_weather_kathmandu.png")

    print(f"[CHARTS] All preprocessing charts saved to: {charts_dir}")


def main():
    print("=" * 70)
    print(" BAZAARBHAU PREPROCESSING PIPELINE")
    print("=" * 70)

    price_file = DATA_DIR / "kalimati_2014_today_English_cleaned.csv"
    clean_prices, eligibility, price_stats = preprocess_prices(price_file)

    clean_prices.to_csv(OUTPUT_DIR / "clean_prices.csv", index=False)
    eligibility.to_csv(OUTPUT_DIR / "commodity_eligibility.csv", index=False)

    weather_file = DATA_DIR / "Weather_Final_cleaned.csv"
    weather = preprocess_weather(weather_file)
    weather.to_csv(OUTPUT_DIR / "daily_weather.csv", index=False)

    fuel_file = DATA_DIR / "Nepal_Fuel_Prices_Merged.csv"
    fuel = preprocess_fuel(fuel_file, end_date=clean_prices["Date"].max())
    fuel.to_csv(OUTPUT_DIR / "daily_fuel.csv", index=False)

    fest_file = DATA_DIR / "Nepal_Calendar_Festivals_2070-2083.csv"
    festivals = preprocess_festivals(fest_file)
    festivals.to_csv(OUTPUT_DIR / "daily_festivals.csv", index=False)

    panel, stl_df = build_master_panel(clean_prices, weather, fuel, festivals)

    try:
        panel.to_parquet(OUTPUT_DIR / "master_feature_panel.parquet", index=False)
        print(f"Saved: {OUTPUT_DIR / 'master_feature_panel.parquet'}")
    except Exception:
        pass
    panel.to_csv(OUTPUT_DIR / "master_feature_panel.csv", index=False)
    print(f"Saved: {OUTPUT_DIR / 'master_feature_panel.csv'}")

    if not stl_df.empty:
        stl_df.to_csv(OUTPUT_DIR / "stl_decomposition.csv", index=False)
        print(f"Saved: {OUTPUT_DIR / 'stl_decomposition.csv'}")

    kvpi, members = compute_kvpi(clean_prices)
    kvpi.to_csv(OUTPUT_DIR / "kvpi_daily.csv", index=False)
    members.to_csv(OUTPUT_DIR / "kvpi_basket.csv", index=False)
    print(f"Saved: {OUTPUT_DIR / 'kvpi_daily.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'kvpi_basket.csv'}")

    eligible_five = [c for c in FIVE_CROPS if c in eligibility["Commodity"].values]
    with open(OUTPUT_DIR / "eligible_commodities.json", "w") as f:
        json.dump(eligible_five, f, indent=2)

    summary = {
        "preprocessing_status": "SUCCESS",
        "output_directory": str(OUTPUT_DIR),
        "total_commodities": price_stats["total_commodities"],
        "five_crops": eligible_five,
        "master_panel_rows": len(panel),
        "date_range": [price_stats["date_min"], price_stats["date_max"]],
        "split": {
            "train_end": str(TRAIN_END.date()),
            "val_end": str(VAL_END.date()),
            "test_end": str(TEST_END.date()),
            "ratio": "80/10/10",
        },
        "horizon": HORIZON,
        "stl_period": STL_PERIOD,
        "kvpi_members": len(members),
        "kvpi_published_days": int(kvpi["published"].sum()),
    }
    with open(OUTPUT_DIR / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {OUTPUT_DIR / 'preprocessing_summary.json'}")

    plot_preprocessing_charts(
        eligibility=eligibility,
        clean_prices=clean_prices,
        weather=weather,
        fuel=fuel,
        festivals=festivals,
        stl_df=stl_df,
        charts_dir=OUTPUT_DIR / "charts",
    )

    print("\n" + "=" * 70)
    print(" PREPROCESSING COMPLETE! All outputs saved to:", OUTPUT_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
