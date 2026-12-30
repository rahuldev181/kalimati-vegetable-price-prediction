"""Load the four CSVs, clean them, build a daily panel for the five vegetables.

Includes STL decomposition for seasonal/trend analysis.
Does not overwrite data/. Does not write extra CSVs — training reads these
functions in memory. Product B still needs the full kg price table for KVPI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CALENDAR_CSV,
    FESTIVAL_NAMES,
    FIVE_CROPS,
    FUEL_CSV,
    FUEL_DIESEL_COL,
    FUEL_PETROL_COL,
    IQR_K,
    KVPI_COVERAGE_MIN,
    KVPI_MIN_TRAIN_FRAC,
    KVPI_MIN_TRAIN_OBS,
    KVPI_STALE_DAYS,
    MAX_INPUT_FILL_DAYS,
    NON_VEGETABLE,
    PREPROCESS_DIR,
    PRICE_CSV,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VALID_END,
    VALID_START,
    WEATHER_CSV,
    WEATHER_LOCATION,
    ensure_preprocess_dirs,
)
from stl_decomposition import add_stl_features, get_stl_summary
from utils import (
    banner,
    date_split_label,
    is_kg,
    parse_rs,
    section,
    substep,
    write_xlsx,
)


def load_prices() -> pd.DataFrame:
    df = pd.read_csv(PRICE_CSV)
    df["Date"] = pd.to_datetime(df["Date"])
    df["MinPrice_n"] = parse_rs(df["MinPrice"])
    df["MaxPrice_n"] = parse_rs(df["MaxPrice"])
    df["AvgPrice_n"] = parse_rs(df["AvgPrice"])
    df["is_kg"] = is_kg(df["Unit"])

    reason = np.full(len(df), "OK", dtype=object)
    reason = np.where(~df["is_kg"], "UNIT", reason)
    reason = np.where(df["is_kg"] & df["AvgPrice_n"].isna(), "NONNUMERIC", reason)
    reason = np.where(
        df["is_kg"] & df["AvgPrice_n"].notna() & (df["AvgPrice_n"] <= 0),
        "NONPOSITIVE",
        reason,
    )
    order_bad = (
        df["is_kg"]
        & df["MinPrice_n"].notna()
        & df["AvgPrice_n"].notna()
        & df["MaxPrice_n"].notna()
        & (
            (df["MinPrice_n"] > df["AvgPrice_n"])
            | (df["AvgPrice_n"] > df["MaxPrice_n"])
        )
    )
    reason = np.where(order_bad, "ORDER_MIN_AVG_MAX", reason)
    df["reason_code"] = reason
    df["ok"] = df["reason_code"].eq("OK")
    return df


def kg_ok_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.loc[prices["ok"], ["Date", "Commodity", "AvgPrice_n"]].copy()


def _days_since_observed(observed: pd.Series) -> pd.Series:
    idx = np.arange(len(observed))
    last = np.where(observed.to_numpy(), idx, np.nan)
    last = pd.Series(last).ffill().to_numpy()
    return pd.Series(idx - last, index=observed.index)


def build_five_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per day per vegetable. Missing days stay missing (not filled as y)."""
    start, end = pd.Timestamp(TRAIN_START), pd.Timestamp(TEST_END)
    calendar = pd.date_range(start, end, freq="D")
    train_ok = (
        (prices["Date"] >= TRAIN_START)
        & (prices["Date"] <= TRAIN_END)
        & prices["ok"]
    )

    frames = []
    for crop in FIVE_CROPS:
        s = prices.loc[train_ok & prices["Commodity"].eq(crop), "AvgPrice_n"]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = float(q1 - IQR_K * iqr), float(q3 + IQR_K * iqr)

        sub = (
            prices.loc[prices["Commodity"].eq(crop)]
            .sort_values("Date")
            .drop_duplicates("Date")
            .set_index("Date")
        )
        panel = pd.DataFrame(index=calendar)
        panel.index.name = "Date"
        panel["commodity"] = crop
        panel["avg"] = sub["AvgPrice_n"]
        panel["min_n"] = sub["MinPrice_n"]
        panel["max_n"] = sub["MaxPrice_n"]
        panel["reason_code"] = sub["reason_code"]
        panel["observed"] = panel["reason_code"].eq("OK")
        panel["reason_code"] = panel["reason_code"].fillna("MISSING_DAY")
        panel["is_spike"] = panel["observed"] & ((panel["avg"] < lo) | (panel["avg"] > hi))
        panel["y"] = np.where(panel["observed"], panel["avg"], np.nan)

        inp = pd.Series(panel["y"], index=panel.index)
        filled = inp.ffill(limit=MAX_INPUT_FILL_DAYS)
        panel["input_price"] = filled
        panel["input_filled"] = inp.isna() & filled.notna()
        panel["days_since_observed"] = _days_since_observed(panel["observed"])
        panel["split_date"] = date_split_label(panel.index.to_series())
        frames.append(panel.reset_index())
    return pd.concat(frames, ignore_index=True)


def load_weather_ktm() -> pd.DataFrame:
    w = pd.read_csv(WEATHER_CSV)
    w["Date"] = pd.to_datetime(w["Date"])
    w = w.loc[w["Location"].eq(WEATHER_LOCATION)].sort_values("Date").drop_duplicates("Date")
    return w[
        [
            "Date",
            "Temp_Max",
            "Temp_Min",
            "Temp_Mean",
            "Humidity_Mean",
            "Rain_mm",
            "Precipitation_mm",
            "Temp_Range",
        ]
    ]


def load_fuel() -> pd.DataFrame:
    f = pd.read_csv(FUEL_CSV)
    f["Date"] = pd.to_datetime(f["Date"])
    f = f.sort_values("Date").drop_duplicates("Date")
    f["petrol"] = f[FUEL_PETROL_COL]
    f["diesel"] = f[FUEL_DIESEL_COL]
    chg = (f["petrol"].diff().fillna(0).ne(0)) | (f["diesel"].diff().fillna(0).ne(0))
    chg.iloc[0] = True
    last_chg = f["Date"].where(chg).ffill()
    f["fuel_age_days"] = (f["Date"] - last_chg).dt.days
    f["petrol_change_7"] = f["petrol"] - f["petrol"].shift(7)
    f["diesel_change_7"] = f["diesel"] - f["diesel"].shift(7)
    f["petrol_change_30"] = f["petrol"] - f["petrol"].shift(30)
    f["diesel_change_30"] = f["diesel"] - f["diesel"].shift(30)
    return f[
        [
            "Date",
            "petrol",
            "diesel",
            "fuel_age_days",
            "petrol_change_7",
            "diesel_change_7",
            "petrol_change_30",
            "diesel_change_30",
        ]
    ]


def load_festivals() -> pd.DataFrame:
    c = pd.read_csv(CALENDAR_CSV)
    c["Date"] = pd.to_datetime(c["Date"])
    c["festival"] = c["Festival / Holiday"].where(c["Is Festival"].astype(str).eq("Yes"))
    c.loc[~c["festival"].isin(FESTIVAL_NAMES), "festival"] = pd.NA
    c["fest_any"] = c["festival"].notna().astype(int)
    dummy = pd.get_dummies(c["festival"], prefix="fest")
    for name in FESTIVAL_NAMES:
        col = f"fest_{name}"
        if col not in dummy.columns:
            dummy[col] = 0
    dummy = dummy[[f"fest_{n}" for n in FESTIVAL_NAMES]]
    out = pd.concat([c[["Date", "fest_any"]], dummy], axis=1)
    return out.sort_values("Date").drop_duplicates("Date")


def build_exog() -> pd.DataFrame:
    cal = pd.DataFrame({"Date": pd.date_range(TRAIN_START, TEST_END, freq="D")})
    ex = (
        cal.merge(load_weather_ktm(), on="Date", how="left")
        .merge(load_fuel(), on="Date", how="left")
        .merge(load_festivals(), on="Date", how="left")
    )
    fuel_cols = [
        "petrol",
        "diesel",
        "fuel_age_days",
        "petrol_change_7",
        "diesel_change_7",
        "petrol_change_30",
        "diesel_change_30",
    ]
    ex[fuel_cols] = ex[fuel_cols].ffill()
    chg = (ex["petrol"].diff().fillna(0).ne(0)) | (ex["diesel"].diff().fillna(0).ne(0))
    chg = chg | (ex["petrol"].notna() & ex["petrol"].shift(1).isna())
    last_chg = ex["Date"].where(chg).ffill()
    ex["fuel_age_days"] = (ex["Date"] - last_chg).dt.days

    fest_cols = ["fest_any"] + [f"fest_{n}" for n in FESTIVAL_NAMES]
    ex[fest_cols] = ex[fest_cols].fillna(0).astype(int)
    ex["rain_mean_7"] = ex["Rain_mm"].rolling(7, min_periods=3).mean()
    ex["rain_mean_14"] = ex["Rain_mm"].rolling(14, min_periods=7).mean()
    ex["temp_mean_7"] = ex["Temp_Mean"].rolling(7, min_periods=3).mean()
    ex["temp_mean_14"] = ex["Temp_Mean"].rolling(14, min_periods=7).mean()
    ex["hum_mean_7"] = ex["Humidity_Mean"].rolling(7, min_periods=3).mean()
    ex["is_saturday"] = (ex["Date"].dt.dayofweek == 5).astype(int)
    ex["weekday"] = ex["Date"].dt.dayofweek
    ex["month"] = ex["Date"].dt.month
    return ex


def join_panel(panel: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
    out = panel.merge(exog, on="Date", how="left")
    if out.duplicated(["commodity", "Date"]).any():
        raise ValueError("Join created duplicate crop-dates")
    return out


def load_all():
    """Return prices, five-crop panel with weather/fuel/festivals, and exog."""
    prices = load_prices()
    panel = join_panel(build_five_panel(prices), build_exog())
    exog = build_exog()
    substep(
        "five vegetables, observed days: "
        + str(panel.groupby("commodity")["observed"].sum().to_dict())
    )
    return prices, panel, exog


def _is_vegetable(name: str) -> bool:
    return not (name in NON_VEGETABLE or str(name).startswith("Fish "))


def build_basket(kg_ok: pd.DataFrame) -> pd.DataFrame:
    train = kg_ok.loc[(kg_ok["Date"] >= TRAIN_START) & (kg_ok["Date"] <= TRAIN_END)]
    train_days = train["Date"].nunique()
    min_frac_n = int(np.ceil(KVPI_MIN_TRAIN_FRAC * train_days))
    rows = []
    for name, g in train.groupby("Commodity"):
        n = g["Date"].nunique()
        mean = g["AvgPrice_n"].mean()
        std = g["AvgPrice_n"].std(ddof=0)
        cv = (std / mean) if mean else np.nan
        veg = _is_vegetable(name)
        include = bool(veg and n >= KVPI_MIN_TRAIN_OBS and n >= min_frac_n and mean > 0)
        rows.append(
            {
                "commodity": name,
                "is_vegetable": veg,
                "train_n": int(n),
                "train_mean": float(mean) if pd.notna(mean) else np.nan,
                "train_cv": float(cv) if pd.notna(cv) else np.nan,
                "include": include,
            }
        )
    return pd.DataFrame(rows).sort_values(["include", "train_n"], ascending=[False, False])


def _weights(basket: pd.DataFrame) -> pd.DataFrame:
    b = basket.loc[basket["include"]].copy()
    if b.empty:
        raise ValueError("Empty vegetable basket — lower KVPI_MIN_TRAIN_FRAC.")
    b["w_equal"] = 1.0 / len(b)
    inv = 1.0 / b["train_cv"].clip(lower=1e-3)
    b["w_invvol"] = inv / inv.sum()
    return b


def compute_kvpi(kg_ok: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    names = members["commodity"].tolist()
    wide = (
        kg_ok.loc[kg_ok["Commodity"].isin(names)]
        .pivot_table(index="Date", columns="Commodity", values="AvgPrice_n", aggfunc="mean")
        .sort_index()
        .reindex(pd.date_range(TRAIN_START, TEST_END, freq="D"))
    )
    base = members.set_index("commodity")["train_mean"]
    w_eq = members.set_index("commodity")["w_equal"]
    w_iv = members.set_index("commodity")["w_invvol"]
    rel = wide.divide(base, axis=1) * 100.0
    rel_stale = rel.ffill(limit=KVPI_STALE_DAYS)
    present = rel_stale.notna()
    observed = rel.notna()
    stale = present & ~observed

    def wmean(w):
        num = rel_stale.where(present).mul(w, axis=1).sum(axis=1)
        den = present.mul(w, axis=1).sum(axis=1)
        return num / den.replace(0, np.nan)

    cov = present.mul(w_eq, axis=1).sum(axis=1)
    out = pd.DataFrame(
        {
            "Date": wide.index,
            "kvpi_equal": wmean(w_eq).to_numpy(),
            "kvpi_invvol": wmean(w_iv).to_numpy(),
            "coverage": cov.to_numpy(),
            "stale_weight_share": stale.mul(w_eq, axis=1).sum(axis=1).to_numpy(),
            "n_crops": present.sum(axis=1).to_numpy(),
            "basket_n": len(names),
        }
    )
    pub = out["coverage"] >= KVPI_COVERAGE_MIN
    out["kvpi"] = np.where(pub, out["kvpi_equal"], np.nan)
    out["published"] = pub
    return out


def _coverage_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for crop in FIVE_CROPS:
        g = panel.loc[panel["commodity"].eq(crop)].sort_values("Date")
        d = g.loc[g["observed"], "Date"]
        diffs = d.diff().dt.days.fillna(1)
        longest = int((diffs - 1).max()) if len(d) else 0
        for split in ("train", "valid", "test"):
            s = g.loc[g["split_date"].eq(split)]
            rows.append(
                {
                    "commodity": crop,
                    "split": split,
                    "calendar_days": int(len(s)),
                    "observed_days": int(s["observed"].sum()),
                    "coverage_pct": round(100.0 * float(s["observed"].mean()), 2) if len(s) else 0,
                    "longest_gap_days_full_series": longest,
                    "zero_avg": int((g["y"] == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> dict:
    """Create outputs/preprocessing/ Excel files. Does not train models."""
    ensure_preprocess_dirs()
    banner("PREPROCESSING PIPELINE")

    section("Load & clean price data", 1, 5)
    prices, panel, exog = load_all()

    section("Build KVPI basket & index", 2, 5)
    kg_ok = kg_ok_prices(prices)
    basket = build_basket(kg_ok)
    members = _weights(basket)
    kvpi = compute_kvpi(kg_ok, members)
    substep(f"Basket members: {len(members)}")
    substep(f"Published days: {int(kvpi['published'].sum())} / {len(kvpi)}")

    section("STL decomposition", 3, 5)
    substep("computing STL decomposition...")
    stl_df = add_stl_features(panel[["Date", "commodity", "y"]])
    stl_summary = get_stl_summary(stl_df) if not stl_df.empty else pd.DataFrame()

    section("Write Excel workbooks", 4, 5)
    notes = pd.DataFrame(
        {
            "item": [
                "Product A crops",
                "Train",
                "Valid",
                "Test",
                "Split ratio",
                "Input fill",
                "Targets",
                "Festivals",
                "Weather",
                "KVPI rule",
                "STL decomposition",
            ],
            "value": [
                ", ".join(FIVE_CROPS),
                f"{TRAIN_START} to {TRAIN_END} (10 years, ~80%)",
                f"{VALID_START} to {VALID_END} (1 year, ~8%)",
                f"{TEST_START} to {TEST_END} (1.5 years, ~12%)",
                "80/10/10 (train/valid/test)",
                f"forward-fill at most {MAX_INPUT_FILL_DAYS} days for lags only",
                "never fill y — blank days are not scored later",
                ", ".join(FESTIVAL_NAMES),
                f"{WEATHER_LOCATION} only (one row per date)",
                f"publish if coverage ≥ {KVPI_COVERAGE_MIN:.0%}",
                "STL trend/seasonal/residual features for each crop" if not stl_df.empty else "STL not available",
            ],
        }
    )

    wide = (
        panel.pivot_table(index="Date", columns="commodity", values="y", aggfunc="mean")
        .reindex(columns=FIVE_CROPS)
        .reset_index()
    )
    wide = wide.merge(
        exog[
            ["Date", "petrol", "diesel", "fest_any"]
            + [f"fest_{n}" for n in FESTIVAL_NAMES]
        ],
        on="Date",
        how="left",
    )

    sheets_01 = {
        "How_to_read": pd.DataFrame(
            {
                "sheet": ["How_to_read", "Notes", "Five_crop_coverage", "Reason_codes_all", "Reason_codes_five", "STL_summary"],
                "meaning": [
                    "This workbook is preprocessing only — no forecasts.",
                    "Locked dates, crops, festival list. 80/10/10 split.",
                    "Observed-day % for each of the five vegetables.",
                    "All 145 Kalimati names (Asparagus zeros live here).",
                    "The five Product A names only.",
                    "STL decomposition summary (trend, seasonal amplitude, residual std).",
                ],
            }
        ),
        "Notes": notes,
        "Five_crop_coverage": _coverage_table(panel),
        "Reason_codes_all": prices["reason_code"].value_counts().rename_axis("reason_code").reset_index(name="n"),
        "Reason_codes_five": prices.loc[prices["Commodity"].isin(FIVE_CROPS), "reason_code"]
        .value_counts()
        .rename_axis("reason_code")
        .reset_index(name="n"),
    }
    if not stl_summary.empty:
        sheets_01["STL_summary"] = stl_summary

    write_xlsx(PREPROCESS_DIR / "01_data_audit.xlsx", sheets_01)

    write_xlsx(
        PREPROCESS_DIR / "02_five_crops_daily.xlsx",
        {
            "Wide_daily_NPR_kg": wide,
            "Long_panel": panel[
                ["Date", "commodity", "y", "observed", "input_price", "input_filled", "reason_code", "split_date"]
            ],
        },
    )

    write_xlsx(
        PREPROCESS_DIR / "03_kvpi.xlsx",
        {
            "Basket": members,
            "Daily_index": kvpi,
            "Notes": pd.DataFrame(
                {
                    "item": ["What KVPI is", "Not", "Published days", "Last published"],
                    "value": [
                        "Vegetable-only index, base 100 = train mean of each member, equal weights.",
                        "Not the average of the five Product A forecasts.",
                        str(int(kvpi["published"].sum())),
                        (
                            str(kvpi.loc[kvpi["published"], "Date"].max().date())
                            if kvpi["published"].any()
                            else "none"
                        ),
                    ],
                }
            ),
        },
    )

    write_xlsx(PREPROCESS_DIR / "04_weather_fuel_festivals.xlsx", {"Daily": exog})

    if not stl_df.empty:
        write_xlsx(PREPROCESS_DIR / "05_stl_decomposition.xlsx", {"STL_daily": stl_df})

    section("Save pickle & JSON summary", 5, 5)
    kvpi.to_pickle(PREPROCESS_DIR / "kvpi_daily.pkl")
    panel.to_pickle(PREPROCESS_DIR / "panel_a.pkl")
    exog.to_pickle(PREPROCESS_DIR / "exog.pkl")
    if not stl_df.empty:
        stl_df.to_pickle(PREPROCESS_DIR / "stl_decomposition.pkl")

    summary = {
        "preprocessing_status": "SUCCESS",
        "output_directory": str(PREPROCESS_DIR),
        "five_crops": FIVE_CROPS,
        "split": {
            "train": [TRAIN_START, TRAIN_END],
            "valid": [VALID_START, VALID_END],
            "test": [TEST_START, TEST_END],
            "ratio": "80/10/10",
        },
        "horizon_days": 7,
        "stl_period": 365,
        "kvpi_members": len(members),
        "kvpi_published_days": int(kvpi["published"].sum()),
        "panel_rows": len(panel),
    }
    with open(PREPROCESS_DIR / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    substep(f"wrote preprocessing_summary.json")

    banner("PREPROCESSING COMPLETE")
    substep(f"All outputs saved to: {PREPROCESS_DIR}")
    return {"panel": panel, "exog": exog, "kvpi": kvpi, "members": members, "stl": stl_df}


if __name__ == "__main__":
    main()
