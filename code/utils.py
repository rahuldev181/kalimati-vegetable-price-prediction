"""Small helpers: parse prices, time splits, error scores, section banners."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    RANDOM_SEED,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VALID_END,
    VALID_START,
)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("PYTHONHASHSEED", str(RANDOM_SEED))


# ── Section banner helpers ─────────────────────────────────────────────────
def banner(title: str, char: str = "=", width: int = 70) -> None:
    """Print a section banner."""
    print("\n" + char * width)
    print(f" {title}")
    print(char * width)


def section(title: str, current: int, total: int) -> None:
    """Print a numbered section header."""
    print("\n" + "-" * 50)
    print(f" [{current}/{total}] {title}...")
    print("-" * 50)


def substep(msg: str) -> None:
    """Print a sub-step message."""
    print(f"  {msg}")


def parse_rs(series: pd.Series) -> pd.Series:
    """Turn 'Rs 105.00' into 105.0."""
    cleaned = (
        series.astype(str)
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def is_kg(unit: pd.Series) -> pd.Series:
    return unit.astype(str).str.strip().str.lower().eq("kg")


def assign_split_by_targets(origin: pd.Series) -> pd.Series:
    """An origin t is train/valid/test only if ALL seven target days sit in that window."""
    origin = pd.to_datetime(origin)
    t1 = origin + pd.Timedelta(days=1)
    t7 = origin + pd.Timedelta(days=7)
    split = pd.Series("drop", index=origin.index)
    split = split.mask(t7 <= pd.Timestamp(TRAIN_END), "train")
    split = split.mask(
        (t1 >= pd.Timestamp(VALID_START)) & (t7 <= pd.Timestamp(VALID_END)), "valid"
    )
    split = split.mask(
        (t1 >= pd.Timestamp(TEST_START)) & (t7 <= pd.Timestamp(TEST_END)), "test"
    )
    return split


def date_split_label(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    out = pd.Series("other", index=d.index)
    out = out.mask((d >= TRAIN_START) & (d <= TRAIN_END), "train")
    out = out.mask((d >= VALID_START) & (d <= VALID_END), "valid")
    out = out.mask((d >= TEST_START) & (d <= TEST_END), "test")
    return out


def mae(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y[mask] - yhat[mask])))


def rmse(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[mask] - yhat[mask]) ** 2)))


def mape(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat) & (np.abs(y) > 1e-6)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100.0)


def wape(y, yhat) -> float:
    """Weighted Absolute Percentage Error."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return float("nan")
    denom = np.sum(np.abs(y[mask]))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y[mask] - yhat[mask])) / denom * 100.0)


def mase(y, yhat, y_train) -> float:
    """Mean Absolute Scaled Error. y_train is the training series for naive denominator."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() == 0:
        return float("nan")
    if len(y_train) < 8:
        return float("nan")
    naive_errors = np.abs(y_train[7:] - y_train[:-7])
    naive_errors = naive_errors[np.isfinite(naive_errors)]
    if len(naive_errors) == 0 or naive_errors.mean() == 0:
        return float("nan")
    denom = naive_errors.mean()
    return float(np.mean(np.abs(y[mask] - yhat[mask])) / denom)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    substep(f"wrote {path.name} ({len(df):,} rows)")


def write_xlsx(path: Path, sheets: dict) -> None:
    """Write one Excel workbook. Each dict key is a sheet name (max 31 chars)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            sheet = str(name)[:31]
            if isinstance(df, pd.DataFrame):
                out = df.copy()
                for col in out.columns:
                    if pd.api.types.is_datetime64_any_dtype(out[col]):
                        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
                out.to_excel(writer, sheet_name=sheet, index=False)
            else:
                pd.DataFrame(df).to_excel(writer, sheet_name=sheet, index=False)
    substep(f"wrote {path}")


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    try:
        import random

        random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass
