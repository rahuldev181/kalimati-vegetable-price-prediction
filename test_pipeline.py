#!/usr/bin/env python3
"""
Test Suite for BazaarBhau Forecasting Pipeline
Verifies:
  1. Preprocessing outputs exist and have correct schema
  2. STL decomposition features are present
  3. Train/Valid/Test splits are correct (80/10/10)
  4. Target alignment (target_h1 = next day's price)
  5. Feature columns synchronization between training and inference
  6. Model artifacts are saved correctly
"""

import os
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PREPROCESSED_DIR = BASE_DIR / "preprocessed_output"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


class TestBazaarBhauPipeline(unittest.TestCase):

    def test_01_preprocessing_outputs_exist(self):
        """Verify all preprocessing output files exist."""
        required_files = [
            "clean_prices.csv",
            "master_feature_panel.csv",
            "daily_weather.csv",
            "daily_fuel.csv",
            "daily_festivals.csv",
            "kvpi_daily.csv",
            "eligible_commodities.json",
            "preprocessing_summary.json",
        ]
        for f in required_files:
            path = PREPROCESSED_DIR / f
            self.assertTrue(path.exists(), f"{f} must exist in preprocessed_output/")

    def test_02_master_panel_schema(self):
        """Verify master panel has all required feature columns."""
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file, nrows=1000)

        required_cols = [
            "Date", "Commodity", "price_t",
            "lag_1", "lag_7", "lag_14", "lag_28",
            "stl_trend", "stl_seasonal", "stl_residual",
            "petrol", "diesel",
            "wx_temp", "wx_rain", "wx_hum",
            "is_festival", "festival_next_1d", "festival_next_7d",
            "target_h1", "target_h7",
            "split",
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Column {col} must exist in master panel")

    def test_03_stl_features_present(self):
        """Verify STL decomposition features are not all NaN."""
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file)

        self.assertFalse(df["stl_trend"].isna().all(), "stl_trend must not be entirely NaN")
        self.assertFalse(df["stl_seasonal"].isna().all(), "stl_seasonal must not be entirely NaN")
        self.assertFalse(df["stl_residual"].isna().all(), "stl_residual must not be entirely NaN")

    def test_04_split_ratios(self):
        """Verify 80/10/10 train/valid/test split."""
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file)
        df["Date"] = pd.to_datetime(df["Date"])

        train_end = pd.Timestamp("2023-12-31")
        val_end = pd.Timestamp("2024-12-31")

        train_count = (df["Date"] <= train_end).sum()
        val_count = ((df["Date"] > train_end) & (df["Date"] <= val_end)).sum()
        test_count = (df["Date"] > val_end).sum()
        total = len(df)

        train_pct = train_count / total * 100
        val_pct = val_count / total * 100
        test_pct = test_count / total * 100

        print(f"\n  Split ratios: Train={train_pct:.1f}% Valid={val_pct:.1f}% Test={test_pct:.1f}%")
        self.assertGreater(train_pct, 70, "Train should be ~80%")
        self.assertLess(train_pct, 90, "Train should be ~80%")
        self.assertGreater(val_pct, 5, "Valid should be ~10%")
        self.assertLess(val_pct, 20, "Valid should be ~10%")
        self.assertGreater(test_pct, 5, "Test should be ~10%")
        self.assertLess(test_pct, 20, "Test should be ~10%")

    def test_05_target_alignment(self):
        """Verify target_h1 equals the NEXT calendar day's price_t."""
        panel_file = PREPROCESSED_DIR / "master_feature_panel.csv"
        df = pd.read_csv(panel_file)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Commodity", "Date"])

        comm = df["Commodity"].iloc[0]
        one = df[df["Commodity"] == comm].set_index("Date")
        nxt = one["price_t"].reindex(one.index + pd.Timedelta(days=1)).values
        ok = ~np.isnan(nxt) & one["target_h1"].notna().values
        if ok.sum() > 0:
            np.testing.assert_allclose(
                one["target_h1"].values[ok], nxt[ok], rtol=1e-5,
                err_msg="target_h1 must equal next day's price_t"
            )

    def test_06_model_artifacts_exist(self):
        """Verify model artifacts are saved after training."""
        xgb_dir = MODELS_DIR / "xgboost"
        gru_dir = MODELS_DIR / "gru"
        ens_dir = MODELS_DIR / "ensemble"

        # Check XGBoost models (may not exist if training hasn't run)
        if xgb_dir.exists():
            xgb_files = list(xgb_dir.glob("xgb_horizon_*.joblib"))
            print(f"\n  XGBoost models found: {len(xgb_files)}")

        if gru_dir.exists():
            self.assertTrue((gru_dir / "gru_model.pt").exists() or (gru_dir / "gru_config.json").exists(),
                          "GRU model artifacts should exist")

        if ens_dir.exists():
            ens_files = list(ens_dir.glob("ridge_horizon_*.joblib"))
            print(f"  Ensemble models found: {len(ens_files)}")

    def test_07_feature_cols_sync(self):
        """Verify FEATURE_COLS is synchronized between training and inference."""
        try:
            from train_models import FEATURE_COLS as train_features
            from generate_forecast_and_report import FEATURE_COLS as infer_features
            self.assertEqual(train_features, infer_features,
                           "FEATURE_COLS must be identical between training and inference")
        except ImportError:
            self.skipTest("train_models or generate_forecast_and_report not importable")

    def test_08_kvpi_computed(self):
        """Verify KVPI was computed with published days."""
        kvpi_file = PREPROCESSED_DIR / "kvpi_daily.csv"
        if kvpi_file.exists():
            kvpi = pd.read_csv(kvpi_file)
            self.assertIn("kvpi", kvpi.columns)
            self.assertIn("coverage", kvpi.columns)
            self.assertIn("published", kvpi.columns)
            published_days = int(kvpi["published"].sum())
            print(f"\n  KVPI published days: {published_days} / {len(kvpi)}")
            self.assertGreater(published_days, 0, "KVPI should have some published days")

    def test_09_reports_exist(self):
        """Verify reports were generated after training."""
        if REPORTS_DIR.exists():
            metrics_file = REPORTS_DIR / "metrics_by_horizon.csv"
            if metrics_file.exists():
                metrics = pd.read_csv(metrics_file)
                self.assertIn("model", metrics.columns)
                self.assertIn("horizon", metrics.columns)
                self.assertIn("split", metrics.columns)
                self.assertIn("MAE", metrics.columns)
                self.assertIn("RMSE", metrics.columns)
                self.assertIn("WAPE_pct", metrics.columns)
                splits = metrics["split"].unique()
                print(f"\n  Metrics splits found: {list(splits)}")
                self.assertIn("Train", splits)
                self.assertIn("Validation", splits)
                self.assertIn("Test", splits)


if __name__ == "__main__":
    unittest.main()
