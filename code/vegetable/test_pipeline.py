"""Checks for the maintained forecast artifacts."""
from pathlib import Path
import unittest
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
class PipelineTests(unittest.TestCase):
    def test_index_basket(self):
        audit=json.loads((ROOT/"outputs/kvpi/basket_audit.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(audit["listed_items"],audit["included_items"])
        self.assertEqual(audit["items_without_valid_quotes"],[])
    def test_index_base_year(self):
        d=pd.read_csv(ROOT/"outputs/kvpi/kvpi_all_items_daily.csv",parse_dates=["Date"])
        self.assertAlmostEqual(d.loc[d.Date.dt.year.eq(2014),"index"].mean(),100.0,places=6)
        self.assertTrue(np.isfinite(d["index"]).all())
        self.assertTrue(d["index"].gt(0).all())
    def test_index_forecast(self):
        d=pd.read_csv(ROOT/"outputs/kvpi/kvpi_7day_forecast.csv")
        self.assertEqual(list(d.Horizon),list(range(1,8)))
        self.assertTrue(np.isfinite(d[["XGBoost","GRU","Ensemble"]]).all().all())
    def test_vegetable_forecasts(self):
        d=pd.read_csv(ROOT/"outputs/vegetables/forecast_v2/vegetable_7day_forecast.csv")
        self.assertEqual(d.Commodity.nunique(),5)
        self.assertTrue(d.groupby("Commodity").Horizon.apply(lambda s:sorted(s)==list(range(1,8))).all())
        self.assertTrue(np.isfinite(d[["XGBoost","GRU","Ensemble"]]).all().all())
        self.assertTrue((d[["XGBoost","GRU","Ensemble"]]>0).all().all())
        self.assertTrue((pd.to_datetime(d.ForecastDate)-pd.to_datetime(d.OriginDate)).dt.days.eq(d.Horizon).all())
    def test_no_weather_features(self):
        run=json.loads((ROOT/"outputs/vegetables/forecast_v2/training_run.json").read_text(encoding="utf-8-sig"))
        forbidden=("weather","temp_mean","humidity","rain_mm")
        self.assertFalse(any(term in col.lower() for col in run["features"] for term in forbidden))
    def test_models_exist(self):
        for folder in ("models/kvpi","models/vegetables/forecast_v2"):
            for file in ("xgboost.joblib","gru.pt"):
                self.assertGreater((ROOT/folder/file).stat().st_size,0)
if __name__=="__main__":
    unittest.main()


