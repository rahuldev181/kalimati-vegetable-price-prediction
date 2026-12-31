# Nepal Vegetable Price Forecasting

7-day multi-horizon forecasting of vegetable prices at Kalimati Market, Kathmandu, Nepal.
Uses XGBoost, GRU, and ensemble stacking with STL decomposition features.

## Two Implementations

This repository contains two versions:

### 1. Modular Pipeline (`code/`)
Clean, modular structure with separate files for each stage.

```
code/
├── config.py              # Settings, split dates, model params, dark theme
├── utils.py               # Error metrics, section banners, helpers
├── stl_decomposition.py   # STL trend/seasonal/residual analysis
├── preprocessing.py       # Data loading, KVPI, STL integration
├── features.py            # Feature engineering with STL features
├── train_models.py        # XGBoost + GRU + 3 ensembles
├── charts.py              # Dark-themed presentation charts
└── run_all.py             # Pipeline runner
```

**Run:**
```bash
python code/run_all.py
```

### 2. Single-File Pipeline (root)
BazaarBhau-style single comprehensive scripts with dark charts, section banners, and numbered outputs.

| File | Purpose |
|------|---------|
| `preprocess_data.py` | Preprocessing with STL, dark charts, JSON configs |
| `train_models_single.py` | XGBoost + GRU + Ensemble training |
| `generate_forecast_and_report.py` | Live forecast generation |
| `test_pipeline.py` | Test suite |

**Run:**
```bash
python preprocess_data.py
python train_models_single.py
python generate_forecast_and_report.py
python test_pipeline.py
```

## Data Split (80/10/10)

| Split | Dates | % |
|-------|-------|---|
| Train | 2014-01-01 to 2023-12-31 | ~80% |
| Validation | 2024-01-01 to 2024-12-31 | ~10% |
| Test | 2025-01-01 to 2026-06-20 | ~10% |

## Models

1. **XGBoost**: 7 horizon-specific models (t+1 to t+7)
2. **GRU**: Shared sequence model with commodity embeddings
3. **Ensembles** (3 variants):
   - `ensemble_equal`: 50/50 weight
   - `ensemble_invmae`: inverse-MAE weighted
   - `ensemble_opt`: Optuna-optimized weight (grid search)

## Features

- Price history & momentum (lags, rolling stats, pct changes)
- **STL decomposition** (trend, seasonal, residual)
- Fuel prices & freight exposure
- Kathmandu Valley weather
- Festival dynamics (upcoming + post-festival effects)
- Cyclical calendar harmonics (sin/cos)

## Error Metrics

All metrics computed for **Train, Validation, AND Test** splits:

- **MAE**: Mean Absolute Error (NPR)
- **RMSE**: Root Mean Squared Error (NPR)
- **MAPE**: Mean Absolute Percentage Error (%)
- **WAPE**: Weighted Absolute Percentage Error (%)
- **MASE**: Mean Absolute Scaled Error (< 1 means better than naive)

## Chart Style

All charts use a dark theme (GitHub dark):
- Background: `#0D1117`
- Panel: `#161B22`
- Accent: `#58A6FF` (blue)
- Success: `#3FB950` (green)
- Warning: `#E3B341` (orange)
- Error: `#F85149` (red)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Put your CSV files in data/ folder:
#    - kalimati_2014_today_English_cleaned.csv
#    - Weather_Final_cleaned.csv
#    - Nepal_Fuel_Prices_Merged.csv
#    - Nepal_Calendar_Festivals_2070-2083.csv

# 3. Run modular pipeline
python code/run_all.py

# OR run single-file pipeline
python preprocess_data.py
python train_models_single.py
python generate_forecast_and_report.py
```

## Outputs

```
outputs/ (modular) or preprocessed_output/ + models/ + reports/ (single-file)
├── preprocessing/ or preprocessed_output/
├── product_a_five_vegetables/ or models/xgboost/
├── product_b_kvpi/ or models/gru/
├── models/ (JSON configs)
├── reports/ (Markdown reports)
└── presentation_charts/ or reports/charts/
```

## References

- STL-ATTLSTM: Vegetable Price Forecasting Using STL and Attention Mechanism-Based LSTM (MDPI Agriculture 2020)
- Kalimati Vegetable Price Index Forecasting with a Momentum Corrected Online Stacking Ensemble (arXiv 2605.30720)
- Analyzing Behavior of Agricultural Commodities in Kalimati Tarkari Market (ICICSET 2025)
