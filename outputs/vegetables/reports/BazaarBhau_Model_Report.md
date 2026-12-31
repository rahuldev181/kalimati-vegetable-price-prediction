# BazaarBhau: Multi-Horizon Vegetable Price Prediction System
## Comprehensive Model & Operations Report

### Executive Summary
- **Target Market**: Kalimati Fruits and Vegetables Market Development Board, Kathmandu, Nepal.
- **Scope**: Direct 7-day multi-horizon forecasting (t+1 to t+7) across 5 commodities.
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

| Horizon | Model | Test MAE (NPR) | Test RMSE (NPR) | Test WAPE (%) |
| :-----: | :---- | :-------------: | :-------------: | :-----------: |
| Day +1 | **XGBoost** | 3.16 | 6.02 | 6.69% |
| Day +1 | **GRU** | 4.00 | 7.27 | 8.46% |
| Day +1 | **Ensemble** | 3.51 | 6.40 | 7.43% |
| Day +2 | **XGBoost** | 4.62 | 7.86 | 9.78% |
| Day +2 | **GRU** | 5.73 | 9.41 | 12.13% |
| Day +2 | **Ensemble** | 4.93 | 8.07 | 10.44% |
| Day +3 | **XGBoost** | 5.55 | 9.12 | 11.75% |
| Day +3 | **GRU** | 6.84 | 10.80 | 14.49% |
| Day +3 | **Ensemble** | 5.95 | 9.33 | 12.60% |
| Day +4 | **XGBoost** | 6.39 | 10.19 | 13.53% |
| Day +4 | **GRU** | 7.81 | 11.94 | 16.53% |
| Day +4 | **Ensemble** | 6.82 | 10.37 | 14.44% |
| Day +5 | **XGBoost** | 7.06 | 10.93 | 14.95% |
| Day +5 | **GRU** | 8.44 | 12.72 | 17.84% |
| Day +5 | **Ensemble** | 7.43 | 11.03 | 15.70% |
| Day +6 | **XGBoost** | 7.50 | 11.41 | 15.86% |
| Day +6 | **GRU** | 8.87 | 13.30 | 18.72% |
| Day +6 | **Ensemble** | 7.92 | 11.62 | 16.72% |
| Day +7 | **XGBoost** | 7.92 | 12.02 | 16.75% |
| Day +7 | **GRU** | 9.20 | 13.73 | 19.41% |
| Day +7 | **Ensemble** | 8.41 | 12.24 | 17.73% |

---
### Operational Folders
- **Preprocessed Data**: `preprocessed_output/`
- **XGBoost Artifacts**: `models/xgboost/`
- **GRU Artifacts**: `models/gru/`
- **Ensemble Artifacts**: `models/ensemble/`
- **Evaluation Reports**: `reports/`
