# Kalimati Vegetable Price Prediction

A Python-based forecasting pipeline for vegetable prices and the Kalimati Vegetable Price Index (KVPI) in Kathmandu, Nepal. The project combines historical market prices with fuel prices, weather, festival calendars, STL decomposition, XGBoost, GRU neural networks, and ensemble weighting to produce seven-day forecasts.

This repository contains both the source code and a working project snapshot: input datasets, trained model artifacts, evaluation outputs, forecast files, charts, logs, and reports.

## Project goals

The project has two related forecasting products:

1. **Kalimati Vegetable Price Index (KVPI):** builds an all-item chain-linked index from market quotations and forecasts the next seven index levels.
2. **Selected vegetable forecasts:** predicts seven daily horizons for five vegetables using pooled features and a combination of XGBoost and GRU models.

The selected vegetables are:

- `Cauli Local`
- `Cabbage(Local)`
- `Potato Red(Long)`
- `Carrot(Local)`
- `Tomato Small(Local)`

Forecast values are generated in the original price unit represented by the source data, with the vegetable pipeline using `KG` as its unit.

## Repository structure

```text
.
├── code/
│   ├── run_all.py                         # Main pipeline runner
│   ├── plot_results.py                    # Consolidated chart generation
│   ├── forecast_charts.py                 # Forecast/evaluation charts
│   ├── kvpi/
│   │   └── train_all_item_index.py        # KVPI construction and forecasting
│   ├── vegetable/
│   │   ├── vegetable_pipeline.py          # Shared preparation, training, forecast logic
│   │   ├── preprocess_data.py              # Feature-panel export
│   │   ├── train_models_single.py         # Vegetable model training entry point
│   │   ├── generate_forecast_and_report.py# Forecast entry point
│   │   └── test_pipeline.py               # Pipeline checks
│   └── modular/
│       └── run_all.py                     # Compatibility runner
├── data/                                   # Source CSV data used by the snapshot
├── models/                                 # Trained model artifacts and configurations
├── outputs/                                # Forecasts, metrics, charts, logs, and reports
├── docs/
│   ├── vegetable_pipeline.md               # Technical pipeline notes
│   ├── vegetable_requirements.txt          # Historical dependency list
│   └── source_before_unification.zip       # Earlier source snapshot
├── requirements.txt
└── .gitignore
```

## Technology stack

- Python 3.10 or newer recommended
- pandas and NumPy for data preparation
- scikit-learn and statsmodels for preprocessing and STL decomposition
- XGBoost for horizon-specific gradient-boosting regressors
- PyTorch for the GRU sequence model
- joblib for model serialization
- matplotlib and seaborn for charts
- openpyxl for Excel forecast exports

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

For a clean setup, use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick start

Run the maintained pipeline from the repository root:

```bash
python code/run_all.py
```

The runner executes the main stages in sequence:

1. vegetable preprocessing
2. KVPI index training and forecasting
3. selected-vegetable model training and forecasting
4. chart generation
5. pipeline tests

Run one stage at a time when iterating:

```bash
python code/run_all.py --only preprocess
python code/run_all.py --only index
python code/run_all.py --only vegetables
python code/run_all.py --only charts
python code/run_all.py --only test
```

The convenience option below runs the two model-training stages:

```bash
python code/run_all.py --only train
```

The scripts write stage logs to `outputs/logs/`. If a stage fails, inspect its log before rerunning it.

## Pipeline design

### 1. Data preparation

The raw Kalimati price file is parsed into dates, commodities, units, and numeric average prices. Invalid dates, non-positive prices, and unusable quotations are removed. The vegetable pipeline pivots the data into daily commodity series and forward-fills missing observations for up to seven days.

The supporting data sources are aligned by date:

- `data/kalimati_2014_today_English_cleaned.csv` — historical Kalimati market prices
- `data/Nepal_Fuel_Prices_Merged.csv` — fuel-price history and freight-related features
- `data/Weather_Final_cleaned.csv` — Kathmandu Valley weather data used by the broader feature workflow
- `data/Nepal_Calendar_Festivals_2070-2083.csv` — festival indicators and calendar effects

### 2. Feature engineering

The models use causal features derived from price history and supporting data, including:

- lagged log-price changes
- rolling means and rolling volatility
- momentum and percentage-change features
- STL trend, seasonal, and residual components
- lagged fuel-price features
- festival indicators and calendar harmonics
- weekday and annual seasonal signals

Fuel variables are lagged by one day in the vegetable pipeline so the model does not assume that same-day fuel information was available when the market price was published.

### 3. KVPI construction

The index pipeline uses 2014 average prices as its base where available. Commodities that enter later are linked to the prevailing index level at first valid observation. Available item relatives are equally weighted, with up to seven days of carry-forward, and the 2014 mean is rebased to 100.

The process also creates `outputs/kvpi/basket_audit.json`, which records the number of listed and included items and identifies items without valid quotations.

### 4. Model training

The project trains seven horizon-specific forecasts for `t+1` through `t+7`.

- **XGBoost:** separate regressors for each forecast horizon, with model depth selected through walk-forward validation.
- **GRU:** a recurrent neural network trained on normalized sequences and configured for multi-horizon output.
- **Ensemble:** combines XGBoost and GRU log-change predictions using horizon-specific weights selected from validation predictions.

The cross-validation folds use historical years 2021, 2022, and 2023. The 2024 period is used for validation, while 2025 onward is treated as the held-out test period in the included snapshot.

### 5. Evaluation

The pipeline reports model performance by split, model, commodity, and horizon. Metrics and supporting tables include:

- MAE — Mean Absolute Error
- RMSE — Root Mean Squared Error
- MAPE — Mean Absolute Percentage Error
- WAPE — Weighted Absolute Percentage Error
- MASE — Mean Absolute Scaled Error where available

Evaluation charts are written under `outputs/charts/` and `outputs/vegetables/reports/charts/`.

## Main outputs

The included snapshot contains representative outputs from a completed run:

```text
outputs/
├── kvpi/
│   ├── kvpi_7day_forecast.csv
│   ├── kvpi_7day_forecast.xlsx
│   ├── kvpi_all_items_daily.csv
│   ├── kvpi_all_items_basket.csv
│   ├── kvpi_model_metrics.csv
│   └── training_run.json
├── vegetables/
│   ├── forecast_export.csv
│   ├── forecast_v2/
│   │   ├── vegetable_7day_forecast.csv
│   │   ├── vegetable_7day_forecast.xlsx
│   │   ├── model_metrics.csv
│   │   ├── train_cv_scores.csv
│   │   └── training_run.json
│   ├── preprocessed/
│   │   ├── feature panels and cleaned tables
│   │   └── preprocessing charts
│   └── reports/
│       ├── BazaarBhau_Model_Report.md
│       ├── forecast summaries
│       ├── evaluation metrics
│       └── presentation charts
└── charts/
    ├── preprocessing charts
    ├── forecast charts
    └── evaluation charts
```

The trained artifacts are stored under `models/`, including XGBoost/joblib files, GRU/PyTorch files, ensemble weights, scalers, and JSON configurations. These artifacts allow the included forecast scripts to run without retraining, provided the matching data and Python dependencies are available.

## Re-running from fresh data

To retrain the project with new source data:

1. Replace or update the CSV files in `data/` while keeping their expected column names.
2. Review the crop names in `code/vegetable/vegetable_pipeline.py`.
3. Run preprocessing and training from the repository root.
4. Review the generated metrics and logs before using the forecast files.
5. Confirm that the latest data date and forecast origin are recorded in the generated `training_run.json` files.

The model files in this repository are a snapshot and should be regenerated when the data schema, crop list, or feature logic changes.

## Reproducibility notes

- Random seeds are set in the GRU and XGBoost workflows where applicable.
- Model outputs depend on the installed versions of PyTorch, XGBoost, pandas, NumPy, and statsmodels.
- Forecasts are sensitive to missing observations, commodity-name spelling, units, and the latest source date.
- The index methodology is affected by item availability and the seven-day carry-forward rule.
- This project is for research and analysis. Forecasts should be reviewed against current market conditions before being used for operational or financial decisions.

## Troubleshooting

### Import or dependency errors

Activate the virtual environment and reinstall the declared requirements:

```bash
python -m pip install --upgrade -r requirements.txt
```

### Missing commodity errors

Check that the commodity names in the raw CSV match the names listed in `CROPS` inside `code/vegetable/vegetable_pipeline.py`.

### Empty validation fold or unavailable features

Check the date range and completeness of the input CSV files. The pipeline requires enough historical observations for the configured lookback, seven-day horizon, rolling windows, and validation periods.

### Stale or incompatible models

Delete or move the relevant files under `models/` and rerun the appropriate training stage. Do not use an old model artifact after changing the feature schema without retraining.

## License and data usage

No separate software license is declared in the uploaded project. Before redistributing the included market, weather, fuel, or festival data, verify the terms under which each dataset was obtained. Add a project license and dataset citations before publishing a public release.

## Technical documentation

For the shorter pipeline-specific notes, see [`docs/vegetable_pipeline.md`](docs/vegetable_pipeline.md). The generated model report is available at [`outputs/vegetables/reports/BazaarBhau_Model_Report.md`](outputs/vegetables/reports/BazaarBhau_Model_Report.md).
