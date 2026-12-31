# Kalimati Vegetable Price Prediction

A Python forecasting project for vegetable prices and the Kalimati Vegetable Price Index (KVPI) in Kathmandu, Nepal. The pipeline builds daily market-price features, trains multi-horizon XGBoost and GRU models, combines their predictions with horizon-specific weights, and exports seven-day forecasts.

This repository contains the latest uploaded project snapshot, including source code, input data, trained model artifacts, forecast files, evaluation charts, and execution logs.

## What this project provides

### Kalimati Vegetable Price Index

The KVPI workflow builds an all-item price index from Kalimati market quotations. It uses 2014 average prices as a fixed base, links later-entering items at the prevailing index level, carries quotations forward for up to seven days, and rebases the 2014 mean to 100.

The latest snapshot includes 145 listed and included items, with no items excluded for missing valid quotations.

### Selected vegetable forecasting

The vegetable workflow produces seven daily horizons for:

- `Cauli Local`
- `Cabbage(Local)`
- `Potato Red(Long)`
- `Carrot(Local)`
- `Tomato Small(Local)`

The latest included training run uses data through **2026-06-20**, walk-forward cross-validation folds for **2021, 2022, and 2023**, 2024 validation, and 2025 onward as the held-out test period.

## Repository structure

```text
.
├── code/
│   ├── run_all.py                         # Main pipeline runner
│   ├── plot_results.py                    # Result and evaluation charts
│   ├── forecast_charts.py                 # Forecast visualizations
│   ├── kvpi/
│   │   └── train_all_item_index.py        # KVPI construction and forecasting
│   ├── vegetable/
│   │   ├── vegetable_pipeline.py          # Shared preparation and modeling logic
│   │   ├── preprocess_data.py              # Feature-panel export
│   │   ├── train_models_single.py         # Vegetable training entry point
│   │   ├── generate_forecast_and_report.py# Forecast entry point
│   │   └── test_pipeline.py               # Artifact validation tests
│   └── modular/
│       └── run_all.py                     # Compatibility runner
├── data/
│   ├── kalimati_2014_today_English_cleaned.csv
│   ├── Nepal_Fuel_Prices_Merged.csv
│   └── Nepal_Calendar_Festivals_2070-2083.csv
├── models/
│   ├── kvpi/                              # KVPI XGBoost and GRU artifacts
│   └── vegetables/forecast_v2/             # Vegetable XGBoost and GRU artifacts
├── outputs/
│   ├── charts/                             # Evaluation and forecast charts
│   ├── kvpi/                               # Index forecasts, metrics, and metadata
│   ├── logs/                               # Stage logs
│   └── vegetables/forecast_v2/             # Vegetable features, metrics, and forecasts
├── requirements.txt
├── README.md
└── .gitignore
```

## Technology stack

- Python 3.10 or newer recommended
- pandas and NumPy for data loading and feature engineering
- scikit-learn and statsmodels for preprocessing and time-series features
- XGBoost for horizon-specific regression models
- PyTorch for GRU sequence models
- joblib for model serialization
- matplotlib and seaborn for charts
- openpyxl for Excel forecast exports

## Installation

Create an isolated environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The declared dependencies are:

```text
pandas>=2.0
numpy>=1.24
xgboost>=2.0
torch>=2.0
joblib>=1.3
openpyxl>=3.1
matplotlib>=3.7
seaborn>=0.13
scikit-learn>=1.3
statsmodels>=0.14
```

## Running the pipeline

Run the maintained pipeline from the repository root:

```bash
python code/run_all.py
```

The full runner executes preprocessing, KVPI training, selected-vegetable training and forecasting, chart generation, and tests. Individual stages can be run while developing:

```bash
python code/run_all.py --only preprocess
python code/run_all.py --only index
python code/run_all.py --only vegetables
python code/run_all.py --only forecast
python code/run_all.py --only charts
python code/run_all.py --only test
```

To run the two model-training stages together:

```bash
python code/run_all.py --only train
```

Logs are written to `outputs/logs/`. The runner streams each stage to the terminal and records the same output in its stage-specific log file.

## Pipeline workflow

### 1. Market-price preparation

The price data is cleaned by parsing dates, normalizing commodity names and units, converting average prices to numeric values, removing invalid quotations, and creating daily commodity series. Missing observations can be carried forward for up to seven days where the pipeline allows it.

The supporting datasets are:

- `kalimati_2014_today_English_cleaned.csv` — historical Kalimati market prices
- `Nepal_Fuel_Prices_Merged.csv` — fuel-price history used as a supporting market feature
- `Nepal_Calendar_Festivals_2070-2083.csv` — festival indicators and calendar features

### 2. Feature engineering

The models use causal features derived from price history and supporting data:

- lagged log-price changes
- rolling means and rolling standard deviations
- short- and long-window momentum
- weekday features
- annual sine/cosine calendar features
- one-day-lagged fuel-price values
- festival indicators
- crop identifiers for pooled vegetable modeling

The vegetable model targets log price changes for horizons `t+1` through `t+7`. Predictions are converted back to price levels for the exported forecast files.

### 3. XGBoost model

Seven XGBoost regressors are trained, one for each forecast horizon. The selected tree depth is chosen from walk-forward validation candidates. The latest vegetable training metadata records a selected depth of `2`.

### 4. GRU model

The GRU model receives normalized recent price sequences and predicts multiple future log changes. Training uses deterministic seeds and validation-based early stopping where configured. The latest vegetable model was trained for 13 selected epochs.

### 5. Ensemble prediction

XGBoost and GRU predictions are combined using a separate weight for each forecast horizon. The latest vegetable run selected the following XGBoost weights:

```text
horizon 1: 0.45
horizon 2: 0.45
horizon 3: 0.45
horizon 4: 0.50
horizon 5: 0.60
horizon 6: 0.65
horizon 7: 0.70
```

The KVPI workflow uses its own horizon-specific weights, which are recorded in `outputs/kvpi/training_run.json`.

## Outputs

### KVPI outputs

`outputs/kvpi/` contains:

- `kvpi_7day_forecast.csv` and `.xlsx` — seven-day index forecasts
- `kvpi_all_items_daily.csv` — daily calculated index and coverage
- `kvpi_all_items_basket.csv` — item base-price and entry information
- `kvpi_model_metrics.csv` — validation and test metrics
- `train_cv_scores.csv` — cross-validation scores
- `basket_audit.json` — included/excluded item audit
- `training_run.json` — run metadata and reproducibility details

### Vegetable outputs

`outputs/vegetables/forecast_v2/` contains:

- `vegetable_7day_forecast.csv` and `.xlsx` — forecasts for the five selected vegetables
- `feature_panel.csv` — prepared feature data
- `model_metrics.csv` — metrics by split, model, commodity, and horizon
- `train_cv_scores.csv` — walk-forward validation scores
- `training_run.json` — data date, feature list, selected model settings, and ensemble weights

### Charts and logs

- `outputs/charts/` contains index history, coverage, forecast, and evaluation charts.
- `outputs/logs/` contains preprocessing, index, vegetable, chart, and test logs.

## Validation and evaluation

The project evaluates forecast performance with the following metrics where applicable:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **MAPE:** Mean Absolute Percentage Error
- **WAPE:** Weighted Absolute Percentage Error
- **MASE:** Mean Absolute Scaled Error

The included artifact test suite checks that:

- all index basket items are valid
- the 2014 index base-year mean equals 100
- index forecasts contain seven valid horizons
- all five vegetable series contain seven valid horizons
- forecast dates match their horizon offsets
- required model files exist
- forbidden weather features are not present in the vegetable training metadata

Run the checks with:

```bash
python code/vegetable/test_pipeline.py
```

## Updating the data and retraining

1. Replace the relevant CSV files under `data/` while preserving the expected column names.
2. Confirm the crop names in `code/vegetable/vegetable_pipeline.py` match the new data.
3. Run the preprocessing stage.
4. Run the index and vegetable training stages.
5. Review generated metrics, charts, and `training_run.json` metadata.
6. Use the new forecast files only after checking the latest source date and model logs.

The checked-in model files are a snapshot. Retrain them whenever the input data, feature schema, crop list, or model code changes.

## Reproducibility and limitations

- Forecast quality depends on the completeness and consistency of the market-price history.
- Commodity-name spelling and unit changes can affect eligibility and model inputs.
- The KVPI can change when item availability changes because the index uses available item relatives and a seven-day carry-forward rule.
- Results can vary slightly across library versions and hardware environments.
- This is a research and analysis project, not financial or operational advice. Review forecasts against current market conditions before making decisions.

## Data and licensing note

No separate software license is declared in the uploaded project. Before redistributing the included market, fuel, or festival data, verify the terms under which each dataset was obtained. Add appropriate dataset citations and a project license before making a public release.
