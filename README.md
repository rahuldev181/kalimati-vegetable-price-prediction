# Kalimati Vegetable Price Prediction

A reproducible, research-oriented pipeline for forecasting daily wholesale prices at Kalimati Market in Kathmandu, Nepal. The project combines causal feature engineering, a GRU sequence model, XGBoost, and a temporal Ridge stacking model to generate seven-day forecasts for five vegetables.

## Forecast targets

The configured commodities are:

- Potato Red(Long)
- Cauli Local
- Cabbage(Local)
- Brinjal Long
- Carrot(Local)

The supplied data covers Kalimati market prices from 2014-01-01 through 2026-06-20, together with Nepal fuel prices and a festival calendar. The default training configuration uses a chronological 80/10/10 train-validation-test split and preserves time order throughout feature construction and evaluation.

## What the pipeline does

1. Loads and validates the raw market, fuel-price, and festival-calendar data.
2. Builds complete daily observations and handles missing dates without using future information.
3. Creates lag, rolling, calendar, fuel-price, festival, and cross-vegetable features.
4. Trains three complementary models:
   - a GRU sequence model for recent temporal patterns;
   - XGBoost for nonlinear tabular relationships;
   - a temporally validated Ridge stacker for combining model predictions.
5. Evaluates the models with MAE, RMSE, MAPE, sMAPE, WAPE, and R².
6. Produces seven-day recursive forecasts and saves tables, charts, reports, metadata, and trained model artifacts.

## Repository structure

```text
.
├── pipeline.py                 # Main train/predict command-line entry point
├── config.yaml                 # Dataset, feature, split, model, and output settings
├── requirements.txt             # Python dependencies
├── plan.md                      # Implementation and validation plan
├── code/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation_visualization.py
│   └── forecasting.py
├── tests/
│   └── test_pipeline.py         # Synthetic-data end-to-end self-check
├── data/raw/                    # Supplied source datasets
├── artifacts/                   # Trained models and training metadata
└── results/                     # Generated predictions, metrics, charts, and reports
```

## Installation

Python 3.11 or a newer supported Python version is recommended. The dependency range includes TensorFlow 2.20–2.22, which is compatible with current Kaggle notebook runtimes. Create an isolated environment and install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate` instead.

## Usage

Run the complete training and evaluation workflow:

```bash
python pipeline.py train
```

Generate the latest seven-day forecast using the saved artifacts:

```bash
python pipeline.py predict
```

To use a different configuration file:

```bash
python pipeline.py train --config path/to/config.yaml
python pipeline.py predict --config path/to/config.yaml
```

The main output location is controlled by `output_root` in `config.yaml` and defaults to `results/`. Model files and training metadata are stored under `artifacts/`.

## Testing

The included self-check creates a temporary synthetic project, verifies that feature construction does not leak future information, checks missing-value handling, trains reduced-size models, reloads the artifacts, and validates a seven-day forecast:

```bash
python tests/test_pipeline.py
```

For a lightweight syntax check:

```bash
python -m compileall -q code tests pipeline.py
```

## Configuration and editing guidance

Project behavior is intentionally configuration-driven. Edit `config.yaml` to change dataset paths, target vegetables, forecast horizon, split ratios, sequence length, model hyperparameters, feature groups, or output directories. Keep chronological ordering intact when changing the split configuration, and avoid adding features that use information unavailable at forecast time.

The raw datasets supplied with this repository are retained under `data/raw/`. If replacing them with another source, preserve the expected date, commodity, unit, and price fields or update the preprocessing code and configuration together.

## Reproducibility and limitations

The project is designed for offline research and demonstration. Forecast quality depends on the coverage and consistency of the supplied market data, fuel prices, and festival calendar. The saved models in `artifacts/` correspond to the included data and configuration; retrain them after changing the source data or important settings. Forecasts should be treated as analytical estimates rather than guaranteed market prices.

## License

No license has been specified for this repository. Add an appropriate license before distributing or reusing the project publicly.
