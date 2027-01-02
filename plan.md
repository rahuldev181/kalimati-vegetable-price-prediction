# Vegetable Price Prediction Implementation Plan

## Scope

Create a maintainable, research-quality Python codebase in the project root.
The implementation will use five main source files and no project execution. Original
datasets and existing projects will remain unchanged.

## Workspace Findings

- The canonical combined Kalimati source is
  `Bazaarbhau-main-stg/Bazaarbhau-main/data/raw/vegetables.csv`.
- It contains `Date`, `Commodity`, `Unit`, `MinPrice`, `MaxPrice`, and `AvgPrice`.
- The five project vegetables are Potato Red(Long), Cauli Local, Cabbage(Local),
  Brinjal Long, and Carrot(Local).
- The combined source starts on 2016-01-01, although the requested study period is
  2015-01-01 through 2025-12-31.
- Existing missing runs are short (largest run in the main targets is six days).
- The source has no exact target-vegetable conflicts or target zero/negative prices
  in the audit snapshot.

## Files

1. `config.yaml`: canonical paths, five vegetables, split ratios, features, STL,
   scaling, models, metrics, and output locations.
2. `code/data_preprocessing.py`: loading, schema validation, audit tables, missing
   calendar construction, observed/model-price separation, duplicate handling,
   configurable imputation, IQR/robust/rolling outlier flags, training-only scaling,
   chronological split metadata, and preprocessing outputs.
3. `code/feature_engineering.py`: causal temporal, lag, rolling, momentum, STL,
   cross-vegetable, missingness, and external festival/fuel features, plus
   training-only feature selection utilities.
4. `code/model_training.py`: baseline, GRU, direct-horizon XGBoost, and temporal
   stacking classes. Training is implemented but never executed by setup.
5. `code/evaluation_visualization.py`: metrics, horizon/vegetable tables,
   heatmaps, test charts, feature charts, residual charts, and report helpers.
6. `code/forecasting.py`: artifact loading and reusable seven-day prediction
   interface that requires saved models and preprocessing objects.
7. `README.md` and `requirements.txt`: usage, structure, dependency, and limitation
   documentation.

## Implementation Rules

- Use `pathlib`, type hints, logging, dataclasses, classes, and reusable functions.
- Imports must not execute preprocessing, training, visualization, or forecasting.
- Original CSV files are read-only.
- Targets remain observed values; imputed values are inputs only.
- Scalers, feature transformations, and STL fit information use training history.
- Chronological 80/10/10 split ratios are configurable.
- Forecast origins and seven-day windows must stay inside one split period.
- Stacking meta-training accepts temporally valid out-of-fold predictions only.
- No scripts or tests will be run during this code-writing task.
