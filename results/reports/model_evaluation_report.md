# Model Evaluation Report

This report contains generated metrics only. It contains no fabricated results.

## Model Comparison

| model              |     MAE |     RMSE |    MAPE |   sMAPE |    WAPE |       R2 |
|:-------------------|--------:|---------:|--------:|--------:|--------:|---------:|
| GRU                | 6.51697 |  9.89571 | 15.3535 | 13.8822 | 13.0733 | 0.893819 |
| Naive (last price) | 6.16272 | 10.268   | 13.298  | 12.72   | 12.3627 | 0.885679 |
| Stacking           | 6.21125 |  9.88922 | 14.1273 | 13.0858 | 12.46   | 0.893958 |
| XGBoost            | 6.12177 |  9.70859 | 13.9991 | 13.0303 | 12.2805 | 0.897797 |