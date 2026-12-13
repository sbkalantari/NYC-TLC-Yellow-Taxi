# Phase 3 — Daily Yellow Taxi Demand Forecasting (January–April 2026)

## Executive summary

## Data provenance and verification status

**Important reproducibility note:** the committed daily aggregation is a derived input table, not the original NYC TLC Parquet source files. The January–April monthly totals and model metrics in this report should be treated as provisional until the daily counts are independently regenerated from the official monthly Yellow Taxi Parquet files and compared date-by-date. The source Parquet files were not included in this repository, and this report does not claim that those raw files were independently re-downloaded and audited during publication. In particular, unusually low daily counts should be checked against the source before interpreting them as genuine demand changes. The script's structural checks (120 unique consecutive dates, non-null and non-negative counts) do not establish source-data authenticity or completeness.

The forecasting analysis uses 120 consecutive daily pickup-count observations from January 1 through April 30, 2026. The daily series has 120 unique consecutive dates and contains no null or negative counts. Five out-of-window dates in the first export were excluded before modelling. Two notably low daily totals (January 25: 44,858; February 23: 26,039) remain flagged for source-level review; their cause is not established by this aggregation.

The chronological protocol is:
- **Training:** January 15–February 28 (45 supervised observations; the first 14 days initialize lag features).
- **Validation:** March 1–31 (31 observations), used to select Random Forest hyperparameters.
- **Locked test:** April 1–30 (30 observations), used for final comparison.

Predictions are **one-step-ahead**: the actual counts from preceding days are available when producing each day's lag features. This is not a multi-day-ahead forecast.

## Data audit

| Month | Days | Total trips | Daily minimum | Daily maximum |
|---|---:|---:|---:|---:|
| 2026-01 | 31 | 3,724,894 | 44,858 | 153,101 |
| 2026-02 | 28 | 3,399,866 | 26,039 | 154,672 |
| 2026-03 | 31 | 3,952,443 | 101,370 | 161,051 |
| 2026-04 | 30 | 3,831,230 | 99,708 | 161,081 |

April mean daily demand was 127,708, compared with 123,080 over the reference period January 15–March 31, a descriptive change of +3.76%. This is a temporal-shift indicator, not a causal explanation.

## Models and test results

Baselines are previous-day naive and seven-day seasonal naive. Ridge regression is the linear model; Random Forest is the non-linear ensemble. Random Forest hyperparameters were selected using March validation MAE only; April was not used for tuning.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Seasonal naive (7 days) | 7,750.50 | 9,220.82 | 0.560 |
| Random Forest | 7,859.92 | 10,137.23 | 0.469 |
| Ridge | 10,521.86 | 13,113.18 | 0.111 |
| Naive (previous day) | 11,697.17 | 14,871.01 | -0.143 |

The best April test MAE was achieved by **Seasonal naive (7 days)**. Random Forest achieved MAE 7,860 and RMSE 10,137. The seasonal naive baseline achieved MAE 7,751 and slightly outperformed the ensemble on MAE. Therefore, the more complex model does not demonstrate a clear improvement over the strongest simple baseline.

The Random Forest configuration selected on March validation was `max_depth=2`, `min_samples_leaf=6`, with 400 trees and random seed 42. The benchmark was recomputed from the corrected 120-day daily series generated from the four supplied monthly Parquet files.

## Uncertainty and large-error interpretation

The exploratory bootstrap 95% interval for Random Forest test MAE is 5,686–10,235 trips/day. It resamples the 30 April absolute errors and should be interpreted cautiously because it does not account for all temporal dependence or month-to-month variation.

Large daily errors may arise around abrupt demand changes, unusual weather, holidays, operational disruptions, or data anomalies. The daily-count-only dataset does not contain covariates to attribute errors to specific causes.

## Extended analyses

1. **Temporal shift:** April mean daily demand is +3.76% versus the January 15–March 31 reference mean.
2. **Day-type evaluation:** weekday/weekend subgroup metrics are in `outputs/phase3/subgroup_evaluation.csv`.
3. **Uncertainty:** a day-level bootstrap interval is in `outputs/phase3/test_uncertainty.csv`.

## Reproducibility

From the repository root:

```bash
python -m pip install pandas numpy scikit-learn
python src/phase3/forecasting.py
```

Input: `outputs/tables/daily_demand_2026_jan_apr.csv`.

The script validates 120 consecutive dates and non-negative, non-null daily counts. It trains on January–February, selects hyperparameters on March, then fits through March and evaluates on April.

## Limitations

- Four months are stronger evidence than a single month, but are insufficient to establish annual seasonality or long-term generalization.
- There is only one held-out test month (30 days). Rolling-origin tests across additional months would strengthen conclusions.
- The target is citywide daily trip count, not individual trip duration, fare, or zone-level demand.
- Forecasting is one-step-ahead and assumes prior-day actual counts are available.
- Daily aggregation hides within-day and zone-level variation.
- Forecast errors do not imply fraud or misconduct.

## Deliverables

- Reproducible code: `src/phase3/forecasting.py`
- Hyperparameter search: `outputs/phase3/validation_hyperparameter_search.csv`
- Benchmark and predictions: `outputs/phase3/test_benchmark.csv`, `test_predictions.csv`
- Temporal shift, subgroup, uncertainty, and monthly audit tables under `outputs/phase3/`
- Daily series: `outputs/tables/daily_demand_2026_jan_apr.csv`
