# PROJECT CARD — NYC TLC Yellow Taxi

## Final phase

The final report is `outputs/reports/final_report_fa.pdf`. Phase 5 evaluates held-out zones, a Manhattan transfer scenario, historical undercount stress, feature ablation and uncertainty. The four monthly files were reconciled with the committed daily series across all 120 dates. Zone tests use observed prior history and are not cold-start tests. See `README_PHASE5.md` and `VIDEO_DEFENSE_GUIDE_FA.md`. Final tag `phase-5-final`.

## Project overview

This project studies NYC Yellow Taxi trip records through three phases: exploratory data analysis, trip-level machine learning, and daily demand forecasting.

## Data scope

- Phases 1–2: March 2026 Yellow Taxi trip records; unit of analysis is an individual trip.
- Phase 3: daily citywide pickup counts from January 1 through April 30, 2026 (120 consecutive dates), aggregated by the calendar date of `tpep_pickup_datetime`.
- Geographic context: NYC TLC Taxi Zone Shapefile and Taxi Zone Lookup Table.
- Raw monthly Parquet files are intentionally excluded from Git. Download them from the official NYC TLC data page and place them under `data/raw/`.

## Phase 1 — Data understanding and exploratory analysis

- Data structure, missingness, duplicates, and data-quality assessment
- Descriptive statistics and distribution analysis
- Hourly, weekday, and daily demand patterns
- Pickup/drop-off zone and origin-destination analysis
- Naive and seasonal-naive forecasting baselines

## Phase 2 — Feature engineering and machine learning

- Temporal, cyclical, and data-quality features
- K-Means clustering and PCA
- Cluster profiling and spatial analysis
- Stability checks across samples/seeds
- Isolation Forest anomaly detection

Key results:
- Feature engineering produced 45 columns.
- `payment_type_zero` and `missing_profile` each flagged 945,748 rows, with zero mismatches.
- Six PCA components explained approximately 95.79% of variance.
- The selected two-cluster K-Means solution had silhouette score approximately 0.250 (limited/moderate separation).
- Isolation Forest flagged 3,000 observations in a 150,000-row sample at 2% contamination. These are statistical anomalies, not confirmed fraud.

## Phase 3 — Daily demand forecasting and evaluation

- Target: number of Yellow Taxi pickups per calendar day across NYC.
- Observation period: 2026-01-01 to 2026-04-30 (120 daily observations).
- Feature warm-up: first 14 days.
- Training: 2026-01-15 to 2026-02-28.
- Validation: 2026-03-01 to 2026-03-31.
- Locked test: 2026-04-01 to 2026-04-30.
- Forecast horizon: one-step-ahead; prior observed daily counts are available for lag features.
- Models: previous-day naive, 7-day seasonal naive, Ridge, and Random Forest.
- Hyperparameters are selected on validation MAE only; April is not used for tuning.

April test results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| 7-day seasonal naive | 7,750.50 | 9,220.82 | 0.560 |
| Random Forest | 7,859.92 | 10,137.23 | 0.469 |
| Ridge | 10,521.86 | 13,113.18 | 0.111 |
| Previous-day naive | 11,697.17 | 14,871.01 | -0.143 |

The strongest simple baseline slightly outperformed Random Forest on the locked April MAE. The ensemble therefore does not demonstrate a clear improvement over the best baseline.

Data audit totals: January 3,724,894; February 3,399,866; March 3,952,443; April 3,831,230 trips. Two unusually low daily counts (January 25: 44,858; February 23: 26,039) remain flagged. They are not silently removed and their causes are not established by the daily aggregation.

## Reproducibility

- Phase 3 code: `src/phase3/forecasting.py`
- Phase 3 notebook: `notebooks/phase3_forecasting.ipynb`
- Configuration: `configs/phase3_config.json`
- Reports: `outputs/reports/`
- Metrics, predictions, audit, subgroup and uncertainty tables: `outputs/phase3/`
- Daily series: `outputs/tables/daily_demand_2026_jan_apr.csv`
- AI disclosure: `AI_USAGE.md`

Run Phase 3 from the repository root:

```bash
python -m pip install -r requirements.txt
python src/phase3/forecasting.py
```

To rebuild the daily series from raw monthly Parquet files, use `src/phase3/build_daily_series.py` after placing the four files in `data/raw/`.

## Limitations

- Only four months are available; annual seasonality and long-term generalization cannot be established.
- The final test contains one month (30 days).
- The analysis is citywide and daily; it does not forecast individual zones or within-day demand.
- The two low-count days require source-level contextual investigation.
- Forecast errors and Isolation Forest flags are statistical findings, not evidence of misconduct.

## Versioning

- Phase 1 tag/release: `phase-1`
- Phase 2 tag/release: `phase-2`
- Phase 3 tag/release: `phase-3`


## Phase 4 — Interpretability and advanced analysis

- Global Random Forest interpretation by March-validation permutation importance (30 repeats, seed 42)
- Feature-set sensitivity/ablation on March validation; April remains untouched for model choice
- April weekday/weekend and case-level error review, with bootstrap interval for the RF MAE
- Descriptive temporal-shift profile and event windows for the source-flagged low-count days on January 25 and February 23
- Decision scenario under equal per-day absolute-error costs; the 7-day seasonal-naive baseline remains preferable citywide (April MAE 7,750.50 vs RF 7,859.92)
- Reproducible entry point: `src/phase4/advanced_analysis.py`; settings: `configs/phase4_config.json`; report: `outputs/reports/phase_4_report.md`

Interpretation is predictive/descriptive, not causal. Four months of daily aggregates and one 30-day test month do not establish year-round performance; event causes remain unverified.
