\# PROJECT CARD — NYC TLC Yellow Taxi (Phase 1 \& Phase 2)



\## Project Overview



This project analyzes NYC Yellow Taxi trip records for March 2026. It combines data quality assessment, exploratory data analysis, demand forecasting, feature engineering, clustering, and anomaly detection.



The project is organized into two phases.



\## Phase 1 — Data Understanding and Exploratory Analysis



\- Data auditing and quality assessment

\- Missing-value and invalid-record analysis

\- Descriptive statistics and distribution analysis

\- Temporal demand analysis by hour, weekday, and date

\- Geographic pickup and drop-off analysis

\- Origin-destination analysis

\- Naive and Seasonal Naive demand forecasting

\- Forecast evaluation and error analysis



\## Phase 2 — Feature Engineering and Machine Learning



\- Feature engineering and data quality flags

\- Temporal and cyclical feature extraction

\- Missingness profile and payment-type indicators

\- K-Means clustering

\- PCA dimensionality reduction

\- Cluster profiling and spatial analysis

\- Pickup, drop-off, and popular route analysis

\- Clustering stability evaluation

\- Isolation Forest anomaly detection

\- Geographic analysis of anomalous trips



\## Data Sources



\- NYC TLC Yellow Taxi Trip Records, March 2026

\- NYC TLC Taxi Zone Shapefile

\- NYC TLC Taxi Zone Lookup Table



Expected local data paths:



\- `data/raw/yellow\_tripdata\_2026-03.parquet`

\- `data/external/taxi\_zones.shp`

\- `data/external/taxi\_zone\_lookup.csv`



Raw datasets and external geographic files are not included in Git tracking. They must be obtained separately from the official NYC TLC sources.



\## Analysis Scope



\- Unit of analysis: Individual taxi trip

\- Main observation period: March 1–31, 2026

\- Pickup datetime is used to define the March observation period.

\- Demand forecasting is based on daily trip counts.



\## Methods and Tools



\- Python

\- pandas and NumPy

\- Matplotlib and Seaborn

\- GeoPandas

\- scikit-learn

\- Principal Component Analysis (PCA)

\- K-Means clustering

\- Isolation Forest

\- JupyterLab



\## Key Deliverables



\- Phase 1 report: `outputs/reports/phase\_1\_report.md`

\- Phase 2 report: `outputs/reports/phase\_2\_report.md`

\- Source code: `src/`

\- Notebooks: `notebooks/`

\- Figures: `outputs/figures/`

\- Phase 2 outputs: `outputs/phase2/`



\## Phase 2 Results



\- Feature engineering produced a dataset with 45 columns.

\- The `payment\_type\_zero` and `missing\_profile` indicators each identify 945,748 records; their values match with zero mismatches.

\- PCA retained 6 components to explain approximately 95.79% of the variance.

\- The selected K-Means solution uses 2 clusters, with a Silhouette Score of approximately 0.250.

\- The first two PCA components explain approximately 53.9% of the variance and are used in the 2D cluster visualization.

\- Stability comparisons across random seeds produced Adjusted Rand Index values of approximately 0.98 on common comparison subsets.

\- Isolation Forest identified 3,000 anomalies in a sample of 150,000 trips, corresponding to the configured 2% contamination rate.



\## Quality, Reproducibility, and Limitations



\- Data quality checks are performed before analysis.

\- Invalid and unusual observations are identified using explicit criteria.

\- Phase 2 clustering and anomaly detection use samples of 150,000 observations.

\- Clustering results are evaluated using internal validation metrics and sampling stability checks.

\- The selected clustering solution has limited to moderate separation; clusters should not be interpreted as perfectly distinct groups.

\- Isolation Forest anomalies are statistically unusual observations, not confirmed errors or fraud.

\- Forecasting results are based on a limited observation period and should be interpreted accordingly.

\- Full reproduction requires the original datasets, geographic files, and dependencies listed in `requirements.txt`.



\## Versioning



\- Phase 1 release: `phase-1`

\- Phase 2 release: `phase-2`



\## Project Status



Both project phases have been completed and published as GitHub releases.


## Phase 3 — Daily Demand Forecasting (January–April 2026)

- **Observation period:** January 1–April 30, 2026 (120 daily observations).
- **Target:** citywide daily Yellow Taxi pickup count.
- **Chronological split:** train January 15–February 28; validation March 1–31; locked test April 1–30.
- **Forecast protocol:** one-step-ahead daily forecasting using only previously observed daily counts in lag features.
- **Baselines:** previous-day naive and seven-day seasonal naive.
- **Models:** Ridge regression and Random Forest.
- **Evaluation:** MAE, RMSE, and R²; weekday/weekend subgroup evaluation; temporal-shift summary; exploratory bootstrap uncertainty.
- **Test result:** seven-day seasonal naive achieved MAE 7,750.87 and RMSE 9,221.05; Random Forest achieved MAE 7,860.17 and RMSE 10,137.50. The simple seasonal baseline slightly outperformed the ensemble.
- **Reproducibility:** `src/phase3/forecasting.py`, `configs/phase3_config.json`, and the daily aggregation in `outputs/tables/daily_demand_2026_jan_apr.csv`.
- **Limitations:** four months and one held-out month do not establish annual seasonality; forecasts are one-step-ahead and citywide.


## Phase 3 — Daily demand forecasting

- Four monthly Yellow Taxi Parquet files (January–April 2026) were aggregated locally by pickup date into 120 consecutive daily observations.
- Training: January 15–February 28; validation: March; locked test: April; one-step-ahead evaluation.
- Baselines: previous-day naive and seven-day seasonal naive; models: Ridge and Random Forest.
- On April, the seven-day seasonal naive baseline achieved MAE 7,750.50; Random Forest achieved MAE 7,859.92. The ensemble did not outperform the strongest baseline.
- April mean demand was 2.47% above the January 15–March 31 reference mean. This descriptive difference is not causal evidence.
- January 25 (44,858) and February 23 (26,039) have unusually low daily totals and require further source-level validation.
- See `outputs/reports/phase_3_report.md` for protocol, error analysis, uncertainty, limitations, and reproducibility instructions.
