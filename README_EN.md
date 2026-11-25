# NYC TLC Yellow Taxi: Data Analysis and Machine Learning

## Project Overview

This project analyzes NYC TLC Yellow Taxi trip records for March 2026. Its main objectives are to assess data quality, explore temporal and geographical travel patterns, engineer analytical features, identify behavioral patterns through clustering, and detect statistically unusual trips.

The project is organized into two main phases:

- **Phase 1:** Data auditing, exploratory data analysis (EDA), and demand forecasting.
- **Phase 2:** Feature engineering, base clustering, spatial clustering, and anomaly detection.

## Dataset

- **Source:** NYC Taxi & Limousine Commission (TLC)
- **Dataset:** Yellow Taxi Trip Records
- **Time Period:** March 2026
- **Additional Geographic Data:** Taxi Zone Shapefile and Taxi Zone Lookup Table

The raw trip data and supplementary geographic files are included in the repository under the `data/` directory.

## Technologies and Libraries

- Python 3.11+
- Pandas and NumPy
- Matplotlib and Seaborn
- GeoPandas
- Scikit-learn
- Jupyter Notebook
- Principal Component Analysis (PCA)
- K-Means Clustering
- Isolation Forest

## Project Structure

```text
NYC-TLC-Yellow-Taxi/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── external/
│
├── notebooks/
│
├── src/
│   ├── audit_data.py
│   └── phase2/
│       ├── feature_engineering.py
│       ├── clustering.py
│       ├── clustering_spatial.py
│       └── anomaly_detection.py
│
└── outputs/
    ├── figures/
    ├── tables/
    ├── reports/
    └── phase2/
```

## Phase 1 — Data Auditing and Exploratory Analysis

The first phase focuses on understanding the dataset and evaluating its quality before applying advanced analytical methods.

Key activities include:

- Loading and inspecting the dataset
- Examining column structures and data types
- Identifying missing values, duplicate records, and invalid observations
- Computing descriptive statistics
- Analyzing temporal travel demand patterns
- Exploring pickup and drop-off locations and frequently used routes
- Creating exploratory visualizations
- Developing and evaluating baseline demand forecasting models

**Main execution script:**

```bash
python src/audit_data.py
```

Additional analyses and interpretations are provided in the Jupyter notebooks and Phase 1 report.

## Phase 2 — Advanced Analysis

The second phase focuses on extracting analytical features, identifying travel behavior patterns, and detecting statistically unusual observations.

It consists of four sequential stages.

### 1. Feature Engineering

This stage transforms the original dataset and generates features for subsequent machine learning models.

Key features include:

- Trip duration
- Pickup hour, day, weekday, and month
- Weekend indicator
- Cyclical time features
- Data quality indicators
- Missingness profile
- `payment_type_zero` indicator

The `missing_profile` and `payment_type_zero` indicators were validated against each other:

| Validation Metric | Result |
|---|---:|
| Records flagged by missingness profile | 945,748 |
| Records with `payment_type = 0` | 945,748 |
| Mismatched records | 0 |

Missing values are not automatically treated as errors. Their handling depends on the analytical purpose of each feature.

**Execution:**

```bash
python src/phase2/feature_engineering.py
```

### 2. Base Clustering

K-Means clustering is applied to behavioral and numerical trip features, including trip duration, distance, and fare, to identify major groups of travel patterns.

Main steps:

- Filtering eligible observations
- Feature preparation and scaling
- Dimensionality reduction using Principal Component Analysis (PCA)
- K-Means clustering
- Model evaluation using Silhouette Score, Davies–Bouldin Index, and Calinski–Harabasz Index
- Cluster profiling and interpretation
- Pickup and drop-off zone analysis
- Frequent route analysis
- Clustering stability evaluation

**Results:**

- Six PCA components explain approximately **95.79%** of the data variance.
- The selected solution contains **two clusters**.
- The Silhouette Score is approximately **0.250**, indicating limited cluster separation.

**Cluster interpretation:**

- **Cluster 0:** Generally represents shorter and less expensive trips, with lower average duration, distance, fare, and total amount.
- **Cluster 1:** Generally represents longer and more expensive trips, with higher average duration, distance, fare, and total amount.

**Execution:**

```bash
python src/phase2/clustering.py
```

### 3. Spatial Clustering

This stage extends the clustering analysis by incorporating geographical information about trip origins and destinations.

Borough information is extracted using the Taxi Zone Lookup Table and converted into numerical features through One-Hot Encoding.

Main steps:

- Integrating geographic information with pickup and drop-off zones
- Creating spatial features
- Feature preparation and scaling
- PCA-based dimensionality reduction
- K-Means clustering
- Cluster evaluation and profiling
- Pickup, drop-off, and frequent route analysis
- Clustering stability evaluation

**Results:**

- The model uses 23 features, including 14 spatial features.
- Seventeen PCA components explain approximately **96.18%** of the data variance.
- The selected solution contains **two clusters**.
- The Silhouette Score is approximately **0.260**.

The resulting clusters show a similar general distinction between shorter, less expensive trips and longer, more expensive trips.

**Important:** The base and spatial clustering models are independent. Cluster labels should therefore be interpreted using the statistical summaries of their respective models. Identical cluster numbers do not necessarily represent identical behavioral groups.

**Execution:**

```bash
python src/phase2/clustering_spatial.py
```

### 4. Anomaly Detection

The Isolation Forest algorithm is used to identify trips that differ statistically from common travel patterns.

The model is trained on a sample of **150,000 observations** using eight features:

1. Log Duration
2. Log Distance
3. Log Fare
4. Log Total Amount
5. Log Tip Amount
6. Log Average Speed
7. Pickup Hour Sin
8. Pickup Hour Cos

**Model configuration:**

| Parameter | Value |
|---|---:|
| Sample size | 150,000 |
| Number of trees | 200 |
| Contamination | 0.02 |
| Random state | 42 |

**Results:**

| Observation Type | Count |
|---|---:|
| Normal observations | 147,000 |
| Detected anomalies | 3,000 |
| Anomaly proportion | 2% |

Further analysis examines the characteristics of detected anomalies, their temporal distribution, and their geographical patterns, including their relationship with airport-related trips.

**Important:** A statistically detected anomaly does not necessarily indicate fraud, data error, or an invalid trip. Legitimate trips, such as airport journeys, may also be identified as anomalies because of their unusual distance, duration, or cost.

**Execution:**

```bash
python src/phase2/anomaly_detection.py
```

## Running the Project

### 1. Set Up the Environment

Python 3.11 or newer is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run Phase 1

```bash
python src/audit_data.py
```

### 3. Run Phase 2

Execute the following scripts in order:

```bash
python src/phase2/feature_engineering.py
python src/phase2/clustering.py
python src/phase2/clustering_spatial.py
python src/phase2/anomaly_detection.py
```

Feature engineering must be completed before running the subsequent Phase 2 models.

For spatial clustering, the `taxi_zone_lookup.csv` file must be available at:

```text
data/external/taxi_zone_lookup.csv
```

## Project Outputs

The generated outputs are organized into the following directories:

- `outputs/figures/` — Visualizations from both phases
- `outputs/tables/` — Statistical and analytical tables
- `outputs/reports/` — Project reports
- `outputs/phase2/` — Engineered data and model outputs
- `outputs/phase2/spatial_clustering/` — Spatial clustering results
- `outputs/figures/spatial_clustering/` — Spatial clustering visualizations

Some important outputs include:

**Clustering:**
- `clustering_model_selection.csv`
- `cluster_profile_summary.csv`
- `clustering_stability_summary.csv`
- `clustering_ari_stability.csv`
- `cluster_pickup_zone_summary.csv`
- `cluster_dropoff_zone_summary.csv`
- `cluster_route_summary.csv`

**Anomaly Detection:**
- `anomaly_profile_summary.csv`
- `top_1000_anomalies.csv`
- `anomaly_pickup_zone_summary.csv`
- `anomaly_dropoff_zone_summary.csv`
- `anomaly_airport_summary.csv`
- `anomaly_hourly_summary.csv`

**Visualizations:**
- `phase2_pca_variance.png`
- `phase2_pca_clusters_2d.png`
- `phase2_cluster_sizes.png`
- `phase2_anomaly_score_distribution.png`
- `phase2_anomaly_duration_distance.png`
- `phase2_anomaly_top_pickup_zones.png`
- `phase2_anomaly_top_dropoff_zones.png`
- `phase2_anomaly_rate_by_hour.png`

The Phase 2 analytical report is available at:

```text
outputs/reports/phase_2_report.md
```

## Reproducibility

To reproduce the results:

- Install the required dependencies using `requirements.txt`.
- Ensure that the raw dataset and geographic files are available in their expected directories.
- Run the scripts from the project root directory.
- Follow the specified execution order for Phase 2.
- Keep the predefined random states unchanged unless conducting stability experiments.
- Interpret the base and spatial clustering results using their respective output tables.

## Limitations

- The analysis covers only March 2026 and may not represent seasonal or long-term travel patterns.
- Results depend on the quality and completeness of the original dataset.
- Clustering results are sensitive to feature selection, preprocessing, and sampling.
- Silhouette Scores of approximately 0.250 and 0.260 indicate limited cluster separation.
- The base and spatial models use different feature sets and are not directly interchangeable.
- Anomaly detection results depend on model parameters, particularly the contamination setting.
- Statistical anomalies should not automatically be interpreted as fraudulent or erroneous records.
- Geographic patterns should be interpreted in the context of NYC travel demand and airport-related trips.

## Project Versions

The project development is maintained in separate Git branches:

- `phase-1` — Data auditing and exploratory analysis
- `phase-2` — Feature engineering, base clustering, spatial clustering, and anomaly detection

## Data Source and Attribution

The original trip records are provided by the **NYC Taxi & Limousine Commission (TLC)**.

Users should consult the official TLC data policies and attribution requirements when using or redistributing the dataset.
