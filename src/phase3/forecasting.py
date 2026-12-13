#!/usr/bin/env python
"""Four-month daily yellow-taxi demand forecasting (Jan-Apr 2026).

Input: outputs/tables/daily_demand_2026_jan_apr.csv
Protocol: train Jan-Feb, select RF hyperparameters on March, final locked test on April.
Forecasts are one-step-ahead: observed prior-day counts are available for each prediction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/tables/daily_demand_2026_jan_apr.csv"
OUT = ROOT / "outputs/phase3"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, parse_dates=["pickup_date"]).sort_values("pickup_date")
assert len(df) == 120 and df["pickup_date"].is_unique
assert df["pickup_date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
assert df["trip_count"].notna().all() and (df["trip_count"] >= 0).all()
df = df.set_index("pickup_date")
y = df["trip_count"]

def make_features(date):
    row = {}
    for lag in [1, 2, 3, 7, 14]:
        row[f"lag_{lag}"] = y.loc[date - pd.Timedelta(days=lag)]
    for window in [7, 14]:
        row[f"roll_mean_{window}"] = y.loc[
            date - pd.Timedelta(days=window):date - pd.Timedelta(days=1)
        ].mean()
    row.update({
        "dow": date.dayofweek,
        "day_of_month": date.day,
        "month": date.month,
        "is_weekend": int(date.dayofweek >= 5),
        "trend": (date - y.index.min()).days,
    })
    return row

dates = y.index[14:]
X = pd.DataFrame([make_features(d) for d in dates], index=dates)
train = X.index < "2026-03-01"
valid = (X.index >= "2026-03-01") & (X.index < "2026-04-01")
test = (X.index >= "2026-04-01") & (X.index <= "2026-04-30")
X_train, y_train = X.loc[train], y.loc[X.index[train]]
X_valid, y_valid = X.loc[valid], y.loc[X.index[valid]]
X_fit, y_fit = pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid])
X_test, y_test = X.loc[test], y.loc[X.index[test]]

def mae(a, b):
    return mean_absolute_error(a, b)

search = []
for depth in [2, 3, 5, None]:
    for leaf in [2, 4, 6]:
        model = RandomForestRegressor(
            n_estimators=400, max_depth=depth, min_samples_leaf=leaf,
            random_state=42, n_jobs=-1
        ).fit(X_train, y_train)
        search.append({
            "validation_MAE": mae(y_valid, model.predict(X_valid)),
            "max_depth": depth, "min_samples_leaf": leaf
        })
search_df = pd.DataFrame(search).sort_values("validation_MAE")
search_df.to_csv(OUT / "validation_hyperparameter_search.csv", index=False)
best = search_df.iloc[0]

ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
ridge.fit(X_fit, y_fit)
rf = RandomForestRegressor(
    n_estimators=400, max_depth=None if pd.isna(best.max_depth) else int(best.max_depth),
    min_samples_leaf=int(best.min_samples_leaf), random_state=42, n_jobs=-1
).fit(X_fit, y_fit)
preds = {
    "Naive (previous day)": y.shift(1).loc[X_test.index].to_numpy(),
    "Seasonal naive (7 days)": y.shift(7).loc[X_test.index].to_numpy(),
    "Ridge": ridge.predict(X_test),
    "Random Forest": rf.predict(X_test),
}

def scores(actual, pred):
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": mean_squared_error(actual, pred) ** 0.5,
        "R2": r2_score(actual, pred),
    }

benchmark = pd.DataFrame([
    {"Model": name, **scores(y_test, pred)} for name, pred in preds.items()
]).sort_values("MAE")
benchmark.to_csv(OUT / "test_benchmark.csv", index=False)
pred_frame = pd.DataFrame({"pickup_date": X_test.index, "actual": y_test.to_numpy(), **preds})
pred_frame.to_csv(OUT / "test_predictions.csv", index=False)
print(benchmark.to_string(index=False))
print(f"Selected RF: max_depth={best.max_depth}, min_samples_leaf={best.min_samples_leaf}")
