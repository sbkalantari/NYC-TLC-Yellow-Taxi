#!/usr/bin/env python
"""Phase 4: interpretability, sensitivity, temporal events, and decisions.

All model choices are made on Jan-Feb training and March validation. April is
used only for the already specified final subgroup, case, and error analyses.
The daily CSV is the project-provided aggregation; this script does not claim
independent row-level validation of the source Parquet files.
"""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/tables/daily_demand_2026_jan_apr.csv"
OUT = ROOT / "outputs/phase4"
FIG = ROOT / "outputs/figures/phase4"
REPORT = ROOT / "outputs/reports/phase_4_report.md"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42

raw = pd.read_csv(INPUT, parse_dates=["pickup_date"]).sort_values("pickup_date")
assert len(raw) == 120 and raw.pickup_date.is_unique
assert raw.pickup_date.diff().dropna().eq(pd.Timedelta(1, unit="D")).all()
assert raw.trip_count.notna().all() and (raw.trip_count >= 0).all()
y = raw.set_index("pickup_date").trip_count.astype(float)

def features_for(date: pd.Timestamp, series: pd.Series) -> dict[str, float]:
    row: dict[str, float] = {}
    for lag in (1, 2, 3, 7, 14):
        row[f"lag_{lag}"] = float(series.loc[date - pd.Timedelta(lag, unit="D")])
    for window in (7, 14):
        row[f"roll_mean_{window}"] = float(series.loc[
            date - pd.Timedelta(window, unit="D"):date - pd.Timedelta(1, unit="D")
        ].mean())
    row.update({"dow": date.dayofweek, "day_of_month": date.day,
                "month": date.month, "is_weekend": int(date.dayofweek >= 5),
                "trend": (date - series.index.min()).days})
    return row

dates = y.index[14:]
X = pd.DataFrame([features_for(d, y) for d in dates], index=dates)
train = X.index < "2026-03-01"
valid = (X.index >= "2026-03-01") & (X.index < "2026-04-01")
test = (X.index >= "2026-04-01") & (X.index <= "2026-04-30")
X_train, y_train = X.loc[train], y.loc[X.index[train]]
X_valid, y_valid = X.loc[valid], y.loc[X.index[valid]]
X_fit, y_fit = pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid])
X_test, y_test = X.loc[test], y.loc[X.index[test]]

# Re-select the phase-3 Random Forest exactly on March validation MAE.
search = []
for depth in (2, 3, 5, None):
    for leaf in (2, 4, 6):
        candidate = RandomForestRegressor(n_estimators=400, max_depth=depth,
            min_samples_leaf=leaf, random_state=SEED, n_jobs=1)
        candidate.fit(X_train, y_train)
        search.append((mean_absolute_error(y_valid, candidate.predict(X_valid)), depth, leaf))
val_mae, best_depth, best_leaf = min(search, key=lambda x: x[0])
rf_val = RandomForestRegressor(n_estimators=400, max_depth=best_depth,
    min_samples_leaf=best_leaf, random_state=SEED, n_jobs=1).fit(X_train, y_train)
rf_test = RandomForestRegressor(n_estimators=400, max_depth=best_depth,
    min_samples_leaf=best_leaf, random_state=SEED, n_jobs=1).fit(X_fit, y_fit)

# Global interpretation is computed on validation, never on April test.
perm = permutation_importance(rf_val, X_valid, y_valid, scoring="neg_mean_absolute_error",
    n_repeats=30, random_state=SEED, n_jobs=-1)
importance = pd.DataFrame({"feature": X.columns,
    "mae_increase_mean": perm.importances_mean,
    "mae_increase_std": perm.importances_std}).sort_values("mae_increase_mean", ascending=False)
importance.to_csv(OUT / "permutation_importance_validation.csv", index=False)

# Sensitivity / ablation: fit on Jan-Feb, compare on March only.
ablation_rows = []
feature_sets = {"all_features": list(X.columns),
    "without_weekly_lags": [c for c in X.columns if c not in ("lag_7", "lag_14")],
    "without_trend": [c for c in X.columns if c != "trend"],
    "lags_only": [c for c in X.columns if c.startswith("lag_") or c.startswith("roll_mean_")]}
for label, cols in feature_sets.items():
    m = RandomForestRegressor(n_estimators=400, max_depth=best_depth,
        min_samples_leaf=best_leaf, random_state=SEED, n_jobs=1).fit(X_train[cols], y_train)
    p = m.predict(X_valid[cols])
    ablation_rows.append({"feature_set": label, "n_features": len(cols),
        "validation_MAE": mean_absolute_error(y_valid, p),
        "validation_RMSE": mean_squared_error(y_valid, p) ** .5,
        "delta_MAE_vs_all": mean_absolute_error(y_valid, p) - val_mae})
ablation = pd.DataFrame(ablation_rows).sort_values("validation_MAE")
ablation.to_csv(OUT / "feature_ablation_validation.csv", index=False)

# April results: report subgroup metrics and concrete cases, no retuning.
prediction = rf_test.predict(X_test)
seasonal = y.shift(7).loc[X_test.index].to_numpy()
prev = y.shift(1).loc[X_test.index].to_numpy()
rows = []
for group, mask in (("weekday", X_test.index.dayofweek < 5), ("weekend", X_test.index.dayofweek >= 5)):
    for name, p in (("Seasonal naive (7 days)", seasonal), ("Random Forest", prediction), ("Naive (previous day)", prev)):
        a = y_test.to_numpy()[mask]
        q = p[mask]
        rows.append({"segment": group, "model": name, "n_days": int(mask.sum()),
            "MAE": mean_absolute_error(a, q), "RMSE": mean_squared_error(a, q) ** .5})
subgroup = pd.DataFrame(rows)
subgroup.to_csv(OUT / "subgroup_evaluation.csv", index=False)

cases = pd.DataFrame({"pickup_date": X_test.index, "actual": y_test.to_numpy(),
    "rf_prediction": prediction, "seasonal_naive": seasonal})
cases["rf_abs_error"] = (cases.actual - cases.rf_prediction).abs()
cases["rf_signed_error"] = cases.rf_prediction - cases.actual
cases["day_type"] = np.where(cases.pickup_date.dt.dayofweek >= 5, "weekend", "weekday")
cases["case_type"] = "typical"
cases.loc[cases.rf_abs_error.nsmallest(3).index, "case_type"] = "low_error"
cases.loc[cases.rf_abs_error.nlargest(3).index, "case_type"] = "high_error"
# A borderline comparison is the day the two methods' absolute errors are closest.
cases["seasonal_abs_error"] = (cases.actual - cases.seasonal_naive).abs()
cases["error_gap"] = (cases.rf_abs_error - cases.seasonal_abs_error).abs()
border_index = cases.error_gap.idxmin()
cases.loc[border_index, "case_type"] = "borderline_comparison"
cases["borderline_comparison"] = cases.index == border_index
cases.to_csv(OUT / "case_review_april.csv", index=False)

# Bootstrap interval for the already locked April RF MAE; descriptive only.
errors = cases.rf_abs_error.to_numpy()
rng = np.random.default_rng(SEED)
boot = np.array([rng.choice(errors, size=len(errors), replace=True).mean() for _ in range(10_000)])
rf_mae = float(errors.mean())
seasonal_mae = float(np.abs(y_test.to_numpy() - seasonal).mean())
uncertainty = pd.DataFrame([{"model": "Random Forest", "n_test_days": len(errors),
    "MAE": rf_mae, "bootstrap_95_low": np.quantile(boot, .025),
    "bootstrap_95_high": np.quantile(boot, .975), "seed": SEED,
    "note": "resamples 30 daily absolute errors; one held-out month; not a new independent month"}])
uncertainty.to_csv(OUT / "test_mae_bootstrap.csv", index=False)

# Retrospective anomaly screening on Jan-Feb only. Remove weekday medians
# before calculating a robust modified z-score. No dates are removed.
screen = y.loc[:"2026-02-28"].rename("trip_count").to_frame()
screen["weekday_median"] = screen.groupby(screen.index.dayofweek).trip_count.transform("median")
screen["residual"] = screen.trip_count - screen.weekday_median
residual_center = screen.residual.median()
mad = (screen.residual - residual_center).abs().median()
if mad == 0:
    raise ValueError("Cannot calculate robust anomaly scores with zero MAD.")
screen["modified_z"] = 0.67448975 * (screen.residual - residual_center) / mad
screen["flagged"] = screen.modified_z.abs() > 3.5
screen.to_csv(OUT / "anomaly_screen_jan_feb.csv", index_label="pickup_date")

# Descriptive windows around the previously flagged low-count days.
event_rows = []
events = {"2026-01-25": "January flagged low count", "2026-02-23": "February flagged low count"}
for date_s, label in events.items():
    event_date = pd.Timestamp(date_s)
    local = y.loc[event_date - pd.Timedelta(3, unit="D"):event_date + pd.Timedelta(3, unit="D")]
    weekday_pool = y[(y.index.dayofweek == event_date.dayofweek) &
        (y.index < "2026-03-01") & ((y.index < event_date - pd.Timedelta(7, unit="D")) |
                                     (y.index > event_date + pd.Timedelta(7, unit="D")))]
    ref = float(weekday_pool.median())
    for d, value in local.items():
        event_rows.append({"event": label, "event_date": event_date.date().isoformat(),
            "relative_day": (d - event_date).days, "date": d.date().isoformat(),
            "trip_count": value, "weekday_median_reference": ref,
            "pct_from_weekday_median": (value / ref - 1) * 100})
event_frame = pd.DataFrame(event_rows)
event_frame.to_csv(OUT / "flagged_event_windows.csv", index=False)

# Temporal shift summary: monthly means and weekday-aligned reference comparison.
monthly = raw.assign(month=raw.pickup_date.dt.strftime("%Y-%m")).groupby("month").trip_count.agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
monthly.to_csv(OUT / "monthly_temporal_profile.csv", index=False)
reference = y.loc["2026-01-15":"2026-03-31"]
april = y.loc["2026-04-01":"2026-04-30"]
shift = pd.DataFrame([{"reference_period": "2026-01-15 to 2026-03-31",
    "test_period": "2026-04-01 to 2026-04-30", "reference_mean": reference.mean(),
    "april_mean": april.mean(), "relative_change_pct": (april.mean()/reference.mean()-1)*100,
    "reference_weekday_mean": reference[reference.index.dayofweek < 5].mean(),
    "april_weekday_mean": april[april.index.dayofweek < 5].mean(),
    "reference_weekend_mean": reference[reference.index.dayofweek >= 5].mean(),
    "april_weekend_mean": april[april.index.dayofweek >= 5].mean()}])
shift.to_csv(OUT / "temporal_shift_summary.csv", index=False)

# Compare the same frozen model across successive future windows. March was
# also used for hyperparameter selection, so its score is optimistic.
temporal_rows = []
for window, mask in (("2026-03_validation", valid), ("2026-04_frozen_test", test)):
    xx = X.loc[mask]
    yy = y.loc[xx.index].to_numpy()
    for name, pred in (("Random Forest (Jan-Feb fit)", rf_val.predict(xx)),
                       ("Seasonal naive (7 days)", y.shift(7).loc[xx.index].to_numpy()),
                       ("Naive (previous day)", y.shift(1).loc[xx.index].to_numpy())):
        temporal_rows.append({"window": window, "model": name, "n_days": len(yy),
            "MAE": mean_absolute_error(yy, pred),
            "RMSE": mean_squared_error(yy, pred) ** .5})
temporal = pd.DataFrame(temporal_rows)
temporal.to_csv(OUT / "temporal_model_performance.csv", index=False)

group_profile = cases.groupby("day_type").agg(n_days=("actual", "size"),
    actual_mean=("actual", "mean"), actual_std=("actual", "std"),
    rf_mean_signed_error=("rf_signed_error", "mean")).reset_index()
group_profile.to_csv(OUT / "subgroup_demand_profile.csv", index=False)

# Decision comparison under equal per-day absolute-error cost.
decision = pd.DataFrame([
    {"policy": "Seasonal naive (7 days)", "April_MAE": seasonal_mae,
     "weekday_MAE": float(subgroup.query("segment == 'weekday' and model == 'Seasonal naive (7 days)'").MAE.iloc[0]),
     "weekend_MAE": float(subgroup.query("segment == 'weekend' and model == 'Seasonal naive (7 days)'").MAE.iloc[0])},
    {"policy": "Random Forest", "April_MAE": rf_mae,
     "weekday_MAE": float(subgroup.query("segment == 'weekday' and model == 'Random Forest'").MAE.iloc[0]),
     "weekend_MAE": float(subgroup.query("segment == 'weekend' and model == 'Random Forest'").MAE.iloc[0])},
])
decision.to_csv(OUT / "decision_policy_comparison.csv", index=False)

# Illustrative costs only. No operational cost ratio was supplied.
cost_rows = []
for name, pred in (("Seasonal naive (7 days)", seasonal), ("Random Forest", prediction)):
    residual = y_test.to_numpy() - pred
    under = np.maximum(residual, 0).mean()
    over = np.maximum(-residual, 0).mean()
    cost_rows.append({"model": name, "mean_underforecast": under,
        "mean_overforecast": over, "equal_cost": under + over,
        "illustrative_under_2_over_1_cost": 2 * under + over})
costs = pd.DataFrame(cost_rows)
costs.to_csv(OUT / "illustrative_decision_costs.csv", index=False)

# Publication-ready, labeled figures.
fig, ax = plt.subplots(figsize=(9, 5))
top = importance.head(10).sort_values("mae_increase_mean")
ax.barh(top.feature, top.mae_increase_mean, xerr=top.mae_increase_std, color="#247BA0", alpha=.9)
ax.axvline(0, color="#444", linewidth=.8); ax.set_xlabel("Increase in March MAE after permutation (trips/day)")
ax.set_title("Random Forest global importance — March validation")
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(X_test.index, y_test, marker="o", linewidth=1.5, label="Actual")
ax.plot(X_test.index, seasonal, linewidth=1.2, label="7-day seasonal naive")
ax.plot(X_test.index, prediction, linewidth=1.2, label="Random Forest")
ax.set_ylabel("Trips per day"); ax.set_title("Locked April 2026: observed demand and forecasts")
ax.legend(ncol=3, frameon=False); ax.grid(alpha=.2); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(FIG / "april_forecasts.png", dpi=180); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
for ax, (date_s, label) in zip(axes, events.items()):
    event_date = pd.Timestamp(date_s)
    local = y.loc[event_date - pd.Timedelta(3, unit="D"):event_date + pd.Timedelta(3, unit="D")]
    ax.plot(local.index, local.values, marker="o", color="#D1495B")
    ax.axvline(event_date, color="#222", linestyle="--", linewidth=1)
    ax.set_title(label); ax.set_ylabel("Trips per day"); ax.grid(alpha=.2); ax.tick_params(axis="x", rotation=35)
fig.suptitle("Context around two source-flagged low-count dates")
fig.tight_layout(); fig.savefig(FIG / "flagged_event_windows.png", dpi=180); plt.close(fig)

from report_fa import write_report
write_report(REPORT, y, cases, importance, ablation, subgroup, temporal, costs, screen,
             reference, april, shift, rf_mae, seasonal_mae, SEED)
metadata = {"phase": 4, "random_state": SEED, "rf_max_depth": best_depth,
    "rf_min_samples_leaf": int(best_leaf), "rf_n_estimators": 400,
    "selection_metric": "March validation MAE", "test_set_used_for_tuning": False,
    "permutation_repeats": 30, "bootstrap_replicates": 10000,
    "input": "outputs/tables/daily_demand_2026_jan_apr.csv"}
(OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote {REPORT.relative_to(ROOT)}")
print(f"April MAE seasonal={seasonal_mae:.2f}; RF={rf_mae:.2f}; RF params depth={best_depth}, leaf={best_leaf}")
