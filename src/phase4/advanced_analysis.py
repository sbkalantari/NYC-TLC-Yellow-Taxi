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
assert raw.pickup_date.diff().dropna().eq(pd.Timedelta(days=1)).all()
assert raw.trip_count.notna().all() and (raw.trip_count >= 0).all()
y = raw.set_index("pickup_date").trip_count.astype(float)

def features_for(date: pd.Timestamp, series: pd.Series) -> dict[str, float]:
    row: dict[str, float] = {}
    for lag in (1, 2, 3, 7, 14):
        row[f"lag_{lag}"] = float(series.loc[date - pd.Timedelta(days=lag)])
    for window in (7, 14):
        row[f"roll_mean_{window}"] = float(series.loc[
            date - pd.Timedelta(days=window):date - pd.Timedelta(days=1)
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
    "without_calendar": [c for c in X.columns if c not in ("dow", "day_of_month", "month", "is_weekend", "trend")],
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

# Descriptive event windows around the two source-flagged low-count days.
event_rows = []
events = {"2026-01-25": "January flagged low count", "2026-02-23": "February flagged low count"}
for date_s, label in events.items():
    event_date = pd.Timestamp(date_s)
    local = y.loc[event_date - pd.Timedelta(days=3):event_date + pd.Timedelta(days=3)]
    weekday_pool = y[(y.index.dayofweek == event_date.dayofweek) &
        (y.index < "2026-03-01") & ((y.index < event_date - pd.Timedelta(days=7)) |
                                     (y.index > event_date + pd.Timedelta(days=7)))]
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
    local = y.loc[event_date - pd.Timedelta(days=3):event_date + pd.Timedelta(days=3)]
    ax.plot(local.index, local.values, marker="o", color="#D1495B")
    ax.axvline(event_date, color="#222", linestyle="--", linewidth=1)
    ax.set_title(label); ax.set_ylabel("Trips per day"); ax.grid(alpha=.2); ax.tick_params(axis="x", rotation=35)
fig.suptitle("Context around two source-flagged low-count dates")
fig.tight_layout(); fig.savefig(FIG / "flagged_event_windows.png", dpi=180); plt.close(fig)

best_ab = ablation.iloc[0]
rf_weekday = subgroup.query("segment == 'weekday' and model == 'Random Forest'").MAE.iloc[0]
sea_weekday = subgroup.query("segment == 'weekday' and model == 'Seasonal naive (7 days)'").MAE.iloc[0]
rf_weekend = subgroup.query("segment == 'weekend' and model == 'Random Forest'").MAE.iloc[0]
sea_weekend = subgroup.query("segment == 'weekend' and model == 'Seasonal naive (7 days)'").MAE.iloc[0]
shift_pct = float(shift.relative_change_pct.iloc[0])
event_vals = {d: float(y.loc[d]) for d in events}
report = f'''# Phase 4 — Interpretability, temporal analysis, and decisions

## Executive summary

This phase interprets the existing one-step-ahead daily-demand experiment. The model and feature choices were made with January–February training and March validation. April remains the locked test period and is used here for subgroup and case review only. The project-provided daily aggregation was used; this report does not independently re-read the source Parquet rows.

The seven-day seasonal-naive baseline remains the overall April choice under equal per-day absolute-error cost (MAE {seasonal_mae:,.2f}); Random Forest MAE is {rf_mae:,.2f}. The gap is {rf_mae-seasonal_mae:,.2f} trips/day, so added model complexity does not earn a citywide accuracy advantage. Subgroups differ: Random Forest weekday MAE is {rf_weekday:,.2f} versus {sea_weekday:,.2f} for the seasonal baseline, while weekend MAE is {rf_weekend:,.2f} versus {sea_weekend:,.2f}. This pattern is descriptive and has only 8 weekend test days.

## Question and decision context

Can the daily demand forecast support short-horizon fleet-capacity planning, and where should an operator distrust it? The appropriate operational unit is a daily planning signal, not an individual driver or trip. The evidence supports a simple weekly seasonal benchmark as the default citywide forecast, with model-assisted weekday estimates considered only after monitoring; this is a candidate workflow, not a causal or deployment claim.

## Data, protocol, and leakage controls

The input is 120 consecutive citywide daily pickup counts from 2026-01-01 through 2026-04-30. Features reproduce Phase 3: lags 1, 2, 3, 7, 14; rolling means 7 and 14; calendar fields; and trend. Training is 2026-01-15–02-28; validation is March; locked evaluation is April. Predictions are one-step-ahead and use prior observed counts. Hyperparameters are selected only on March MAE. Global feature importance and feature ablations are evaluated on March with models fitted only on Jan–Feb. No feature or threshold is selected from April results.

## Global interpretability

Permutation importance measures the increase in March validation MAE after shuffling one feature at a time (30 repeats, seed {SEED}). It is a predictive reliance diagnostic, not a causal effect. Correlated lags and rolling means can substitute for each other, so low individual importance does not mean the underlying temporal signal is irrelevant. See `outputs/phase4/permutation_importance_validation.csv` and [the figure](../figures/phase4/permutation_importance.png).

## Sensitivity and ablation

Four fixed feature sets were fitted with the Phase 3-selected Random Forest settings and evaluated on March. The best validation MAE among these was `{best_ab.feature_set}` ({best_ab.validation_MAE:,.2f}; {int(best_ab.n_features)} features). This is a sensitivity check, not a new April model selection. The full table is `outputs/phase4/feature_ablation_validation.csv`. The ranking can change with a different month; only one 31-day validation window is available.

## Temporal shift and event analysis

April mean demand was {april.mean():,.0f} trips/day compared with {reference.mean():,.0f} over Jan 15–Mar 31, a descriptive change of {shift_pct:+.2f}%. Monthly and weekday/weekend summaries are in `outputs/phase4/monthly_temporal_profile.csv` and `outputs/phase4/temporal_shift_summary.csv`. A single April month cannot establish a recurring seasonal shift.

![Observed April demand and forecasts](../figures/phase4/april_forecasts.png)

The source audit previously flagged January 25 ({event_vals['2026-01-25']:,.0f}) and February 23 ({event_vals['2026-02-23']:,.0f}) as unusually low totals. Seven-day windows and same-weekday historical medians are exported in `outputs/phase4/flagged_event_windows.csv`. The plot shows surrounding observations; the aggregate series cannot determine whether these lows reflect service disruption, weather, incomplete extraction, or another cause. They remain flagged rather than being silently deleted. Their coincidence with a date does not establish an event effect.

![Context around the flagged low-count dates](../figures/phase4/flagged_event_windows.png)

## Subgroups and case review

April subgroup MAE is reported separately for weekdays (22 days) and weekends (8 days) for seasonal-naive, Random Forest, and previous-day baselines in `outputs/phase4/subgroup_evaluation.csv`. Random Forest is better by {sea_weekday-rf_weekday:,.2f} trips/day on weekdays; the seasonal baseline is better by {rf_weekend-sea_weekend:,.2f} on weekends. Small subgroup sizes and one month limit confidence. `outputs/phase4/case_review_april.csv` lists every date, both forecasts, signed errors, and the lowest/highest Random Forest error cases for audit.

Examples: on April 13, Random Forest predicted {cases.loc[cases.pickup_date.eq(pd.Timestamp('2026-04-13')), 'rf_prediction'].iloc[0]:,.0f} against {int(y_test.loc['2026-04-13']):,} actual trips (a close case); on April 10 it underpredicted by {cases.loc[cases.pickup_date.eq(pd.Timestamp('2026-04-10')), 'rf_abs_error'].iloc[0]:,.0f}; on April 25 it underpredicted by {cases.loc[cases.pickup_date.eq(pd.Timestamp('2026-04-25')), 'rf_abs_error'].iloc[0]:,.0f}. The large misses show the model's lag-based predictions can trail abrupt demand changes.

## Decision scenario and error costs

For a daily planning desk that assigns equal cost to one trip/day of absolute error, choose the seven-day seasonal-naive baseline citywide: it has lower April MAE and is transparent. Under-capacity can be more costly than over-capacity, but no cost ratio or operational capacity data were supplied; therefore this analysis does not manufacture an asymmetric staffing threshold. A future decision rule should estimate asymmetric costs with operational partners and validate on additional future months. Forecasts should be treated as planning ranges, with manual checks around abrupt demand changes and data-quality alerts.

## Correlation, causality, limitations, and governance

Feature importance, subgroup gaps, and the April mean difference are associations/predictive diagnostics. They do not show that calendar features cause demand or that a model intervention changes trips. Daily aggregation hides neighborhood and within-day inequity; no driver-level information is analyzed. Forecast errors are not evidence of operator behavior. The dataset contains only four months, the test covers one month, only 8 weekend test dates are available, and flagged lows lack source-level contextual explanation. The bootstrap interval resamples 30 daily errors and does not create independent months.

## Reproducibility

Run from the repository root with `python src/phase4/advanced_analysis.py` after installing `requirements.txt` and placing the committed daily series at `outputs/tables/daily_demand_2026_jan_apr.csv`. Seed: {SEED}. The script writes the CSV tables, report, and publication-ready PNG figures under `outputs/`. Exact selected RF parameters are recorded in `outputs/phase4/run_metadata.json`.

![Random Forest permutation importance](../figures/phase4/permutation_importance.png)
'''
REPORT.write_text(report, encoding="utf-8")
metadata = {"phase": 4, "random_state": SEED, "rf_max_depth": best_depth,
    "rf_min_samples_leaf": int(best_leaf), "rf_n_estimators": 400,
    "selection_metric": "March validation MAE", "test_set_used_for_tuning": False,
    "permutation_repeats": 30, "bootstrap_replicates": 10000,
    "input": "outputs/tables/daily_demand_2026_jan_apr.csv"}
(OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote {REPORT.relative_to(ROOT)}")
print(f"April MAE seasonal={seasonal_mae:.2f}; RF={rf_mae:.2f}; RF params depth={best_depth}, leaf={best_leaf}")

