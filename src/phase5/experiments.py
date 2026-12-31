"""Final experiments for the NYC TLC Yellow Taxi project.

Run from any directory. All splits and stress settings are fixed in advance.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/final"
FIG = ROOT / "outputs/figures/final"
SEED = 42
RAW = ROOT / "data/raw/yellow_tripdata_2026-03.parquet"
LOOKUP = ROOT / "data/external/taxi_zone_lookup.csv"
DAILY = ROOT / "outputs/tables/daily_demand_2026_jan_apr.csv"


def save(frame, name):
    frame.to_csv(OUT / name, index=False)


def metrics(actual, predicted):
    a, p = np.asarray(actual), np.asarray(predicted)
    err = p - a
    return {"n": len(a), "MAE": mean_absolute_error(a, p),
            "RMSE": mean_squared_error(a, p) ** .5,
            "bias": float(err.mean()),
            "WAPE": float(np.abs(err).sum() / a.sum()) if a.sum() else np.nan}


def forest():
    return RandomForestRegressor(n_estimators=400, max_depth=2,
        min_samples_leaf=6, random_state=SEED, n_jobs=1)


def city_features(history, dates):
    rows = []
    for d in dates:
        row = {f"lag_{k}": history.loc[d - pd.Timedelta(k, unit="D")]
               for k in (1, 2, 3, 7, 14)}
        for k in (7, 14):
            row[f"roll_mean_{k}"] = history.loc[
                d - pd.Timedelta(k, unit="D"):d - pd.Timedelta(1, unit="D")].mean()
        row.update(dow=d.dayofweek, day_of_month=d.day, month=d.month,
                   is_weekend=int(d.dayofweek >= 5), trend=(d - history.index.min()).days)
        rows.append(row)
    return pd.DataFrame(rows, index=dates)


def city_experiment():
    data = pd.read_csv(DAILY, parse_dates=["pickup_date"]).sort_values("pickup_date")
    y = data.set_index("pickup_date").trip_count.astype(float)
    assert y.index.equals(pd.date_range("2026-01-01", "2026-04-30", name="pickup_date"))
    assert y.notna().all() and (y >= 0).all()
    X = city_features(y, y.index[14:])
    train = X.index < "2026-03-01"
    val = (X.index >= "2026-03-01") & (X.index < "2026-04-01")
    test = X.index >= "2026-04-01"
    fit = train | val
    # Expanding training window, one-step predictions with weekly refits.
    # Post-hoc diagnostic only. No April settings selected.
    rolling = []
    for start in pd.date_range("2026-04-01", "2026-04-29", freq="7D"):
        block = X.loc[start:start + pd.Timedelta(6, unit="D")]
        past = X.loc[X.index < start]
        m = forest().fit(past, y.loc[past.index])
        a = y.loc[block.index]
        rolling.append(dict(first=start.date(), last=block.index[-1].date(),
                            train_end=past.index[-1].date(), days=len(block),
                            rf_mae=mean_absolute_error(a, m.predict(block)),
                            seasonal_mae=mean_absolute_error(a, block.lag_7)))
    save(pd.DataFrame(rolling), "weekly_refit_april.csv")
    reference = y.loc["2026-01-15":"2026-03-31"]
    april = y.loc["2026-04-01":"2026-04-30"]
    save(pd.DataFrame([dict(reference_days=len(reference), reference_mean=reference.mean(),
                            test_days=len(april), april_mean=april.mean(),
                            change_pct=100*(april.mean()/reference.mean()-1),
                            archived_pct=3.76)]), "phase3_reconciliation.csv")
    weekly_cols = ["lag_7", "lag_14", "roll_mean_7", "roll_mean_14"]
    ab_cols = [c for c in X.columns if c not in weekly_cols]
    # March ablation uses only January-February for fitting.
    rows = []
    for label, cols in (("full", list(X.columns)), ("no_weekly_history", ab_cols)):
        model = forest().fit(X.loc[train, cols], y.loc[X.index[train]])
        pred = model.predict(X.loc[val, cols])
        rows.append({"features": label, **metrics(y.loc[X.index[val]], pred)})
    save(pd.DataFrame(rows), "city_ablation_march.csv")
    models = {"Random Forest": forest(),
              "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10))}
    for model in models.values():
        model.fit(X.loc[fit], y.loc[X.index[fit]])
    dates = X.index[test]
    # One fixed set of historically corrupted dates across all stress levels.
    rng = np.random.default_rng(SEED)
    candidates = y.index[(y.index >= "2026-03-18") & (y.index < "2026-04-30")]
    corrupt = pd.DatetimeIndex(rng.choice(candidates, size=round(.2 * len(candidates)), replace=False)).sort_values()
    save(pd.DataFrame({"date": corrupt}), "stress_corrupted_dates.csv")
    predictions, scores = [], []
    for severity in (0., .5, 1.):
        history = y.copy()
        history.loc[corrupt] *= 1 - severity
        xx = city_features(history, dates)
        preds = {"Seasonal naive (7 days)": history.shift(7).loc[dates].to_numpy(),
                 "Naive (previous day)": history.shift(1).loc[dates].to_numpy(),
                 **{name: model.predict(xx) for name, model in models.items()}}
        for name, pred in preds.items():
            scores.append({"history_reduction": severity, "model": name, **metrics(y.loc[dates], pred)})
            predictions.append(pd.DataFrame({"date": dates, "history_reduction": severity,
                "model": name, "actual": y.loc[dates].to_numpy(), "prediction": pred}))
    score = pd.DataFrame(scores)
    pred = pd.concat(predictions, ignore_index=True)
    save(score, "city_shift_stress.csv")
    save(pred, "city_predictions.csv")
    clean = pred[pred.history_reduction == 0].copy()
    # Taxonomy thresholds are calculated from pre-April observations only.
    threshold = float((y.loc[:"2026-03-31"] - y.shift(7).loc[:"2026-03-31"]).abs().dropna().quantile(.9))
    clean["seasonal_change"] = clean.actual - y.shift(7).loc[pd.to_datetime(clean.date)].to_numpy()
    clean["type"] = np.select([clean.seasonal_change > threshold, clean.seasonal_change < -threshold],
                              ["high_vs_week", "low_vs_week"], default="ordinary")
    clean["abs_error"] = (clean.prediction - clean.actual).abs()
    clean["direction"] = np.select([clean.prediction > clean.actual, clean.prediction < clean.actual],
                                  ["over", "under"], default="exact")
    tax = clean.groupby(["model", "type", "direction"]).agg(
        days=("date", "size"), MAE=("abs_error", "mean")).reset_index()
    tax["threshold"] = threshold
    save(tax, "city_error_taxonomy.csv")
    pre = y.loc[:"2026-03-31"]
    error_reference = (pre - pre.shift(7)).abs().dropna()
    low, high = error_reference.quantile([.5, .9])
    clean["magnitude"] = np.select([clean.abs_error <= low, clean.abs_error <= high],
                                    ["small", "moderate"], default="large")
    magnitude = clean.groupby(["model", "magnitude", "direction"]).agg(
        days=("date", "size"), MAE=("abs_error", "mean")).reset_index()
    magnitude["small_upper"] = low
    magnitude["moderate_upper"] = high
    save(magnitude, "city_error_magnitude.csv")
    examples = clean.loc[clean.groupby("model").abs_error.idxmax(),
                         ["date", "model", "actual", "prediction", "abs_error", "direction", "magnitude"]]
    save(examples, "city_largest_errors.csv")
    # Paired moving-block bootstrap of RF minus seasonal absolute errors.
    wide = clean.pivot(index="date", columns="model", values="prediction").sort_index()
    actual = y.loc[pd.to_datetime(wide.index)].to_numpy()
    diff = np.abs(wide["Random Forest"].to_numpy() - actual) - np.abs(wide["Seasonal naive (7 days)"].to_numpy() - actual)
    n, block = len(diff), 7
    boot = []
    for _ in range(5000):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        sample = np.concatenate([diff[s:s+block] for s in starts])[:n]
        boot.append(sample.mean())
    save(pd.DataFrame([{"comparison": "RF minus seasonal MAE", "days": n, "block_days": block,
         "difference": diff.mean(), "low_95": np.quantile(boot, .025),
         "high_95": np.quantile(boot, .975), "replicates": 5000}]), "city_paired_interval.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, group in score.groupby("model"):
        ax.plot(group.history_reduction, group.MAE, marker="o", label=name)
    ax.set(xlabel="Reduction on corrupted historical dates", ylabel="April MAE (trips/day)",
           title="Citywide forecast under historical undercount")
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "city_stress.png", dpi=160); plt.close(fig)


def zone_experiment():
    lookup = pd.read_csv(LOOKUP)
    zones = np.sort(lookup.loc[lookup.Borough.isin(["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]),
                              "LocationID"].astype(int).unique())
    rng = np.random.default_rng(SEED)
    held = np.sort(rng.choice(zones, size=round(.2 * len(zones)), replace=False))
    save(pd.DataFrame({"zone_id": zones, "split": np.where(np.isin(zones, held), "unseen", "seen")}),
         "zone_split.csv")
    raw = pd.read_parquet(RAW, columns=["tpep_pickup_datetime", "PULocationID"])
    raw["date"] = pd.to_datetime(raw.tpep_pickup_datetime, errors="coerce").dt.floor("D")
    in_month = (raw.date >= "2026-03-01") & (raw.date < "2026-04-01")
    valid = in_month & raw.PULocationID.isin(zones)
    audit = {"raw_rows": len(raw), "in_month_rows": int(in_month.sum()),
             "valid_city_zone_rows": int(valid.sum()), "excluded_rows": int((~valid).sum()),
             "city_zones": len(zones), "unseen_zones": len(held)}
    raw_daily = raw.loc[in_month].groupby("date").size().rename("march_file_count")
    city_daily = pd.read_csv(DAILY, parse_dates=["pickup_date"]).set_index("pickup_date").trip_count
    comparison = pd.concat([raw_daily, city_daily.loc["2026-03-01":"2026-03-31"].rename("city_series_count")],
                           axis=1).fillna(0).astype(int).rename_axis("date").reset_index()
    comparison["city_minus_march_file"] = comparison.city_series_count - comparison.march_file_count
    save(comparison, "march_source_reconciliation.csv")
    audit["city_series_march_total"] = int(comparison.city_series_count.sum())
    audit["city_minus_march_file"] = int(comparison.city_minus_march_file.sum())
    (OUT / "zone_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    counts = raw.loc[valid].groupby(["PULocationID", "date"]).size()
    dates = pd.date_range("2026-03-01", "2026-03-31")
    panel = counts.reindex(pd.MultiIndex.from_product([zones, dates],
        names=["zone_id", "date"]), fill_value=0).rename("actual").reset_index()
    for lag in (1, 2, 7):
        panel[f"lag_{lag}"] = panel.groupby("zone_id").actual.shift(lag)
    panel["roll_7"] = panel.groupby("zone_id").actual.transform(lambda s: s.shift(1).rolling(7).mean())
    panel["dow"] = panel.date.dt.dayofweek
    panel["weekend"] = (panel.dow >= 5).astype(int)
    panel["zone_split"] = np.where(panel.zone_id.isin(held), "unseen", "seen")
    panel = panel[panel.date >= "2026-03-08"].copy()
    cols = ["lag_1", "lag_2", "lag_7", "roll_7", "dow", "weekend"]
    train = (panel.date <= "2026-03-20") & (panel.zone_split == "seen")
    val = panel.date.between("2026-03-21", "2026-03-24") & (panel.zone_split == "seen")
    test = panel.date >= "2026-03-25"
    models = {"Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
              "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8,
                   min_samples_leaf=12, random_state=SEED, n_jobs=1)}
    val_rows = []
    for name, model in models.items():
        model.fit(panel.loc[train, cols], panel.loc[train, "actual"])
        val_rows.append({"model": name, **metrics(panel.loc[val, "actual"], model.predict(panel.loc[val, cols]))})
    save(pd.DataFrame(val_rows), "zone_validation_seen.csv")
    results = panel.loc[test, ["zone_id", "date", "zone_split", "actual"]].copy()
    results["Seasonal naive (7 days)"] = panel.loc[test, "lag_7"]
    results["Naive (previous day)"] = panel.loc[test, "lag_1"]
    for name, model in models.items():
        results[name] = model.predict(panel.loc[test, cols])
    # Remove the weekly history group, keeping all other model settings fixed.
    ab_cols = [c for c in cols if c not in ("lag_7", "roll_7")]
    ab = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=12,
                               random_state=SEED, n_jobs=1)
    ab.fit(panel.loc[train, ab_cols], panel.loc[train, "actual"])
    results["RF without weekly history"] = ab.predict(panel.loc[test, ab_cols])
    rows = []
    for split, group in results.groupby("zone_split"):
        for name in ["Seasonal naive (7 days)", "Naive (previous day)", "Ridge", "Random Forest", "RF without weekly history"]:
            rows.append({"zone_split": split, "model": name, **metrics(group.actual, group[name])})
    save(pd.DataFrame(rows), "zone_test_metrics.csv")
    save(results, "zone_test_predictions.csv")
    unseen = results[results.zone_split == "unseen"].copy()
    unseen["difference"] = (unseen["Random Forest"] - unseen.actual).abs() - (unseen["Seasonal naive (7 days)"] - unseen.actual).abs()
    zone_diff = unseen.groupby("zone_id").difference.mean().to_numpy()
    boot = rng.choice(zone_diff, size=(5000, len(zone_diff)), replace=True).mean(axis=1)
    save(pd.DataFrame([{"comparison": "RF minus seasonal MAE", "zones": len(zone_diff),
        "difference": zone_diff.mean(), "low_95": np.quantile(boot, .025),
        "high_95": np.quantile(boot, .975), "replicates": 5000}]), "zone_paired_interval.csv")
    # Geographic stress: no Manhattan labels are used for fitting.
    manhattan = lookup.loc[lookup.Borough == "Manhattan", "LocationID"].astype(int)
    in_manhattan = panel.zone_id.isin(manhattan)
    geo_train = (panel.date <= "2026-03-20") & ~in_manhattan
    geo_test = (panel.date >= "2026-03-25") & in_manhattan
    geo = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=12,
                                random_state=SEED, n_jobs=1).fit(
                                    panel.loc[geo_train, cols], panel.loc[geo_train, "actual"])
    geo_rows = []
    for name, pred in (("Random Forest", geo.predict(panel.loc[geo_test, cols])),
                       ("Seasonal naive (7 days)", panel.loc[geo_test, "lag_7"])):
        geo_rows.append({"held_out_borough": "Manhattan", "zones": panel.loc[geo_test, "zone_id"].nunique(),
                         "model": name, **metrics(panel.loc[geo_test, "actual"], pred)})
    save(pd.DataFrame(geo_rows), "borough_transfer.csv")
    metrics_frame = pd.DataFrame(rows)
    plot = metrics_frame.pivot(index="model", columns="zone_split", values="MAE")
    ax = plot.plot.barh(figsize=(9, 5), color=["#267a94", "#dc8844"])
    ax.set(xlabel="MAE (trips per zone-day)", title="March 25–31: seen and unseen zones")
    ax.figure.tight_layout(); ax.figure.savefig(FIG / "zone_generalization.png", dpi=160); plt.close(ax.figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    city_experiment()
    zone_experiment()
    (OUT / "protocol.json").write_text(json.dumps({"seed": SEED,
        "city_train": "Jan-Feb", "city_validation": "March", "city_test": "April",
        "zone_train": "March 8-20, seen zones only", "zone_validation": "March 21-24, seen zones",
        "zone_test": "March 25-31, seen and unseen zones",
        "zone_history": "Observed prior counts available for unseen zones; not zero-shot",
        "stress": "20% of dates March 18-April 29; 50% and 100% historical undercount",
        "test_status": "April was previously evaluated in Phase 3/4; stress is retrospective",
        "bootstrap": "5000 paired 7-day blocks for city; zone clusters for unseen zones"}, indent=2), encoding="utf-8")
    print("Final experiments completed:", OUT)


if __name__ == "__main__":
    main()
