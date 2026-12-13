#!/usr/bin/env python
"""Aggregate monthly NYC TLC Yellow Taxi Parquet files into a daily pickup series.

Expected inputs:
  data/raw/yellow_tripdata_2026-01.parquet ... 2026-04.parquet

Counts rows by the calendar date of tpep_pickup_datetime. Does not remove
unusual daily counts. Writes the 120-day modelling series and monthly audit.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "tables"
AUDIT = ROOT / "outputs" / "phase3"
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    parts = []
    for month in MONTHS:
        path = RAW / f"yellow_tripdata_{month}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")
        frame = pd.read_parquet(path, columns=["tpep_pickup_datetime"])
        pickup = pd.to_datetime(frame["tpep_pickup_datetime"], errors="coerce")
        parts.append(pickup.dropna().dt.floor("D").value_counts().rename_axis("pickup_date").rename("trip_count"))
    daily = pd.concat(parts).groupby(level=0).sum().sort_index()
    expected = pd.date_range("2026-01-01", "2026-04-30", freq="D")
    daily = daily.reindex(expected, fill_value=0)
    result = daily.rename_axis("pickup_date").reset_index()
    result["pickup_date"] = result["pickup_date"].dt.strftime("%Y-%m-%d")
    result.to_csv(OUT / "daily_demand_2026_jan_apr.csv", index=False)

    audit = result.copy()
    audit["month"] = audit["pickup_date"].str[:7]
    summary = audit.groupby("month").agg(
        days=("pickup_date", "count"),
        unique_days=("pickup_date", "nunique"),
        total_trips=("trip_count", "sum"),
        min_daily=("trip_count", "min"),
        max_daily=("trip_count", "max"),
    ).reset_index()
    summary.to_csv(AUDIT / "monthly_data_audit.csv", index=False)
    print(summary.to_string(index=False))
    print("Daily series:", len(result), "rows; date range", result.pickup_date.min(), "to", result.pickup_date.max())


if __name__ == "__main__":
    main()
