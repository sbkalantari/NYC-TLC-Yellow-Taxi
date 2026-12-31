"""March plausibility checks. Flags are overlapping diagnostics only."""
from pathlib import Path
import pandas as pd
import numpy as np
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def audit():
    raw = ROOT / "data/raw/yellow_tripdata_2026-03.parquet"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        tmp = raw.with_suffix(".download")
        urllib.request.urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/" + raw.name, tmp)
        tmp.replace(raw)
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "fare_amount"]
    a = pd.read_parquet(raw, columns=cols)
    a = a[a[cols[0]].between("2026-03-01","2026-04-01",inclusive="left")]
    minutes = (a[cols[1]] - a[cols[0]]).dt.total_seconds() / 60
    miles, fare = a.trip_distance, a.fare_amount
    valid = (minutes > 0) & (miles > 0) & np.isfinite(miles)
    speed = miles.div(minutes.where(valid)) * 60
    flags = {"all": valid | ~valid, "nonpositive_duration": minutes <= 0,
             "zero_distance": miles == 0, "negative_fare": fare < 0,
             "positive_duration_distance": valid, "above_60": speed > 60,
             "above_80": speed > 80, "above_100": speed > 100,
             "above_80_under_minute": (speed > 80) & (minutes < 1),
             "above_80_nonpositive_fare": (speed > 80) & (fare <= 0)}
    rows = []
    for label, mask in flags.items():
        rows.append(dict(group=label, count=int(mask.sum()), share_all=mask.mean(),
                         median_minutes=minutes[mask].median(), median_miles=miles[mask].median(),
                         median_fare_usd=fare[mask].median(), median_mph=speed[mask].median() if speed[mask].notna().any() else np.nan))
    out = ROOT / "outputs/phase4"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).set_index("group")
    summary.to_csv(out / "trip_quality_march.csv")
    return summary


if __name__ == "__main__":
    print(audit().to_string())
