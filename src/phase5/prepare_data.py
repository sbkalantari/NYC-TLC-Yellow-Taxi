"""Optionally download official TLC inputs and reconcile them with the committed series."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUT = ROOT / "outputs/final"
DAILY = ROOT / "outputs/tables/daily_demand_2026_jan_apr.csv"
BASE = "https://d37ci6vzurychx.cloudfront.net"
MONTHS = [f"2026-{month:02d}" for month in range(1, 5)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing official monthly files")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    series, manifest, contributions = [], [], []
    for month in MONTHS:
        name = f"yellow_tripdata_{month}.parquet"
        path = RAW / name
        url = f"{BASE}/trip-data/{name}"
        if not path.exists():
            if not args.download:
                raise FileNotFoundError(f"{path}; use --download to fetch official TLC files")
            temporary = path.with_suffix(".part")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest.append({"file": name, "url": url, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
        times = pd.to_datetime(pd.read_parquet(path, columns=["tpep_pickup_datetime"]).iloc[:, 0], errors="coerce")
        daily = times.dropna().dt.floor("D").value_counts().sort_index()
        series.append(daily)
        contributions.extend({"source_month": month, "pickup_date": date, "trips": int(count)}
                             for date, count in daily.items())
    counts = pd.concat(series).groupby(level=0).sum().sort_index()
    dates = pd.date_range("2026-01-01", "2026-04-30")
    committed = pd.read_csv(DAILY, parse_dates=["pickup_date"]).set_index("pickup_date").trip_count
    result = pd.DataFrame({"date": dates, "rebuilt": counts.reindex(dates, fill_value=0).to_numpy(),
                           "committed": committed.reindex(dates).to_numpy()})
    result["difference"] = result.rebuilt - result.committed
    result.to_csv(OUT / "source_rebuild_comparison.csv", index=False)
    pd.DataFrame(contributions).to_csv(OUT / "source_month_contributions.csv", index=False)
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if result.difference.ne(0).any():
        raise ValueError("Source mismatch: inspect source_rebuild_comparison.csv before reporting.")
    print("Days with differences:", int((result.difference != 0).sum()),
          "net difference:", int(result.difference.sum()))


if __name__ == "__main__":
    main()
