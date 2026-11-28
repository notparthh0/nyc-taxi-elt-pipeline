"""
Step 4a: build the full-year 2023 hourly zone-demand table from the v2 lake.

Input : data/lake/trips_cleaned/year=2023/month=MM/*.parquet  (PySpark job, rules 1-7)
Output: research_results/tables/fy_hourly_demand_mart.parquet  (same aggregation as the dbt
        mart trips_hourly_demand: one row per pickup hour x pickup zone that has >= 1 trip)
        research_results/tables/R4a_fullyear_build.json            (counts + reconciliation)

The mart is checked against the counts the dbt build produced on DuckDB and Athena
(January 65,512 zone-hours / 2,881,138 trips; February 59,126 / 2,729,650).

Run from the repo root:  python3 research_results/scripts/04_build_fullyear.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAKE = os.path.join(ROOT, "data", "lake", "trips_cleaned", "year=2023")
TAB = os.path.join(ROOT, "research_results", "tables")
COLS = ["tpep_pickup_datetime", "PULocationID", "trip_distance", "fare_amount",
        "passenger_count", "total_amount", "trip_duration_minutes"]
EXPECTED = {1: (65512, 2881138), 2: (59126, 2729650)}

parts, months = [], {}
for m in range(1, 13):
    files = sorted(glob.glob(os.path.join(LAKE, f"month={m:02d}", "*.parquet")))
    t = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)
    t["ts"] = t["tpep_pickup_datetime"].dt.floor("h")
    g = (t.groupby(["ts", "PULocationID"])
           .agg(trip_count=("fare_amount", "size"), total_revenue=("total_amount", "sum"),
                avg_fare=("fare_amount", "mean"), avg_trip_distance=("trip_distance", "mean"),
                avg_passengers=("passenger_count", "mean"),
                avg_duration_mins=("trip_duration_minutes", "mean"))
           .reset_index().rename(columns={"PULocationID": "zone"}))
    months[m] = {"clean_trips": int(len(t)), "zone_hours": int(len(g)),
                 "pickup_min": str(t["tpep_pickup_datetime"].min()),
                 "pickup_max": str(t["tpep_pickup_datetime"].max())}
    if m in EXPECTED:
        months[m]["matches_dbt_counts"] = (len(g), int(g.trip_count.sum())) == EXPECTED[m]
    parts.append(g)
    print(m, months[m], flush=True)

mart = pd.concat(parts, ignore_index=True)
mart.to_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"), index=False)

zones_all = sorted(mart.zone.unique().tolist())
res = {
    "months": months,
    "total_clean_trips": int(mart.trip_count.sum()),
    "total_zone_hours_nonzero": int(len(mart)),
    "distinct_zones_with_trips": len(zones_all),
    "trips_in_unknown_zones_264_265": int(mart[mart.zone.isin([264, 265])].trip_count.sum()),
    "zones_list": zones_all,
}
with open(os.path.join(TAB, "R4a_fullyear_build.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print({k: v for k, v in res.items() if k not in ("months", "zones_list")})
