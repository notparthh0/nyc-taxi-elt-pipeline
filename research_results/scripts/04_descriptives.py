"""
Step 4f: descriptive statistics quoted in the paper (data section).

Inputs : research_results/tables/fy_hourly_demand_mart.parquet, R4a_fullyear_build.json,
         data/lake/trips_cleaned/_reports/quality_2023-MM.json
Output : research_results/tables/R4f_descriptives.json
Run from the repo root:  python3 research_results/scripts/04_descriptives.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
res = {}

q = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "data/lake/trips_cleaned/_reports/quality_2023-*.json")))]
rules = {}
for r in q:
    for k, v in r["removed_by_rule_in_order"].items():
        rules[k] = rules.get(k, 0) + v
raw = sum(r["raw_rows"] for r in q); clean = sum(r["clean_rows"] for r in q)
res["cleaning"] = {"raw_records": raw, "clean_trips": clean, "removed": raw - clean,
                   "removed_pct": round(100 * (raw - clean) / raw, 2),
                   "removed_by_rule": {k: {"rows": v, "pct_of_raw": round(100 * v / raw, 2)} for k, v in rules.items()},
                   "clean_ratio_min": min(r["clean_ratio"] for r in q), "clean_ratio_max": max(r["clean_ratio"] for r in q),
                   "clean_ratio_by_month": {r["month"]: r["clean_ratio"] for r in q},
                   "all_passed_gate": all(r["passed_quality_gate"] for r in q), "min_clean_ratio_gate": q[0]["min_clean_ratio"],
                   "spark_version": q[0]["spark_version"]}

m = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
res["mart_rows_incl_codes_264_265"] = int(len(m))
codes = m.zone.isin([264, 265])
res["trips_codes_264_265"] = int(m.loc[codes, "trip_count"].sum())
res["trips_codes_264_265_pct"] = round(100 * float(m.loc[codes, "trip_count"].sum() / m.trip_count.sum()), 2)
m = m[~codes]
zt = m.groupby("zone").trip_count.sum().sort_values(ascending=False)
cum = zt.cumsum() / zt.sum()
n = len(zt)
res["zones"] = n
res["concentration"] = {f"top_{p}pct_zones_trip_share_pct": round(100 * float(cum.iloc[int(np.ceil(n * p / 100)) - 1]), 1)
                        for p in (1, 5, 10, 20, 50)}
res["concentration"]["busiest_zone"] = int(zt.index[0])
res["concentration"]["busiest_zone_trips"] = int(zt.iloc[0])
res["nonzero_zone_hours"] = int(len(m))
res["trips_per_nonzero_zone_hour"] = {"mean": round(float(m.trip_count.mean()), 2), "median": float(m.trip_count.median()),
                                      "max": int(m.trip_count.max())}
grid_cells = n * 8760
res["grid_cells"] = grid_cells
res["grid_zero_share_pct"] = round(100 * (1 - len(m) / grid_cells), 2)
res["grid_mean_trips"] = round(float(m.trip_count.sum() / grid_cells), 3)
with open(os.path.join(TAB, "R4f_descriptives.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=1))
