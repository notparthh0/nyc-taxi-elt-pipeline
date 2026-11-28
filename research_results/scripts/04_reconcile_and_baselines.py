"""
Step 4g: two checks used in the paper.

  (1) Reconciliation: the hourly table rebuilt from the cleaned lake partitions
      (fy_hourly_demand_mart.parquet, script 04_build_fullyear.py) against the dbt mart
      nyc_taxi.trips_hourly_demand in data/lake/warehouse.duckdb, for all 12 months (read-only).
  (2) Best admissible baseline per information setting and metric. A baseline is admissible for a
      setting if it only uses information available at that setting's issue time: calendar-only ->
      training mean, historical mean; day-ahead -> also naive t-24, seasonal naive, four-week mean;
      hour-ahead -> also naive t-1. Paired moving-block bootstrap (7-day blocks, 2,000 resamples,
      seed 42) over the 271 primary days, from fy_daily_errors_primary.parquet.
  (3) Ratio of mean forecast to mean actual demand for the example zones of Fig. 5.

Output: research_results/tables/R4g_reconcile_baselines.json
Run from the repo root:  python3 research_results/scripts/04_reconcile_and_baselines.py   (needs duckdb)
Author: Parth Alagh (USICT, GGSIPU)
"""
import json, os
import numpy as np
import pandas as pd
import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
res = {}

# (1) reconciliation with the dbt warehouse
con = duckdb.connect(os.path.join(ROOT, "data", "lake", "warehouse.duckdb"), read_only=True)
dbt = {r[0]: (int(r[1]), int(r[2])) for r in con.sql(
    "select month_key, count(*), sum(trip_count) from nyc_taxi.trips_hourly_demand group by 1").fetchall()}
con.close()
mart = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
mart["month_key"] = mart.ts.dt.strftime("%Y-%m")
ours = {k: (int(len(g)), int(g.trip_count.sum())) for k, g in mart.groupby("month_key")}
res["reconciliation"] = {"months_compared": len(dbt), "all_match": dbt == ours,
                         "dbt_zone_hours_total": sum(v[0] for v in dbt.values()), "dbt_trips_total": sum(v[1] for v in dbt.values())}

# (2) best admissible baseline per setting and metric
R = json.load(open(os.path.join(TAB, "R4_fullyear_results.json")))
M = R["metrics_all_rows"]
D = pd.read_parquet(os.path.join(TAB, "fy_daily_errors_primary.parquet"))
CAL_B = ["BASE_train_mean", "BASE_hist_mean_zhd"]
DAY_B = CAL_B + ["BASE_naive24", "BASE_snaive168", "BASE_snaive4wk"]
HOUR_B = DAY_B + ["BASE_naive1"]
SETTINGS = {"calendar": (CAL_B, ["xgb_CAL_ROLL", "xgbtuned_CAL_ROLL", "lgb_CAL_ROLL"]),
            "day_ahead": (DAY_B, ["xgb_DAY_ROLL", "xgbtuned_DAY_ROLL", "lgb_DAY_ROLL"]),
            "hour_ahead": (HOUR_B, ["xgb_HOUR_ROLL", "lgb_HOUR_ROLL"])}
rng = np.random.default_rng(42)
L, B, nd = 7, 2000, len(D)
starts = rng.integers(0, nd - L + 1, size=(B, int(np.ceil(nd / L))))
samp = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :nd]
n = D["n"].to_numpy()[samp].sum(1)


def boot(a, b, met):
    suf = "abs" if met == "mae" else "sq"
    f = (lambda s: s / n) if met == "mae" else (lambda s: np.sqrt(s / n))
    da = f(D[f"{a}|{suf}"].to_numpy()[samp].sum(1)); db = f(D[f"{b}|{suf}"].to_numpy()[samp].sum(1))
    return [round(float(np.percentile(da - db, 2.5)), 3), round(float(np.percentile(da - db, 97.5)), 3)]


res["best_baseline"] = {}
for s, (bases, models) in SETTINGS.items():
    out = {}
    for met in ("mae", "rmse"):
        best = min(bases, key=lambda b: M[b][met])
        out[met] = {"best_baseline": best, "best_value": M[best][met], "models": {}}
        for m in models:
            out[met]["models"][m] = {"value": M[m][met], "gain_pct": round(100 * (M[best][met] - M[m][met]) / M[best][met], 1),
                                     "diff": round(M[m][met] - M[best][met], 3), "ci95": boot(m, best, met)}
    res["best_baseline"][s] = out

# (3) example zones: ratio of mean forecast to mean actual over the plotted week
ser = pd.read_parquet(os.path.join(TAB, "fy_series_examples.parquet"))
res["example_zone_ratios"] = {str(z): {m: round(float(g[m].mean() / g["actual"].mean()), 3)
                                       for m in ("xgb_CAL_ROLL", "xgb_CAL_ROLL_zoneint", "BASE_snaive4wk")}
                              | {"mean_actual": round(float(g["actual"].mean()), 3)}
                              for z, g in ser.groupby("zone")}
with open(os.path.join(TAB, "R4g_reconcile_baselines.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=1))
