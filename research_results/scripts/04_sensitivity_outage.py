"""
Step 4e: sensitivity of the full-year results to a gap in the TLC source data.

The raw September 2023 file (raw/yellow_tripdata_2023-09.parquet) holds only ~4,600-5,700
records per day for 22-24 September (against ~100,000 on neighbouring days) and is partly
missing on 21 September; almost all remaining records there have a null passenger_count and
are removed by cleaning rule 3. Those hours therefore look like near-zero demand.

This script recomputes the main metrics from the per-day error sums of script
04_fullyear_experiments.py after excluding
  (a) the gap days 21-24 September, and
  (b) the gap days plus the 14 days after them (25 Sep - 8 Oct), whose lag-168/336 features
      point into the gap.
Output: research_results/tables/R4e_sensitivity.json
Run from the repo root:  python3 research_results/scripts/04_sensitivity_outage.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
d = pd.read_parquet(os.path.join(TAB, "fy_daily_errors.parquet"))
d["day"] = pd.to_datetime(d["day"])
models = sorted({c.split("|")[0] for c in d.columns if "|" in c})

raw = pd.read_parquet(os.path.join(ROOT, "raw", "yellow_tripdata_2023-09.parquet"), columns=["tpep_pickup_datetime", "passenger_count"])
raw = raw[(raw.tpep_pickup_datetime >= "2023-09-18") & (raw.tpep_pickup_datetime < "2023-09-28")]
gap_table = (raw.assign(day=raw.tpep_pickup_datetime.dt.date.astype(str))
                .groupby("day").agg(raw_records=("passenger_count", "size"),
                                    null_passenger_count=("passenger_count", lambda s: int(s.isna().sum())))
                .to_dict(orient="index"))
clean_trips = {str(k.date()): int(v) for k, v in d.set_index("day")["y"].items()
               if pd.Timestamp("2023-09-18") <= k <= pd.Timestamp("2023-09-27")}

scen = {"all_days": d.day.notna(),
        "excl_gap_21-24_Sep": ~d.day.between("2023-09-21", "2023-09-24"),
        "excl_gap_and_lag_window_21_Sep-8_Oct": ~d.day.between("2023-09-21", "2023-10-08")}


def met(sub, m):
    n = sub["n"].sum()
    return {"mae": round(float(sub[f"{m}|abs"].sum() / n), 3), "rmse": round(float(np.sqrt(sub[f"{m}|sq"].sum() / n)), 3)}


res = {"gap_raw_records": gap_table, "clean_trips_per_day": clean_trips, "scenarios": {}}
for s, mask in scen.items():
    sub = d[mask.to_numpy()]
    M = {m: met(sub, m) for m in models}
    opt = {}
    for lr in ("xgb", "lgb"):
        for fs in ("CAL", "CAL_T", "DAY", "HOUR", "LEAK_AVG", "LEAK_REV"):
            ro, ra, bl = M[f"{lr}_{fs}_ROLL"], M[f"{lr}_{fs}_RAND"], M[f"{lr}_{fs}_BLOCK"]
            opt[f"{lr}_{fs}"] = {"rand_rmse_optimism_pct": round(100 * (ro["rmse"] - ra["rmse"]) / ro["rmse"], 1),
                                 "block_rmse_optimism_pct": round(100 * (ro["rmse"] - bl["rmse"]) / ro["rmse"], 1),
                                 "rand_mae_optimism_pct": round(100 * (ro["mae"] - ra["mae"]) / ro["mae"], 1)}
    res["scenarios"][s] = {"days": int(mask.sum()), "metrics": M, "protocol_optimism": opt}
# Where does the remaining random-CV advantage of the day-ahead model come from? (primary window)
# Per-day difference in squared error between blocked and random CV (positive = RAND better).
p = d[scen["excl_gap_21-24_Sep"].to_numpy()].copy()
diff = p["xgb_DAY_BLOCK|sq"] - p["xgb_DAY_RAND|sq"]
HOL = pd.to_datetime(["2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10",
                      "2023-11-11", "2023-11-23", "2023-12-25"])
special = p.day.isin(HOL) | p.day.between("2023-09-25", "2023-10-08")
top = diff.sort_values(ascending=False)
res["lag_residual_decomposition"] = {
    "pair": "xgb_DAY: BLOCK minus RAND, squared error summed per day, primary window",
    "total_sq_diff": round(float(diff.sum()), 1),
    "top_n": 10, "top_n_share_pct": round(100 * float(top.head(10).sum() / diff.sum()), 1),
    "top_n_days": [str(x.date()) for x in p.loc[top.head(10).index, "day"]],
    "holiday_and_postgap_share_pct": round(100 * float(diff[special].sum() / diff.sum()), 1),
    "holiday_and_postgap_day_share_pct": round(100 * float(special.mean()), 1),
    "holiday_and_postgap_days": int(special.sum()),
}
print(res["lag_residual_decomposition"])
# monthly MAE on the primary window (for the Fig. 4a text)
pm = p.assign(month=p.day.dt.month).groupby("month").sum(numeric_only=True)
res["sep_oct_split_mae"] = {lab: {m: round(float(d[d.day.between(x, y)][f"{m}|abs"].sum() / d[d.day.between(x, y)]["n"].sum()), 3)
                                     for m in ("BASE_hist_mean_zhd", "BASE_snaive4wk", "xgb_DAY_ROLL", "xgb_CAL_ROLL")}
                              for lab, (x, y) in {"1-20 Sep": ("2023-09-01", "2023-09-20"), "25-30 Sep": ("2023-09-25", "2023-09-30"),
                                                  "1-8 Oct": ("2023-10-01", "2023-10-08"), "9-31 Oct": ("2023-10-09", "2023-10-31")}.items()}
res["monthly_mae_primary"] = {m: {str(k): round(float(v), 3) for k, v in (pm[f"{m}|abs"] / pm["n"]).items()} for m in models}
with open(os.path.join(TAB, "R4e_sensitivity.json"), "w") as fh:
    json.dump(res, fh, indent=2)
for s, v in res["scenarios"].items():
    M = v["metrics"]
    print(s, v["days"], "days")
    for m in ("BASE_hist_mean_zhd", "BASE_snaive4wk", "xgb_CAL_ROLL", "xgbtuned_CAL_ROLL", "xgb_DAY_ROLL", "xgb_HOUR_ROLL",
              "BASE_naive1", "xgb_CAL_ROLL_zoneint", "xgb_CAL_ROLL_nonzerotrain", "xgb_DAY_ROLL_nonzerotrain", "xgb_LEAK_AVG_ROLL"):
        print(f"   {m:30s} {M[m]}")
    print("   optimism xgb:", {k: (o["rand_rmse_optimism_pct"], o["block_rmse_optimism_pct"]) for k, o in v["protocol_optimism"].items() if k.startswith("xgb")})
print(gap_table)
