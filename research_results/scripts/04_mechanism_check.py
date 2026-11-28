"""
Step 4d: mechanism checks for two findings of the full-year study (script 04_fullyear_experiments.py).

  M1  Why is random CV optimistic? Under the rolling origin the model never sees the test month,
      so the `month` feature must be extrapolated, while random CV trains on the same month.
      -> repeat CAL and DAY without `month` under ROLL, BLOCK and RAND.
  M2  Why do post-trip averages help on the zero-filled grid? An average exists only in hours
      that had a trip. -> CAL + a 0/1 "had at least one trip" flag (pure missingness information),
      and CAL + averages restricted to rows with trips is reported in R4 (metrics_nonzero_rows).

Same grid, primary evaluation rows (April-December without 21-24 September), folds, learner
settings and seed as script 04_fullyear_experiments.py.
Output: research_results/tables/R4d_mechanism.json
Run from the repo root:  python3 research_results/scripts/04_mechanism_check.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import json, os, time
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
SEED = 42
T0 = time.time()
mart = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
mart = mart[~mart.zone.isin([264, 265])]
ZONES = np.sort(mart.zone.unique())
HOURS = pd.date_range("2023-01-01 00:00", "2023-12-31 23:00", freq="h")
g = pd.MultiIndex.from_product([HOURS, ZONES], names=["ts", "zone"]).to_frame(index=False)
g = g.merge(mart[["ts", "zone", "trip_count"]], how="left", on=["ts", "zone"])
g["trip_count"] = g["trip_count"].fillna(0).astype("float32")
HOL = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
                      "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10", "2023-11-11", "2023-11-23", "2023-12-25"])
g["hour"] = g.ts.dt.hour; g["dow"] = g.ts.dt.dayofweek + 1; g["month"] = g.ts.dt.month
g["doy"] = g.ts.dt.dayofyear; g["hol"] = g.ts.dt.normalize().isin(HOL).astype(int)
wide = g.pivot(index="ts", columns="zone", values="trip_count")
for k in (24, 48, 168, 336):
    g[f"lag{k}"] = wide.shift(k).to_numpy(dtype="float32").ravel()
g["had_trip"] = (g["trip_count"] > 0).astype(int)
g["zone_cat"] = pd.Categorical(g["zone"], categories=ZONES)
Y = g["trip_count"].to_numpy(); TSV = g["ts"].to_numpy(); MON = g["month"].to_numpy()
E = (g.ts >= "2023-04-01").to_numpy(); yE = Y[E]
# primary rows: drop 21-24 Sep 2023 (gap in the TLC source file; see script 04_fullyear_experiments.py)
dE = g.loc[E, "ts"].dt.normalize().to_numpy()
KEEP = ~((dE >= np.datetime64("2023-09-21")) & (dE <= np.datetime64("2023-09-24")))
P = dict(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
         tree_method="hist", n_jobs=-1, verbosity=0, random_state=SEED, enable_categorical=True)


def fit(cols, tr, te):
    m = XGBRegressor(**P).fit(g.loc[tr, cols], Y[tr])
    return np.clip(m.predict(g.loc[te, cols]), 0, None)


def run(proto, cols):
    oof = np.full(len(g), np.nan)
    if proto == "ROLL":
        for mm in range(4, 13):
            te = MON == mm; oof[te] = fit(cols, TSV < np.datetime64(f"2023-{mm:02d}-01"), te)
    elif proto == "RAND":
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(np.arange(len(g))):
            tr = np.zeros(len(g), bool); tr[a] = True; te = np.zeros(len(g), bool); te[b] = True
            oof[te] = fit(cols, tr, te)
    elif proto == "BLOCK":
        blk = np.minimum((g["doy"].to_numpy() - 1) // 73, 4)
        for k in range(5):
            te = blk == k; oof[te] = fit(cols, ~te, te)
    e = (oof[E] - yE)[KEEP]          # primary evaluation rows
    return {"mae": round(float(np.abs(e).mean()), 3), "rmse": round(float(np.sqrt((e ** 2).mean())), 3)}


CAL = ["hour", "dow", "month", "hol", "zone_cat"]
CAL_NOM = ["hour", "dow", "hol", "zone_cat"]
DAY_NOM = CAL_NOM + ["lag24", "lag48", "lag168", "lag336"]
res = {}
for name, cols in (("CAL_without_month", CAL_NOM), ("DAY_without_month", DAY_NOM)):
    res[name] = {p: run(p, cols) for p in ("ROLL", "BLOCK", "RAND")}
    r = res[name]
    r["rand_rmse_optimism_pct"] = round(100 * (r["ROLL"]["rmse"] - r["RAND"]["rmse"]) / r["ROLL"]["rmse"], 1)
    r["rand_mae_optimism_pct"] = round(100 * (r["ROLL"]["mae"] - r["RAND"]["mae"]) / r["ROLL"]["mae"], 1)
    print(f"[{time.time()-T0:6.0f}s]", name, r, flush=True)
res["CAL_plus_had_trip_flag_ROLL"] = run("ROLL", CAL + ["had_trip"])
print(f"[{time.time()-T0:6.0f}s]", "CAL+had_trip", res["CAL_plus_had_trip_flag_ROLL"], flush=True)
with open(os.path.join(TAB, "R4d_mechanism.json"), "w") as fh:
    json.dump(res, fh, indent=2)
