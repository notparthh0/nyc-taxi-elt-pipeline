"""
Step 4c: Study 1 of the paper - the original one-month setup, recomputed on the v2 lake.

Input : research_results/tables/fy_hourly_demand_mart.parquet (script 04_build_fullyear.py),
        January 2023 only: 65,512 zone-hours, 2,881,138 trips (identical to the dbt mart).
Output: research_results/tables/R4c_january_results.json

The setup is the one the original pipeline used (transform/xgboost_demand_model.py):
  rows    = zone-hours with at least one trip (the dbt mart has no zero rows)
  target  = trips per zone-hour
  features= hour, weekday, month, pickup zone as an integer ID
  split   = last 20% of days held out (train up to and including 25 Jan, test 26-31 Jan)
  model   = XGBoost, 300 trees, depth 6, learning rate 0.08, subsample 0.8, colsample 0.8
Every XGBoost number is the mean +- sd over 5 seeds.

Run from the repo root:  python3 research_results/scripts/04_january_replication.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import json, os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
SEEDS = [42, 1, 2, 3, 4]
P = dict(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
         tree_method="hist", n_jobs=-1, verbosity=0)
T = "trip_count"
A = ["pickup_hour", "pickup_day_of_week", "pickup_month", "pulocationid"]
LAGS = ["lag_1h", "lag_2h", "lag_24h"]
LEAKY = ["avg_trip_distance", "avg_fare", "avg_passengers", "avg_duration_mins"]


def met(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    return {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean()),
            "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "bias": float(e.mean())}


def rnd(r):
    return {k: round(v, 4 if k == "r2" else 2) for k, v in r.items()}


def summ(rs):
    out = {}
    for k in rs[0]:
        v = [r[k] for r in rs]
        out[k] = round(float(np.mean(v)), 4 if k == "r2" else 2)
        out[k + "_sd"] = round(float(np.std(v)), 4 if k == "r2" else 2)
    return out


def xgb(tr, te, f, seed, cat=False):
    return XGBRegressor(**P, random_state=seed, enable_categorical=cat).fit(tr[f], tr[T]).predict(te[f])


m = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
d = m[m.ts < "2023-02-01"].rename(columns={"zone": "pulocationid"}).copy()
d["pickup_date"] = d.ts.dt.normalize()
d["pickup_hour"] = d.ts.dt.hour
d["pickup_day_of_week"] = d.ts.dt.dayofweek + 1
d["pickup_month"] = d.ts.dt.month
res = {"rows": int(len(d)), "trips": int(d[T].sum()), "zones": int(d.pulocationid.nunique()),
       "trip_count_range": [int(d[T].min()), int(d[T].max())], "trip_count_mean": round(float(d[T].mean()), 2)}

# lags from the complete January grid (missing zone-hour = 0 trips)
grid = d.pivot_table(index="ts", columns="pulocationid", values=T, aggfunc="sum")
grid = grid.reindex(pd.date_range("2023-01-01", "2023-01-31 23:00", freq="h")).fillna(0)
for name, k in [("lag_1h", 1), ("lag_2h", 2), ("lag_24h", 24), ("lag_168h", 168)]:
    s = grid.shift(k).stack().rename(name).reset_index().rename(columns={"level_0": "ts"})
    d = d.merge(s, on=["ts", "pulocationid"], how="left")
d[LAGS + ["lag_168h"]] = d[LAGS + ["lag_168h"]].fillna(0)
d = d.sort_values(["ts", "pulocationid"]).reset_index(drop=True)

cut = d.pickup_date.quantile(0.80)
tr, te = d[d.pickup_date <= cut], d[d.pickup_date > cut]
res["split"] = {"train_until_inclusive": str(cut.date()), "test_from": str(te.pickup_date.min().date()),
                "test_to": str(te.pickup_date.max().date()), "train_rows": int(len(tr)), "test_rows": int(len(te))}

# ---- main model + baselines on the test rows (non-zero zone-hours only, as in the mart)
res["model_temporal_5seeds"] = summ([met(te[T], xgb(tr, te, A, s)) for s in SEEDS])
base = {"training_mean": np.full(len(te), tr[T].mean())}
for name, keys in [("zone_mean", ["pulocationid"]), ("zone_hour_mean", ["pulocationid", "pickup_hour"]),
                   ("zone_hour_weekday_mean", ["pulocationid", "pickup_hour", "pickup_day_of_week"])]:
    tab = tr.groupby(keys)[T].mean().rename("b").reset_index()
    base[name] = te.merge(tab, how="left", on=keys)["b"].fillna(tr[T].mean()).to_numpy()
base["naive_lag24"] = te["lag_24h"].to_numpy()
base["seasonal_naive_lag168"] = te["lag_168h"].to_numpy()
res["baselines_test"] = {k: rnd(met(te[T], v)) for k, v in base.items()}

# ---- E1: validation protocols (feature set A)
e1 = {}
e1["random_80_20"] = summ([met(b[T], xgb(a, b, A, s)) for s in SEEDS
                           for a, b in [train_test_split(d, test_size=0.2, random_state=s)]])
kf = []
for s in SEEDS:
    oof = np.zeros(len(d))
    for a, b in KFold(5, shuffle=True, random_state=s).split(d):
        oof[b] = xgb(d.iloc[a], d.iloc[b], A, s)
    kf.append(met(d[T], oof))
e1["random_5fold_cv"] = summ(kf)
e1["temporal_holdout"] = res["model_temporal_5seeds"]
ro = []
for s in SEEDS:
    ys, ps = [], []
    for day in sorted(te.pickup_date.unique()):
        a, b = d[d.pickup_date < day], d[d.pickup_date == day]
        ys.append(b[T].to_numpy()); ps.append(xgb(a, b, A, s))
    ro.append(met(np.concatenate(ys), np.concatenate(ps)))
e1["rolling_origin_daily"] = summ(ro)
res["E1_protocols"] = e1

# ---- E2: feature sets x protocol
sets = {"A": A, "A+lags(1,2,24h)": A + LAGS, "A+post-trip averages": A + LEAKY, "A+total revenue": A + ["total_revenue"]}
e2 = {}
for lab, f in sets.items():
    e2[lab] = {"temporal": summ([met(te[T], xgb(tr, te, f, s)) for s in SEEDS]),
               "random_80_20": summ([met(b[T], xgb(a, b, f, s)) for s in SEEDS
                                     for a, b in [train_test_split(d, test_size=0.2, random_state=s)]])}
res["E2_feature_sets"] = e2

# ---- E3: zone encoding + demand tiers (temporal holdout, set A)
cats = sorted(d.pulocationid.unique())
trc, tec = tr.copy(), te.copy()
for x in (trc, tec):
    x["pulocationid"] = pd.Categorical(x["pulocationid"], categories=cats)
vol = tr.groupby("pulocationid")[T].sum()
q80, q50 = vol.quantile(0.8), vol.quantile(0.5)
tier = te.pulocationid.map(lambda z: "high" if vol.get(z, 0) >= q80 else ("medium" if vol.get(z, 0) >= q50 else "low")).to_numpy()
enc = {}
for lab, (a, b, cat) in {"integer_zone": (tr, te, False), "categorical_zone": (trc, tec, True)}.items():
    allr, tiers = [], {t: [] for t in ("high", "medium", "low")}
    for s in SEEDS:
        p = xgb(a, b, A, s, cat)
        allr.append(met(te[T], p))
        for t in tiers:
            mask = tier == t
            r = met(te[T].to_numpy()[mask], p[mask]); r.pop("r2")
            r["mean_pred"] = float(p[mask].mean()); tiers[t].append(r)
    enc[lab] = {"all": summ(allr), "tiers": {t: summ(v) for t, v in tiers.items()}}
enc["tier_info"] = {t: {"zones": int(len(set(te.pulocationid[tier == t]))), "test_rows": int((tier == t).sum()),
                        "mean_actual": round(float(te[T].to_numpy()[tier == t].mean()), 2)} for t in ("high", "medium", "low")}
res["E3_zone_encoding"] = enc

# ---- E4: share of zero zone-hours in the test period (zones seen in January)
gt = grid.loc[grid.index.normalize() > cut]
res["E4_zero_share_test_grid_pct"] = round(100 * float((gt.to_numpy() == 0).mean()), 1)
res["E4_test_grid_cells"] = int(gt.size)

with open(os.path.join(TAB, "R4c_january_results.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=1))
