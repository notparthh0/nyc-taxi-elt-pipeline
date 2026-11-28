"""
Step 4b: full-year 2023 evaluation study (Study 2 of the paper).

Input : research_results/tables/fy_hourly_demand_mart.parquet   (script 04_build_fullyear.py)
Output: research_results/tables/R4_fullyear_results.json         (every number used in the paper)
        research_results/tables/fy_daily_errors.parquet           (per-day error sums per model)
        research_results/tables/fy_monthly_errors.parquet         (per-month error sums per model)
        research_results/tables/fy_series_examples.parquet        (predictions for example zones)

Design
  * Unit: pickup zone x hour. 260 TLC zones (264 "Unknown" and 265 "Outside of NYC" excluded),
    all 8,760 hours of 2023, zero-filled -> 2,277,600 rows.
  * Evaluation window E: 1 April - 31 December 2023 (275 days). Every protocol produces an
    out-of-sample prediction for exactly the same rows of E, so protocols are compared on
    identical targets.
  * Protocols
      RAND  5-fold cross-validation with shuffled rows (out-of-fold predictions)
      BLOCK 5-fold blocked cross-validation: 5 contiguous 73-day blocks, not shuffled
      ROLL  rolling origin, expanding window, monthly: train on everything before month m,
            predict month m, for m = April ... December (9 folds)
  * Forecast settings (feature sets). Zone is categorical unless stated otherwise.
      CAL       calendar only: hour, weekday, month, US federal holiday flag, zone
      CAL_T     CAL + day of year (a feature that identifies the date)
      DAY       day-ahead:  CAL + demand lags 24, 48, 168, 336 h (all known at midnight before)
      HOUR      hour-ahead: CAL + demand lags 1, 2, 24, 168 h
      LEAK_AVG  CAL + same-hour averages of fare, distance, passengers, duration (post-trip)
      LEAK_REV  CAL + same-hour total revenue (post-trip and proportional to the trip count)
  * Learners: XGBoost (pipeline configuration), LightGBM (comparable configuration),
    XGBoost tuned on a temporal slice (train Jan-Feb, validate March; never sees E).
  * Baselines: zone x hour x weekday historical mean (rolling), seasonal naive (lag 168),
    mean of the same hour in the previous 4 weeks, naive lag 24, naive lag 1, training mean.
  * Primary evaluation rows: E without 21-24 September 2023. The raw TLC file for September
    holds only ~5,000 records per day on 22-24 September (about 5% of a normal day) and is partly
    missing on 21 September, so those hours do not measure demand. Models are still trained on
    all hours; metrics over all 275 days are also saved (metrics_all_days_incl_gap).
  * Uncertainty: moving-block bootstrap over the 271 primary days (block 7 days, 2,000 resamples)
    for paired differences between two models on the same rows.

Run from the repo root:  python3 research_results/scripts/04_fullyear_experiments.py
Set QUICK=1 for a fast smoke test (two folds, few trees). Author: Parth Alagh (USICT, GGSIPU)
"""
import json, os, platform, time
import numpy as np
import pandas as pd
import sklearn, xgboost, lightgbm
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

QUICK = os.environ.get("QUICK") == "1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
OUTJ = os.path.join(TAB, "R4_fullyear_results_QUICK.json" if QUICK else "R4_fullyear_results.json")
SEED = 42
NTREE = 30 if QUICK else 300
EVAL_START = pd.Timestamp("2023-11-01" if QUICK else "2023-04-01")
FOLD_MONTHS = [11, 12] if QUICK else list(range(4, 13))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------- data
mart = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
mart = mart[~mart.zone.isin([264, 265])]
ZONES = np.sort(mart.zone.unique())
HOURS = pd.date_range("2023-01-01 00:00", "2023-12-31 23:00", freq="h")
g = pd.MultiIndex.from_product([HOURS, ZONES], names=["ts", "zone"]).to_frame(index=False)
g = g.merge(mart, how="left", on=["ts", "zone"])          # rows are ts-major, zone-minor
g["trip_count"] = g["trip_count"].fillna(0).astype("float32")
g["total_revenue"] = g["total_revenue"].fillna(0.0)
# post-trip averages stay NaN in hours without trips (they do not exist there)

# US federal holidays 2023 (date and observed date), OPM schedule
HOLIDAYS = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29",
                           "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10",
                           "2023-11-11", "2023-11-23", "2023-12-25"])
g["hour"] = g.ts.dt.hour.astype("int16")
g["dow"] = (g.ts.dt.dayofweek + 1).astype("int16")
g["month"] = g.ts.dt.month.astype("int16")
g["doy"] = g.ts.dt.dayofyear.astype("int16")
g["hol"] = g.ts.dt.normalize().isin(HOLIDAYS).astype("int8")
g["day"] = g.ts.dt.normalize()

wide = g.pivot(index="ts", columns="zone", values="trip_count")
assert list(wide.columns) == list(ZONES) and len(wide) == len(HOURS)
for k in (1, 2, 24, 48, 168, 336, 504, 672):
    g[f"lag{k}"] = wide.shift(k).to_numpy(dtype="float32").ravel()
g["snaive4"] = g[["lag168", "lag336", "lag504", "lag672"]].mean(axis=1, skipna=False)

g["zone_int"] = g["zone"].astype("int32")
g["zone_cat"] = pd.Categorical(g["zone"], categories=ZONES)

Y = g["trip_count"].to_numpy()
E = (g.ts >= EVAL_START).to_numpy()
E_IDX = np.flatnonzero(E)
yE = Y[E]
dayE = g.loc[E, "day"].to_numpy()
monthE = g.loc[E, "month"].to_numpy()
zoneE = g.loc[E, "zone"].to_numpy()
log("grid", len(g), "rows; eval rows", int(E.sum()), "; zero share in E", round(float((yE == 0).mean()), 4))

CAL = ["hour", "dow", "month", "hol"]
FSETS = {
    "CAL": CAL,
    "CAL_T": CAL + ["doy"],
    "DAY": CAL + ["lag24", "lag48", "lag168", "lag336"],
    "HOUR": CAL + ["lag1", "lag2", "lag24", "lag168"],
    "LEAK_AVG": CAL + ["avg_fare", "avg_trip_distance", "avg_passengers", "avg_duration_mins"],
    "LEAK_REV": CAL + ["total_revenue"],
}


def feats(fs, zone="cat"):
    return FSETS[fs] + (["zone_cat"] if zone == "cat" else ["zone_int"])


# --------------------------------------------------------------------------- learners
XGB_DEFAULT = dict(n_estimators=NTREE, max_depth=6, learning_rate=0.08, subsample=0.8,
                   colsample_bytree=0.8, tree_method="hist", n_jobs=-1, verbosity=0)
LGB_DEFAULT = dict(n_estimators=NTREE, learning_rate=0.08, num_leaves=63, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, verbose=-1)


def make(learner, seed=SEED, params=None):
    if learner == "xgb":
        return XGBRegressor(**XGB_DEFAULT, random_state=seed, enable_categorical=True)
    if learner == "lgb":
        return LGBMRegressor(**LGB_DEFAULT, random_state=seed)
    if learner == "xgb_tuned":
        p = dict(XGB_DEFAULT); p.update(params); p["random_state"] = seed
        return XGBRegressor(**p, enable_categorical=True)
    raise ValueError(learner)


def fit_predict(learner, cols, tr_mask, te_mask, seed=SEED, params=None, nonzero_train=False):
    tm = tr_mask & (Y > 0) if nonzero_train else tr_mask
    m = make(learner, seed, params).fit(g.loc[tm, cols], Y[tm])
    p = np.clip(m.predict(g.loc[te_mask, cols]), 0, None).astype("float32")
    return m, p


month_start = {mm: pd.Timestamp(f"2023-{mm:02d}-01") for mm in range(1, 13)}
TSV = g["ts"].to_numpy()
MONTHV = g["month"].to_numpy()


def protocol_predict(proto, learner, cols, seed=SEED, params=None, nonzero_train=False):
    """Out-of-sample predictions for the rows of E under one protocol."""
    oof = np.full(len(g), np.nan, dtype="float32")
    if proto == "ROLL":
        for mm in FOLD_MONTHS:
            te = MONTHV == mm
            tr = TSV < np.datetime64(month_start[mm])
            _, oof[te] = fit_predict(learner, cols, tr, te, seed, params, nonzero_train)
    elif proto == "RAND":
        idx = np.arange(len(g))
        for a, b in KFold(5, shuffle=True, random_state=seed).split(idx):
            tr = np.zeros(len(g), bool); tr[a] = True
            te = np.zeros(len(g), bool); te[b] = True
            _, oof[te] = fit_predict(learner, cols, tr, te, seed, params, nonzero_train)
    elif proto == "BLOCK":
        dnum = g["doy"].to_numpy() - 1                     # 0..364
        block = np.minimum(dnum // 73, 4)
        for k in range(5):
            te = block == k
            _, oof[te] = fit_predict(learner, cols, ~te, te, seed, params, nonzero_train)
    else:
        raise ValueError(proto)
    p = oof[E]
    assert not np.isnan(p).any(), (proto, learner, cols)
    return p


# --------------------------------------------------------------------------- metrics
def metrics(y, p):
    e = p - y
    return {"mae": round(float(np.abs(e).mean()), 3), "rmse": round(float(np.sqrt((e ** 2).mean())), 3),
            "wape_pct": round(float(100 * np.abs(e).sum() / y.sum()), 2),
            "r2": round(float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
            "bias": round(float(e.mean()), 3)}


PRED = {}       # name -> predictions on E
RES = {"env": {"python": platform.python_version(), "xgboost": xgboost.__version__,
               "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
       "quick_mode": QUICK, "xgb_default": {k: v for k, v in XGB_DEFAULT.items() if k not in ("n_jobs", "verbosity")},
       "lgb_default": {k: v for k, v in LGB_DEFAULT.items() if k not in ("n_jobs", "verbose")},
       "data": {"zones": int(len(ZONES)), "hours": int(len(HOURS)), "grid_rows": int(len(g)),
                "trips_in_grid": int(Y.sum()), "zero_share_all_pct": round(100 * float((Y == 0).mean()), 2),
                "eval_window": [str(EVAL_START.date()), "2023-12-31"], "eval_rows": int(E.sum()),
                "eval_days": int(len(np.unique(dayE))), "zero_share_eval_pct": round(100 * float((yE == 0).mean()), 2),
                "fold_months": FOLD_MONTHS}}


def add(name, p):
    PRED[name] = p
    log(name, metrics(yE, p))


# --------------------------------------------------------------------------- baselines (all causal)
train_mean = {mm: float(Y[TSV < np.datetime64(month_start[mm])].mean()) for mm in FOLD_MONTHS}
add("BASE_train_mean", np.array([train_mean[mm] for mm in monthE], dtype="float32"))
hm = np.full(len(g), np.nan, dtype="float32")
key = g[["zone", "hour", "dow"]]
for mm in FOLD_MONTHS:
    tr = TSV < np.datetime64(month_start[mm]); te = MONTHV == mm
    tab = g.loc[tr].groupby(["zone", "hour", "dow"])["trip_count"].mean().rename("hm")
    hm[te] = key[te].merge(tab.reset_index(), how="left", on=["zone", "hour", "dow"])["hm"].fillna(0).to_numpy()
add("BASE_hist_mean_zhd", hm[E])
add("BASE_snaive168", g.loc[E, "lag168"].fillna(0).to_numpy(dtype="float32"))
add("BASE_snaive4wk", g.loc[E, "snaive4"].fillna(0).to_numpy(dtype="float32"))
add("BASE_naive24", g.loc[E, "lag24"].fillna(0).to_numpy(dtype="float32"))
add("BASE_naive1", g.loc[E, "lag1"].fillna(0).to_numpy(dtype="float32"))

# --------------------------------------------------------------------------- E1: protocol x feature set
for learner in ("xgb", "lgb"):
    for fs in FSETS:
        for proto in ("ROLL", "BLOCK", "RAND"):
            add(f"{learner}_{fs}_{proto}", protocol_predict(proto, learner, feats(fs)))

# --------------------------------------------------------------------------- E2: zone encoding (ROLL)
for learner in ("xgb", "lgb"):
    for fs in ("CAL", "DAY"):
        add(f"{learner}_{fs}_ROLL_zoneint", protocol_predict("ROLL", learner, feats(fs, zone="int")))

# --------------------------------------------------------------------------- E3: tuned XGBoost (temporal slice)
tune = {}
tr_t = TSV < np.datetime64(month_start[3]); va_t = MONTHV == 3
grid = [dict(max_depth=d, learning_rate=lr, objective=obj, min_child_weight=5)
        for d in (6, 10) for lr in (0.05, 0.1) for obj in ("reg:squarederror", "count:poisson")]
for fs in ("CAL", "DAY"):
    cols = feats(fs); best = None; trials = []
    for p in grid:
        prm = dict(p, n_estimators=200 if QUICK else 1500, early_stopping_rounds=50, eval_metric="rmse")
        m = make("xgb_tuned", params=prm)
        m.fit(g.loc[tr_t, cols], Y[tr_t], eval_set=[(g.loc[va_t, cols], Y[va_t])], verbose=False)
        r = {**p, "best_iteration": int(m.best_iteration), "val_rmse": round(float(m.best_score), 3)}
        trials.append(r)
        if best is None or r["val_rmse"] < best["val_rmse"]:
            best = r
    tune[fs] = {"trials": trials, "selected": best}
    prm = {k: best[k] for k in ("max_depth", "learning_rate", "objective", "min_child_weight")}
    prm["n_estimators"] = best["best_iteration"] + 1
    add(f"xgbtuned_{fs}_ROLL", protocol_predict("ROLL", "xgb_tuned", cols, params=prm))
    log("tuned", fs, best)
RES["E3_tuning"] = tune

# --------------------------------------------------------------------------- E4: zero-demand hours
for fs in ("CAL", "DAY"):
    add(f"xgb_{fs}_ROLL_nonzerotrain", protocol_predict("ROLL", "xgb", feats(fs), nonzero_train=True))
# the historical mean a mart without zero rows would give (mean over hours that had trips)
hmz = np.full(len(g), np.nan, dtype="float32")
for mm in FOLD_MONTHS:
    tr = (TSV < np.datetime64(month_start[mm])) & (Y > 0); te = MONTHV == mm
    tab = g.loc[tr].groupby(["zone", "hour", "dow"])["trip_count"].mean().rename("hm")
    hmz[te] = key[te].merge(tab.reset_index(), how="left", on=["zone", "hour", "dow"])["hm"].fillna(0).to_numpy()
add("BASE_hist_mean_zhd_nonzerotrain", hmz[E])

# --------------------------------------------------------------------------- E5: seed sensitivity
for s in (1, 2):
    add(f"xgb_DAY_ROLL_seed{s}", protocol_predict("ROLL", "xgb", feats("DAY"), seed=s))

# --------------------------------------------------------------------------- results tables
GAP = (dayE >= np.datetime64("2023-09-21")) & (dayE <= np.datetime64("2023-09-24"))
RES["metrics_all_days_incl_gap"] = {k: metrics(yE, p) for k, p in PRED.items()}
# per-day error sums over ALL 275 days (incl. the gap), for the sensitivity analysis and Fig. 4b
_days = np.unique(dayE); _idx = np.searchsorted(_days, dayE); _D = {"day": _days}
for _m, _p in PRED.items():
    _e = _p - yE
    _D[f"{_m}|abs"] = np.bincount(_idx, np.abs(_e), minlength=len(_days))
    _D[f"{_m}|sq"] = np.bincount(_idx, _e ** 2, minlength=len(_days))
_D["n"] = np.bincount(_idx, minlength=len(_days)).astype(float); _D["y"] = np.bincount(_idx, yE, minlength=len(_days))
pd.DataFrame(_D).to_parquet(os.path.join(TAB, "fy_daily_errors_QUICK_all.parquet" if QUICK else "fy_daily_errors.parquet"), index=False)
# from here on every metric uses the primary rows (E without the data-gap days)
keep = ~GAP
yE, dayE, monthE, zoneE = yE[keep], dayE[keep], monthE[keep], zoneE[keep]
PRED = {k: p[keep] for k, p in PRED.items()}
RES["data"]["primary_eval_rows"] = int(keep.sum())
RES["data"]["primary_eval_days"] = int(len(np.unique(dayE)))
RES["data"]["primary_zero_share_pct"] = round(100 * float((yE == 0).mean()), 2)
RES["data"]["excluded_gap_days"] = ["2023-09-21", "2023-09-24"]
nz = yE > 0
RES["metrics_all_rows"] = {k: metrics(yE, p) for k, p in PRED.items()}
RES["metrics_nonzero_rows"] = {k: metrics(yE[nz], p[nz]) for k, p in PRED.items()}

# optimism of random / blocked CV relative to rolling origin (same learner, features, rows)
opt = {}
for learner in ("xgb", "lgb"):
    for fs in FSETS:
        r = RES["metrics_all_rows"]
        roll, rand, blk = r[f"{learner}_{fs}_ROLL"], r[f"{learner}_{fs}_RAND"], r[f"{learner}_{fs}_BLOCK"]
        opt[f"{learner}_{fs}"] = {
            "rmse_roll": roll["rmse"], "rmse_rand": rand["rmse"], "rmse_block": blk["rmse"],
            "mae_roll": roll["mae"], "mae_rand": rand["mae"], "mae_block": blk["mae"],
            "rand_rmse_optimism_pct": round(100 * (roll["rmse"] - rand["rmse"]) / roll["rmse"], 1),
            "block_rmse_optimism_pct": round(100 * (roll["rmse"] - blk["rmse"]) / roll["rmse"], 1),
            "rand_mae_optimism_pct": round(100 * (roll["mae"] - rand["mae"]) / roll["mae"], 1)}
RES["E1_protocol_optimism"] = opt

# zone tiers by Jan-Mar volume (fixed before E)
vol = g.loc[TSV < np.datetime64(month_start[4])].groupby("zone")["trip_count"].sum()
q80, q50 = vol.quantile(0.8), vol.quantile(0.5)
tier_of = {z: ("high" if v >= q80 else "medium" if v >= q50 else "low") for z, v in vol.items()}
tierE = np.array([tier_of[z] for z in zoneE])
tier_models = ["BASE_hist_mean_zhd", "BASE_snaive4wk", "xgb_CAL_ROLL", "xgb_CAL_ROLL_zoneint",
               "xgb_DAY_ROLL", "xgb_DAY_ROLL_zoneint", "lgb_DAY_ROLL", "lgb_DAY_ROLL_zoneint",
               "xgb_CAL_ROLL_nonzerotrain"]
RES["tiers"] = {"zones_per_tier": {t: int(sum(1 for v in tier_of.values() if v == t)) for t in ("high", "medium", "low")},
                "trip_share_pct": {t: round(100 * float(yE[tierE == t].sum() / yE.sum()), 2) for t in ("high", "medium", "low")},
                "mean_actual": {t: round(float(yE[tierE == t].mean()), 3) for t in ("high", "medium", "low")},
                "zero_share_pct": {t: round(100 * float((yE[tierE == t] == 0).mean()), 1) for t in ("high", "medium", "low")},
                "metrics": {m: {t: metrics(yE[tierE == t], PRED[m][tierE == t]) for t in ("high", "medium", "low")}
                            for m in tier_models if m in PRED}}

# rankings on nonzero rows vs all rows
rank_models = ["BASE_train_mean", "BASE_hist_mean_zhd", "BASE_hist_mean_zhd_nonzerotrain", "BASE_snaive168",
               "BASE_snaive4wk", "xgb_CAL_ROLL", "xgb_CAL_ROLL_nonzerotrain", "xgb_DAY_ROLL", "xgb_DAY_ROLL_nonzerotrain"]
for key_, rows in (("rank_rmse_all_rows", "metrics_all_rows"), ("rank_rmse_nonzero_rows", "metrics_nonzero_rows")):
    RES[key_] = sorted(rank_models, key=lambda m: RES[rows][m]["rmse"])
for key_, rows in (("rank_mae_all_rows", "metrics_all_rows"), ("rank_mae_nonzero_rows", "metrics_nonzero_rows")):
    RES[key_] = sorted(rank_models, key=lambda m: RES[rows][m]["mae"])

# monthly errors (ROLL fold = calendar month) and daily sums for the bootstrap
models = list(PRED)
days = np.unique(dayE)
day_idx = np.searchsorted(days, dayE)
D = {"day": days}
for m in models:
    e = PRED[m] - yE
    D[f"{m}|abs"] = np.bincount(day_idx, np.abs(e), minlength=len(days))
    D[f"{m}|sq"] = np.bincount(day_idx, e ** 2, minlength=len(days))
D["n"] = np.bincount(day_idx, minlength=len(days)).astype(float)
D["y"] = np.bincount(day_idx, yE, minlength=len(days))
daily = pd.DataFrame(D)
daily.to_parquet(os.path.join(TAB, "fy_daily_errors_QUICK.parquet" if QUICK else "fy_daily_errors_primary.parquet"), index=False)
mon = daily.assign(month=pd.to_datetime(daily.day).dt.month).groupby("month").sum(numeric_only=True)
mon.to_parquet(os.path.join(TAB, "fy_monthly_errors_QUICK.parquet" if QUICK else "fy_monthly_errors.parquet"))

# moving-block bootstrap over days for paired differences (A minus B; negative = A better)
rng = np.random.default_rng(SEED)
L, B, nd = 7, 2000, len(days)
starts = rng.integers(0, nd - L + 1, size=(B, int(np.ceil(nd / L))))
samp = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :nd]


def boot(a, b):
    n = D["n"][samp].sum(1)
    out = {}
    for met, f in (("mae", lambda s: s / n), ("rmse", lambda s: np.sqrt(s / n))):
        suf = "abs" if met == "mae" else "sq"
        da = f(D[f"{a}|{suf}"][samp].sum(1)); db = f(D[f"{b}|{suf}"][samp].sum(1))
        full_a = RES["metrics_all_rows"][a][met]; full_b = RES["metrics_all_rows"][b][met]
        out[met] = {"a": full_a, "b": full_b, "diff": round(full_a - full_b, 3),
                    "ci95": [round(float(np.percentile(da - db, 2.5)), 3), round(float(np.percentile(da - db, 97.5)), 3)]}
    return out


pairs = [(f"{l}_{fs}_RAND", f"{l}_{fs}_ROLL") for l in ("xgb", "lgb") for fs in FSETS]
pairs += [(f"{l}_{fs}_BLOCK", f"{l}_{fs}_ROLL") for l in ("xgb", "lgb") for fs in FSETS]
pairs += [(f"{l}_{fs}_RAND", f"{l}_{fs}_BLOCK") for l in ("xgb", "lgb") for fs in FSETS]
pairs += [("xgb_CAL_ROLL", "BASE_hist_mean_zhd"), ("lgb_CAL_ROLL", "BASE_hist_mean_zhd"),
          ("xgbtuned_CAL_ROLL", "BASE_hist_mean_zhd"),
          ("xgb_DAY_ROLL", "BASE_snaive4wk"), ("lgb_DAY_ROLL", "BASE_snaive4wk"), ("xgbtuned_DAY_ROLL", "BASE_snaive4wk"),
          ("xgb_DAY_ROLL", "BASE_snaive168"), ("BASE_snaive4wk", "BASE_hist_mean_zhd"),
          ("xgb_HOUR_ROLL", "BASE_naive1"), ("xgb_HOUR_ROLL", "xgb_DAY_ROLL"),
          ("xgbtuned_DAY_ROLL", "xgb_DAY_ROLL"), ("xgbtuned_CAL_ROLL", "xgb_CAL_ROLL"),
          ("xgb_CAL_ROLL", "xgb_CAL_ROLL_zoneint"), ("xgb_DAY_ROLL", "xgb_DAY_ROLL_zoneint"),
          ("lgb_CAL_ROLL", "lgb_CAL_ROLL_zoneint"), ("lgb_DAY_ROLL", "lgb_DAY_ROLL_zoneint"),
          ("xgb_LEAK_AVG_ROLL", "xgb_CAL_ROLL"), ("xgb_LEAK_REV_ROLL", "xgb_CAL_ROLL"),
          ("xgb_CAL_ROLL_nonzerotrain", "xgb_CAL_ROLL"), ("xgb_DAY_ROLL_nonzerotrain", "xgb_DAY_ROLL")]
RES["bootstrap"] = {"method": f"moving-block bootstrap over days, block {L} days, {B} resamples, percentile 95% CI of A-B",
                    "pairs": {f"{a} vs {b}": boot(a, b) for a, b in pairs}}

RES["seed_sensitivity_xgb_DAY_ROLL"] = {m: RES["metrics_all_rows"][m] for m in
                                       ("xgb_DAY_ROLL", "xgb_DAY_ROLL_seed1", "xgb_DAY_ROLL_seed2")}

# example series for figures (one week in November, three zones: busiest, a medium and a low zone)
zr = vol.sort_values(ascending=False)
ex_zones = [int(zr.index[0]), int(zr.index[len(zr) // 3]), int(zr.index[int(len(zr) * 0.75)])]
tsE = g.loc[E, "ts"].to_numpy()[keep]
wk = (tsE >= np.datetime64("2023-11-13")) & (tsE < np.datetime64("2023-11-20"))
sel = wk & np.isin(zoneE, ex_zones)
ser = pd.DataFrame({"ts": tsE[sel], "zone": zoneE[sel], "actual": yE[sel]})
for m in ("BASE_snaive4wk", "BASE_hist_mean_zhd", "xgb_CAL_ROLL", "xgb_CAL_ROLL_zoneint", "xgb_DAY_ROLL"):
    ser[m] = PRED[m][sel]
ser.to_parquet(os.path.join(TAB, "fy_series_examples_QUICK.parquet" if QUICK else "fy_series_examples.parquet"), index=False)
RES["example_zones"] = ex_zones

# feature importance (gain) of the last ROLL fold for XGBoost DAY and CAL
imp = {}
for fs in ("CAL", "DAY"):
    tr = TSV < np.datetime64(month_start[FOLD_MONTHS[-1]])
    m, _ = fit_predict("xgb", feats(fs), tr, MONTHV == FOLD_MONTHS[-1])
    sc = m.get_booster().get_score(importance_type="gain"); tot = sum(sc.values())
    imp[fs] = {k: round(100 * v / tot, 2) for k, v in sorted(sc.items(), key=lambda kv: -kv[1])}
RES["feature_importance_gain_pct_last_fold"] = imp

RES["runtime_s"] = round(time.time() - T0, 1)
with open(OUTJ, "w") as fh:
    json.dump(RES, fh, indent=2, default=str)
log("done ->", OUTJ)
