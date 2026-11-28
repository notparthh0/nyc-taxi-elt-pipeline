"""
Step 5: every figure in the paper, drawn only from saved result files.

Inputs : research_results/tables/R4_fullyear_results.json, fy_monthly_errors.parquet,
         fy_series_examples.parquet, fy_hourly_demand_mart.parquet,
         data/lake/trips_cleaned/_reports/quality_2023-MM.json
Outputs: research_results/figures/paper_fig*.png (300 dpi)

Run from the repo root:  python3 research_results/scripts/05_paper_figures.py
Author: Parth Alagh (USICT, GGSIPU)
"""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "research_results", "tables")
FIG = os.path.join(ROOT, "research_results", "figures")
R = json.load(open(os.path.join(TAB, "R4_fullyear_results.json")))
M = R["metrics_all_rows"]

# Okabe-Ito colour-blind-safe palette
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#7F7F7F", "black": "#222222", "yellow": "#F0E442"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
boxes = [("NYC TLC\nmonthly Parquet", "raw trip records"), ("PySpark cleaning", "7 ordered rules +\nquality gate"),
         ("Apache Iceberg\nlake table", "monthly partitions,\nidempotent overwrite"),
         ("dbt models + tests", "staging view ->\nzone-hour mart"), ("Zero-filled grid", "260 zones x\n8,760 hours"),
         ("Forecasting\nexperiments", "models, baselines,\nprotocols")]
w, gap = 13.8, 2.9
for i, (t, s) in enumerate(boxes):
    x = 1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 9), w, 15, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#EAF2FA" if i < 4 else "#FDF1DC", ec=C["blue"] if i < 4 else C["orange"], lw=0.9))
    ax.text(x + w / 2, 19.5, t, ha="center", va="center", fontsize=7.6, weight="bold")
    ax.text(x + w / 2, 12.6, s, ha="center", va="center", fontsize=6.6, color="#333")
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + w + gap - 0.3, 16.5), xytext=(x + w + 0.5, 16.5),
                    arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=0.8))
ax.text(1, 3.5, "One month per run; a per-month Apache Airflow DAG is included (local DuckDB or AWS: S3 + Athena)", fontsize=6.8,
        color="#444", style="italic")
ax.text(68, 3.5, "Evaluation study (this paper)", fontsize=6.8, color=C["orange"], style="italic")
save(fig, "paper_fig1_pipeline.png")

# ---------------------------------------------------------------- Fig 2: data overview
mart = pd.read_parquet(os.path.join(TAB, "fy_hourly_demand_mart.parquet"))
mart = mart[~mart.zone.isin([264, 265])]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
q = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "data/lake/trips_cleaned/_reports/quality_2023-*.json")))]
axs[0].bar(range(1, 13), [r["clean_rows"] / 1e6 for r in q], color=C["blue"], width=0.7)
axs[0].set(xticks=range(1, 13), xticklabels=list("JFMAMJJASOND"), ylabel="Clean trips (millions)",
           title="(a) Clean trips per month, 2023"); axs[0].set_ylim(0, 3.6)
hr = mart.assign(h=mart.ts.dt.hour, wk=mart.ts.dt.dayofweek >= 5)
ndays = {False: 260, True: 105}                         # 2023: 260 weekdays, 105 weekend days
for wk, col, lab in ((False, C["blue"], "Weekday"), (True, C["orange"], "Weekend")):
    s = hr[hr.wk == wk].groupby("h").trip_count.sum() / ndays[wk] / 1e3
    axs[1].plot(s.index, s.values, color=col, lw=1.4, label=lab)
axs[1].set(xlabel="Hour of day", ylabel="Trips per hour (thousands)", title="(b) Average hourly demand", xticks=range(0, 24, 4))
axs[1].legend(frameon=False)
zt = mart.groupby("zone").trip_count.sum().sort_values(ascending=False)
cum = 100 * zt.cumsum() / zt.sum(); xs = 100 * np.arange(1, len(zt) + 1) / len(zt)
axs[2].plot(xs, cum.values, color=C["green"], lw=1.4)
for p in (10, 20):
    k = int(np.ceil(len(zt) * p / 100)); axs[2].plot([p], [cum.iloc[k - 1]], "o", color=C["red"], ms=3.5)
    axs[2].annotate(f"top {p}% of zones:\n{cum.iloc[k - 1]:.0f}% of trips", (p, cum.iloc[k - 1]), xytext=(p + 18, cum.iloc[k - 1] - 28),
                    fontsize=6.8, arrowprops=dict(arrowstyle="-", lw=0.5, color="#555"))
axs[2].set(xlabel="Share of zones (%, busiest first)", ylabel="Cumulative share of trips (%)",
           title="(c) Demand concentration", ylim=(0, 102), xlim=(0, 100))
fig.tight_layout(); save(fig, "paper_fig2_data_overview.png")

# ---------------------------------------------------------------- Fig 3: protocols
fs_lab = {"CAL": "Calendar", "CAL_T": "Calendar +\nday of year", "DAY": "Day-ahead\nlags", "HOUR": "Hour-ahead\nlags",
          "LEAK_AVG": "Post-trip\naverages", "LEAK_REV": "Post-trip\nrevenue"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, lr, ttl in ((axs[0], "xgb", "(a) XGBoost"), (axs[1], "lgb", "(b) LightGBM")):
    x = np.arange(len(fs_lab)); wd = 0.26
    for j, (pr, col, lab) in enumerate((("ROLL", C["blue"], "Rolling origin"), ("BLOCK", C["sky"], "Blocked 5-fold"),
                                         ("RAND", C["orange"], "Random 5-fold"))):
        v = [M[f"{lr}_{fs}_{pr}"]["rmse"] for fs in fs_lab]
        ax.bar(x + (j - 1) * wd, v, wd, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(list(fs_lab.values()), fontsize=7); ax.set_title(ttl)
axs[0].set_ylabel("RMSE (trips per zone-hour)")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "paper_fig3_protocols.png")

# ---------------------------------------------------------------- Fig 4: error by month
mon = pd.read_parquet(os.path.join(TAB, "fy_monthly_errors.parquet"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
lines = [("BASE_hist_mean_zhd", "Historical mean (zone x hour x weekday)", C["grey"], "--"),
         ("BASE_snaive4wk", "Seasonal naive, 4-week mean", C["green"], "--"),
         ("xgb_CAL_ROLL", "XGBoost, calendar", C["orange"], "-"),
         ("xgb_DAY_ROLL", "XGBoost, day-ahead lags", C["blue"], "-"),
         ("xgbtuned_DAY_ROLL", "XGBoost tuned, day-ahead", C["purple"], "-"),
         ("xgb_HOUR_ROLL", "XGBoost, hour-ahead lags", C["red"], "-")]
for m, lab, col, ls in lines:
    axs[0].plot(mon.index, mon[f"{m}|abs"] / mon["n"], ls, color=col, lw=1.3, label=lab, marker="o", ms=2.5)
axs[0].set(xticks=mon.index, xticklabels=[list("JFMAMJJASOND")[i - 1] for i in mon.index], ylabel="MAE (trips per zone-hour)",
           title="(a) Error by test month (rolling origin)")
dd = pd.read_parquet(os.path.join(TAB, "fy_daily_errors.parquet")); dd["day"] = pd.to_datetime(dd["day"])
dd = dd[dd.day.between("2023-08-20", "2023-10-20")]
for m, lab, col, ls in lines:
    if m in ("BASE_hist_mean_zhd", "BASE_snaive4wk", "xgb_CAL_ROLL", "xgb_DAY_ROLL"):
        axs[1].plot(dd.day, dd[f"{m}|abs"] / dd["n"], ls, color=col, lw=1.1)
axs[1].axvspan(pd.Timestamp("2023-09-21"), pd.Timestamp("2023-09-25"), color=C["red"], alpha=0.12, lw=0)
axs[1].text(pd.Timestamp("2023-09-25 12:00"), 15.2, "gap in TLC source\nfile, 21-24 Sep", fontsize=6.8, color=C["red"], va="top")
axs[1].set(ylabel="MAE (trips per zone-hour)", title="(b) Daily error around the data gap")
axs[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b")); axs[1].tick_params(axis="x", labelsize=7)
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=7.2)
fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "paper_fig4_monthly.png")

# ---------------------------------------------------------------- Fig 5: example series
ser = pd.read_parquet(os.path.join(TAB, "fy_series_examples.parquet"))
zl = pd.read_csv(os.path.join(ROOT, "dashboard", "taxi_zone_lookup.csv")).set_index("LocationID")
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
for ax, z in zip(axs, R["example_zones"]):
    s = ser[ser.zone == z].sort_values("ts")
    ax.plot(s.ts, s.actual, color=C["black"], lw=1.1, label="Actual")
    ax.plot(s.ts, s["xgb_CAL_ROLL"], color=C["orange"], lw=1.0, label="XGBoost calendar, categorical zone")
    ax.plot(s.ts, s["xgb_CAL_ROLL_zoneint"], color=C["red"], lw=1.0, ls=":", label="XGBoost calendar, integer zone ID")
    ax.plot(s.ts, s["BASE_snaive4wk"], color=C["green"], lw=1.0, ls="--", label="Seasonal naive (4-week mean)")
    ax.set_ylabel("Trips"); ax.set_title(f"Zone {z}: {zl.loc[z, 'Zone']} ({zl.loc[z, 'Borough']})", loc="left")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.02))
axs[-1].set_xlabel("13-19 November 2023 (hourly)")
fig.tight_layout(rect=(0, 0, 1, 0.96)); save(fig, "paper_fig5_series.png")

# ---------------------------------------------------------------- Fig 6: tiers
TM = R["tiers"]["metrics"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
tiers = ["high", "medium", "low"]; x = np.arange(3); wd = 0.2
pairs = [("xgb_CAL_ROLL_zoneint", "Calendar, integer zone", C["red"]), ("xgb_CAL_ROLL", "Calendar, categorical zone", C["orange"]),
         ("xgb_DAY_ROLL_zoneint", "Day-ahead, integer zone", C["sky"]), ("xgb_DAY_ROLL", "Day-ahead, categorical zone", C["blue"])]
for ax, metric, ttl in ((axs[0], "mae", "(a) MAE by zone tier"), (axs[1], "wape_pct", "(b) WAPE by zone tier (%)")):
    for j, (m, lab, col) in enumerate(pairs):
        ax.bar(x + (j - 1.5) * wd, [TM[m][t][metric] for t in tiers], wd, color=col, label=lab)
    zp = R["tiers"]["zones_per_tier"]
    ax.set_xticks(x); ax.set_xticklabels([f"{t.capitalize()}\n({zp[t]} zones)" for t in tiers]); ax.set_title(ttl)
axs[0].set_ylabel("Trips per zone-hour"); axs[1].set_ylabel("% (log scale)"); axs[1].set_yscale("log")
axs[0].legend(frameon=False, fontsize=6.8)
fig.tight_layout(); save(fig, "paper_fig6_tiers.png")
