# Experiment code and results for the paper

"Reliable evaluation of urban taxi-demand forecasting" (Paper A). Every number in the paper is
read from `tables/R4*.json`; every figure is `figures/paper_fig*.png`.

## What is here

| Script | Writes | Used for |
|---|---|---|
| `04_build_fullyear.py` | `fy_hourly_demand_mart.parquet`, `R4a_fullyear_build.json` | the full-year 2023 zone-hour table |
| `04_fullyear_experiments.py` | `R4_fullyear_results.json`, `fy_*errors*.parquet`, `fy_series_examples.parquet` | Study 2: protocols, baselines, learners, zone coding, zero hours, leakage |
| `04_january_replication.py` | `R4c_january_results.json` | Study 1: the original one-month setup |
| `04_mechanism_check.py` | `R4d_mechanism.json` | why random CV is optimistic; post-trip averages |
| `04_sensitivity_outage.py` | `R4e_sensitivity.json` | the September 2023 source-data gap |
| `04_reconcile_and_baselines.py` | `R4g_reconcile_baselines.json` | rebuilt table vs the dbt mart; best admissible baseline |
| `04_descriptives.py` | `R4f_descriptives.json` | data-section statistics |
| `05_paper_figures.py` | `figures/paper_fig*.png` | all figures |

The `.parquet` tables are not committed (size); the scripts rebuild them.

## Reproduce

1. Build the cleaned 2023 lake and the dbt warehouse with the pipeline (repo README):
   `make month MONTH=2023-01`, then `make backfill MONTHS="2023-02 ... 2023-12"`.
   This gives `data/lake/trips_cleaned/`, its quality reports and `data/lake/warehouse.duckdb`.
   `04_sensitivity_outage.py` also reads `raw/yellow_tripdata_2023-09.parquet`.
2. Install `xgboost lightgbm scikit-learn pandas pyarrow matplotlib duckdb`. The paper's run used
   Python 3.9.6, xgboost 2.1.4, lightgbm 4.6.0, scikit-learn 1.6.1, pandas 2.2.1.
3. From the repo root, run in this order:

```
python3 research_results/scripts/04_build_fullyear.py
python3 research_results/scripts/04_fullyear_experiments.py   # about 35 min; QUICK=1 for a smoke test
python3 research_results/scripts/04_january_replication.py
python3 research_results/scripts/04_mechanism_check.py
python3 research_results/scripts/04_sensitivity_outage.py
python3 research_results/scripts/04_reconcile_and_baselines.py
python3 research_results/scripts/04_descriptives.py
python3 research_results/scripts/05_paper_figures.py
```
