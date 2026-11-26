# CSCI447P013 report — figure and table manifest (revision of 22 Nov 2026)

Paths are relative to the project folder `D:\raffle_project\PILOT`. Every `T*` table and every
figure is written by the notebook `CSCI447P013.ipynb` (built by `tools/build_notebook.py`,
executed with `jupyter nbconvert --execute`). The LaTeX table rows and every number in the text
(`\V{...}` macros in `report/tables/numbers.tex`) are generated from those CSV files by
`report/make_report_tables.py`; nothing is typed by hand. `report/check_numbers.py` checks the
few numbers in the prose that are not macros (settings, counts of the selection rule, values
from the papers).

## How to rebuild

```
python -m experiments.classification.nominal_features          # nominal-feature inventory
python tools/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 CSCI447P013.ipynb
cd report
python make_report_tables.py source_tables_final tables         # copy of report_tables/final + the extra CSVs below
python order_bib.py main.tex
pdflatex main.tex && pdflatex main.tex
python check_numbers.py main.tex source_tables_final source_tables_final/R31_cpp_vs_python.csv
```

## Raw results → notebook → report

| Result folder (`experiments/classification/results/`) | Written by | Used for |
|---|---|---|
| `tuning_v3/` | `run_tuning_v3.py` (17 Nov) | RaFFLE, RF, XGBoost (300 rounds), LogReg on the 23 datasets whose data did not change; encoding comparison (integer codes) |
| `tuning_v4/` | `run_tuning_v4.py` (22 Nov) | the same families on the 8 datasets with one-hot nominal features |
| `xgb_es_v4/` | `run_xgb_es.py` (22 Nov) | XGBoost with early stopping (main comparison) |
| `lgbm_es/` | `run_lgbm_es.py` (22 Nov, LightGBM 4.6.0) | LightGBM with early stopping (main comparison) |
| `nodetype_ablation_v4/` | `run_nodetype_ablation_v4.py` (22 Nov) | mechanism ablation, node-type counts |
| `conformal_v4/` | `run_conformal_v4.py` (22 Nov) | conformal table |
| `main_v3/` | `run_main_v2.py --study v3` (17 Nov) | hold-out, single trees |
| `benchmark_v2/`, `benchmark_v2_cpp/` | `run_benchmark_v2.py` (16–17 Nov) | 86-dataset benchmark, forced split |
| `report_tables/experiments/tie_equivalence.csv` | `run_tie_equivalence.py` (22 Nov) | C++ vs Python, tie rules |
| `report_tables/experiments/nominal_*.csv` | `nominal_features.py` (22 Nov) from `Data/pmlb_metadata`, `Data/openml_metadata` | inventory, one-hot columns |
| `report_tables/experiments/dataset_selection_counts.csv` | selection rule applied to the pool (21 Nov) | inclusion counts |
| `report_tables/experiments/ttt_summary.csv` | `ttt_experiment.py` (20 Nov) | tic-tac-toe follow-up |
| `report_tables/v2/R21a_newton_agreement.csv`, `R21b_speed_quality_summary.csv` | `newton_agreement.py`, `run_speed_quality.py` (16 Nov) | Newton screening |
| `report_tables/v2/R31_cpp_vs_python.csv` | `compare_backends.py` (17 Nov) | C++ check of earlier configurations |

Superseded and not used: `results/xgb_es/` (`run_xgb_es_v1.py`, 24 settings, 2,000 rounds,
integer codes), `results/nodetype_ablation/` (default settings), `results/encoding_sensitivity/`,
`results/conformal_v3/`, `report_tables/experiments/fp_equivalence.csv`.

## Figures

| Report | File (`report_figures/final/`) | Data |
|---|---|---|
| Fig. 1 Methodology and architecture | `fig01_methodology.png` | drawn by the notebook (§3) |
| Fig. 2 Paired differences | `fig02_paired_differences.png` | per-dataset means from the tuned predictions (§5.4) |
| Fig. 3 Reliability diagram | `fig03_reliability.png` | `T20b_reliability_bins.csv` |
| Fig. 4 Mean confusion matrix | `fig04_confusion_main.png` | `T19_confusion_rates.csv`, `T18_confusion_counts.csv` |
| Fig. 5 ROC curves | `fig05_roc.png` | datasets in `T21_roc_datasets.csv` |
| Fig. A1 Performance chart | `figA1_performance_chart.png` | `T03b_all_models_means.csv` |
| Fig. A2 Training curves | `figA2_training_curves.png` | `T17_training_curves.csv` |

## Tables

| Report table | Source (`report_tables/final/`) |
|---|---|
| Node types | `pilot_classification/tree.py` (`_BASE_COMPLEXITY`) |
| Dataset inclusion | `T01b_inclusion_counts.csv` |
| Models and grids | the run scripts above; paper defaults from arXiv:2502.10185, Sec. 4.1 and Table 1 |
| Main results | `T03_main_results.csv` (fit time: `T16_fit_cost_tuned.csv`) |
| RaFFLE vs each baseline | `T04_stats_tuned.csv` |
| Mechanism ablation | `T23_mechanism_ablation.csv`; node counts `T23b_node_type_counts.csv`; platform check `T25b_cross_platform.csv` |
| Conformal | `T14_conformal.csv` (per dataset: `T14b_conformal_per_dataset.csv`) |
| App. exploratory metrics | `T04_stats_tuned.csv` |
| App. XGBoost 300 rounds | `T04b_stats_xgb300.csv` |
| App. defaults, tuning effect | `T05_stats_default.csv`, `T06_tuning_effect.csv`, `T07_chosen_settings.csv` |
| App. hold-out | `T10_holdout_means.csv`, `T11_holdout_stats.csv` |
| App. benchmark, forced split | `T12_benchmark_stats.csv`, `T13_forced_split_and_steps.csv` |
| App. single trees | `T09_pilot_vs_cart.csv` |
| App. encoding, tic-tac-toe | `T24_encoding.csv`, `report_tables/experiments/ttt_summary.csv` |
| App. node types | `T23b_node_type_counts.csv` |
| App. thresholds, confusion | `T22_threshold_edges.csv`, `T19_confusion_rates.csv`, `T18_confusion_counts.csv` |
| App. C++ checks | `T25_tie_equivalence.csv`, `report_tables/v2/R31_cpp_vs_python.csv` |
| App. stack | `T00_versions.csv` |
| App. datasets | `T01_main_study_datasets.csv` |
