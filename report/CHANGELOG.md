# CHANGELOG — revision of 22 Nov 2026 (brief "one claim")

Status: **done**, **partly done**, **skipped** or **no change needed**, with the reason. File names are relative to
`D:\raffle_project\PILOT`. Numbers are not repeated here; they are in the report and in `RESULTS_DIFF.md`.

## Phase 1 — experiments

| # | Item | Status | What was done / why not |
|---|---|---|---|
| 1a | XGBoost early stopping, ≤ 1,000 rounds, learning rate {0.03, 0.1} × min child weight {1, 5} on top of the 4-setting grid | done | `run_xgb_es.py` (16 settings, inner 3-fold CV, stop after 50 rounds, refit with the mean best round) → `results/xgb_es_v4`. The first early-stopping run of 21 Nov (24 settings incl. learning rate 0.3, ≤ 2,000 rounds, integer codes) is kept as `run_xgb_es_v1.py` / `results/xgb_es` and not used. |
| 1b | Platt and isotonic calibration for all models, fitted on the tuning predictions (OOB / inner CV), applied to the test fold | done | notebook §5 (`recalibrated`); log loss before and after in `T03_main_results.csv`, tests in `T04_stats_tuned.csv`. |
| 1c | Brier score and calibration slope for every model | done | `T03_main_results.csv`, per dataset `T20c_calibration_per_dataset.csv`. |
| 2 | Mechanism ablation with tuned settings (full / con-pcon only / no forced split) and node-type counts | done | `run_nodetype_ablation_v4.py` → `results/nodetype_ablation_v4`; `T23_mechanism_ablation.csv`, `T23b_node_type_counts.csv`. The notebook asserts that the refits used exactly the tuning picks of §5. The default-setting ablation of 21 Nov (`results/nodetype_ablation`) is superseded. |
| 3 | Forced split on/off for the 65 real and 21 artificial benchmark datasets | done | `T13_forced_split_and_steps.csv` (from the existing benchmark runs; the forced-split step is the only one-change step). |
| 4 | Nominal-feature inventory; one-hot for all models; rerun the main study | done | `nominal_features.py` (PMLB `metadata.yaml`, OpenML feature lists, both saved under `Data/`) → `nominal_features.csv`, `nominal_columns.csv`; `data_v4.load_v4`; full tuned rerun of the 8 changed datasets for all families (`run_tuning_v4.py`, XGBoost/LightGBM with early stopping on all 31). The one-hot version is the main table. Hold-out, 86-dataset benchmark and single-tree results keep the original encoding (stated in the appendix captions). tokyo1's two "categorical" columns are constant and were left as they are. |
| 5 | Pima zeros as missing before imputation | no change needed | The original loader (`run_classification.py`, Pima section) already set zeros in glucose, blood pressure, skin thickness, insulin and BMI to missing before the median imputation; `T01` counts these cells. Stated in the Preprocessing subsection. |
| 6 | Deterministic tie-breaking in both cores; C++ vs Python check on ~10 datasets × 5 folds | partly done | Implemented as an option `tie_break="index"` in `tree.py`, `forest.py`, `_cpp.py` and `pilot_cls.cpp` (new export `pilot_cls_fit_v2`; the default path is bit-identical to before). `run_tie_equivalence.py` (10 smallest datasets × 5 folds, both rules, both cores) → `T25_tie_equivalence.csv`. The main results were **not** refitted with the new rule (decision of 22 Nov: check only; a full rerun was estimated at 8–12 h); stated in Methods and Limitations. Ties inside the Newton screening pool are ordered by (approximate Δ, feature, threshold) without a tolerance. |
| 7a | LightGBM baseline | done | `run_lgbm_es.py` (16 settings, early stopping, ≤ 1,000 rounds) → `results/lgbm_es`; part of the main comparison. LightGBM 4.7.0 failed on every job in the laptop environment (cause not diagnosed); the run used LightGBM 4.6.0. |
| 7b | Oblique forest (SPORF via treeple) | skipped | treeple was not installed; the workspace has no network for package installs and Windows wheels for the laptop's Python were not checked. One sentence in Limitations. |

## Phase 2 — statistics

| Item | Status | Notes |
|---|---|---|
| Primary log loss; secondary ROC-AUC, Brier, calibration slope; required metrics labelled secondary | done | Methods, "Metrics". |
| W/T/L with the 1e-12 tie rule | done | |
| Median paired difference with 95 % bootstrap CI (10,000 resamples, fixed seed 447) | done | replaces the Hodges–Lehmann intervals of the first review round. |
| Two-sided Wilcoxon (normal approximation) with Holm over baselines within a metric | done | |
| Remove Friedman, Nemenyi, CD diagrams | done | removed from code output and report; the required sentence is in Methods. |
| Tests only for log loss, ROC-AUC, Brier; others exploratory | done | tests also for log loss after Platt and isotonic recalibration (same primary metric); exploratory metrics in Appendix A without p-values. |
| Benchmark: no six-model ranks; head-to-head for log loss and ROC-AUC | done | `T12_benchmark_stats.csv`. |

## Phase 3 — naming and presentation

| Item | Status | Notes |
|---|---|---|
| RaFFLE-FP → "RaFFLE"; ablation variants named descriptively; "RaFFLE (first)/RaFFLE-F" out of the main text | done | the development steps appear only in Appendix E with descriptive names. |
| Main comparison = tuned models; defaults in the appendix with one sentence | done | |
| Tuning effect with numbers | done | `T06_tuning_effect.csv`, Appendix C and one sentence in Results. |
| Model table marks paper defaults vs new settings; defaults checked against arXiv:2502.10185 | done | paper Sec. 4.1: dRaFFLE alpha 0.5, n_features_node 1.0, max_depth 20, n_estimators 100, max_model_depth 100, min_sample_leaf 5; Table 1 grid. Forced split, early stopping, extra XGBoost values, LightGBM and the LogReg grid marked as ours. |

## Phase 4 — figures and tables

| Item | Status | Notes |
|---|---|---|
| 5 main figures (workflow+architecture, paired differences, reliability before/after Platt, mean confusion matrix, ROC on 2 datasets by rule) | done | |
| 6 main tables (dataset inclusion, models/grids, main results, tests, mechanism, conformal) | done | plus the small node-type table in Methods. |
| Appendix list | done | defaults, tuning effect, hold-out, benchmark, single trees (with the leaf-smoothing note), tic-tac-toe, datasets, confusion counts; manifest moved to `report/README.md` with one sentence in Appendix L. |
| Cuts | done | relative ROC-AUC, CD diagrams, Friedman/Nemenyi, benchmark rank plot, Pima/Spambase demonstration, conformal figure. |
| Training curves and performance chart | kept in the appendix | the course rubric requires them; one dataset chosen by the stated rule, OOB curves. |
| Conformal: table only, per-dataset spread (min/median/max over seeds), singleton and empty rates; validation split moved into calibration and rerun | done | `run_conformal_v4.py` → `results/conformal_v4`, `T14_conformal.csv`, `T14b_conformal_per_dataset.csv`. |

## Phase 5 — text

| Item | Status | Notes |
|---|---|---|
| Abstract in four parts | done | |
| Contributions reframed; C++ "reproduces" replaced by the measured agreement rate | done | |
| Related work subsection with verified citations | done | LMT (doi 10.1007/s10994-005-0466-3), MOB (doi 10.1198/106186008X319331), oblique RF (doi 10.1007/978-3-642-23783-6_29), SPORF (JMLR 21(104)), checked before adding. |
| Discussion: [UNVERIFIED] removed, replaced by the ablation result; node-type statement only as supported by the counts; mean-vs-rank discordance reported | done | discordance flagged by `mean_median_discordant` in `T04`. |
| Limitations (development overlap with the list of design choices; XGBoost settings and grid asymmetry with bias direction; skipped items) | done | |
| Fixes: "last three gaps", development-step caption, ROC caption, epsilon, Demšar, 3 decimals | done | |
| Data and code availability statement | partly done | the repository URL is not known to me; marked **[repository URL to be added by the author]** in the report. |
| Dataset table with PMLB names / OpenML IDs and inclusion counts | done | Table "Dataset inclusion" and Appendix L. |
| Future work | done | |

## Deliverables

| Deliverable | Status |
|---|---|
| Updated code and notebook, runs top to bottom | done (`tools/build_notebook.py`; previous version kept as `tools/build_notebook_review1.py`) |
| CHANGELOG.md | this file |
| RESULTS_DIFF.md | done |
| Revised report | done (`report/CSCI447P013_Report.pdf`, source zip) |

---

# Final editorial review (22 Nov 2026): changes

Same conventions as above. New numbers are in `RESULTS_DIFF.md` (section "Final review"), not here.
New notebook outputs: `T03d_paired_per_dataset.csv`, `T03e_fig2_clipped_points.csv`,
`T04c_discordance_drivers.csv`, `T16b_cost_with_tuning.csv`, `T16c_raffle_time_ratio.csv`,
`T23c_conpcon_vs_rf.csv`, `T23d_forced_split_per_dataset.csv` (all computed from existing result files; no model was refitted).
Previous versions kept as `tools/build_notebook_review2_before.py`, `CSCI447P013_review2_before.ipynb`,
`report/make_report_tables_review2_before.py`, `report/CHANGELOG_before_review2.md`.

| # | Review item | Status | What was done / why not |
|---|---|---|---|
| 1 | Repository URL | not done | Author's decision: the placeholder stays until the URL exists. |
| 2 | Author line | done | "Nurly Abikenova, 202140770". |
| 3 | Remove references to earlier versions and review rounds | done | Preprocessing, Models, Results (XGBoost 300 rounds now a sensitivity analysis), Conformal, Discussion, encoding appendix, dataset legend, footnote. Timeline kept (rubric) with rows renamed to the work done. "Original encoding" → "PMLB integer codes". The claim that 300 rounds is the RaFFLE paper's setting was **not** added: the paper (Sec. 4.1, Table 1) gives the XGBoost grid (colsample × depth) but not the number of rounds. |
| 4 | Empty appendix headings / floating tables | done | One sentence under every appendix heading; single-column appendix tables placed with `[H]` (package `float`) so they stay under their heading; the two wide appendix tables still float to the top of a page. |
| 5a | Mechanism: con/pcon-only vs RF row | done | `T23c` (W/T/L, median, bootstrap CI), added as part (b) of Table VI; **descriptive, no test**, because the comparison was chosen after the ablation results were seen. The variant ran on the Linux workspace and RF on the laptop (stated in the table note). Result: the variant is not better than RF, so the suggested sentence was used. |
| 5b | Forced split: name the datasets that carry it | done | `T23d`; text now says the linear node types give most of the gain and the forced split mainly helps tic-tac-toe and chess. "Both parts contribute" removed. |
| 6 | Name the outlier dataset; replace the list of mean-vs-median disagreements | done, with a correction | `T03d`/`T04c`. The outlier is tic-tac-toe. The reviewer's sentence ("because of [dataset]") is only partly true: without tic-tac-toe the mean turns in RaFFLE's favour for Platt log loss, but still favours XGBoost/LightGBM for raw log loss and Brier. The text says exactly that. |
| 7 | Conformal scope | done | Contribution 3, Table VII caption and §V-D: default settings, XGBoost 300 rounds, LightGBM not run ("all four models evaluated"). |
| 8 | Shorter abstract | done | Four results kept: log loss vs RF with CI, W/T/L vs XGBoost, ablation count, fit-time ratio. |
| 9 | Practical bottom line | done, with a correction | Added as "For practitioners" in the Discussion. The cost part was **changed**: RaFFLE's final fit is many times slower than early-stopped XGBoost's and LightGBM's, but with the tuning counted (all settings, fit + validation) the gap is much smaller, because boosting is tuned over 16 settings with inner 3-fold CV (`T16c`; values in `RESULTS_DIFF.md`). The report gives both instead of "30–60× cheaper". |
| 10 | ROC-AUC "comparable to or slightly higher" | done | Abstract, Results, Discussion. |
| 11 | Justify ≥134 minority rows | done | Reason taken from the docstring of `run_main_v2.py` (rule fixed before the v3 runs): a 15 % conformal calibration part would hold about 20 minority rows. The report notes that the conformal study now uses a larger calibration part. |
| 12 | Figures | done | Fig. 2: LightGBM column added; log-loss axis cut by a stated rule (a dataset > 3× further from 0 than any other), clipped points labelled (`T03e`). Fig. 4: full width, larger labels. Fig. 5: larger legend. |
| 13 | Cross-machine sentence → Limitation (vii) | done | |
| Del. | Single tree vs CART (table and Discussion sentence) | done | Notebook still writes `T09`. |
| Del. | tic-tac-toe follow-up table | done | The one sentence on its AUC change stays. |
| Del. | "4 settings" development rows | done | Only the forced-split rows remain. |
| Del. | Node-count table | done | Summary sentence stays. |
| Del. | Threshold-edge table | done | Sentence stays. |
| Del. | Confusion rate columns | done | Counts only (rates are in Fig. 4). |
| Del. | Encoding table: XGBoost (300) and LogReg rows | done | RaFFLE and RF rows only. |
| Del. | Timeline | not done | Author: required by the rubric; kept, rows renamed. |
| Del. | Hold-out appendix | not done | Author: the 80/20 split is required by the rubric. |
| m1 | Reference formatting | done | DOI for Niculescu-Mizil & Caruana (10.1145/1102351.1102430), URL for SPORF (jmlr.org/papers/v21/18-664.html), volume and arXiv link for Bischl et al.; checked online. |
| m2 | Shi, Li & Li (2019) | done | IJCAI 2019, pp. 3432–3438, doi 10.24963/ijcai.2019/476 (checked on ijcai.org); one sentence in Related Work and in Limitations (iv). |
| m3 | Table VII: mean vs median columns | done | Caption note. |
| m4 | Time including tuning | done | `T16b`, `T16c`; Results "Cost" paragraph. Times are the per-job times recorded by the runners; the 8 one-hot datasets mix two machines, so the medians over the other 23 datasets are also given. |
| m5 | Single CV seed | done | Limitation (viii). |

---

# Cut and claim revision (24 Nov 2026)

Report shortened from 14 to 10 pages; every number still comes from notebook tables (`check_numbers.py`: 0 unmatched).
Laptop tables of the 23 Nov notebook run are used, plus `T26_rf_leaf_check.csv` (new notebook §5.3c; computed from
`results/rf_leaf_check`, written by `experiments/classification/run_rf_leaf_check.py`, prediction and kill criterion in its docstring).

| Change | Why |
|---|---|
| New robustness check: RF also tuned over min_samples_leaf {5, 10, 20} | Baseline-tuning check; RaFFLE's log-loss advantage shrinks but remains. Reported as descriptive (added after the results). |
| Deleted appendices: exploratory metrics, XGBoost 300 rounds, defaults/tuning effect, 86-dataset benchmark and development steps, encoding, confusion counts, C++ checks | No claim in the main text rests on them; one sentence each kept where a result is used (XGBoost 300, defaults, tuning, encoding, C++ agreement). Kept: hold-out and timeline (rubric), course-required figures, software stack, dataset list. |
| Main text: shortened related work, Newton screening, ties, C++ core, cost, conformal, robustness, limitations | Detail that does not bear on the claim. |
| Isotonic recalibration dropped from text and tests | Not needed for the claim; Platt answers the calibration-artefact question. |
| Claims corrected: forced split "lets trees start on interaction data" → design intent; "addresses the last three gaps" → what is actually done; "biases the comparison against RaFFLE" → direction unknown; "linear-node structure" as a practical advantage → interpretability not measured; "property of Mondrian conformal" → both effects are properties of the conformal methods | Stated more than the evidence shows. |
| Reference added: Barreñada et al. (2024), random-forest leaf size and probability estimation; reference removed: Saito & Rehmsmeier (no longer cited) | |

---

# Simplified report (24 Nov 2026)

Report rewritten around the project objectives only: (1) rerun of the RaFFLE regression benchmark, (2) RaFFLE for binary
classification, (3) 80/20 train–test split and 5-fold cross-validation with accuracy, precision, recall, F1, ROC-AUC and
log loss, (4) a small conformal check. 6 pages; 7 references, each checked online (DOI or arXiv id).

| Change | Why |
|---|---|
| New notebook section 3b and tables `T27_regression_reproduction.csv`, `T27b_regression_reproduction_info.csv` | The regression rerun (`Output/reduced_run/results_10k.csv`, authors' code) was not yet built by the notebook; same computation as `report_numbers.py` R1. |
| Fig. 1 labels updated in the notebook | Removed Platt/isotonic, Brier and calibration, which are no longer in the report. |
| Removed from the report (still computed by the notebook): calibration slope, reliability diagram, Platt/isotonic recalibration, Brier score, mechanism ablation, forced-split per-dataset analysis, cost with tuning, XGBoost-300 appendix, default-settings appendix, encoding appendix, 86-dataset benchmark, C++/tie checks, implementation table | Not needed for the objectives; fewer new concepts. |
| Log loss kept as one of the metrics, not called "primary" | It is the fitted quantity and the only metric on which RaFFLE differs from random forest. |
| Tested metrics in the report: log loss and ROC-AUC only (Holm over baselines, unchanged) | Brier and Platt log loss agree with log loss; they are in the notebook. |
| References cut from 28 to 7 | PILOT, RaFFLE, random forest, conformal (Vovk et al.), PMLB, XGBoost, LightGBM. |
| Claims corrected during the rewrite | "same decision metrics" limited to cross-validation (80/20: recall at 0.5 is lower than default XGBoost's); tic-tac-toe described as the outlier, not as the cause of the mean difference; regression rerun described as "same ranking except PILOT and random forest". |
