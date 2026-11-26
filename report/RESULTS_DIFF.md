# RESULTS_DIFF — what changed between the report of 20 Nov and the revision of 22 Nov 2026

The table at the end lists every headline number, old vs new, read from the CSV tables of the two
notebook runs (`make_results_diff.py`; old = `report_tables/final` of 20 Nov, new = this run).
This section lists the claims that changed because of those numbers.

## Claims that changed

1. **"RaFFLE gives better probabilities than random forest and XGBoost" → only than random
   forest.** With XGBoost tuned with early stopping (instead of a fixed 300 rounds) the per-dataset
   log-loss comparison with XGBoost is even (W/T/L close to 16/15, median difference ≈ 0, Holm p
   far above 0.05), and XGBoost has the lower *mean* log loss and Brier score. The new LightGBM
   baseline behaves the same way. The earlier
   advantage over XGBoost came from under-tuned boosting: the 300-round XGBoost (still in
   Appendix B) loses to RaFFLE as before. Against random forest the log-loss advantage remains,
   with a 95 % CI that excludes zero.
2. **"Significantly better ROC-AUC than RF and XGBoost" → better than RF only.** The ROC-AUC gain
   over RF is a median of about +0.002 (CI touching zero at three decimals, Holm p < 0.01); against
   early-stopped XGBoost it is not significant.
3. **Calibration is new.** RaFFLE and RF are under-confident (median calibration slope > 1);
   XGBoost with early stopping is close to calibrated. After Platt recalibration RaFFLE still beats
   RF and still does not beat XGBoost; isotonic recalibration worsens log loss for every model.
4. **Mean ranks, Friedman and Nemenyi removed.** The first report's "best mean rank on 8 of 9
   metrics" is no longer reported (the brief removes all-pairs ranks); the paired median
   differences replace it. Where the mean and the median difference point in opposite
   directions (RaFFLE vs XGBoost on log loss, Platt log loss and Brier), the report says so.
5. **Decisions.** Unchanged in substance: accuracy, precision, recall and F1 do not separate
   RaFFLE from RF or XGBoost; these are now exploratory (no tests). At the 0.5 cut-off RaFFLE's
   recall is lower than XGBoost's on most datasets.
6. **Mechanism.** The first report marked "the linear node types cause the gain" as
   [UNVERIFIED]. The tuned ablation now supports it: switching off `lin` and `plogit` worsens log
   loss and ROC-AUC on most datasets (Holm p < 0.01), and linear nodes are the large majority of
   the fitted nodes. Removing the forced split also worsens log loss.
7. **Tuning effect.** The first report said tuning helps RaFFLE but not RF or XGBoost. In this
   run tuning also improves RF's log loss and Brier score (not its ROC-AUC); for XGBoost, early
   stopping matters far more than the 300-round grid.
8. **Encoding.** One-hot encoding of PMLB nominal features (8 datasets) largely removes the
   tic-tac-toe weakness of RaFFLE; other datasets change in both directions.
9. **Fitting cost.** The first report gave 15.15× RF for default models; the main table now gives
   the cost of the tuned models (chosen setting per fold), about 9.8× RF. XGBoost with early
   stopping is cheaper than RF on this measure.
10. **Conformal.** With the unused 15 % validation part moved into calibration, the numbers move
    slightly; the finding (standard conformal fails the minority class for every model, per-class
    conformal restores it) is unchanged.
11. **LightGBM** is a new baseline (run with LightGBM 4.6.0; 4.7.0 failed in the laptop
    environment). It has the lowest mean log loss of all models and is even with RaFFLE per dataset.

## Headline numbers, old vs new

Old means come from T03 of 20 Nov, which was stored with 4 decimals, so differences of 0.001 in a mean can be rounding.

| Quantity | Model | Old (20 Nov) | New (22 Nov) | Table | Note |
|---|---|---|---|---|---|
| Mean log_loss | RaFFLE | 0.246 | 0.242 | T03 (old) / T03b (new) |  |
| Mean log_loss | Random Forest | 0.248 | 0.247 | T03 (old) / T03b (new) |  |
| Mean log_loss | XGBoost | 0.288 | 0.231 | T03 (old) / T03b (new) | old: 300 rounds, 4 settings; new: early stopping, 16 settings |
| Mean log_loss | LogReg | 0.302 | 0.263 | T03 (old) / T03b (new) |  |
| Mean roc_auc | RaFFLE | 0.903 | 0.906 | T03 (old) / T03b (new) |  |
| Mean roc_auc | Random Forest | 0.901 | 0.901 | T03 (old) / T03b (new) |  |
| Mean roc_auc | XGBoost | 0.898 | 0.903 | T03 (old) / T03b (new) | old: 300 rounds, 4 settings; new: early stopping, 16 settings |
| Mean roc_auc | LogReg | 0.869 | 0.887 | T03 (old) / T03b (new) |  |
| Mean accuracy | RaFFLE | 0.889 | 0.893 | T03 (old) / T03b (new) |  |
| Mean accuracy | Random Forest | 0.892 | 0.893 | T03 (old) / T03b (new) |  |
| Mean accuracy | XGBoost | 0.895 | 0.893 | T03 (old) / T03b (new) | old: 300 rounds, 4 settings; new: early stopping, 16 settings |
| Mean accuracy | LogReg | 0.862 | 0.881 | T03 (old) / T03b (new) |  |
| Mean f1 | RaFFLE | 0.760 | 0.766 | T03 (old) / T03b (new) |  |
| Mean f1 | Random Forest | 0.758 | 0.760 | T03 (old) / T03b (new) |  |
| Mean f1 | XGBoost | 0.764 | 0.766 | T03 (old) / T03b (new) | old: 300 rounds, 4 settings; new: early stopping, 16 settings |
| Mean f1 | LogReg | 0.694 | 0.722 | T03 (old) / T03b (new) |  |
| Mean log_loss | LightGBM | not run | 0.230 | T03b | new baseline |
| log_loss: RaFFLE vs Random Forest, W/T/L |  | 24/0/7 | 25/0/6 | T04 |  |
| log_loss: RaFFLE vs Random Forest, Holm p |  | 0.00898 | 0.00398 | T04 | old: Holm over 3 baselines; new: over 4 |
| log_loss: RaFFLE vs Random Forest, median diff [95% CI] |  | not reported | -0.0090 [-0.0122, -0.0044] | T04 |  |
| log_loss: RaFFLE vs XGBoost, W/T/L |  | 22/0/9 | 16/0/15 | T04 |  |
| log_loss: RaFFLE vs XGBoost, Holm p |  | 0.00898 | 1 | T04 | old: Holm over 3 baselines; new: over 4 |
| log_loss: RaFFLE vs XGBoost, median diff [95% CI] |  | not reported | -0.0004 [-0.0057, +0.0032] | T04 |  |
| log_loss: RaFFLE vs LogReg, W/T/L |  | 27/0/4 | 24/0/7 | T04 |  |
| log_loss: RaFFLE vs LogReg, Holm p |  | 8.98e-05 | 0.00398 | T04 | old: Holm over 3 baselines; new: over 4 |
| log_loss: RaFFLE vs LogReg, median diff [95% CI] |  | not reported | -0.0093 [-0.0164, -0.0052] | T04 |  |
| roc_auc: RaFFLE vs Random Forest, W/T/L |  | 20/3/8 | 20/2/9 | T04 |  |
| roc_auc: RaFFLE vs Random Forest, Holm p |  | 0.00615 | 0.00534 | T04 | old: Holm over 3 baselines; new: over 4 |
| roc_auc: RaFFLE vs Random Forest, median diff [95% CI] |  | not reported | +0.0022 [+0.0000, +0.0068] | T04 |  |
| roc_auc: RaFFLE vs XGBoost, W/T/L |  | 19/3/9 | 17/2/12 | T04 |  |
| roc_auc: RaFFLE vs XGBoost, Holm p |  | 0.0476 | 0.163 | T04 | old: Holm over 3 baselines; new: over 4 |
| roc_auc: RaFFLE vs XGBoost, median diff [95% CI] |  | not reported | +0.0005 [-0.0004, +0.0062] | T04 |  |
| roc_auc: RaFFLE vs LogReg, W/T/L |  | 26/1/4 | 23/3/5 | T04 |  |
| roc_auc: RaFFLE vs LogReg, Holm p |  | 4.92e-05 | 0.000627 | T04 | old: Holm over 3 baselines; new: over 4 |
| roc_auc: RaFFLE vs LogReg, median diff [95% CI] |  | not reported | +0.0083 [+0.0036, +0.0167] | T04 |  |
| accuracy: RaFFLE vs Random Forest, W/T/L |  | 16/4/11 | 18/2/11 | T04 |  |
| accuracy: RaFFLE vs Random Forest, Holm p |  | 1 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| accuracy: RaFFLE vs Random Forest, median diff [95% CI] |  | not reported | +0.0004 [-0.0003, +0.0029] | T04 |  |
| accuracy: RaFFLE vs XGBoost, W/T/L |  | 14/3/14 | 15/3/13 | T04 |  |
| accuracy: RaFFLE vs XGBoost, Holm p |  | 1 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| accuracy: RaFFLE vs XGBoost, median diff [95% CI] |  | not reported | +0.0000 [-0.0019, +0.0015] | T04 |  |
| accuracy: RaFFLE vs LogReg, W/T/L |  | 24/3/4 | 20/5/6 | T04 |  |
| accuracy: RaFFLE vs LogReg, Holm p |  | 0.000325 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| accuracy: RaFFLE vs LogReg, median diff [95% CI] |  | not reported | +0.0057 [+0.0000, +0.0094] | T04 |  |
| f1: RaFFLE vs Random Forest, W/T/L |  | 19/3/9 | 21/1/9 | T04 |  |
| f1: RaFFLE vs Random Forest, Holm p |  | 0.316 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| f1: RaFFLE vs Random Forest, median diff [95% CI] |  | not reported | +0.0038 [+0.0004, +0.0072] | T04 |  |
| f1: RaFFLE vs XGBoost, W/T/L |  | 17/3/11 | 16/2/13 | T04 |  |
| f1: RaFFLE vs XGBoost, Holm p |  | 0.909 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| f1: RaFFLE vs XGBoost, median diff [95% CI] |  | not reported | +0.0016 [-0.0027, +0.0062] | T04 |  |
| f1: RaFFLE vs LogReg, W/T/L |  | 24/1/6 | 22/3/6 | T04 |  |
| f1: RaFFLE vs LogReg, Holm p |  | 0.000615 | not tested (exploratory) | T04 | old: Holm over 3 baselines; new: over 4 |
| f1: RaFFLE vs LogReg, median diff [95% CI] |  | not reported | +0.0082 [+0.0044, +0.0253] | T04 |  |
| log loss after Platt: RaFFLE vs RF |  | not computed | 23/0/8, median -0.0071, Holm p 0.00671 | T04 | new analysis |
| Median fit time / RF | RaFFLE | 15.15 (default models) | 9.84 (tuned models) | T16 | basis changed |
| Conformal standard: minority coverage | RaFFLE (default) | 0.633 | 0.620 | T14 | new: 15 % validation part moved to calibration; one-hot data |
| Conformal standard: mean set size | RaFFLE (default) | 1.099 | 1.082 | T14 |  |
| Conformal per_class: minority coverage | RaFFLE (default) | 0.913 | 0.906 | T14 | new: 15 % validation part moved to calibration; one-hot data |
| Conformal per_class: mean set size | RaFFLE (default) | 1.206 | 1.176 | T14 |  |
| Benchmark 86, log_loss vs Random Forest | RaFFLE (default) | 64/0/22, Holm p 7.94e-07 | 64/0/22, Holm p 7.94e-07 | T12 | old: Holm over 5 comparisons (six-model table); new: over 3 |
| Benchmark 86, log_loss vs XGBoost | RaFFLE (default) | 58/0/28, Holm p 0.00101 | 58/0/28, Holm p 0.00101 | T12 | old: Holm over 5 comparisons (six-model table); new: over 3 |
| Benchmark 86, roc_auc vs Random Forest | RaFFLE (default) | 41/3/42, Holm p 0.713 | 41/3/42, Holm p 0.713 | T12 | old: Holm over 5 comparisons (six-model table); new: over 3 |
| Benchmark 86, roc_auc vs XGBoost | RaFFLE (default) | 43/6/37, Holm p 0.675 | 43/6/37, Holm p 0.675 | T12 | old: Holm over 5 comparisons (six-model table); new: over 3 |
