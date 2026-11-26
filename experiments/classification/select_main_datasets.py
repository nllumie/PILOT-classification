"""Pick 2 real medium-difficulty datasets for the main study (decision 16 Nov).

Rule (fixed before RaFFLE's benchmark results were read; uses ONLY the
RandomForest files of the benchmark):
  1. real-world data: PMLB's artificial generators are excluded (list below);
  2. not already in the main study; at least 500 rows;
  3. RandomForest mean AUC over 3 seeds x 5 folds between 0.70 and 0.95;
  4. take the 2 with the LOWEST RandomForest AUC (the hardest that qualify).

    python -m experiments.classification.select_main_datasets
"""
import pathlib

import pandas as pd

BENCH = pathlib.Path("experiments/classification/results/benchmark_v2")
ARTIFICIAL_PREFIXES = ("GAMETES", "parity", "mofn", "monk", "Hill_Valley")
ARTIFICIAL = {"mux6", "corral", "xd6", "threeOf9", "ring", "twonorm", "prnn_synth"}
IN_MAIN = {"ionosphere", "spambase", "main_pima", "main_banknote",
           "main_breast_cancer_wdbc"}

rows = []
for f in BENCH.glob("*/seed*__RandomForest.csv"):
    rows.append(pd.read_csv(f))
rf = pd.concat(rows).groupby("dataset").agg(rf_auc=("roc_auc", "mean"),
                                            n_rows=("n_rows", "first"),
                                            n_features=("n_features", "first"),
                                            seeds=("seed", "nunique"))
rf["artificial"] = [n.startswith(ARTIFICIAL_PREFIXES) or n in ARTIFICIAL for n in rf.index]
eligible = rf[~rf.artificial & ~rf.index.isin(IN_MAIN) & (rf.n_rows >= 500)
              & rf.rf_auc.between(0.70, 0.95) & (rf.seeds == 3)]
chosen = eligible.sort_values("rf_auc").head(2)
out = pathlib.Path("report_tables/v2/R26_main_study_selection.csv")
eligible.sort_values("rf_auc").round(4).to_csv(out)
print("Eligible (sorted by RF AUC):\n", eligible.sort_values("rf_auc").round(4).to_string())
print("\nChosen:", list(chosen.index))
print("Saved:", out)
