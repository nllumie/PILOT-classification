"""Plan task 4.2 pilot: does a forced top-level split help RaFFLE?

RaFFLE (benchmark defaults: 30 trees, depth 4, alpha 0.5, newton search,
node features min(7, p)) with forced_split_depth in {0, 1, 2, 3}; 0 = the
current method. One seed (42), stratified 5-fold CV, same folds for every
setting. This is a pilot to pick ONE value of forced_split_depth; the chosen
value is then run on the full benchmark (task 4.1 protocol, 3 seeds).

    python -m experiments.classification.forced_split_check --workers 2
    python -m experiments.classification.forced_split_check --summary
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_benchmark_v2 import load, make
from experiments.classification.run_classification import calculate_metrics

ARTIFICIAL = ["parity5+5", "monk1", "monk2", "monk3", "mux6", "xd6", "threeOf9",
              "corral", "GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1",
              "GAMETES_Epistasis_2_Way_20atts_0.4H_EDM_1_1"]
REAL = ["tic_tac_toe", "bupa", "saheart", "sonar", "ionosphere", "hepatitis",
        "spect", "breast_cancer", "haberman", "main_pima"]
DEPTHS = (0, 1, 2, 3)
SEED = 42
OUT = pathlib.Path("experiments/classification/results/forced_split_check")
TABLE = pathlib.Path("report_tables/v2/R28_forced_split_pilot.csv")


def run(name: str, depth: int):
    path = OUT / f"{name}__F{depth}.csv"
    if path.exists():
        return name, depth, "skipped", 0.0
    X, y = load(name)
    t0 = time.perf_counter()
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = make("RaFFLE", SEED, X.shape[1])
        model.set_params(model__forced_split_depth=depth)
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        rows.append({"dataset": name, "forced_split_depth": depth, "fold": fold,
                     "group": "artificial" if name in ARTIFICIAL else "real",
                     **calculate_metrics(model, X[te], y[te]),
                     "fit_seconds": time.perf_counter() - t})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name, depth, "done", time.perf_counter() - t0


def summarise():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))])
    per = (df.groupby(["group", "dataset", "forced_split_depth"])
           [["roc_auc", "accuracy", "fit_seconds"]].mean().reset_index())
    wide = per.pivot_table(index=["group", "dataset"], columns="forced_split_depth",
                           values="roc_auc").round(3)
    print("ROC-AUC by forced_split_depth (0 = current RaFFLE)\n")
    print(wide.to_string())
    print("\nMean AUC per group:\n")
    print(wide.groupby(level="group").mean().round(3).to_string())
    print("\nMedian fit seconds per fold:\n")
    print(per.groupby("forced_split_depth").fit_seconds.median().round(2).to_string())
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    per.to_csv(TABLE, index=False)
    print(f"\nSaved: {TABLE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarise()
        return
    jobs = [(n, d) for n in ARTIFICIAL + REAL for d in DEPTHS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, depth, status, sec in pool.map(run, *zip(*jobs)):
            print(f"{name} F{depth}: {status} ({sec:.1f}s)", flush=True)
    summarise()


if __name__ == "__main__":
    main()
