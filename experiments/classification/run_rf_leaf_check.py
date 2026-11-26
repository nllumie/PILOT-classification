"""Sanity check (24 Nov 2026): is RaFFLE's log-loss advantage over RF only a leaf-size effect?

Pre-registered before running:
  HYPOTHESIS   RaFFLE's lower log loss than tuned RF comes from its linear node types, not from
               RF being held at min_samples_leaf=5 (larger leaves give smoother RF probabilities).
  PREDICTION   With RF tuned over min_samples_leaf {5, 10, 20} x the 7 existing settings
               (21 settings, chosen per fold by OOB log loss), RaFFLE still has the lower log
               loss on >= 20 of 31 datasets and the 95 % bootstrap CI of the median difference
               stays below 0.
  KILL         The CI includes 0, or RaFFLE wins on <= 18 of 31 datasets.

Same folds (StratifiedKFold(5, shuffle, seed 42)), loaders (v3 for the 23 unchanged datasets,
v4 one-hot for the 8 changed ones), OOB validation predictions and file layout as
run_tuning_v3.py / run_tuning_v4.py. Only min_samples_leaf differs; leaf 5 is not rerun (its
results are the existing tuning_v3 / tuning_v4 files).

    python -m experiments.classification.run_rf_leaf_check --workers 2
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.classification.data_v4 import changed_datasets, load_v4
from experiments.classification.run_main_v2 import CV_SEED, load_study
from experiments.classification.run_tuning_v3 import GRIDS, OUT as V3, build, config_name, validation_proba

OUT = pathlib.Path("experiments/classification/results/rf_leaf_check")
LEAVES = (10, 20)


def run_job(dataset, cfg, leaf):
    name = f"{config_name(cfg)}_leaf-{leaf}"
    out_dir = OUT / dataset
    done = out_dir / f"RandomForest__{name}.csv"
    if done.exists():
        return dataset, name, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_v4(dataset) if dataset in changed_datasets() else load_study(dataset, "v3")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = build("RandomForest", cfg, X.shape[1])
        model.set_params(model__min_samples_leaf=leaf)
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_sec = time.perf_counter() - t
        val = validation_proba("RandomForest", model, X[tr], y[tr])
        test = np.asarray(model.predict_proba(X[te]))[:, list(model.classes_).index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr], "p": val}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "config": name, "fold": fold, "fit_seconds": fit_sec,
                     "min_samples_leaf": leaf, **cfg})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"RandomForest__{name}_pred.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)
    return dataset, name, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    datasets = a.datasets or sorted(p.name for p in V3.iterdir() if p.is_dir())
    jobs = [(d, c, leaf) for d in datasets for c in GRIDS["RandomForest"] for leaf in LEAVES]
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), start=1):
            try:
                d, n, s, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {n}: {s} ({sec:.1f}s)", flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
