"""Encoding sensitivity on the main-study PMLB datasets (review comment M5).

PMLB ships categorical features as integer codes, and the main study used them as
they are (OpenML datasets were one-hot encoded at download, see download_openml_cc18.py).
A linear or plogit correction on a nominal code depends on an arbitrary ordering, so
this run repeats RaFFLE-FP and Random Forest (default settings of run_tuning_v3.py)
with those columns one-hot encoded.

Rule (mechanical, no metadata available offline): a column is one-hot encoded when all
its values are integers and it has 3 to 10 distinct values in the dataset. Two-level
columns are already indicators. The rule can also catch genuinely ordinal columns
(e.g. counts); one-hot is then a different, not a wrong, encoding.
Datasets: the main-study PMLB datasets with at least one such column.

Variants (same folds as the main study; files as in run_tuning_v3.py):
  RaFFLE__onehot, RandomForest__ordinal, RandomForest__onehot
(RaFFLE on the original coding is RaFFLE__full of run_nodetype_ablation.py, same machine.)

    python -m experiments.classification.run_encoding_sensitivity --workers 2
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_main_v2 import CV_SEED, STUDIES, load_study
from experiments.classification.run_tuning_v3 import DEFAULTS, build

OUT = pathlib.Path("experiments/classification/results/encoding_sensitivity")
PMLB = [d for d in STUDIES["v3"]["datasets"] if not d.startswith(("openml_", "main_"))]


def coded_columns(X):
    cols = []
    for j in range(X.shape[1]):
        v = X[:, j][np.isfinite(X[:, j])]
        u = np.unique(v)
        if 3 <= len(u) <= 10 and np.all(np.mod(u, 1) == 0):
            cols.append(j)
    return cols


def one_hot(X, cols):
    parts = []
    for j in range(X.shape[1]):
        if j in cols:
            for v in np.unique(X[:, j][np.isfinite(X[:, j])]):
                parts.append((X[:, j] == v).astype(float))
        else:
            parts.append(X[:, j])
    return np.column_stack(parts)


def run_job(dataset, family, encoding):
    out_dir = OUT / dataset
    done = out_dir / f"{family}__{encoding}.csv"
    if done.exists():
        return dataset, family, encoding, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_study(dataset, "v3")
    cols = coded_columns(X)
    if encoding == "onehot":
        X = one_hot(X, cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = build(family, DEFAULTS[family], X.shape[1])
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_sec = time.perf_counter() - t
        est = model.named_steps["model"]
        val = est.oob_proba_ if family == "RaFFLE" else \
            est.oob_decision_function_[:, list(est.classes_).index(1)]
        test = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr], "p": val}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "family": family, "encoding": encoding, "fold": fold,
                     "fit_seconds": fit_sec, "n_features": X.shape[1], "n_coded_columns": len(cols)})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"{family}__{encoding}_pred.csv.gz", index=False,
                            float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)
    return dataset, family, encoding, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    datasets = [d for d in PMLB if coded_columns(load_study(d, "v3")[0])]
    print("datasets:", datasets, flush=True)
    jobs = [(d, f, e) for d in datasets for f, e in
            (("RaFFLE", "onehot"), ("RandomForest", "ordinal"), ("RandomForest", "onehot"))]
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                print(f"[{i}/{len(jobs)}]", *fut.result(), flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
