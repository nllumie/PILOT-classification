"""Tuning round of run_tuning_v3.py repeated on the version-4 data (one-hot nominal features).

Same folds (StratifiedKFold(5, shuffle, seed 42)), grids, models, validation predictions and
file layout as run_tuning_v3.py; only the loader differs (data_v4.load_v4). It is run on the
8 main-study datasets whose columns change (data_v4.changed_datasets()); the other 23
datasets keep their tuning_v3 results, which are identical to what this script would give.

    python -m experiments.classification.run_tuning_v4 --families RaFFLE RandomForest LogReg --workers 2
    python -m experiments.classification.run_tuning_v4 --families XGBoost --workers 4   (laptop)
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
from experiments.classification.run_main_v2 import CV_SEED
from experiments.classification.run_tuning_v3 import GRIDS, build, config_name, validation_proba

OUT = pathlib.Path("experiments/classification/results/tuning_v4")


def run_job(dataset, family, cfg):
    name = config_name(cfg)
    out_dir = OUT / dataset
    done = out_dir / f"{family}__{name}.csv"
    if done.exists():
        return dataset, family, name, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_v4(dataset)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = build(family, cfg, X.shape[1])
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_sec = time.perf_counter() - t
        t = time.perf_counter()
        val = validation_proba(family, model, X[tr], y[tr])
        val_sec = time.perf_counter() - t
        test = np.asarray(model.predict_proba(X[te]))[:, list(model.classes_).index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr], "p": val}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "family": family, "config": name, "fold": fold,
                     "fit_seconds": fit_sec, "validation_seconds": val_sec,
                     "n_features": X.shape[1], **cfg})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"{family}__{name}_pred.csv.gz", index=False,
                            float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)  # written last = job complete
    return dataset, family, name, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--families", nargs="+", default=list(GRIDS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    datasets = a.datasets or changed_datasets()
    slow = {"coil2000": 0, "mushroom": 1, "chess": 2, "churn": 3, "hypothyroid": 4}
    order = {"RaFFLE": 0, "XGBoost": 1, "RandomForest": 2, "LogReg": 3}
    jobs = sorted(((d, f, c) for d in datasets for f in a.families for c in GRIDS[f]),
                  key=lambda j: (order[j[1]], slow.get(j[0], 99)))
    print(f"{len(jobs)} jobs ({len(datasets)} datasets)", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, f, c, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {f} {c}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
