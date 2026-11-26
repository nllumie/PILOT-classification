"""XGBoost with early stopping on the 31-dataset main study (brief of 22 Nov 2026, item 1a).

The main study ran XGBoost with a fixed 300 rounds and learning rate 0.1. The review
points out that fixed rounds can make XGBoost overconfident, which would favour RaFFLE
on log loss. This run tunes XGBoost properly and writes the same kind of files as
run_tuning_v3.py, so the notebook can use it as "XGBoost (tuned)".

Protocol, per outer fold of the main study (StratifiedKFold(5, shuffle, seed 42)):
  * inner stratified 3-fold CV on the outer TRAINING rows; each inner fit uses up to
    MAX_ROUNDS rounds with early stopping (EARLY_STOP rounds without improvement in
    log loss on the inner validation fold);
  * "val" predictions = the inner-fold predictions at each inner fit's best iteration
    (out-of-sample for every training row, as for the other families);
  * the final model is refitted on all outer training rows with the mean best number
    of rounds, and predicts the outer test fold ("test").
Grid (16 settings): colsample_bynode {0.7, 1.0} x max_depth {6, 20} (the RaFFLE paper's
grid, as before) x learning_rate {0.03, 0.1} x min_child_weight {1, 5}; at most 1,000 rounds.
Data: version 4 (data_v4.load_v4: nominal PMLB features one-hot encoded).
The first version of this run (24 settings, 2,000 rounds, original encoding) is
run_xgb_es_v1.py / results/xgb_es; it is superseded and not used.
The setting is chosen later, per outer fold, by the lowest validation log loss.
Note: the validation predictions also chose the number of rounds, so they are slightly
optimistic for every setting alike; the test fold is never used.

    python -m experiments.classification.run_xgb_es --workers 4
    python -m experiments.classification.run_xgb_es --datasets main_pima --workers 1
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

from experiments.classification.data_v4 import load_v4
from experiments.classification.run_main_v2 import CV_SEED, STUDIES

OUT = pathlib.Path("experiments/classification/results/xgb_es_v4")
DATASETS = STUDIES["v3"]["datasets"]
FAMILY = "XGBoostES"
MAX_ROUNDS = 1000
EARLY_STOP = 50
INNER_CV = 3
GRID = [{"colsample_bynode": c, "max_depth": d, "learning_rate": lr, "min_child_weight": w}
        for c in (0.7, 1.0) for d in (6, 20) for lr in (0.03, 0.1) for w in (1, 5)]


def config_name(cfg):
    return "_".join(f"{k}-{v}" for k, v in cfg.items())


def make(cfg, n_rounds, early_stop):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=n_rounds, learning_rate=cfg["learning_rate"],
                         max_depth=cfg["max_depth"], min_child_weight=cfg["min_child_weight"],
                         colsample_bynode=cfg["colsample_bynode"], tree_method="hist",
                         random_state=CV_SEED, n_jobs=1, eval_metric="logloss",
                         early_stopping_rounds=early_stop)


def fit_predict(cfg, X_tr, y_tr, X_te, n_rounds=None, X_val=None, y_val=None):
    """Median-impute on the fitting rows, fit, return (positive-class proba, best rounds)."""
    imp = SimpleImputer(strategy="median").fit(X_tr)
    A, B = imp.transform(X_tr), imp.transform(X_te)
    if n_rounds is None:                       # early stopping on (X_val, y_val)
        model = make(cfg, MAX_ROUNDS, EARLY_STOP)
        model.fit(A, y_tr, eval_set=[(imp.transform(X_val), y_val)], verbose=False)
        best = int(model.best_iteration) + 1
        p = model.predict_proba(B, iteration_range=(0, best))
    else:                                      # fixed number of rounds
        model = make(cfg, n_rounds, None)
        model.fit(A, y_tr, verbose=False)
        best = n_rounds
        p = model.predict_proba(B)
    return p[:, list(model.classes_).index(1)], best


def run_job(dataset, cfg):
    name = config_name(cfg)
    out_dir = OUT / dataset
    done = out_dir / f"{FAMILY}__{name}.csv"
    if done.exists():
        return dataset, name, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_v4(dataset)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        # inner CV with early stopping -> validation predictions and number of rounds
        t = time.perf_counter()
        val = np.full(len(tr), np.nan)
        rounds = []
        inner = StratifiedKFold(n_splits=INNER_CV, shuffle=True, random_state=CV_SEED)
        for itr, iva in inner.split(X[tr], y[tr]):
            p, best = fit_predict(cfg, X[tr][itr], y[tr][itr], X[tr][iva],
                                  X_val=X[tr][iva], y_val=y[tr][iva])
            val[iva] = p
            rounds.append(best)
        val_sec = time.perf_counter() - t
        n_rounds = max(1, int(round(float(np.mean(rounds)))))
        # final fit on all outer training rows
        t = time.perf_counter()
        test, _ = fit_predict(cfg, X[tr], y[tr], X[te], n_rounds=n_rounds)
        fit_sec = time.perf_counter() - t
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr], "p": val}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "family": FAMILY, "config": name, "fold": fold,
                     "fit_seconds": fit_sec, "validation_seconds": val_sec,
                     "n_rounds": n_rounds, "inner_rounds": " ".join(map(str, rounds)), **cfg})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"{FAMILY}__{name}_pred.csv.gz", index=False,
                            float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)  # written last = job complete
    return dataset, name, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    slow = {"openml_Bioresponse": 0, "openml_Internet_Advertisements": 1, "coil2000": 2,
            "chess": 3, "clean2": 4, "mushroom": 5, "spambase": 6}
    jobs = sorted(((d, c) for d in a.datasets for c in GRID),
                  key=lambda j: (slow.get(j[0], 99), j[1]["learning_rate"]))
    print(f"{len(jobs)} jobs ({len(a.datasets)} datasets x {len(GRID)} settings)", flush=True)
    if a.workers <= 1:
        for j in jobs:
            print(*run_job(*j), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, c, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {c}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:  # keep the other jobs running; rerun to retry
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
