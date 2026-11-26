"""Hyperparameter tuning round (17 Nov) on the 31-dataset main study (v3).

Every model family is fitted on each outer training fold of the main study's
5-fold CV (StratifiedKFold, seed 42) once per grid setting. For each fit we
save two sets of predicted probabilities:
  * "val": out-of-sample predictions for the TRAINING rows, used only for
    choosing the setting and the decision threshold (no test data involved):
      - RaFFLE and Random Forest: out-of-bag predictions of the forest;
      - XGBoost and logistic regression: inner stratified 3-fold CV.
  * "test": predictions for the outer test fold.
analyze_tuning_v3.py then picks, per outer fold, the setting with the lowest
validation log loss ("tuned") and, separately for each reported metric, the
threshold that maximises that metric on the validation predictions.

Grids follow the RaFFLE paper (Table 1: alpha {0.01, 0.5, 1}, features per
node {0.7, 1} as a fraction of p, max depth {6, 20, None}); each family's
untuned default is in its grid, so "default" results come from the same run:
  RaFFLE  (100 trees, max_depth 20, max_model_depth 100, min_samples_leaf 5,
           forced split depth 3): alpha x node-feature fraction        -> 6
           default alpha 0.5, all features = RaFFLE_FP
  RF      (100 trees, min_samples_leaf 5): max_features {0.7, 1.0} x
           max_depth {6, 20, None}, plus the default (sqrt, None)        -> 7
  XGBoost (300 rounds, learning rate 0.1): colsample_bynode {0.7, 1.0} x
           max_depth {6, 20}; default (1.0, 6)                            -> 4
  LogReg  C {0.01, 0.1, 1, 10, 100}; default C = 1                        -> 5

    python -m experiments.classification.run_tuning_v3 --workers 4
    python -m experiments.classification.run_tuning_v3 --datasets main_pima --families RaFFLE
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments.classification.run_main_v2 import (CV_SEED, FORCED_DEPTH, STUDIES,
                                                    load_study)
from pilot_classification import RaFFLEClassifier

OUT = pathlib.Path("experiments/classification/results/tuning_v3")
DATASETS = STUDIES["v3"]["datasets"]
GRIDS = {
    "RaFFLE": [{"alpha": a, "node_frac": f} for a in (0.01, 0.5, 1.0) for f in (0.7, 1.0)],
    "RandomForest": ([{"max_features": f, "max_depth": d} for f in (0.7, 1.0)
                      for d in (6, 20, None)] + [{"max_features": "sqrt", "max_depth": None}]),
    "XGBoost": [{"colsample_bynode": c, "max_depth": d} for c in (0.7, 1.0) for d in (6, 20)],
    "LogReg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
}
DEFAULTS = {"RaFFLE": {"alpha": 0.5, "node_frac": 1.0},
            "RandomForest": {"max_features": "sqrt", "max_depth": None},
            "XGBoost": {"colsample_bynode": 1.0, "max_depth": 6},
            "LogReg": {"C": 1.0}}
INNER_CV = 3


def config_name(cfg):
    return "_".join(f"{k}-{v}" for k, v in cfg.items())


def build(family, cfg, n_features, seed=CV_SEED):
    imp = ("imputer", SimpleImputer(strategy="median"))
    if family == "RaFFLE":
        node = None if cfg["node_frac"] == 1.0 else max(1, int(round(cfg["node_frac"] * n_features)))
        est = RaFFLEClassifier(n_estimators=100, max_depth=20, max_model_depth=100,
                               min_samples_leaf=5, max_features_node=node, alpha=cfg["alpha"],
                               random_state=seed, split_search="newton", backend="cpp",
                               forced_split_depth=FORCED_DEPTH, decision_threshold="oob_f1")
        return Pipeline([imp, ("model", est)])
    if family == "RandomForest":
        est = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                     max_features=cfg["max_features"], max_depth=cfg["max_depth"],
                                     random_state=seed, n_jobs=1, oob_score=True)
        return Pipeline([imp, ("model", est)])
    if family == "XGBoost":
        from xgboost import XGBClassifier
        est = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=cfg["max_depth"],
                            colsample_bynode=cfg["colsample_bynode"], tree_method="hist",
                            random_state=seed, n_jobs=1, eval_metric="logloss")
        return Pipeline([imp, ("model", est)])
    return Pipeline([imp, ("scaler", StandardScaler()),
                     ("model", LogisticRegression(C=cfg["C"], max_iter=1000))])


def validation_proba(family, model, X, y):
    """Out-of-sample positive-class probabilities for the training rows."""
    est = model.named_steps["model"]
    if family == "RaFFLE":
        return est.oob_proba_
    if family == "RandomForest":
        return est.oob_decision_function_[:, list(est.classes_).index(1)]
    folds = StratifiedKFold(n_splits=INNER_CV, shuffle=True, random_state=CV_SEED)
    from sklearn.base import clone
    p = cross_val_predict(clone(model), X, y, cv=folds, method="predict_proba")
    return p[:, 1]


def run_job(dataset, family, cfg):
    name = config_name(cfg)
    out_dir = OUT / dataset
    done = out_dir / f"{family}__{name}.csv"
    if done.exists():
        return dataset, family, name, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_study(dataset, "v3")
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
        classes = list(model.classes_)
        test = np.asarray(model.predict_proba(X[te]))[:, classes.index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr], "p": val}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "family": family, "config": name, "fold": fold,
                     "fit_seconds": fit_sec, "validation_seconds": val_sec, **cfg})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"{family}__{name}_pred.csv.gz", index=False,
                            float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)  # written last = job complete
    return dataset, family, name, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--families", nargs="+", default=list(GRIDS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    # widest/slowest datasets first so the long RaFFLE jobs start early
    slow = {"openml_Bioresponse": 0, "openml_Internet_Advertisements": 1, "coil2000": 2,
            "chess": 3, "clean2": 4, "mushroom": 5, "spambase": 6}
    order = {"RaFFLE": 0, "XGBoost": 1, "RandomForest": 2, "LogReg": 3}
    jobs = sorted(((d, f, c) for d in a.datasets for f in a.families for c in GRIDS[f]),
                  key=lambda j: (order[j[1]], slow.get(j[0], 99)))
    print(f"{len(jobs)} jobs ({len(a.datasets)} datasets)")
    if a.workers <= 1:
        for j in jobs:
            print(*run_job(*j))
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, f, c, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {f} {c}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:  # keep the other jobs running; rerun to retry
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
