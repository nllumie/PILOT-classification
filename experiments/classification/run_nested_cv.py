"""Plan Day 3: nested CV with equal tuning budgets, XGBoost, tuned thresholds.

Outer loop: the existing 5 stratified folds (seed 42). Inner loop: stratified
3-fold CV on each outer training set. Each model's configuration is chosen by
mean inner log loss, refit on the outer training set and scored once on the
outer test fold. The F1-maximising threshold (0.05-0.95, step 0.01) is chosen
from the chosen configuration's inner out-of-fold probabilities (task 3.3).
Outer-fold probabilities are saved for calibration (task 3.4).

    python -m experiments.classification.run_nested_cv --suite main --workers 2
    python -m experiments.classification.run_nested_cv --suite pmlb --grid default --workers 2
    python -m experiments.classification.run_nested_cv --summary

--grid tuned   : the plan's grids (about 12 configurations per model)
--grid default : one fixed configuration per model, no inner loop (G2 fallback)

PILOT and RaFFLE run with split_search="newton". XGBoost needs the xgboost
package (installed in the laptop venv).
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments.classification.run_speed_quality import dataset_names, load, node_features
from pilot_classification import PILOTClassifier, RaFFLEClassifier

CV_SEED = 42
OUT = pathlib.Path("experiments/classification/results/v2_nested")
TABLES = pathlib.Path("report_tables/v2")
MODELS = ("LogReg", "RandomForest", "XGBoost", "PILOT", "RaFFLE")
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

TUNED = {
    "RaFFLE": {"alpha": [0.01, 0.5, 1.0], "max_depth": [4, 6], "node_frac": [0.7, 1.0]},
    "RandomForest": {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 5],
                     "max_depth": [None, 10]},
    "XGBoost": {"max_depth": [3, 6], "learning_rate": [0.05, 0.1, 0.3],
                "n_estimators": [100, 300]},
    "PILOT": {"alpha": [0.01, 0.5, 1.0], "max_depth": [4, 6]},
    "LogReg": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
}
# Defaults = the main-study settings (XGBoost: the plan's default).
DEFAULT = {
    "RaFFLE": {"alpha": [0.5], "max_depth": [4], "node_frac": [None], "n_estimators": [30]},
    "RandomForest": {"max_features": ["sqrt"], "min_samples_leaf": [5], "max_depth": [None]},
    "XGBoost": {"max_depth": [6], "learning_rate": [0.1], "n_estimators": [300]},
    "PILOT": {"alpha": [0.5], "max_depth": [4]},
    "LogReg": {"C": [1.0]},
}


def configs(grid):
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def build(model, params, seed, n_features, suite_nf):
    """Return an unfitted pipeline for one configuration."""
    imputer = ("imputer", SimpleImputer(strategy="median"))
    if model == "LogReg":
        est = LogisticRegression(C=params["C"], max_iter=5000)
        return Pipeline([imputer, ("scaler", StandardScaler()), ("model", est)])
    if model == "RandomForest":
        est = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1, **params)
    elif model == "XGBoost":
        from xgboost import XGBClassifier
        est = XGBClassifier(tree_method="hist", random_state=seed, n_jobs=1,
                            eval_metric="logloss", **params)
    else:
        frac = params.get("node_frac")
        nf = suite_nf if frac is None else max(1, int(round(frac * n_features)))
        common = dict(alpha=params["alpha"], max_depth=params["max_depth"],
                      min_samples_leaf=10, max_features_node=nf, random_state=seed,
                      split_search="newton")
        if model == "PILOT":
            est = PILOTClassifier(**common)
        else:
            est = RaFFLEClassifier(n_estimators=params.get("n_estimators", 100), **common)
    return Pipeline([imputer, ("model", est)])


def positive_proba(model, X):
    classes = list(model.classes_)
    # float64: XGBoost returns float32, where 1 - 1e-15 rounds to 1.0 and
    # log loss becomes NaN for perfectly separated folds (seen on xd6).
    return np.asarray(model.predict_proba(X)[:, classes.index(1)], dtype=np.float64)


def best_threshold(y, p):
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def metrics(y, p, threshold, suffix):
    pred = (p >= threshold).astype(int)
    return {f"accuracy{suffix}": accuracy_score(y, pred),
            f"precision{suffix}": precision_score(y, pred, zero_division=0),
            f"recall{suffix}": recall_score(y, pred, zero_division=0),
            f"f1{suffix}": f1_score(y, pred, zero_division=0)}


def run_task(suite, name, model, grid_name, overwrite=False):
    path = OUT / grid_name / suite / f"{name}__{model}.csv"
    if path.exists() and not overwrite:
        return name, model, "skipped (done)", 0.0
    started = time.perf_counter()
    X, y = load(suite, name)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    p_features = X.shape[1]
    suite_nf = node_features(suite, name, p_features)
    grid = configs((TUNED if grid_name == "tuned" else DEFAULT)[model])
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    rows, probs = [], []
    for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
        Xtr, ytr = X[tr], y[tr]
        if len(grid) > 1:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=CV_SEED + fold)
            inner_splits = list(inner.split(Xtr, ytr))
            scores, oofs = [], []
            for params in grid:
                oof = np.zeros(ytr.size)
                for itr, ite in inner_splits:
                    m = build(model, params, CV_SEED, p_features, suite_nf)
                    m.fit(Xtr[itr], ytr[itr])
                    oof[ite] = positive_proba(m, Xtr[ite])
                oofs.append(oof)
                scores.append(log_loss(ytr, np.clip(oof, 1e-15, 1 - 1e-15), labels=[0, 1]))
            best = int(np.argmin(scores))
            chosen, threshold, inner_ll = grid[best], best_threshold(ytr, oofs[best]), scores[best]
        else:
            chosen, threshold, inner_ll = grid[0], 0.5, np.nan
        m = build(model, chosen, CV_SEED, p_features, suite_nf)
        t = time.perf_counter()
        m.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t
        p = positive_proba(m, X[te])
        row = {"dataset": name, "suite": suite, "model": model, "grid": grid_name,
               "fold": fold, "n_rows": X.shape[0], "n_features": p_features,
               "chosen_config": json.dumps(chosen), "inner_log_loss": inner_ll,
               "threshold": threshold, "roc_auc": roc_auc_score(y[te], p),
               "log_loss": log_loss(y[te], np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
               "brier": brier_score_loss(y[te], p), "refit_seconds": fit_s,
               **metrics(y[te], p, 0.5, "_at_0.5"), **metrics(y[te], p, threshold, "_tuned")}
        rows.append(row)
        probs += [{"dataset": name, "model": model, "fold": fold, "row": int(i),
                   "y": int(yy), "p": float(pp)} for i, yy, pp in zip(te, y[te], p)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(probs).to_csv(path.with_name(path.stem + "_proba.csv"), index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name, model, "done", time.perf_counter() - started


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * np.mean(idx == b)
                     for b in range(bins) if np.any(idx == b)))


def summarise(grid_name):
    files = [f for f in (OUT / grid_name).glob("*/*.csv") if not f.stem.endswith("_proba")]
    if not files:
        raise FileNotFoundError(f"no results under {OUT / grid_name}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = ["roc_auc", "log_loss", "brier", "accuracy_at_0.5", "f1_at_0.5",
            "accuracy_tuned", "f1_tuned", "threshold", "refit_seconds"]
    table = df.groupby(["suite", "dataset", "model"])[cols].mean().reset_index()
    cal = []
    for f in (OUT / grid_name).glob("*/*_proba.csv"):
        pr = pd.read_csv(f)
        # suite from the folder: breast_cancer/ionosphere exist in both suites.
        cal.append({"suite": f.parent.name, "dataset": pr.dataset.iloc[0],
                    "model": pr.model.iloc[0],
                    "ece_pooled": ece(pr.y.to_numpy(), pr.p.to_numpy())})
    table = table.merge(pd.DataFrame(cal), on=["suite", "dataset", "model"], how="left")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES / f"R22_nested_cv_{grid_name}.csv", index=False)
    df.to_csv(TABLES / f"R22_nested_cv_{grid_name}_folds.csv", index=False)
    ranks = table.copy()
    ranks["auc_rank"] = ranks.groupby(["suite", "dataset"]).roc_auc.rank(ascending=False)
    ranks["f1_tuned_rank"] = ranks.groupby(["suite", "dataset"]).f1_tuned.rank(ascending=False)
    print(ranks.groupby(["suite", "model"])[["roc_auc", "f1_at_0.5", "f1_tuned", "brier",
                                             "ece_pooled", "auc_rank", "f1_tuned_rank"]]
          .mean().round(3).to_string())
    print("Saved:", TABLES / f"R22_nested_cv_{grid_name}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("main", "pmlb"))
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--grid", choices=("tuned", "default"), default="tuned")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute even if a result file exists")
    a = ap.parse_args()
    if a.summary:
        summarise(a.grid)
        return
    names = a.datasets or dataset_names(a.suite)
    tasks = [(a.suite, n, m, a.grid, a.overwrite) for n in names for m in a.models]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_task, *t) for t in tasks]
        for f in as_completed(futures):
            name, model, status, sec = f.result()
            print(f"{name} {model}: {status} ({sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
