"""Plan task 1.5: speed and quality of split_search="newton" vs the saved exact runs.

Reruns 5-fold CV (same folds, seed 42, same settings) for PILOT and RaFFLE in
"newton" mode, plus RandomForest as a same-machine timing reference, and
compares with the saved exact-mode results (never overwritten).

    python -m experiments.classification.run_speed_quality --suite pmlb --workers 2
    python -m experiments.classification.run_speed_quality --suite main
    python -m experiments.classification.run_speed_quality --summary

Outputs: experiments/classification/results/v2_newton/<suite>/<name>_cv.csv,
report_tables/v2/R21_speed_quality.csv (per dataset) and
report_tables/v2/R21b_speed_quality_summary.csv (gate G1).
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

RESULTS = pathlib.Path("experiments/classification/results")
OUT = RESULTS / "v2_newton"
TABLES = pathlib.Path("report_tables/v2")
MAIN_CACHE = pathlib.Path("Data/main_cache")
MODELS = ("PILOT", "RaFFLE", "RandomForest")
METRICS = ("roc_auc", "accuracy", "f1_positive", "log_loss")
PMLB_NODE_FEATURES = 7  # as in run_pmlb_benchmark.py


def saved_path(suite, name):
    return RESULTS / ("pmlb" if suite == "pmlb" else "") / f"{name}_cv.csv"


def dataset_names(suite):
    if suite == "pmlb":
        return sorted(p.name[:-7] for p in (RESULTS / "pmlb").glob("*_cv.csv"))
    from experiments.classification.run_classification import DATASET_NAMES
    return list(DATASET_NAMES)


def load(suite, name):
    if suite == "pmlb":
        from experiments.classification.run_pmlb_benchmark import load as load_pmlb
        return load_pmlb(name)
    cached = MAIN_CACHE / f"{name}.npz"
    if cached.exists():
        data = np.load(cached, allow_pickle=False)
        return data["X"], data["y"]
    from experiments.classification.run_classification import load_datasets
    return load_datasets(42, selected=[name])[name]


def node_features(suite, name, n_features):
    if suite == "pmlb":
        return min(PMLB_NODE_FEATURES, n_features)
    from experiments.classification.run_classification import NODE_FEATURES
    return NODE_FEATURES.get(name)


def run_one(suite, name, models, top_k):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from experiments.classification.run_classification import (
        CV_SEED, calculate_metrics, make_models)

    path = OUT / suite / f"{name}_cv.csv"
    if path.exists():
        return name, "skipped (done)", 0.0
    started = time.perf_counter()
    X, y = load(suite, name)
    nf = node_features(suite, name, X.shape[1])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    rows = []
    for model_name in models:
        base = make_models(CV_SEED, nf)[model_name]
        for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
            model = clone(base)
            if model_name in ("PILOT", "RaFFLE"):
                model.set_params(model__split_search="newton",
                                 model__newton_top_k=top_k,
                                 model__max_features_node=nf)
            t = time.perf_counter()
            model.fit(X[tr], y[tr])
            seconds = time.perf_counter() - t
            rows.append({"dataset": name, "model": model_name, "fold": fold,
                         "mode": "newton" if model_name != "RandomForest" else "-",
                         "top_k": top_k, "n_rows": X.shape[0], "n_features": X.shape[1],
                         **calculate_metrics(model, X[te], y[te]),
                         "fit_seconds": seconds})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name, "done", time.perf_counter() - started


def summarise():
    from scipy.stats import wilcoxon
    per_ds = []
    for suite in ("main", "pmlb"):
        for path in sorted((OUT / suite).glob("*_cv.csv")):
            new = pd.read_csv(path)
            name = path.name[:-7]
            old = pd.read_csv(saved_path(suite, name))
            for model in ("PILOT", "RaFFLE"):
                n = new[new.model == model]
                o = old[old.model == model]
                if n.empty or o.empty:
                    continue
                row = {"suite": suite, "dataset": name, "model": model}
                for m in METRICS:
                    row[f"{m}_exact"] = o[m].mean()
                    row[f"{m}_newton"] = n[m].mean()
                    row[f"delta_{m}"] = n[m].mean() - o[m].mean()
                rf_new = new[new.model == "RandomForest"].fit_seconds.mean()
                rf_old = old[old.model == "RandomForest"].fit_seconds.mean()
                row.update({
                    "fit_s_exact_saved": o.fit_seconds.mean(),
                    "fit_s_newton": n.fit_seconds.mean(),
                    "rf_fit_s_saved": rf_old, "rf_fit_s_this_run": rf_new,
                    "x_rf_exact": o.fit_seconds.mean() / rf_old,
                    "x_rf_newton": n.fit_seconds.mean() / rf_new,
                })
                per_ds.append(row)
    df = pd.DataFrame(per_ds)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(TABLES / "R21_speed_quality.csv", index=False)

    rows = []
    for (suite, model), g in df.groupby(["suite", "model"]):
        r = {"suite": suite, "model": model, "n_datasets": len(g),
             "mean_abs_delta_auc": g.delta_roc_auc.abs().mean(),
             "mean_delta_auc": g.delta_roc_auc.mean(),
             "mean_delta_accuracy": g.delta_accuracy.mean(),
             "mean_delta_f1": g.delta_f1_positive.mean(),
             "mean_delta_log_loss": g.delta_log_loss.mean(),
             "median_x_rf_exact": g.x_rf_exact.median(),
             "median_x_rf_newton": g.x_rf_newton.median(),
             "max_x_rf_newton": g.x_rf_newton.max()}
        diffs = g.delta_roc_auc.to_numpy()
        r["wilcoxon_p_auc"] = (wilcoxon(diffs).pvalue
                               if np.count_nonzero(diffs) >= 5 else np.nan)
        rows.append(r)
    s = pd.DataFrame(rows)
    s["G1_main_pass"] = np.where(s.suite == "main", s.mean_abs_delta_auc <= 0.005, np.nan)
    # NaN p = fewer than 5 non-zero differences: no evidence of a difference.
    s["G1_pmlb_pass"] = np.where(s.suite == "pmlb", ~(s.wilcoxon_p_auc <= 0.05), np.nan)
    s.round(4).to_csv(TABLES / "R21b_speed_quality_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    print("Saved:", TABLES / "R21_speed_quality.csv", "and R21b_speed_quality_summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("main", "pmlb"))
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarise()
        return
    names = a.datasets or dataset_names(a.suite)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_one, a.suite, n, a.models, a.top_k) for n in names]
        for f in as_completed(futures):
            name, status, sec = f.result()
            print(f"{name}: {status} ({sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
