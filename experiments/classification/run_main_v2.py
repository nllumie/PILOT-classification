"""Main study, version 2 (plan: rerun the main study after tasks 1-4.2).

Changes from the v1 main study (run_classification.py, results kept):
  * datasets: the two synthetic sets are replaced by two real ones picked by
    the pre-registered rule in select_main_datasets.py (coil2000, churn);
  * models: XGBoost and RaFFLE_F (forced split, depth 3) are added;
  * PILOT/RaFFLE use Newton split screening and the compiled C++ backend
    (validated against the Python backend in R31).
Unchanged: the same 80/20 stratified hold-out with seeds 42, 52, 62 and the
same stratified 5-fold CV with seed 42; median imputation inside each fit;
node features capped at 7 only for the wider/larger datasets.

Every model is fitted single-threaded so fit times are comparable; jobs run
in parallel processes instead.

    python -m experiments.classification.run_main_v2 --workers 4
    python -m experiments.classification.run_main_v2 --summary

--study v3 (17 Nov): the enlarged main study. Rule fixed before any v3 run:
every REAL-WORLD dataset of the 86-dataset benchmark with >= 500 rows and
>= 134 minority-class rows (so the 15% conformal calibration part holds about
20 or more minority rows) -> 31 datasets; node features min(7, p) for all,
as in the benchmark. Results in results/main_v3, tables R34/R34b.

    python -m experiments.classification.run_main_v2 --study v3 --workers 4
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pilot_classification import PILOTClassifier, RaFFLEClassifier

DATASETS = ["breast_cancer", "banknote", "ionosphere", "pima", "spambase",
            "coil2000", "churn"]
NODE_FEATURES = {"spambase": 7, "coil2000": 7, "churn": 7}
MODELS = ["Majority", "LogReg", "DecisionTree", "RandomForest", "XGBoost",
          "PILOT", "RaFFLE", "RaFFLE_F"]
# Improvement round (17 Nov): threshold selection and the RaFFLE paper's
# default forest size. "_thr" models choose the F1 threshold out of sample
# (RaFFLE/RF: out-of-bag; XGBoost/LogReg: inner 3-fold CV, thresholds.py).
# RaFFLE_FP = RaFFLE_F with the paper's dRaFFLE settings: 100 trees,
# max_depth 20, max_model_depth 100, min_samples_leaf 5, all features per node.
IMPROVED_MODELS = ["RaFFLE_F_thr", "RaFFLE_FP", "RaFFLE_FP_thr", "RandomForest_thr",
                   "XGBoost_thr", "LogReg_thr"]
CURVE_MODELS = ("RandomForest", "RaFFLE", "RaFFLE_F")
SEEDS = (42, 52, 62)
CV_SEED = 42
FORCED_DEPTH = 3
MAIN_CACHE = pathlib.Path("Data/main_cache")
OUT = pathlib.Path("experiments/classification/results/main_v2")
TABLES = pathlib.Path("report_tables/v2")

# v3: selected by the rule in the docstring (select list printed by
# select_main_v3 in analyze_main_v3.py); names as in run_benchmark_v2.
DATASETS_V3 = [
    "irish", "openml_dresses_sales", "openml_cylinder_bands", "main_breast_cancer_wdbc",
    "openml_ilpd", "profb", "openml_credit_approval", "openml_breast_w",
    "openml_blood_transfusion_service_center", "main_pima", "tic_tac_toe", "tokyo1",
    "openml_credit_g", "openml_qsar_biodeg", "main_banknote", "openml_pc4", "openml_pc3",
    "openml_kc1", "openml_ozone_level_8hr", "hypothyroid", "chess",
    "openml_Internet_Advertisements", "openml_Bioresponse", "openml_sick", "spambase",
    "openml_wilt", "churn", "phoneme", "clean2", "mushroom", "coil2000",
]
STUDIES = {
    "v2": {"datasets": DATASETS, "out": OUT, "tables": ("R32_main_v2_holdout", "R32b_main_v2_cv")},
    "v3": {"datasets": DATASETS_V3,
           "out": pathlib.Path("experiments/classification/results/main_v3"),
           "tables": ("R34_main_v3_holdout", "R34b_main_v3_cv")},
}


def load_study(name, study):
    if study == "v3":
        from experiments.classification.run_benchmark_v2 import load
        return load(name)
    return load_main(name)


def node_features_for(name, n_features, study):
    return min(7, n_features) if study == "v3" else NODE_FEATURES.get(name)


def load_main(name):
    path = MAIN_CACHE / f"{name}.npz"
    if path.exists():  # same arrays as the v1 loaders (export_main_datasets.py)
        z = np.load(path)
        return z["X"].astype(float), z["y"].astype(int)
    from experiments.classification.run_benchmark_v2 import load
    return load(name)


def build(model, seed, node_features, backend="cpp"):
    imp = ("imputer", SimpleImputer(strategy="median"))
    if model in ("RandomForest_thr", "XGBoost_thr", "LogReg_thr"):
        from experiments.classification.thresholds import TunedThreshold
        base = model[:-4]
        if base == "RandomForest":
            forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                            random_state=seed, n_jobs=1, oob_score=True)
            return TunedThreshold(Pipeline([imp, ("model", forest)]), method="oob")
        return TunedThreshold(build(base, seed, node_features, backend), method="cv",
                              random_state=seed)
    if model in ("RaFFLE_F_thr", "RaFFLE_FP", "RaFFLE_FP_thr"):
        paper = model.startswith("RaFFLE_FP")
        est = RaFFLEClassifier(
            n_estimators=100 if paper else 30, max_depth=20 if paper else 4,
            max_model_depth=100 if paper else 10, min_samples_leaf=5 if paper else 10,
            max_features_node=None if paper else node_features, random_state=seed,
            split_search="newton", backend=backend, forced_split_depth=FORCED_DEPTH,
            decision_threshold="oob_f1" if model.endswith("_thr") else 0.5)
        return Pipeline([imp, ("model", est)])
    if model == "Majority":
        return Pipeline([imp, ("model", DummyClassifier(strategy="most_frequent"))])
    if model == "LogReg":
        return Pipeline([imp, ("scaler", StandardScaler()),
                         ("model", LogisticRegression(max_iter=1000))])
    if model == "DecisionTree":
        est = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=seed)
    elif model == "RandomForest":
        est = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                     random_state=seed, n_jobs=1)
    elif model == "XGBoost":
        from xgboost import XGBClassifier
        est = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                            tree_method="hist", random_state=seed, n_jobs=1,
                            eval_metric="logloss")
    elif model == "PILOT":
        est = PILOTClassifier(max_depth=4, min_samples_leaf=10,
                              max_features_node=node_features, random_state=seed,
                              split_search="newton", backend=backend)
    else:
        est = RaFFLEClassifier(n_estimators=30, max_depth=4, min_samples_leaf=10,
                               max_features_node=node_features, random_state=seed,
                               split_search="newton", backend=backend,
                               forced_split_depth=FORCED_DEPTH if model == "RaFFLE_F" else 0)
    return Pipeline([imp, ("model", est)])


def positive_proba(model, X):
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    return proba[:, list(model.classes_).index(1)]


def nonconverged(model):
    est = model.named_steps["model"]
    if isinstance(est, RaFFLEClassifier):
        return sum(getattr(t, "_nonconverged_candidates", 0) for t in est.estimators_)
    return getattr(est, "_nonconverged_candidates", 0)


def _threshold_holder(model):
    if hasattr(model, "threshold_"):
        return model
    last = model.steps[-1][1] if hasattr(model, "steps") else model
    return last if hasattr(last, "threshold_") else None


def threshold_of(model):
    holder = _threshold_holder(model)
    return float(holder.threshold_) if holder is not None else 0.5


def decision_metrics(model, X, y):
    from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
    pred = model.predict(X)
    return {"balanced_accuracy": balanced_accuracy_score(y, pred),
            "mcc": matthews_corrcoef(y, pred)}


def at_default_threshold(model, row, X, y, calculate_metrics):
    holder = _threshold_holder(model)
    saved = holder.threshold_
    holder.threshold_ = 0.5
    try:
        twin = dict(row)
        twin.update(calculate_metrics(model, X, y))
        twin.update(decision_metrics(model, X, y))
        twin["model"] = "RaFFLE_FP"
        twin["threshold"] = 0.5
    finally:
        holder.threshold_ = saved
    return twin


def tree_curve(model, X, y):
    """Metrics of the ensemble of the first k trees, k = 1..n_trees."""
    Xt = model.named_steps["imputer"].transform(X)
    est = model.named_steps["model"]
    if isinstance(est, RaFFLEClassifier):
        per_tree = [t.predict_proba(Xt[:, f])[:, 1]
                    for t, f in zip(est.estimators_, est.estimators_features_)]
    else:
        per_tree = [t.predict_proba(Xt)[:, 1] for t in est.estimators_]
    cumulative = np.cumsum(per_tree, axis=0) / np.arange(1, len(per_tree) + 1)[:, None]
    rows = []
    for k, p in enumerate(cumulative, start=1):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        rows.append({"n_trees": k, "roc_auc": roc_auc_score(y, p),
                     "log_loss": log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1]),
                     "accuracy": accuracy_score(y, (p >= 0.5).astype(int))})
    return rows


def run_job(dataset, model_name, protocol, study="v2"):
    from experiments.classification.run_classification import calculate_metrics

    out_dir = STUDIES[study]["out"] / dataset
    path = out_dir / f"{protocol}__{model_name}.csv"
    if path.exists():
        return dataset, model_name, protocol, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_study(dataset, study)
    nf = node_features_for(dataset, X.shape[1], study)
    if protocol == "holdout":
        splits = [(seed, *train_test_split(np.arange(len(y)), test_size=0.2,
                                           stratify=y, random_state=seed))
                  for seed in SEEDS]
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
        splits = [(fold, tr, te) for fold, (tr, te) in enumerate(cv.split(X, y), start=1)]
    rows, preds, curves, twin_rows = [], [], [], []
    for key, tr, te in splits:
        seed = key if protocol == "holdout" else CV_SEED
        model = build(model_name, seed, nf)
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        sec = time.perf_counter() - t
        label = "seed" if protocol == "holdout" else "fold"
        rows.append({"dataset": dataset, "model": model_name, label: key,
                     **calculate_metrics(model, X[te], y[te]),
                     **decision_metrics(model, X[te], y[te]), "fit_seconds": sec,
                     "threshold": threshold_of(model),
                     "nonconverged_candidates": nonconverged(model)
                     if model_name in ("PILOT", "RaFFLE", "RaFFLE_F") else 0})
        if model_name == "RaFFLE_FP_thr":  # same fit, labels at 0.5 -> RaFFLE_FP
            twin_rows.append(at_default_threshold(model, rows[-1], X[te], y[te],
                                                  calculate_metrics))
        preds.append(pd.DataFrame({label: key, "row": te, "y": y[te],
                                   "p": positive_proba(model, X[te])}))
        if protocol == "cv" and model_name in CURVE_MODELS:
            for part, idx in (("train", tr), ("test", te)):
                for r in tree_curve(model, X[idx], y[idx]):
                    curves.append({"fold": key, "part": part, **r})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"{protocol}__{model_name}_pred.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(out_dir / f"cv__{model_name}_curve.csv", index=False)
    if twin_rows:
        twin = out_dir / f"{protocol}__RaFFLE_FP.csv"
        if not twin.exists():
            pd.concat(preds).to_csv(out_dir / f"{protocol}__RaFFLE_FP_pred.csv", index=False)
            pd.DataFrame(twin_rows).to_csv(twin, index=False)
    pd.DataFrame(rows).to_csv(path, index=False)  # written last = job complete
    return dataset, model_name, protocol, "done", time.perf_counter() - t0


def summarise(study="v2"):
    from scipy.stats import rankdata
    out_root = STUDIES[study]["out"]

    metrics = ["accuracy", "precision", "recall", "f1_positive", "macro_f1",
               "roc_auc", "log_loss", "fit_seconds"]
    TABLES.mkdir(parents=True, exist_ok=True)
    for protocol, label in zip(("holdout", "cv"), STUDIES[study]["tables"]):
        files = [f for f in out_root.glob(f"*/{protocol}__*.csv")
                 if not f.stem.endswith(("_pred", "_curve"))]
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        table = df.groupby(["dataset", "model"])[metrics].agg(["mean", "std"]).round(4)
        table.to_csv(TABLES / f"{label}.csv")
        auc = df.groupby(["dataset", "model"]).roc_auc.mean().unstack()
        complete = auc.dropna()
        ranks = complete.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
        print(f"\n{protocol}: mean ROC-AUC per dataset ({len(complete)} complete datasets)\n")
        print(auc.round(3).to_string())
        print("\nmean AUC rank:", ranks.mean().round(2).sort_values().to_dict())
        print("Saved:", TABLES / f"{label}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=sorted(STUDIES), default="v2")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--models", nargs="+", choices=MODELS + IMPROVED_MODELS, default=MODELS)
    ap.add_argument("--protocols", nargs="+", choices=["holdout", "cv"],
                    default=["holdout", "cv"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarise(a.study)
        return
    names = a.datasets or STUDIES[a.study]["datasets"]
    jobs = [(d, m, p, a.study) for d in names for m in a.models for p in a.protocols]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for f in as_completed(futures):
            d, m, p, status, sec = f.result()
            print(f"{d} {m} {p}: {status} ({sec:.1f}s)", flush=True)
    summarise(a.study)


if __name__ == "__main__":
    main()
