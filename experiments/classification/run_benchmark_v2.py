"""Plan task 4.1 (widened): PMLB-style benchmark like the RaFFLE paper's Table 2.

Datasets: every available PMLB binary dataset up to 10,000 rows
(results/pmlb_v2/catalog_10000.csv), minus exact/near duplicates, plus the
real main-study datasets not in PMLB (Pima, Banknote, Breast Cancer WDBC).
Protocol: 3 repeats (seeds 42/52/62) of stratified 5-fold CV, fixed default
settings (no tuning). PILOT/RaFFLE use split_search="newton" and the v1 PMLB
node-feature cap of 7. One CSV per (dataset, seed, model); resumable.

    python -m experiments.classification.run_benchmark_v2 --list
    python -m experiments.classification.run_benchmark_v2 --workers 2
    python -m experiments.classification.run_benchmark_v2 --models XGBoost --workers 4   # laptop
    python -m experiments.classification.run_benchmark_v2 --summary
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pilot_classification import PILOTClassifier, RaFFLEClassifier

CATALOG = pathlib.Path("experiments/classification/results/pmlb_v2/catalog_10000.csv")
OUT = pathlib.Path("experiments/classification/results/benchmark_v2")
# --backend cpp: same protocol with the compiled PILOT/RaFFLE trees, kept apart.
OUT_CPP = pathlib.Path("experiments/classification/results/benchmark_v2_cpp")
TABLES = pathlib.Path("report_tables/v2")
MAIN_CACHE = pathlib.Path("Data/main_cache")
# Real-world extension (download_openml_cc18.py): OpenML-CC18 binary datasets.
OPENML_CACHE = pathlib.Path("Data/openml_cache")
SEEDS = (42, 52, 62)
MODELS = ("LogReg", "DecisionTree", "RandomForest", "XGBoost", "PILOT", "RaFFLE",
          "RaFFLE_F", "RaFFLE_F_d20", "RaFFLE_F_d20_t100", "RaFFLE_FP")
# Sensitivity check (17 Nov, user request): RaFFLE_F with max_depth 20 (and
# max_model_depth 20 so the path limit does not cap it), 30 or 100 trees.
LARGE_VARIANTS = {"RaFFLE_F_d20": (30, 20), "RaFFLE_F_d20_t100": (100, 20)}
# Improvement round: RaFFLE_FP = RaFFLE_F with the RaFFLE paper's default
# (dRaFFLE) forest: 100 trees, max_depth 20, max_model_depth 100,
# min_samples_leaf 5, all features per node.
# Task 4.2: RaFFLE_F = RaFFLE with a forced split at split depth < 3. The value
# 3 was picked BEFORE this run as the best mean AUC over {0,1,2,3} on the
# 20-dataset pilot (forced_split_check.py -> R28); those 20 datasets are also
# in this benchmark, which the write-up must disclose.
FORCED_DEPTH = 3
ARTIFICIAL_PREFIXES = ("GAMETES", "parity", "mofn", "monk", "Hill_Valley")
ARTIFICIAL = {"mux6", "corral", "xd6", "threeOf9", "ring", "twonorm", "prnn_synth"}
NODE_FEATURES = 7
# Same data under two names (checked 16 Nov: identical rows / 8,124 vs 8,145 rows).
DUPLICATES = {"kr_vs_kp": "chess", "agaricus_lepiota": "mushroom"}
# Main-study datasets not in the available PMLB set (Ionosphere, Spambase are).
MAIN_EXTRA = {"main_pima": "pima", "main_banknote": "banknote",
              "main_breast_cancer_wdbc": "breast_cancer"}


def datasets():
    cat = pd.read_csv(CATALOG)
    ok = cat[cat.status.isin(["cached", "downloaded"]) & ~cat.dataset.isin(DUPLICATES)]
    names = sorted(ok.dataset) + sorted(MAIN_EXTRA)
    openml_cat = OPENML_CACHE / "catalog.csv"
    if openml_cat.exists():
        oc = pd.read_csv(openml_cat)
        names += sorted(oc.loc[oc.status == "ok", "dataset"])
    return names


def load(name):
    if name in MAIN_EXTRA:
        z = np.load(MAIN_CACHE / f"{MAIN_EXTRA[name]}.npz")
        return z["X"].astype(float), z["y"].astype(int)
    if name.startswith("openml_"):
        z = np.load(OPENML_CACHE / f"{name}.npz")
        return z["X"].astype(float), z["y"].astype(int)
    from experiments.classification.run_pmlb_benchmark import load as load_pmlb
    return load_pmlb(name)


def make(model, seed, n_features, backend="python"):
    imp = ("imputer", SimpleImputer(strategy="median"))
    nf = min(NODE_FEATURES, n_features)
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
        est = PILOTClassifier(max_depth=4, min_samples_leaf=10, max_features_node=nf,
                              random_state=seed, split_search="newton", backend=backend)
    elif model == "RaFFLE_FP":
        est = RaFFLEClassifier(n_estimators=100, max_depth=20, max_model_depth=100,
                               min_samples_leaf=5, max_features_node=None, random_state=seed,
                               split_search="newton", forced_split_depth=FORCED_DEPTH,
                               backend=backend)
    elif model in LARGE_VARIANTS:
        trees, depth = LARGE_VARIANTS[model]
        est = RaFFLEClassifier(n_estimators=trees, max_depth=depth, max_model_depth=depth,
                               min_samples_leaf=10, max_features_node=nf, random_state=seed,
                               split_search="newton", forced_split_depth=FORCED_DEPTH,
                               backend=backend)
    else:
        est = RaFFLEClassifier(n_estimators=30, max_depth=4, min_samples_leaf=10,
                               max_features_node=nf, random_state=seed,
                               split_search="newton",
                               forced_split_depth=FORCED_DEPTH if model == "RaFFLE_F" else 0,
                               backend=backend)
    return Pipeline([imp, ("model", est)])


def run(name, seed, model, backend="python"):
    from sklearn.model_selection import StratifiedKFold
    from experiments.classification.run_classification import calculate_metrics
    path = (OUT_CPP if backend == "cpp" else OUT) / name / f"seed{seed}__{model}.csv"
    if path.exists():
        return name, seed, model, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load(name)
    if np.bincount(y).min() < 5:
        return name, seed, model, "skipped (class < 5 rows)", 0.0
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        m = make(model, seed, X.shape[1], backend)
        t = time.perf_counter()
        m.fit(X[tr], y[tr])
        sec = time.perf_counter() - t
        rows.append({"dataset": name, "seed": seed, "model": model, "fold": fold,
                     "n_rows": X.shape[0], "n_features": X.shape[1],
                     **calculate_metrics(m, X[te], y[te]), "fit_seconds": sec})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name, seed, model, "done", time.perf_counter() - t0


def summarise():
    from scipy.stats import wilcoxon
    files = list(OUT.glob("*/*.csv"))
    df_all = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if (df_all.model == "RaFFLE_F").any():
        summarise_forced(df_all)
    # Main table: the original six models (RaFFLE_F is reported separately).
    df = df_all[~df_all.model.isin(["RaFFLE_F", "RaFFLE_FP"])]
    per = (df.groupby(["dataset", "model"])
             [["roc_auc", "accuracy", "f1_positive", "log_loss", "fit_seconds"]]
             .mean().reset_index())
    models = sorted(per.model.unique())
    complete = per.groupby("dataset").model.nunique() == len(models)
    per = per[per.dataset.isin(complete[complete].index)]
    rows, out = [], []
    for metric in ("roc_auc", "accuracy", "f1_positive"):
        wide = per.pivot(index="dataset", columns="model", values=metric)
        rel = wide.clip(lower=0).div(wide.clip(lower=0).max(axis=1), axis=0)
        ranks = wide.rank(axis=1, ascending=False)
        pvals = {}
        for m in models:
            if m == "RaFFLE":
                continue
            d = wide["RaFFLE"] - wide[m]
            pvals[m] = (wilcoxon(d).pvalue if np.count_nonzero(d) else 1.0,
                        int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()))
        order = sorted(pvals, key=lambda k: pvals[k][0])
        holm, running = {}, 0.0
        for i, m in enumerate(order):  # Holm step-down adjusted p-values
            running = max(running, min(1.0, (len(order) - i) * pvals[m][0]))
            holm[m] = running
        for m in models:
            r = {"metric": metric, "model": m, "n_datasets": len(wide),
                 "relative_mean": rel[m].mean(), "mean_rank": ranks[m].mean()}
            if m in pvals:
                p, w, t, l = pvals[m]
                r.update({"raffle_wins": w, "ties": t, "raffle_losses": l,
                          "wilcoxon_p": p, "holm_p": holm[m]})
            rows.append(r)
    summary = pd.DataFrame(rows)
    rf = per[per.model == "RandomForest"].set_index("dataset").fit_seconds
    timing = (per.set_index("dataset").groupby("model").fit_seconds
              .apply(lambda s: (s / rf.reindex(s.index)).median()))
    summary["median_fit_x_rf"] = summary.model.map(timing)
    # XGBoost ran on the laptop, the others in the workspace: not comparable.
    summary.loc[summary.model == "XGBoost", "median_fit_x_rf"] = np.nan
    TABLES.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(TABLES / "R25_benchmark_summary.csv", index=False)
    per.round(5).to_csv(TABLES / "R25b_benchmark_per_dataset.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print("datasets complete:", int(complete.sum()), "of", len(complete),
          "| seeds:", sorted(df.seed.unique()))


def summarise_forced(df):
    """Task 4.2 table: RaFFLE_F vs RaFFLE / RF / XGBoost, all + real-only."""
    from scipy.stats import wilcoxon
    per = df.groupby(["dataset", "model"]).roc_auc.mean().unstack()
    per = per.dropna(subset=["RaFFLE_F", "RaFFLE"])
    per["group"] = ["artificial" if n.startswith(ARTIFICIAL_PREFIXES) or n in ARTIFICIAL
                    else "real" for n in per.index]
    rows = []
    for group, sub in [("all", per), ("real", per[per.group == "real"]),
                       ("artificial", per[per.group == "artificial"])]:
        for other in ("RaFFLE", "RandomForest", "XGBoost", "LogReg"):
            if other not in sub or sub[other].isna().all():
                continue
            s = sub.dropna(subset=[other])
            d = s["RaFFLE_F"] - s[other]
            rows.append({"group": group, "vs": other, "n_datasets": len(s),
                         "mean_auc_raffle_f": s["RaFFLE_F"].mean(),
                         "mean_auc_other": s[other].mean(),
                         "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                         "losses": int((d < 0).sum()),
                         "wilcoxon_p": wilcoxon(d).pvalue if np.count_nonzero(d) else 1.0})
    out = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(TABLES / "R29_forced_split_benchmark.csv", index=False)
    per.round(5).to_csv(TABLES / "R29b_forced_split_per_dataset.csv")
    print("Task 4.2 (ROC-AUC, RaFFLE_F = forced split depth", FORCED_DEPTH, ")")
    print(out.round(3).to_string(index=False), "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODELS,
                    default=["LogReg", "DecisionTree", "RandomForest", "PILOT", "RaFFLE"])
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--backend", choices=["python", "cpp"], default="python",
                    help="tree backend for PILOT/RaFFLE models (cpp results go to "
                         "results/benchmark_v2_cpp)")
    a = ap.parse_args()
    names = a.datasets or datasets()
    if a.list:
        cat = pd.read_csv(CATALOG).set_index("dataset")
        for n in names:
            print(n, *(cat.loc[n, ["n_rows", "n_features"]] if n in cat.index else ["main"]))
        print(len(names), "datasets")
        return
    if a.summary:
        summarise()
        return
    tasks = [(n, s, m) for s in a.seeds for n in names for m in a.models]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(run, *t, a.backend) for t in tasks]
        for f in as_completed(futs):
            n, s, m, status, sec = f.result()
            print(f"{n} seed{s} {m}: {status} ({sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
