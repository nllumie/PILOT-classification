"""Optional large benchmark: all six classifiers on PMLB binary datasets.

Supplementary to the six-dataset study. Same models and settings as
``run_classification.make_models``; only ``max_features_node`` can be capped
(``--node-features``) to keep RaFFLE's runtime manageable.

Run from the repository root, for example:
    python -X utf8 -m experiments.classification.run_pmlb_benchmark --list
    python -X utf8 -m experiments.classification.run_pmlb_benchmark --download
    python -X utf8 -m experiments.classification.run_pmlb_benchmark --timing 5
    python -X utf8 -m experiments.classification.run_pmlb_benchmark --workers 4
    python -X utf8 -m experiments.classification.run_pmlb_benchmark --summary
Finished datasets are skipped, so the run can be stopped and restarted.
"""

import os

# One BLAS thread per process; parallelism comes from --workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

MAX_ROWS = 1000
NODE_FEATURES = 7
CV_SEED = 42
N_FOLDS = 5
CACHE = pathlib.Path("Data/pmlb_classification")
OUT = pathlib.Path("experiments/classification/results/pmlb")


def binary_datasets(max_rows):
    """PMLB binary classification datasets with at most ``max_rows`` rows."""
    import pmlb

    stats = pathlib.Path(pmlb.__file__).with_name("all_summary_stats.tsv")
    with open(stats, newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    chosen = [
        (row["dataset"], int(row["n_instances"]), int(row["n_features"]))
        for row in rows
        if row["task"] == "classification"
        and float(row["n_classes"]) == 2.0
        and int(row["n_instances"]) <= max_rows
    ]
    return sorted(chosen, key=lambda item: item[1] * item[2])


def load(name):
    """Load one dataset; the minority class is coded as positive (1)."""
    from pmlb import fetch_data

    CACHE.mkdir(parents=True, exist_ok=True)
    X, y = fetch_data(name, return_X_y=True, local_cache_dir=str(CACHE))
    X = np.asarray(X, dtype=float)
    labels, counts = np.unique(y, return_counts=True)
    if labels.size != 2:
        raise ValueError(f"{name}: expected 2 classes, found {labels.size}")
    positive = labels[np.argmin(counts)] if counts[0] != counts[1] else labels[1]
    return X, (np.asarray(y) == positive).astype(int)


def run_dataset(name, node_features):
    """5-fold stratified CV for all six models on one dataset."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold

    from experiments.classification.run_classification import (
        calculate_metrics,
        count_discarded_candidates,
        make_models,
    )

    path = OUT / f"{name}_cv.csv"
    if path.exists():
        return name, "skipped (done)", 0.0

    started = time.perf_counter()
    X, y = load(name)
    if np.bincount(y).min() < N_FOLDS:
        return name, "skipped (class smaller than fold count)", 0.0

    rows = []
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    for model_name, base in make_models(CV_SEED).items():
        for fold, (train, test) in enumerate(cv.split(X, y), start=1):
            model = clone(base)
            if node_features and model_name in ("PILOT", "RaFFLE"):
                model.named_steps["model"].max_features_node = min(
                    node_features, X.shape[1]
                )
            start = time.perf_counter()
            model.fit(X[train], y[train])
            seconds = time.perf_counter() - start
            rows.append({
                "dataset": name, "model": model_name, "fold": fold,
                "n_rows": X.shape[0], "n_features": X.shape[1],
                **calculate_metrics(model, X[test], y[test]),
                "fit_seconds": seconds,
                "nonconverged_candidates": (
                    count_discarded_candidates(model)
                    if model_name == "RaFFLE" else 0
                ),
            })
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return name, "done", time.perf_counter() - started


def summarize():
    """Relative scores (score / best score per dataset), ranks and Wilcoxon tests."""
    from scipy.stats import wilcoxon

    files = sorted(OUT.glob("*_cv.csv"))
    if not files:
        print("No results yet in", OUT)
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.model != "Majority"]
    means = df.groupby(["dataset", "model"])[["roc_auc", "accuracy", "f1_positive"]].mean()
    print(f"{df.dataset.nunique()} datasets finished\n")
    for metric in ("roc_auc", "accuracy", "f1_positive"):
        table = means[metric].unstack()
        relative = table.div(table.max(axis=1), axis=0)
        ranks = table.rank(axis=1, ascending=False)
        summary = pd.DataFrame({
            "relative_mean": relative.mean().round(3),
            "relative_std": relative.std().round(3),
            "mean_rank": ranks.mean().round(2),
            "wins_or_ties": (ranks == 1).sum(),
        }).sort_values("relative_mean", ascending=False)
        p_values = {}
        for other in table.columns.drop("RaFFLE"):
            diff = table["RaFFLE"] - table[other]
            p_values[other] = (
                wilcoxon(diff[diff != 0]).pvalue if (diff != 0).sum() > 0 else np.nan
            )
        summary["wilcoxon_p_vs_RaFFLE"] = pd.Series(p_values).round(4)
        print(f"== {metric} ==\n{summary}\n")
        summary.to_csv(OUT.parent / f"pmlb_summary_{metric}.csv")
    timing = df.groupby("model").fit_seconds.median().round(3)
    print("Median fit seconds per model:\n", timing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    parser.add_argument("--node-features", type=int, default=NODE_FEATURES,
                        help="cap on features per node for PILOT/RaFFLE (0 = all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--list", action="store_true", help="list datasets and stop")
    parser.add_argument("--download", action="store_true", help="download only")
    parser.add_argument("--timing", type=int, default=0,
                        help="run N datasets spread over the size range, one worker")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        summarize()
        return
    datasets = binary_datasets(args.max_rows)
    if args.list:
        for name, n, p in datasets:
            print(f"{name:45s} n={n:6d} p={p:5d}")
        print(len(datasets), "datasets")
        return

    if args.download:
        download_results = []

        for i, (name, _, _) in enumerate(datasets, start=1):
            try:
                load(name)
                status = "available"
                error = ""
                print(f"[{i}/{len(datasets)}] available: {name}", flush=True)

            except Exception as exc:
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[{i}/{len(datasets)}] SKIPPED: {name} -- {error}",
                    flush=True
                )

            download_results.append({
                "dataset": name,
                "status": status,
                "error": error
            })

        OUT.mkdir(parents=True, exist_ok=True)
        report_path = OUT / "download_report.csv"

        with open(report_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["dataset", "status", "error"]
            )
            writer.writeheader()
            writer.writerows(download_results)

        successful = sum(
            row["status"] == "available" for row in download_results
        )
        failed = len(download_results) - successful

        print("\nDownload finished.", flush=True)
        print(f"Available: {successful}", flush=True)
        print(f"Failed: {failed}", flush=True)
        print(f"Total attempted: {len(download_results)}", flush=True)
        print(f"Report saved to: {report_path}", flush=True)

        return


    names = [name for name, _, _ in datasets]
    report = OUT / "download_report.csv"
    if report.exists():
        with open(report, newline="", encoding="utf-8") as handle:
            ok = {r["dataset"] for r in csv.DictReader(handle) if r["status"] == "available"}
        dropped = len(names) - len([n for n in names if n in ok])
        names = [n for n in names if n in ok]
        print(f"Using download_report.csv: {len(names)} available, {dropped} skipped", flush=True)
    workers = args.workers
    if args.timing:
        step = max(1, len(names) // args.timing)
        names, workers = names[::step][: args.timing], 1
    print(f"{len(names)} datasets, {workers} workers, node features "
          f"{args.node_features or 'all'}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_dataset, name, args.node_features): name for name in names}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                name, status, seconds = job.result()
            except Exception as exc:  # keep going; failed datasets can be rerun
                status, seconds = f"FAILED: {exc}"[:40], 0.0
            print(f"{name:45s} {status:40s} {seconds / 60:7.1f} min", flush=True)


if __name__ == "__main__":
    main()
