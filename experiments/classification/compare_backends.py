"""Compiled (C++) vs Python trees under the identical benchmark protocol.

Reads results/benchmark_v2 (Python backend) and results/benchmark_v2_cpp
(`run_benchmark_v2 --backend cpp`) and reports, per model, how far the
fold-level metrics move and how much faster the compiled backend fits.
Both runs used the same machine and the same folds and seeds.

    python -m experiments.classification.compare_backends
"""
import pathlib

import numpy as np
import pandas as pd

PY = pathlib.Path("experiments/classification/results/benchmark_v2")
CPP = pathlib.Path("experiments/classification/results/benchmark_v2_cpp")
TABLE = pathlib.Path("report_tables/v2/R31_cpp_vs_python.csv")
KEYS = ["dataset", "seed", "model", "fold"]


def read(root, models):
    files = [f for f in root.glob("*/*.csv") if f.stem.split("__")[-1] in models]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    cpp = read(CPP, {"PILOT", "RaFFLE", "RaFFLE_F"})
    py = read(PY, set(cpp.model.unique()))
    m = py.merge(cpp, on=KEYS, suffixes=("_py", "_cpp"))
    rows = []
    for model, g in m.groupby("model"):
        per_ds = g.groupby("dataset")[["roc_auc_py", "roc_auc_cpp"]].mean()
        d_fold = (g.roc_auc_cpp - g.roc_auc_py).abs()
        d_ds = (per_ds.roc_auc_cpp - per_ds.roc_auc_py)
        speed = g.groupby("dataset")[["fit_seconds_py", "fit_seconds_cpp"]].sum()
        ratio = speed.fit_seconds_py / speed.fit_seconds_cpp
        rows.append({
            "model": model, "n_datasets": len(per_ds), "n_folds": len(g),
            "folds_identical_auc": int((d_fold < 1e-9).sum()),
            "max_abs_fold_auc_diff": d_fold.max(),
            "mean_abs_dataset_auc_diff": d_ds.abs().mean(),
            "max_abs_dataset_auc_diff": d_ds.abs().max(),
            "mean_auc_python": per_ds.roc_auc_py.mean(),
            "mean_auc_cpp": per_ds.roc_auc_cpp.mean(),
            "median_speedup": ratio.median(), "min_speedup": ratio.min(),
            "max_speedup": ratio.max(),
            "total_fit_hours_python": speed.fit_seconds_py.sum() / 3600,
            "total_fit_hours_cpp": speed.fit_seconds_cpp.sum() / 3600,
        })
    out = pd.DataFrame(rows)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.round(6).to_csv(TABLE, index=False)
    print(out.round(4).T.to_string())
    print("Saved:", TABLE)


if __name__ == "__main__":
    main()
