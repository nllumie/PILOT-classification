"""Plan task 4.3: standard vs per-class (Mondrian) split conformal, 20 seeds.

Same design as v1 (run_conformal.py / run_mondrian_conformal.py) on the v2
main study:
  * the v1 four-way stratified split (about 50/15/15/20 for train /
    validation / calibration / test; the validation part is not used here),
  * score = 1 - probability of the true class, alpha = 0.10,
  * standard: one threshold from all calibration rows; per-class: one
    threshold from the calibration rows of each true class,
  * models fitted on the train part only (models as in run_main_v2.py).
New: 20 seeds fixed in advance (42, 52, ..., 232) instead of 3, the 7 v2
main-study datasets, and RaFFLE_F / XGBoost added.

    python -m experiments.classification.run_conformal_v2 --workers 4
    python -m experiments.classification.run_conformal_v2 --summary
    python -m experiments.classification.run_conformal_v2 --study v3 --workers 4
(--study v3: the 31-dataset main study, results/conformal_v3, table R35.)
"""
from __future__ import annotations

import argparse
import math
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.classification.run_conformal import make_four_way_split
from experiments.classification.run_main_v2 import (STUDIES, build, load_study,
                                                    node_features_for)

MODELS = ["RaFFLE_F", "RaFFLE", "RandomForest", "XGBoost", "LogReg"]
SEEDS = tuple(42 + 10 * i for i in range(20))
ALPHA = 0.10
OUT = pathlib.Path("experiments/classification/results/conformal_v2")
OUTS = {"v2": OUT, "v3": pathlib.Path("experiments/classification/results/conformal_v3")}
TABLE_NAMES = {"v2": "R33_conformal_v2_20seeds", "v3": "R35_conformal_v3_20seeds"}
TABLES = pathlib.Path("report_tables/v2")
FIGS = pathlib.Path("report_figures/v2")


def conformal_threshold(scores, alpha):
    """k-th smallest score, k = ceil((n + 1)(1 - alpha)) (as run_mondrian_conformal.py)."""
    n = scores.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= n else math.inf


def set_metrics(in_set, y_idx, classes):
    """Coverage and set-size metrics (as run_mondrian_conformal.py)."""
    sizes = in_set.sum(axis=1)
    covered = in_set[np.arange(y_idx.size), y_idx]
    out = {"overall_coverage": float(covered.mean()),
           "average_set_size": float(sizes.mean()),
           "empty_set_rate": float(np.mean(sizes == 0)),
           "both_label_rate": float(np.mean(sizes == len(classes)))}
    for c, label in enumerate(classes):
        mask = y_idx == c
        out[f"test_count_class_{label}"] = int(mask.sum())
        out[f"coverage_class_{label}"] = float(covered[mask].mean()) if mask.any() else math.nan
    return out


def run_job(dataset, model_name, seed, study="v2"):
    path = OUTS[study] / dataset / f"{model_name}__seed{seed}.csv"
    if path.exists():
        return dataset, model_name, seed, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_study(dataset, study)
    parts, _ = make_four_way_split(y, seed)
    tr, cal, te = parts["train"], parts["calibration"], parts["test"]
    model = build(model_name, seed, node_features_for(dataset, X.shape[1], study))
    model.fit(X[tr], y[tr])
    classes = np.asarray(model.classes_)
    y_cal = np.searchsorted(classes, y[cal])
    y_te = np.searchsorted(classes, y[te])
    p_cal = np.asarray(model.predict_proba(X[cal]), dtype=np.float64)
    p_te = np.asarray(model.predict_proba(X[te]), dtype=np.float64)
    cal_scores = 1.0 - p_cal[np.arange(cal.size), y_cal]
    q_std = conformal_threshold(cal_scores, ALPHA)
    q_cls = np.array([conformal_threshold(cal_scores[y_cal == c], ALPHA)
                      for c in range(classes.size)])
    rows = []
    for method, thresholds in (("standard", np.full(classes.size, q_std)),
                               ("per_class", q_cls)):
        sets = (1.0 - p_te) <= thresholds[np.newaxis, :]
        row = {"dataset": dataset, "model": model_name, "seed": seed, "method": method,
               "alpha": ALPHA, "n_train": tr.size, "n_calibration": cal.size,
               "n_test": te.size, "test_auc": roc_auc_score(y_te, p_te[:, 1])}
        for c, lab in enumerate(classes):
            row[f"calibration_count_class_{lab}"] = int(np.sum(y_cal == c))
            row[f"threshold_class_{lab}"] = float(thresholds[c])
        row.update(set_metrics(sets, y_te, classes))
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return dataset, model_name, seed, "done", time.perf_counter() - t0


def summarise(study="v2"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(OUTS[study].glob("*/*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = ["overall_coverage", "coverage_class_0", "coverage_class_1",
            "average_set_size", "empty_set_rate", "both_label_rate"]
    g = df.groupby(["dataset", "model", "method"])
    table = g[cols].agg(["mean", "std"]).round(4)
    table[("n_seeds", "")] = g.size()
    # share of seeds whose class-1 (positive) coverage is below the target
    table[("seeds_class1_below_0.9", "")] = g.coverage_class_1.apply(lambda s: (s < 0.9).mean())
    table[("seeds_class0_below_0.9", "")] = g.coverage_class_0.apply(lambda s: (s < 0.9).mean())
    TABLES.mkdir(parents=True, exist_ok=True)
    pos_rate = {d: float(load_study(d, study)[1].mean()) for d in df.dataset.unique()}
    # minority / majority class of each dataset (class 1 is not always the minority)
    minority = {d: (1 if r < 0.5 else 0) for d, r in pos_rate.items()}
    is_min1 = df.dataset.map(minority).to_numpy() == 1
    df["coverage_minority"] = np.where(is_min1, df.coverage_class_1, df.coverage_class_0)
    df["coverage_majority"] = np.where(is_min1, df.coverage_class_0, df.coverage_class_1)
    g = df.groupby(["dataset", "model", "method"])
    for col in ("coverage_minority", "coverage_majority"):
        table[(col, "mean")] = g[col].mean().round(4)
        table[(col, "std")] = g[col].std().round(4)
    table[("seeds_minority_below_0.9", "")] = g.coverage_minority.apply(lambda s: (s < 0.9).mean())
    table.to_csv(TABLES / f"{TABLE_NAMES[study]}.csv")
    print("positive rate:", {k: round(v, 3) for k, v in pos_rate.items()})
    view = df.groupby(["dataset", "method", "model"])[
        ["overall_coverage", "coverage_class_0", "coverage_class_1", "average_set_size"]
    ].mean().round(3)
    print(view.to_string())
    print("seeds per cell:", g.size().min(), "-", g.size().max())
    print("Saved:", TABLES / f"{TABLE_NAMES[study]}.csv")
    if study == "v3":
        figure_v3(df, pos_rate)
        return

    # Figure: positive-class coverage over 20 seeds, standard vs per-class.
    names = [d for d in STUDIES[study]["datasets"] if d in set(df.dataset)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    colours = {"standard": "#E69F00", "per_class": "#0072B2"}
    for ax, metric, label in ((axes[0], "coverage_class_1", "positive-class coverage"),
                              (axes[1], "average_set_size", "average set size")):
        for i, d in enumerate(names):
            for j, method in enumerate(("standard", "per_class")):
                s = df[(df.dataset == d) & (df.model == "RaFFLE_F") & (df.method == method)][metric]
                pos = i + (j - 0.5) * 0.3
                ax.boxplot(s, positions=[pos], widths=0.25, patch_artist=True,
                           boxprops={"facecolor": colours[method], "alpha": 0.6},
                           medianprops={"color": "black"}, flierprops={"markersize": 2})
        ax.set_ylabel(label, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].axhline(1 - ALPHA, color="#555555", ls="--", lw=0.8)
    axes[1].set_xticks(range(len(names)), names)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=colours[m], alpha=0.6, label=m.replace("_", "-"))
                            for m in colours] + [plt.Line2D([], [], color="#555555", ls="--",
                                                            label="target 0.90")],
                   fontsize=8, loc="lower left", frameon=False)
    axes[0].set_title("RaFFLE_F, alpha = 0.10, 20 seeds", fontsize=9)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig_conformal_v2_20seeds.png", dpi=300)
    print("Saved:", FIGS / "fig_conformal_v2_20seeds.png")


def figure_v3(df, pos_rate):
    """Minority-class coverage and set size per dataset (RaFFLE_F, mean of 20 seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(pos_rate, key=lambda d: min(pos_rate[d], 1 - pos_rate[d]))
    r = df[df.model == "RaFFLE_F"].groupby(["dataset", "method"])[
        ["coverage_minority", "average_set_size"]].agg(["mean", "std"])
    colours = {"standard": "#E69F00", "per_class": "#0072B2"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    x = np.arange(len(order))
    for ax, metric, label in ((axes[0], "coverage_minority", "minority-class coverage"),
                              (axes[1], "average_set_size", "average set size")):
        for j, method in enumerate(("standard", "per_class")):
            m = [r.loc[(d, method), (metric, "mean")] for d in order]
            sd = [r.loc[(d, method), (metric, "std")] for d in order]
            ax.errorbar(x + (j - 0.5) * 0.25, m, yerr=sd, fmt="o", ms=3.5, lw=0.8,
                        color=colours[method], label=method.replace("_", "-"))
        ax.set_ylabel(label, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].axhline(1 - ALPHA, color="#555555", ls="--", lw=0.8, label="target 0.90")
    axes[0].legend(fontsize=8, loc="lower right", frameon=False)
    axes[0].set_title("RaFFLE_F, alpha = 0.10, mean +- sd over 20 seeds; datasets "
                      "ordered by minority-class rate", fontsize=9)
    labels = [f"{d.replace('openml_', '').replace('main_', '')[:18]} "
              f"({min(pos_rate[d], 1 - pos_rate[d]):.2f})" for d in order]
    axes[1].set_xticks(x, labels, rotation=70, ha="right", fontsize=7)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig_conformal_v3_minority.png", dpi=300)
    print("Saved:", FIGS / "fig_conformal_v3_minority.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=sorted(OUTS), default="v2")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--models", nargs="+", choices=MODELS + ["RaFFLE_FP"], default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarise(a.study)
        return
    names = a.datasets or STUDIES[a.study]["datasets"]
    jobs = [(d, m, s, a.study) for d in names for s in a.seeds for m in a.models]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for f in as_completed(futures):
            d, m, s, status, sec = f.result()
            print(f"{d} seed{s} {m}: {status} ({sec:.1f}s)", flush=True)
    summarise(a.study)


if __name__ == "__main__":
    main()
