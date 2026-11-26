"""Task 3.4: reliability (calibration) diagrams from the tuned nested-CV runs.

Pooled out-of-fold probabilities of the 5 outer test folds, 10 equal-width
bins; bins holding fewer than 10 rows are drawn hollow (too few rows to read).
Pima and Ionosphere: the main-study datasets with enough rows in the middle
bins (Banknote and Breast Cancer are almost separable, so their middle bins
hold a handful of rows; their ECE is in R22). Spambase was not tuned (G2).

    python -m experiments.classification.plot_reliability_v2
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = pathlib.Path("experiments/classification/results/v2_nested/tuned/main")
OUT = pathlib.Path("report_figures/v2/fig_reliability_tuned_pima_ionosphere.png")
DATASETS = [("pima", "Pima"), ("ionosphere", "Ionosphere")]
MODELS = [("RaFFLE", "#0072B2", "o"), ("RandomForest", "#E69F00", "s"),
          ("XGBoost", "#009E73", "^"), ("LogReg", "#CC79A7", "D")]
BINS = np.linspace(0, 1, 11)


def curve(y, p):
    idx = np.clip(np.digitize(p, BINS) - 1, 0, 9)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), (idx == b).sum())
            for b in range(10) if (idx == b).any()]
    return np.array(rows).T


def ece(y, p):
    mp, fy, n = curve(y, p)
    return float(np.sum(n * np.abs(mp - fy)) / n.sum())


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharex=True, sharey=True)
for ax, (key, title) in zip(axes.ravel(), DATASETS):
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect")
    for model, colour, marker in MODELS:
        pr = pd.read_csv(SRC / f"{key}__{model}_proba.csv")
        mp, fy, n = curve(pr.y.to_numpy(), pr.p.to_numpy())
        ax.plot(mp, fy, color=colour, lw=1.5,
                label=f"{model} (ECE {ece(pr.y.to_numpy(), pr.p.to_numpy()):.3f})")
        full = n >= 10
        ax.scatter(mp[full], fy[full], color=colour, marker=marker, s=18, zorder=3)
        ax.scatter(mp[~full], fy[~full], facecolors="white", edgecolors=colour,
                   marker=marker, s=18, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
for ax in axes:
    ax.set_xlabel("Mean predicted probability")
axes[0].set_ylabel("Observed positive rate")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300)
print("Saved:", OUT)
