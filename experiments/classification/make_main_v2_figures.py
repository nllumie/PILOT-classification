"""Figures for the v2 main study (run_main_v2.py outputs), 300 DPI.

  fig_main_v2_auc_bars.png     CV ROC-AUC (mean +- std over 5 folds)
  fig_main_v2_roc_cv.png       ROC curves from pooled out-of-fold predictions
  fig_main_v2_confusion_cv.png RaFFLE_F confusion matrices (out-of-fold, 0.5)
  fig_main_v2_tree_curves.png  train/test log loss and ROC-AUC vs number of
                               trees (CV folds, mean over folds)

    python -m experiments.classification.make_main_v2_figures
    python -m experiments.classification.make_main_v2_figures --study v3
(v3: ROC, confusion and tree-curve panels for 4 of the 31 datasets, the
v2 main datasets that are in v3: Pima, Spambase, coil2000, churn; the
31-dataset comparison figures come from analyze_main_v3.py.)
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

DATASETS = [("breast_cancer", "Breast Cancer"), ("banknote", "Banknote"),
            ("ionosphere", "Ionosphere"), ("pima", "Pima"), ("spambase", "Spambase"),
            ("coil2000", "coil2000"), ("churn", "churn")]
# Fixed colour per model (Okabe-Ito palette), never re-assigned by rank.
COLOURS = {"RaFFLE_F": "#0072B2", "RaFFLE": "#56B4E9", "RandomForest": "#E69F00",
           "XGBoost": "#009E73", "LogReg": "#CC79A7", "PILOT": "#D55E00",
           "DecisionTree": "#999999"}
BAR_MODELS = ["RaFFLE_F", "RaFFLE", "PILOT", "RandomForest", "XGBoost", "LogReg",
              "DecisionTree"]
ROC_MODELS = ["RaFFLE_F", "RaFFLE", "RandomForest", "XGBoost", "LogReg"]
CURVE_MODELS = ["RaFFLE_F", "RaFFLE", "RandomForest"]
FIGS = pathlib.Path("report_figures/v2")


def grid(n_panels, width=10.5, row_height=2.6, cols=4):
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width, row_height * rows), squeeze=False)
    return fig, axes.ravel()


def auc_bars(root):
    rows = []
    for key, _ in DATASETS:
        for m in BAR_MODELS:
            f = root / key / f"cv__{m}.csv"
            if f.exists():
                d = pd.read_csv(f)
                rows.append((key, m, d.roc_auc.mean(), d.roc_auc.std()))
    df = pd.DataFrame(rows, columns=["dataset", "model", "mean", "std"])
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    width = 0.8 / len(BAR_MODELS)
    for j, m in enumerate(BAR_MODELS):
        sub = df[df.model == m].set_index("dataset").reindex([k for k, _ in DATASETS])
        x = np.arange(len(DATASETS)) + (j - (len(BAR_MODELS) - 1) / 2) * width
        ax.bar(x, sub["mean"], width * 0.92, yerr=sub["std"].fillna(0), capsize=1.5,
               color=COLOURS[m], label=m, error_kw={"lw": 0.6})
    ax.set_xticks(np.arange(len(DATASETS)), [t for _, t in DATASETS])
    ax.set_ylabel("ROC-AUC (5-fold CV)")
    ax.set_ylim(0.5, 1.01)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(BAR_MODELS), fontsize=7, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def roc_panels(root):
    fig, axes = grid(len(DATASETS))
    for ax, (key, title) in zip(axes, DATASETS):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls="--")
        for m in ROC_MODELS:
            f = root / key / f"cv__{m}_pred.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            fpr, tpr, _ = roc_curve(d.y, d.p)
            ax.plot(fpr, tpr, color=COLOURS[m], lw=1.2,
                    label=f"{m} {roc_auc_score(d.y, d.p):.3f}")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6, loc="lower right", frameon=False)
        ax.tick_params(labelsize=7)
    for ax in axes[len(DATASETS):]:
        ax.axis("off")
    fig.supxlabel("False positive rate", fontsize=9)
    fig.supylabel("True positive rate", fontsize=9)
    fig.tight_layout()
    return fig


def confusion_panels(root, model="RaFFLE_F"):
    fig, axes = grid(len(DATASETS), row_height=2.5)
    for ax, (key, title) in zip(axes, DATASETS):
        f = root / key / f"cv__{model}_pred.csv"
        if not f.exists():
            ax.axis("off")
            continue
        d = pd.read_csv(f)
        cm = confusion_matrix(d.y, (d.p >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"], fontsize=7)
        ax.set_yticks([0, 1], ["true 0", "true 1"], fontsize=7)
        ax.set_title(title, fontsize=9)
    for ax in axes[len(DATASETS):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def tree_curves(root):
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(14, 4.6), squeeze=False)
    for col, (key, title) in enumerate(DATASETS):
        for m in CURVE_MODELS:
            f = root / key / f"cv__{m}_curve.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f).groupby(["part", "n_trees"])[["log_loss", "roc_auc"]].mean()
            for row, metric in enumerate(["log_loss", "roc_auc"]):
                for part, ls in (("train", "--"), ("test", "-")):
                    s = d.loc[part][metric]
                    axes[row, col].plot(s.index, s.values, color=COLOURS[m], ls=ls, lw=1.1)
        axes[0, col].set_title(title, fontsize=9)
        for row in range(2):
            axes[row, col].tick_params(labelsize=7)
            axes[row, col].set_xscale("log")
    axes[0, 0].set_ylabel("log loss", fontsize=9)
    axes[1, 0].set_ylabel("ROC-AUC", fontsize=9)
    fig.supxlabel("number of trees (log scale)", fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOURS[m], ls=ls, lw=1.1, label=f"{m} ({part})")
               for m in CURVE_MODELS for part, ls in (("train", "--"), ("test", "-"))]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


V3_PANELS = [("main_pima", "Pima"), ("spambase", "Spambase"), ("coil2000", "coil2000"),
             ("churn", "churn")]


def main():
    global DATASETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["v2", "v3"], default="v2")
    ap.add_argument("--root")
    ap.add_argument("--out", default=str(FIGS))
    a = ap.parse_args()
    root = pathlib.Path(a.root or f"experiments/classification/results/main_{a.study}")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = [("auc_bars", auc_bars), ("roc_cv", roc_panels),
               ("confusion_cv", confusion_panels), ("tree_curves", tree_curves)]
    if a.study == "v3":
        DATASETS = V3_PANELS
        figures = figures[1:]
    for name, make in ((f"fig_main_{a.study}_{n}.png", f) for n, f in figures):
        fig = make(root)
        fig.savefig(out / name, dpi=300)
        plt.close(fig)
        print("Saved:", out / name)


if __name__ == "__main__":
    main()
