"""Confusion matrices and ROC curves pooled over the 5 stratified CV folds
(seed 42): every row is predicted exactly once by a model that did not see it.
Same models and settings as the main study.

Run from the repository root (Pima: about 20-25 minutes, RaFFLE dominates):
    python -X utf8 -m experiments.classification.make_confusion_cv pima
Writes experiments/classification/results/<dataset>_figures/<dataset>_confusion_cv.png
and <dataset>_roc_cv.png, and prints every model's pooled confusion matrix.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_classification import (
    CV_SEED, NODE_FEATURES, OUT, load_datasets, make_models,
)

MODELS = ["LogReg", "RandomForest", "PILOT", "RaFFLE"]
COLORS = {"LogReg": "#2a78d6", "RandomForest": "#1baf7a", "PILOT": "#eda100", "RaFFLE": "#e87ba4"}


def main(dataset="pima"):
    X, y = load_datasets(42, selected=[dataset])[dataset]
    X, y = np.asarray(X, float), np.asarray(y, int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    models = make_models(CV_SEED, NODE_FEATURES.get(dataset))
    pred = {m: np.empty(y.size, dtype=int) for m in MODELS}
    prob = {m: np.empty(y.size) for m in MODELS}
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        for m in MODELS:
            model = clone(models[m]).fit(X[tr], y[tr])
            pred[m][te] = model.predict(X[te])
            prob[m][te] = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        print(f"fold {fold} done", flush=True)

    out_dir = OUT / f"{dataset}_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 3.6))
    for ax, m in zip(axes, MODELS):
        cm = confusion_matrix(y, pred[m], labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        print(f"{m:13s} TN={tn} FP={fp} FN={fn} TP={tp} | accuracy={(tp + tn) / y.size:.3f} "
              f"precision={tp / max(tp + fp, 1):.3f} recall={tp / (tp + fn):.3f} "
              f"pooled AUC={roc_auc_score(y, prob[m]):.3f}")
        rates = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({rates[i, j]:.0%})", ha="center", va="center",
                        color="white" if rates[i, j] > 0.5 else "black")
        ax.set_title(m)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.suptitle(f"Confusion matrices pooled over 5 CV folds: {dataset} (n = {y.size}, each row tested once; % of true class)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_confusion_cv.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for m in MODELS:
        fpr, tpr, _ = roc_curve(y, prob[m])
        ax.plot(fpr, tpr, color=COLORS[m], linewidth=2.2 if m == "RaFFLE" else 1.4,
                label=f"{m} (AUC={roc_auc_score(y, prob[m]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC, pooled over 5 CV folds: {dataset}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_roc_cv.png", dpi=300)
    plt.close(fig)
    print("Saved", out_dir / f"{dataset}_confusion_cv.png", "and", out_dir / f"{dataset}_roc_cv.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pima")
