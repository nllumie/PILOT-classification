"""RaFFLE accuracy and log loss vs number of trees, averaged over the same
stratified 5-fold CV folds as the main study (seed 42). No new model settings:
each fold refits the main-study RaFFLE and averages its first k trees.

Run from the repository root (Pima takes about 20-25 minutes):
    python -X utf8 -m experiments.classification.make_tree_curve_cv pima
Writes experiments/classification/results/<dataset>_figures/<dataset>_tree_curve_cv.png
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_classification import (
    CV_SEED, NODE_FEATURES, OUT, load_datasets, make_models,
)


def curves_for_fold(model, X_te, y_te):
    """Accuracy and log loss of the average of the first k trees, k = 1..B."""
    forest = model.named_steps["model"]
    Xt = model.named_steps["imputer"].transform(X_te)
    per_tree = np.array([est.predict_proba(Xt[:, feats])
                         for est, feats in zip(forest.estimators_, forest.estimators_features_)])
    running = np.cumsum(per_tree, axis=0) / np.arange(1, len(per_tree) + 1)[:, None, None]
    acc = [accuracy_score(y_te, forest.classes_[p.argmax(1)]) for p in running]
    ll = [log_loss(y_te, p, labels=[0, 1]) for p in running]
    return np.array(acc), np.array(ll)


def main(dataset="pima"):
    X, y = load_datasets(42, selected=[dataset])[dataset]
    X, y = np.asarray(X, float), np.asarray(y, int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    models = make_models(CV_SEED, NODE_FEATURES.get(dataset))
    accs, lls, rf_acc, rf_ll = [], [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        raffle = clone(models["RaFFLE"]).fit(X[tr], y[tr])
        a, l = curves_for_fold(raffle, X[te], y[te])
        accs.append(a); lls.append(l)
        rf = clone(models["RandomForest"]).fit(X[tr], y[tr])
        p = rf.predict_proba(X[te])
        rf_acc.append(accuracy_score(y[te], rf.predict(X[te])))
        rf_ll.append(log_loss(y[te], p, labels=[0, 1]))
        print(f"fold {fold}: RaFFLE acc 1 tree {a[0]:.3f} -> {len(a)} trees {a[-1]:.3f}; "
              f"log loss {l[0]:.3f} -> {l[-1]:.3f}", flush=True)
    accs, lls = np.array(accs), np.array(lls)
    k = np.arange(1, accs.shape[1] + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, values, rf_ref, label, color in [
        (axes[0], accs, np.mean(rf_acc), "accuracy", "#e87ba4"),
        (axes[1], lls, np.mean(rf_ll), "log loss", "#e87ba4"),
    ]:
        m, s = values.mean(0), values.std(0, ddof=1)
        ax.plot(k, m, color=color, linewidth=2, label="RaFFLE, mean of 5 folds")
        ax.fill_between(k, m - s, m + s, color=color, alpha=0.2, label="± 1 sd across folds")
        ax.axhline(rf_ref, color="#1baf7a", linestyle="--", linewidth=1.5, label="Random Forest (100 trees)")
        ax.set_xlabel("number of trees averaged")
        ax.set_ylabel(f"test {label}")
        ax.grid(color="#eeeeee"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle(f"RaFFLE vs number of trees: {dataset} (stratified 5-fold CV, seed {CV_SEED})")
    fig.tight_layout()
    out_dir = OUT / f"{dataset}_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset}_tree_curve_cv.png"
    fig.savefig(path, dpi=300)
    print(f"mean over folds: acc {accs[:,0].mean():.3f} (1 tree) -> {accs[:,-1].mean():.3f} ({accs.shape[1]} trees); "
          f"log loss {lls[:,0].mean():.3f} -> {lls[:,-1].mean():.3f}; RF acc {np.mean(rf_acc):.3f}, "
          f"RF log loss {np.mean(rf_ll):.3f}")
    print("Saved", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pima")
