"""Experiment B: why is RaFFLE weak on tic-tac-toe?

Hypotheses (report, Discussion, sentence marked [UNVERIFIED]):
  H1  the nine board positions are coded 0/1/2, so linear corrections are fitted on an
      arbitrary ordering of the categories -> one-hot encoding should help;
  H2  three forced split levels are not enough for the interactions -> a deeper forced
      split should help.

Same protocol as the main study (run_tuning_v3.py): StratifiedKFold(5, shuffle, seed 42),
default RaFFLE-FP settings (alpha 0.5, all features per node, 100 trees, max depth 20,
min leaf 5, C++ core), test-fold probabilities. Only the encoding and the forced split depth
change. Random Forest (default settings of the study) is refitted as a control.

    python -m experiments.classification.ttt_experiment
Writes report_tables/experiments/ttt_experiment.csv (per fold) and ttt_summary.csv.
"""
import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from experiments.classification.run_benchmark_v2 import load
from pilot_classification import RaFFLEClassifier

OUT = pathlib.Path("report_tables/experiments")
SEED = 42


def one_hot(X):
    """Each board position (codes 0/1/2) becomes three 0/1 indicator columns."""
    cols = []
    for j in range(X.shape[1]):
        for v in np.unique(X[:, j]):
            cols.append((X[:, j] == v).astype(float))
    return np.column_stack(cols)


def raffle(forced):
    est = RaFFLEClassifier(n_estimators=100, max_depth=20, max_model_depth=100,
                           min_samples_leaf=5, max_features_node=None, alpha=0.5,
                           random_state=SEED, split_search="newton", backend="cpp",
                           forced_split_depth=forced, decision_threshold="oob_f1")
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", est)])


def forest():
    est = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt",
                                 max_depth=None, random_state=SEED, n_jobs=1)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", est)])


def node_kinds(model):
    """Count node types over all trees of a fitted RaFFLE pipeline."""
    counts = {}
    for tree in model.named_steps["model"].estimators_:
        stack = [tree.tree_]
        while stack:
            n = stack.pop()
            if n is None:
                continue
            counts[n.kind] = counts.get(n.kind, 0) + 1
            stack += [n.left, n.right]
    return counts


VARIANTS = [  # (name, model family, encoding, forced split depth)
    ("RaFFLE-FP ordinal forced3", "RaFFLE", "ordinal", 3),
    ("RaFFLE-FP ordinal forced5", "RaFFLE", "ordinal", 5),
    ("RaFFLE-FP ordinal forced6", "RaFFLE", "ordinal", 6),
    ("RaFFLE-FP one-hot forced3", "RaFFLE", "one-hot", 3),
    ("RaFFLE-FP one-hot forced6", "RaFFLE", "one-hot", 6),
    ("Random Forest ordinal", "RF", "ordinal", None),
    ("Random Forest one-hot", "RF", "one-hot", None),
]


def main():
    X0, y = load("tic_tac_toe")
    data = {"ordinal": X0, "one-hot": one_hot(X0)}
    cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X0, y))
    rows, pooled = [], []
    for name, fam, enc, forced in VARIANTS:
        X = data[enc]
        for fold, (tr, te) in enumerate(cv, start=1):
            m = raffle(forced) if fam == "RaFFLE" else forest()
            t = time.perf_counter()
            m.fit(X[tr], y[tr])
            sec = time.perf_counter() - t
            p = m.predict_proba(X[te])[:, list(m.classes_).index(1)]
            kinds = node_kinds(m) if fam == "RaFFLE" else {}
            rows.append({"variant": name, "encoding": enc, "forced_split_depth": forced,
                         "n_features": X.shape[1], "fold": fold, "roc_auc": roc_auc_score(y[te], p),
                         "log_loss": log_loss(y[te], p), "fit_seconds": sec,
                         **{f"nodes_{k}": v for k, v in kinds.items()}})
            pooled.append(pd.DataFrame({"variant": name, "row": te, "y": y[te], "p": p}))
            print(name, fold, round(rows[-1]["roc_auc"], 4), flush=True)
    per_fold = pd.DataFrame(rows)
    pool = pd.concat(pooled)
    summ = per_fold.groupby("variant", sort=False).agg(
        mean_fold_auc=("roc_auc", "mean"), mean_log_loss=("log_loss", "mean"),
        total_fit_seconds=("fit_seconds", "sum"))
    summ["pooled_auc"] = pool.groupby("variant", sort=False).apply(
        lambda g: roc_auc_score(g.y, g.p))
    kind_cols = [c for c in per_fold.columns if c.startswith("nodes_")]
    if kind_cols:
        k = per_fold.groupby("variant", sort=False)[kind_cols].sum()
        tot = k.sum(axis=1)
        for c in kind_cols:
            summ["share_" + c[6:]] = (k[c] / tot).where(tot > 0)
    OUT.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(OUT / "ttt_experiment.csv", index=False)
    summ.reset_index().to_csv(OUT / "ttt_summary.csv", index=False)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
