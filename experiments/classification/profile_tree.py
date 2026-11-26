"""Plan Day 0: profile one PILOT tree (RaFFLE settings) in exact and newton mode.

    python -m experiments.classification.profile_tree breast_cancer pima spambase

Counts L-BFGS fits and time per node kind; writes report_tables/v2/R21c_profile.csv.
"""
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from experiments.classification.run_speed_quality import load, node_features
from pilot_classification import PILOTClassifier
from pilot_classification import tree as tree_module

OUT = pathlib.Path("report_tables/v2")


def profile(name, mode):
    X, y = load("main", name)
    X = SimpleImputer(strategy="median").fit_transform(X)
    stats = defaultdict(lambda: [0, 0.0])
    original = tree_module.PILOTClassifier._make_candidate

    def timed(self, kind, *args, **kwargs):
        t = time.perf_counter()
        out = original(self, kind, *args, **kwargs)
        stats[kind][0] += 1
        stats[kind][1] += time.perf_counter() - t
        return out

    tree_module.PILOTClassifier._make_candidate = timed
    try:
        model = PILOTClassifier(max_depth=4, min_samples_leaf=10, random_state=42,
                                max_features_node=node_features("main", name, X.shape[1]),
                                split_search=mode)
        t = time.perf_counter()
        model.fit(X, y)
        total = time.perf_counter() - t
    finally:
        tree_module.PILOTClassifier._make_candidate = original

    def count_nodes(node):
        if node is None or node.kind == "terminal":
            return 0
        return 1 + count_nodes(node.left) + count_nodes(node.right)

    nodes = count_nodes(model.tree_)
    rows = []
    for kind, (calls, sec) in sorted(stats.items()):
        rows.append({"dataset": name, "mode": mode, "n_rows": X.shape[0],
                     "n_features": X.shape[1], "kind": kind, "lbfgs_fits": calls,
                     "seconds_in_fits": round(sec, 3),
                     "share_of_fit_time": round(sec / total, 3),
                     "tree_seconds": round(total, 3), "nodes_fitted": nodes,
                     "seconds_per_node": round(total / max(nodes, 1), 4),
                     "approx_candidates": model._n_approx_candidates})
    return rows


rows = []
for name in sys.argv[1:] or ["breast_cancer"]:
    for mode in ("exact", "newton"):
        rows += profile(name, mode)
        print(pd.DataFrame(rows).tail(4).to_string(index=False), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "R21c_profile.csv", index=False)
print("Saved:", OUT / "R21c_profile.csv")
