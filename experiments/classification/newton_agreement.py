"""Plan task 1.4: how often does Newton screening pick the same node as exact search?

For 20 random problems, compare the ROOT node chosen by split_search="exact"
and split_search="newton" (kind, feature, threshold), for several top-k values.
Writes report_tables/v2/R21a_newton_agreement.csv.
"""
import pathlib
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from pilot_classification import PILOTClassifier

OUT = pathlib.Path("report_tables/v2")


def problem(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(150, 400))
    p = int(rng.integers(3, 9))
    X = rng.normal(size=(n, p))
    X[:, 0] = np.round(X[:, 0] * 2)  # a low-cardinality feature
    w = rng.normal(size=p)
    logit = X @ w * 0.8 + np.sin(2 * X[:, 1]) + 1.2 * (X[:, 2] > 0.3)
    y = (rng.random(n) < expit(logit)).astype(int)
    return X, y


def root(model):
    node = model.tree_
    return (node.kind, node.feature,
            None if node.threshold is None else round(node.threshold, 10))


rows = []
for seed in range(20):
    X, y = problem(seed)
    common = dict(max_depth=1, max_model_depth=1, min_samples_leaf=10,
                  random_state=seed)
    t = time.perf_counter()
    exact = PILOTClassifier(**common).fit(X, y)
    t_exact = time.perf_counter() - t
    for k in (1, 3, 10):
        t = time.perf_counter()
        newton = PILOTClassifier(split_search="newton", newton_top_k=k,
                                 **common).fit(X, y)
        t_newton = time.perf_counter() - t
        rows.append({
            "seed": seed, "n": X.shape[0], "p": X.shape[1], "top_k": k,
            "exact_root": str(root(exact)), "newton_root": str(root(newton)),
            "same_root": root(exact) == root(newton),
            "exact_fits": exact._n_exact_fits, "newton_fits": newton._n_exact_fits,
            "exact_s": round(t_exact, 3), "newton_s": round(t_newton, 3),
        })

df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "R21a_newton_agreement.csv", index=False)
summary = df.groupby("top_k").agg(
    same_root_rate=("same_root", "mean"),
    exact_fits=("exact_fits", "median"), newton_fits=("newton_fits", "median"),
    speedup=("exact_s", "sum"),
)
summary["speedup"] = (df.groupby("top_k").exact_s.sum()
                      / df.groupby("top_k").newton_s.sum()).round(1)
print(summary.to_string())
print("Saved:", OUT / "R21a_newton_agreement.csv")
