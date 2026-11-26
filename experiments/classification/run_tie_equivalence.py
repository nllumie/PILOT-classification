"""C++ vs Python core with deterministic tie-breaking (brief of 22 Nov 2026, item 6).

Fits RaFFLE (default setting of run_tuning_v3.py: 100 trees, alpha 0.5, all features per
node, depth 20, min leaf 5, forced split depth 3) with both cores on the 10 smallest
main-study datasets (rows x columns, data version 4), same 5 folds as the main study, twice:
with the original tie rule (tie_break=None) and with the deterministic rule
(tie_break="index": deltas within a relative 1e-9 are ties, broken by feature index, then
threshold, then node type). Records, per fold and rule, the test ROC-AUC of each core, the
largest absolute difference of the test probabilities, and the fit times.

    python -m experiments.classification.run_tie_equivalence
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.classification.data_v4 import load_v4
from experiments.classification.run_main_v2 import CV_SEED, STUDIES
from experiments.classification.run_tuning_v3 import DEFAULTS, build

OUT = pathlib.Path("report_tables/experiments/tie_equivalence.csv")
N_DATASETS = 10


def smallest(n):
    sizes = {}
    for d in STUDIES["v3"]["datasets"]:
        X, _ = load_v4(d)
        sizes[d] = X.shape[0] * X.shape[1]
    return sorted(sizes, key=sizes.get)[:n]


def main():
    rows = []
    for d in smallest(N_DATASETS):
        X, y = load_v4(d)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
        for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
            for rule in (None, "index"):
                res = {}
                for backend in ("cpp", "python"):
                    m = build("RaFFLE", DEFAULTS["RaFFLE"], X.shape[1])
                    m.named_steps["model"].set_params(backend=backend, tie_break=rule)
                    t = time.perf_counter()
                    m.fit(X[tr], y[tr])
                    sec = time.perf_counter() - t
                    p = m.predict_proba(X[te])[:, list(m.classes_).index(1)]
                    res[backend] = (p, sec)
                pc, pp = res["cpp"][0], res["python"][0]
                rows.append({"dataset": d, "fold": fold, "rule": rule or "original",
                             "auc_cpp": roc_auc_score(y[te], pc), "auc_python": roc_auc_score(y[te], pp),
                             "max_abs_prob_diff": float(np.max(np.abs(pc - pp))),
                             "fit_seconds_cpp": res["cpp"][1], "fit_seconds_python": res["python"][1]})
                print(rows[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
