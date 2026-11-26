"""C++ vs Python core for the final RaFFLE-FP configuration (review comment M8).

The earlier check (compare_backends.py, R31) covered PILOT, RaFFLE (first) and RaFFLE-F
only. This run fits RaFFLE-FP (default setting of run_tuning_v3.py) with both cores on the
smallest main-study datasets (the Python core is too slow for the large ones), same folds,
and records the test AUC of each core per fold and the fit time.

    python -m experiments.classification.run_fp_equivalence
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_main_v2 import CV_SEED, load_study
from experiments.classification.run_tuning_v3 import DEFAULTS, build

OUT = pathlib.Path("report_tables/experiments/fp_equivalence.csv")
DATASETS = ["irish", "openml_ilpd", "profb", "openml_breast_w",
            "openml_blood_transfusion_service_center", "main_pima"]


def main():
    rows = []
    for d in DATASETS:
        X, y = load_study(d, "v3")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
        for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
            res = {}
            for backend in ("cpp", "python"):
                m = build("RaFFLE", DEFAULTS["RaFFLE"], X.shape[1])
                m.named_steps["model"].set_params(backend=backend)
                t = time.perf_counter()
                m.fit(X[tr], y[tr])
                sec = time.perf_counter() - t
                p = m.predict_proba(X[te])[:, list(m.classes_).index(1)]
                res[backend] = (p, sec)
            pc, pp = res["cpp"][0], res["python"][0]
            rows.append({"dataset": d, "fold": fold,
                         "auc_cpp": roc_auc_score(y[te], pc), "auc_python": roc_auc_score(y[te], pp),
                         "max_abs_prob_diff": float(np.max(np.abs(pc - pp))),
                         "fit_seconds_cpp": res["cpp"][1], "fit_seconds_python": res["python"][1]})
            print(rows[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
