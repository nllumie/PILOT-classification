"""Standard vs per-class split conformal sets, version 4 (brief of 22 Nov 2026, Phase 4).

Same as run_conformal_v2.py --study v3 except:
  * the validation part (about 15 %) of the four-way split, which no version used, is merged
    into the calibration part: train about 50 %, calibration about 30 %, test about 20 %.
    The train and test rows are exactly those of v3 (make_four_way_split, same seeds);
  * data version 4 (data_v4.load_v4: nominal PMLB features one-hot encoded);
  * the four final models with default settings: RaFFLE (= RaFFLE-FP of earlier versions),
    Random Forest, XGBoost (300 rounds), LogReg.
Score 1 - probability of the true class; miscoverage epsilon = 0.10; 20 seeds 42, 52, ..., 232.

    python -m experiments.classification.run_conformal_v4 --workers 4
    python -m experiments.classification.run_conformal_v4 --models RaFFLE_FP --workers 2
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.classification.data_v4 import load_v4
from experiments.classification.run_conformal import make_four_way_split
from experiments.classification.run_conformal_v2 import SEEDS, conformal_threshold, set_metrics
from experiments.classification.run_main_v2 import STUDIES, build, node_features_for

MODELS = ["RaFFLE_FP", "RandomForest", "XGBoost", "LogReg"]
EPSILON = 0.10
OUT = pathlib.Path("experiments/classification/results/conformal_v4")
DATASETS = STUDIES["v3"]["datasets"]


def run_job(dataset, model_name, seed):
    path = OUT / dataset / f"{model_name}__seed{seed}.csv"
    if path.exists():
        return dataset, model_name, seed, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_v4(dataset)
    parts, _ = make_four_way_split(y, seed)
    tr, te = parts["train"], parts["test"]
    cal = np.sort(np.concatenate([parts["validation"], parts["calibration"]]))
    model = build(model_name, seed, node_features_for(dataset, X.shape[1], "v3"))
    model.fit(X[tr], y[tr])
    classes = np.asarray(model.classes_)
    y_cal = np.searchsorted(classes, y[cal])
    y_te = np.searchsorted(classes, y[te])
    p_cal = np.asarray(model.predict_proba(X[cal]), dtype=np.float64)
    p_te = np.asarray(model.predict_proba(X[te]), dtype=np.float64)
    cal_scores = 1.0 - p_cal[np.arange(cal.size), y_cal]
    q_std = conformal_threshold(cal_scores, EPSILON)
    q_cls = np.array([conformal_threshold(cal_scores[y_cal == c], EPSILON)
                      for c in range(classes.size)])
    rows = []
    for method, thresholds in (("standard", np.full(classes.size, q_std)), ("per_class", q_cls)):
        sets = (1.0 - p_te) <= thresholds[np.newaxis, :]
        row = {"dataset": dataset, "model": model_name, "seed": seed, "method": method,
               "epsilon": EPSILON, "n_train": tr.size, "n_calibration": cal.size,
               "n_test": te.size, "test_auc": roc_auc_score(y_te, p_te[:, 1])}
        for c, lab in enumerate(classes):
            row[f"calibration_count_class_{lab}"] = int(np.sum(y_cal == c))
            row[f"threshold_class_{lab}"] = float(thresholds[c])
        row.update(set_metrics(sets, y_te, classes))
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return dataset, model_name, seed, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    slow = {"openml_Bioresponse": 0, "openml_Internet_Advertisements": 1, "coil2000": 2,
            "chess": 3, "clean2": 4, "mushroom": 5, "spambase": 6}
    jobs = sorted(((d, m, s) for d in a.datasets for m in a.models for s in a.seeds),
                  key=lambda j: (j[1] != "RaFFLE_FP", slow.get(j[0], 99)))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, m, s, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {m} seed{s}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
