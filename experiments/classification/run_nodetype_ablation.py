"""Mechanism ablation for RaFFLE-FP on the 31-dataset main study (review comment M3).

Does the advantage of RaFFLE come from its linear node types? Each variant is
RaFFLE-FP (the default setting of run_tuning_v3.py: 100 trees, alpha 0.5, all features
per node, max depth 20, min leaf 5, forced split depth 3, C++ core) with ONE change:
  full      all node types (reference; refitted here so every variant runs on one machine)
  conpcon   only con and pcon nodes: lin and plogit switched off (node_types=("pcon",))
  noforced  forced split depth 0 (no forced top split)
Same folds as the main study (StratifiedKFold(5, shuffle, seed 42)); the files have the
same layout as run_tuning_v3.py ("val" = OOB predictions of the training rows, "test" =
outer test fold), plus the number of fitted nodes of each type.

    python -m experiments.classification.run_nodetype_ablation --workers 2
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.classification.run_main_v2 import CV_SEED, STUDIES, load_study
from experiments.classification.run_tuning_v3 import DEFAULTS, build

OUT = pathlib.Path("experiments/classification/results/nodetype_ablation")
DATASETS = STUDIES["v3"]["datasets"]
VARIANTS = {"full": {}, "conpcon": {"node_types": ("pcon",)}, "noforced": {"forced_split_depth": 0}}


def node_counts(est):
    counts = {"con": 0, "lin": 0, "pcon": 0, "plogit": 0, "terminal": 0}
    for tree in est.estimators_:
        stack = [tree.tree_]
        while stack:
            n = stack.pop()
            if n is None:
                continue
            counts[n.kind] = counts.get(n.kind, 0) + 1
            stack += [n.left, n.right]
    return counts


def run_job(dataset, variant):
    out_dir = OUT / dataset
    done = out_dir / f"RaFFLE__{variant}.csv"
    if done.exists():
        return dataset, variant, "skipped", 0.0
    t0 = time.perf_counter()
    X, y = load_study(dataset, "v3")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = build("RaFFLE", DEFAULTS["RaFFLE"], X.shape[1])
        model.named_steps["model"].set_params(**VARIANTS[variant])
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_sec = time.perf_counter() - t
        est = model.named_steps["model"]
        test = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr],
                                   "p": est.oob_proba_}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "variant": variant, "fold": fold, "fit_seconds": fit_sec,
                     **{f"nodes_{k}": v for k, v in node_counts(est).items()}})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / f"RaFFLE__{variant}_pred.csv.gz", index=False,
                            float_format="%.6g")
    pd.DataFrame(rows).to_csv(done, index=False)  # written last = job complete
    return dataset, variant, "done", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    slow = {"openml_Bioresponse": 0, "openml_Internet_Advertisements": 1, "coil2000": 2,
            "chess": 3, "clean2": 4, "mushroom": 5, "spambase": 6}
    jobs = sorted(((d, v) for d in a.datasets for v in a.variants),
                  key=lambda j: (slow.get(j[0], 99), j[1]))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, v, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {v}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
