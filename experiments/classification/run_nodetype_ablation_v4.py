"""Mechanism ablation with the TUNED RaFFLE setting of each outer fold (brief of 22 Nov, item 2).

For every dataset and outer fold of the main study, the RaFFLE setting (alpha, features per
node) chosen by the tuning rule (lowest validation log loss; data_v4.pick_settings) is
refitted three times, on one machine, with one change at a time:
  full      all node types (reference)
  conpcon   only con and pcon nodes: lin and plogit switched off (node_types=("pcon",)), same
            ridge-penalised logistic Newton fits and forced split
  noforced  forced split depth 0
The number of fitted nodes of each type (con, lin, pcon, plogit) is counted in every forest.
Data version 4 (data_v4.load_v4); the tuning results come from tuning_v3 for the 23 datasets
whose data did not change and from tuning_v4 for the 8 that did.

    python -m experiments.classification.run_nodetype_ablation_v4 --workers 2
"""
from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.classification.data_v4 import changed_datasets, load_v4, pick_settings
from experiments.classification.run_main_v2 import CV_SEED, STUDIES
from experiments.classification.run_nodetype_ablation import VARIANTS, node_counts
from experiments.classification.run_tuning_v3 import GRIDS, build, config_name

OUT = pathlib.Path("experiments/classification/results/nodetype_ablation_v4")
DATASETS = STUDIES["v3"]["datasets"]
TUNING = {"v3": pathlib.Path("experiments/classification/results/tuning_v3"),
          "v4": pathlib.Path("experiments/classification/results/tuning_v4")}


def run_job(dataset, variant, tuning_v3, tuning_v4):
    out_dir = OUT / dataset
    done = out_dir / f"RaFFLE__{variant}.csv"
    if done.exists():
        return dataset, variant, "skipped", 0.0
    t0 = time.perf_counter()
    source = tuning_v4 if dataset in changed_datasets() else tuning_v3
    picks = pick_settings(source, "RaFFLE", GRIDS["RaFFLE"], config_name, dataset)
    by_name = {config_name(c): c for c in GRIDS["RaFFLE"]}
    X, y = load_v4(dataset)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    preds, rows = [], []
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        cfg = by_name[picks[fold]]
        model = build("RaFFLE", cfg, X.shape[1])
        model.named_steps["model"].set_params(**VARIANTS[variant])
        t = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_sec = time.perf_counter() - t
        est = model.named_steps["model"]
        test = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        preds.append(pd.DataFrame({"fold": fold, "part": "val", "row": tr, "y": y[tr],
                                   "p": est.oob_proba_}))
        preds.append(pd.DataFrame({"fold": fold, "part": "test", "row": te, "y": y[te], "p": test}))
        rows.append({"dataset": dataset, "variant": variant, "fold": fold, "setting": picks[fold],
                     "tuning_source": source.name, "fit_seconds": fit_sec,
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
    ap.add_argument("--tuning-v3", type=pathlib.Path, default=TUNING["v3"])
    ap.add_argument("--tuning-v4", type=pathlib.Path, default=TUNING["v4"])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    slow = {"openml_Bioresponse": 0, "openml_Internet_Advertisements": 1, "coil2000": 2,
            "chess": 3, "clean2": 4, "mushroom": 5, "spambase": 6}
    jobs = sorted(((d, v) for d in a.datasets for v in a.variants),
                  key=lambda j: (slow.get(j[0], 99), j[1]))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(run_job, *j, a.tuning_v3, a.tuning_v4) for j in jobs]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                d, v, status, sec = fut.result()
                print(f"[{i}/{len(jobs)}] {d} {v}: {status} ({sec:.1f}s)", flush=True)
            except Exception as err:
                print(f"[{i}/{len(jobs)}] FAILED: {err!r}", flush=True)


if __name__ == "__main__":
    main()
