"""Standard vs per-class (Mondrian) split conformal on the real datasets.

Standard split conformal uses ONE threshold computed from all calibration
rows, so it guarantees ~90% coverage on average over everyone. Per-class
(Mondrian / class-conditional) conformal computes a SEPARATE threshold from
the calibration rows of each true class, so it targets ~90% coverage within
every class, including the minority class.

Both methods use the same fitted model, the same 50/15/15/20 split and the
same score (1 - probability of the true class), so the only difference is
how the threshold is computed.

Run from the repository root, one dataset per terminal to run in parallel:
    python -m experiments.classification.run_mondrian_conformal --dataset pima
    python -m experiments.classification.run_mondrian_conformal --dataset banknote
    python -m experiments.classification.run_mondrian_conformal --dataset breast_cancer
Then combine:
    python -m experiments.classification.run_mondrian_conformal --summary

Existing results in outputs/ are only READ (to check the refit reproduces
them); new files go to outputs/mondrian/ and report_tables/.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import time

import numpy as np
import pandas as pd

from experiments.classification.conformal_sets import SplitConformalClassifier
from experiments.classification.run_classification import (
    SEEDS,
    load_datasets,
    make_models,
)
from experiments.classification.run_conformal import make_four_way_split

DATASET_NAMES = ("breast_cancer", "banknote", "pima")
MODEL_NAMES = ("RaFFLE", "RandomForest", "LogReg")
ALPHA = 0.10
SAVED_DIR = pathlib.Path("experiments/classification/outputs")
OUT_DIR = SAVED_DIR / "mondrian"
TABLE_PATH = pathlib.Path("report_tables/R20_mondrian_conformal.csv")


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """k-th smallest score with k = ceil((n + 1)(1 - alpha)), as in Eq. 4."""
    n = scores.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= n else math.inf


def set_metrics(in_set: np.ndarray, y_idx: np.ndarray, classes) -> dict:
    """Coverage and set-size metrics for a boolean (rows x classes) set matrix."""
    sizes = in_set.sum(axis=1)
    covered = in_set[np.arange(y_idx.size), y_idx]
    out = {
        "overall_coverage": float(covered.mean()),
        "average_set_size": float(sizes.mean()),
        "empty_set_rate": float(np.mean(sizes == 0)),
        "both_label_rate": float(np.mean(sizes == len(classes))),
    }
    for c, label in enumerate(classes):
        mask = y_idx == c
        out[f"test_count_class_{label}"] = int(mask.sum())
        out[f"coverage_class_{label}"] = (
            float(covered[mask].mean()) if mask.any() else math.nan
        )
    return out


def check_against_saved(dataset, seed, partitions, model_name, std_row):
    """Return True if the refit reproduces the saved standard-conformal run."""
    split_file = SAVED_DIR / f"split_indices_{dataset}_seed{seed}.csv"
    summary_file = SAVED_DIR / f"summary_{dataset}_seed{seed}.csv"
    if not split_file.exists() or not summary_file.exists():
        print(f"    [check] saved files not found for {dataset} seed {seed}")
        return False
    saved_split = pd.read_csv(split_file)
    for part, idx in partitions.items():
        saved_idx = saved_split.loc[saved_split.partition == part, "original_index"]
        if not np.array_equal(np.sort(saved_idx.to_numpy()), np.sort(idx)):
            print(f"    [check] FAIL: {part} split differs from saved run")
            return False
    saved = pd.read_csv(summary_file).set_index("model").loc[model_name]
    ok = all(
        math.isclose(std_row[col], float(saved[col]), rel_tol=1e-9, abs_tol=1e-12)
        for col in ("overall_coverage", "average_set_size", "calibration_threshold")
    )
    print(f"    [check] standard run matches saved results: {ok}")
    return ok


def evaluate(dataset: str, X, y, seed: int, model_names) -> pd.DataFrame:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    partitions, _ = make_four_way_split(y, seed)
    tr, cal, te = (partitions[p] for p in ("train", "calibration", "test"))

    models = make_models(seed)
    rows = []
    for name in model_names:
        start = time.perf_counter()
        model = models[name]
        model.fit(X[tr], y[tr])
        classes = np.asarray(model.classes_)
        # Map labels to probability-column positions.
        y_cal_idx = np.searchsorted(classes, y[cal])
        y_te_idx = np.searchsorted(classes, y[te])
        p_cal = np.asarray(model.predict_proba(X[cal]), dtype=float)
        p_te = np.asarray(model.predict_proba(X[te]), dtype=float)
        cal_scores = 1.0 - p_cal[np.arange(cal.size), y_cal_idx]

        # --- Standard split conformal: one threshold for all rows ---------
        # Uses the same wrapper as the original run, so results are identical.
        wrapper = SplitConformalClassifier(model, alpha=ALPHA).calibrate(X[cal], y[cal])
        q_std = wrapper.threshold_
        assert math.isclose(q_std, conformal_threshold(cal_scores, ALPHA))
        std_sets = (1.0 - p_te) <= q_std

        # --- Per-class (Mondrian): one threshold per true class -----------
        q_class = np.array([
            conformal_threshold(cal_scores[y_cal_idx == c], ALPHA)
            for c in range(classes.size)
        ])
        mon_sets = (1.0 - p_te) <= q_class[np.newaxis, :]

        fit_s = time.perf_counter() - start
        for method, sets, thr in (
            ("standard", std_sets, {"calibration_threshold": q_std}),
            ("per_class", mon_sets, {
                f"threshold_class_{lab}": float(q) for lab, q in zip(classes, q_class)
            }),
        ):
            row = {"dataset": dataset, "seed": seed, "model": name,
                   "method": method, "alpha": ALPHA,
                   "calibration_count": int(cal.size), "test_count": int(te.size)}
            for c, lab in enumerate(classes):
                row[f"calibration_count_class_{lab}"] = int(np.sum(y_cal_idx == c))
            row.update(set_metrics(sets, y_te_idx, classes))
            row.update(thr)
            row["seconds"] = round(fit_s, 2)
            rows.append(row)

        std_row = rows[-2]
        std_row["reproduces_saved"] = check_against_saved(
            dataset, seed, partitions, name, std_row)
        rows[-1]["reproduces_saved"] = std_row["reproduces_saved"]
        print(f"  {dataset} seed {seed} {name} ({fit_s:.0f}s): "
              f"standard cov={rows[-2]['overall_coverage']:.3f} "
              f"size={rows[-2]['average_set_size']:.3f} | "
              f"per-class cov={rows[-1]['overall_coverage']:.3f} "
              f"size={rows[-1]['average_set_size']:.3f}")
    return pd.DataFrame(rows)


def summarise() -> None:
    files = sorted(OUT_DIR.glob("mondrian_*_seed*.csv"))
    if not files:
        raise FileNotFoundError(f"no results in {OUT_DIR}; run the datasets first")
    allrows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allrows.to_csv(OUT_DIR / "mondrian_all.csv", index=False)
    if not allrows["reproduces_saved"].all():
        bad = allrows.loc[~allrows["reproduces_saved"],
                          ["dataset", "seed", "model"]].drop_duplicates()
        print("WARNING: these runs did NOT reproduce the saved standard results:")
        print(bad.to_string(index=False))
    metric_cols = [c for c in allrows.columns
                   if c.startswith(("overall_coverage", "average_set_size",
                                    "empty_set_rate", "both_label_rate",
                                    "coverage_class_"))]
    table = (allrows.groupby(["dataset", "model", "method"])[metric_cols]
             .mean().round(3).reset_index())
    table["n_seeds"] = allrows.groupby(["dataset", "model", "method"]).size().values
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_PATH, index=False)
    print("\nMean over seeds (target coverage 0.90):\n")
    print(table.to_string(index=False))
    print(f"\nSaved: {TABLE_PATH}\nSaved: {OUT_DIR / 'mondrian_all.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="+", choices=DATASET_NAMES,
                        default=list(DATASET_NAMES))
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES,
                        default=list(MODEL_NAMES))
    parser.add_argument("--summary", action="store_true",
                        help="only combine finished results into the report table")
    args = parser.parse_args()

    if args.summary:
        summarise()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets(42, selected=args.dataset)  # same call as run_conformal
    for ds in args.dataset:
        X, y = datasets[ds]
        for seed in args.seed:
            full = set(args.models) == set(MODEL_NAMES)
            # Partial (subset-of-models) runs are kept out of the summary.
            folder = OUT_DIR if full else OUT_DIR / "partial"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"mondrian_{ds}_seed{seed}.csv"
            if full and path.exists():
                print(f"skip {path.name} (already done; delete it to rerun)")
                continue
            evaluate(ds, X, y, seed, args.models).to_csv(path, index=False)
            print("Saved:", path)


if __name__ == "__main__":
    main()
