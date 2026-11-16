"""Plan Day 0 / 4.1: list and download PMLB binary datasets up to a row cap.

    python -m experiments.classification.download_pmlb_v2 --max-rows 100000 --list-only
    python -m experiments.classification.download_pmlb_v2 --max-rows 10000

Writes experiments/classification/results/pmlb_v2/catalog_<cap>.csv (name, rows,
features, already cached, download status). Files are added to the existing
cache Data/pmlb_classification; the old download_report.csv is not touched.
"""
import argparse
import pathlib

import pandas as pd

from experiments.classification.run_pmlb_benchmark import CACHE, binary_datasets, load

OUT = pathlib.Path("experiments/classification/results/pmlb_v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=10000)
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    rows = []
    datasets = binary_datasets(a.max_rows)
    for i, (name, n, p) in enumerate(datasets, start=1):
        cached = (CACHE / name / f"{name}.tsv.gz").exists()
        status, error = ("cached" if cached else "not downloaded"), ""
        if not a.list_only and not cached:
            try:
                load(name)
                status = "downloaded"
            except Exception as exc:  # keep going; record why
                status, error = "failed", f"{type(exc).__name__}: {exc}"
        print(f"[{i}/{len(datasets)}] {name:40s} n={n:6d} p={p:5d} {status}", flush=True)
        rows.append({"dataset": name, "n_rows": n, "n_features": p,
                     "status": status, "error": error})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"catalog_{a.max_rows}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(df.status.value_counts().to_string())
    print("rows <=1000:", int((df.n_rows <= 1000).sum()), "| <=10000:",
          int((df.n_rows <= 10000).sum()), "| total:", len(df))
    print("Saved:", path)


if __name__ == "__main__":
    main()
