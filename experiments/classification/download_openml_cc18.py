"""Real-world extension of the benchmark: OpenML-CC18 binary datasets.

Selection rule, fixed before any results (task 4.1 extension, 16 Nov):
every OpenML-CC18 dataset [Bischl et al., "OpenML Benchmarking Suites",
NeurIPS Datasets & Benchmarks 2021, arXiv:1708.03731, Table of CC18] with
2 classes and <= 10,000 rows, minus
  * datasets already in our benchmark under another name
    (kr-vs-kp = chess, diabetes = Pima, spambase, tic-tac-toe,
     banknote-authentication = Banknote, phoneme, wdbc = Breast Cancer WDBC,
     churn), and
  * madelon (artificial: synthetic NIPS-2003 feature-selection data).
That leaves the 19 datasets below (data_id: expected rows from the paper).

Pre-processing (label-free, so no information from the test labels):
nominal columns are one-hot encoded (a missing value becomes its own
category; 2-level columns without missing values keep one column); numeric
missing values are left as NaN and imputed by the median INSIDE each CV
fold by the benchmark pipeline. The minority class is coded as 1.

Needs internet (laptop). Uses scikit-learn's fetch_openml only.

    python -m experiments.classification.download_openml_cc18
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

OUT = pathlib.Path("Data/openml_cache")
# data_id: (name, expected rows as listed in the CC18 table)
CC18_BINARY_NEW = {
    15: ("breast-w", 699),
    29: ("credit-approval", 690),
    31: ("credit-g", 1000),
    38: ("sick", 3772),
    1049: ("pc4", 1458),
    1050: ("pc3", 1563),
    1063: ("kc2", 522),
    1067: ("kc1", 2109),
    1068: ("pc1", 1109),
    1464: ("blood-transfusion-service-center", 748),
    1480: ("ilpd", 583),
    1487: ("ozone-level-8hr", 2534),
    1494: ("qsar-biodeg", 1055),
    4134: ("Bioresponse", 3751),
    6332: ("cylinder-bands", 540),
    23381: ("dresses-sales", 500),
    40978: ("Internet-Advertisements", 3279),
    40983: ("wilt", 4839),
    40994: ("climate-model-simulation-crashes", 540),
}


def encode(frame: pd.DataFrame) -> np.ndarray:
    parts = []
    for col in frame.columns:
        s = frame[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            parts.append(s.astype(float).to_frame())
            continue
        s = s.astype("object")
        has_na = s.isna().any()
        levels = s.dropna().unique()
        if len(levels) <= 1 and not has_na:
            continue  # constant column
        dummies = pd.get_dummies(s, prefix=str(col), dummy_na=has_na, dtype=float)
        if len(levels) == 2 and not has_na:
            dummies = dummies.iloc[:, 1:]
        parts.append(dummies)
    return pd.concat(parts, axis=1).to_numpy(dtype=float)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for data_id, (name, expected) in CC18_BINARY_NEW.items():
        key = "openml_" + name.replace("-", "_")
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True)
            X = encode(bunch.data)
            y_raw = bunch.target.astype(str).to_numpy()
            labels, counts = np.unique(y_raw, return_counts=True)
            if labels.size != 2:
                raise ValueError(f"expected 2 classes, found {labels.size}")
            positive = labels[np.argmin(counts)] if counts[0] != counts[1] else labels[1]
            y = (y_raw == positive).astype(int)
            np.savez_compressed(OUT / f"{key}.npz", X=X, y=y)
            status = "ok" if X.shape[0] == expected else "ROWS DIFFER"
            rows.append({"dataset": key, "data_id": data_id, "openml_name": bunch.details["name"],
                         "version": bunch.details.get("version"), "n_rows": X.shape[0],
                         "expected_rows": expected, "n_raw_features": bunch.data.shape[1],
                         "n_features": X.shape[1], "positive_label": positive,
                         "positive_rate": round(float(y.mean()), 3),
                         "missing_cells": int(bunch.data.isna().sum().sum()), "status": status})
        except Exception as exc:  # keep going; report at the end
            rows.append({"dataset": key, "data_id": data_id, "status": f"failed: {exc}"})
        r = rows[-1]
        print(f"{data_id:>6} {key:<42} n={r.get('n_rows', '-')!s:>5} "
              f"p={r.get('n_features', '-')!s:>5} pos={r.get('positive_rate', '-')} {r['status']}",
              flush=True)
    cat = pd.DataFrame(rows)
    cat.to_csv(OUT / "catalog.csv", index=False)
    print(cat.status.value_counts().to_string())
    print("Saved:", OUT / "catalog.csv")


if __name__ == "__main__":
    main()
