"""Save the 7 main datasets exactly as load_datasets returns them (run on the laptop).

    python -m experiments.classification.export_main_datasets

Writes Data/main_cache/<name>.npz (X, y) so the workspace can test without
network access. Nothing else is changed.
"""
import pathlib

import numpy as np

from experiments.classification.run_classification import DATASET_NAMES, load_datasets

OUT = pathlib.Path("Data/main_cache")
OUT.mkdir(parents=True, exist_ok=True)
for name, (X, y) in load_datasets(42).items():
    np.savez_compressed(OUT / f"{name}.npz", X=np.asarray(X, dtype=float), y=np.asarray(y))
    print(f"{name}: X={np.shape(X)}, positives={int(np.sum(y))}")
print("Saved to", OUT.resolve(), "| datasets:", len(DATASET_NAMES))
