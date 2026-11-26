"""Quick laptop check: RaFFLE_F fit time, Python vs C++ backend.

One 80/20 stratified split per dataset, same model and seed for both
backends; prints fit seconds, speed-up and the largest probability
difference between the backends.

    python -m experiments.classification.speed_check_cpp
"""
import time

import numpy as np
from sklearn.model_selection import train_test_split

from experiments.classification.run_benchmark_v2 import load, make

DATASETS = ("main_pima", "ionosphere", "openml_qsar_biodeg", "spambase")


def main():
    for name in DATASETS:
        X, y = load(name)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        out = {}
        for backend, n_jobs in (("python", 1), ("cpp", 1), ("cpp", 4)):
            model = make("RaFFLE_F", 42, X.shape[1], backend)
            model.set_params(model__n_jobs=n_jobs)
            t = time.perf_counter()
            model.fit(Xtr, ytr)
            out[(backend, n_jobs)] = (time.perf_counter() - t, model.predict_proba(Xte)[:, 1])
        py, c1, c4 = out[("python", 1)], out[("cpp", 1)], out[("cpp", 4)]
        print(f"{name:<20} python {py[0]:7.2f}s | cpp {c1[0]:6.2f}s (x{py[0] / c1[0]:.1f}) "
              f"| cpp 4 threads {c4[0]:6.2f}s (x{py[0] / c4[0]:.1f}) "
              f"| max|dP| {np.max(np.abs(py[1] - c1[1])):.1e}", flush=True)


if __name__ == "__main__":
    main()
