"""Main-study data, version 4 (revision of 22 Nov 2026): nominal PMLB features one-hot encoded.

load_v4(name) returns the same rows and labels as load_study(name, "v3") (so the 5-fold
split StratifiedKFold(5, shuffle, seed 42) is unchanged); only the columns change:
  * the nominal PMLB columns listed in report_tables/experiments/nominal_columns.csv
    (written by nominal_features.py from PMLB's metadata.yaml) are replaced by one
    indicator column per level; a nominal column with a single level is dropped;
  * all other columns are kept as they are, in their original order, followed by the
    indicator columns.
The levels are those present in the whole dataset; the labels are not used. Datasets with no
nominal column of two or more levels are returned unchanged (CHANGED lists the others).
Pima's zero codes were already turned into missing values by the original loader
(run_classification.py, the five columns glucose, blood pressure, skin thickness, insulin
and BMI), so nothing changes for Pima here.

Also: pick_settings(), the tuning rule of the notebook (lowest validation log loss per outer
fold, first setting in grid order on ties), for runners that refit the tuned RaFFLE.
"""
from __future__ import annotations

import functools
import pathlib

import numpy as np
import pandas as pd

from experiments.classification.run_main_v2 import load_study

NOMINAL = pathlib.Path("report_tables/experiments/nominal_columns.csv")


@functools.lru_cache(maxsize=None)
def _nominal():
    return pd.read_csv(NOMINAL)


def changed_datasets():
    c = _nominal()
    return sorted(c[c.levels >= 2].dataset.unique())


CHANGED = None  # filled lazily by changed_datasets(); kept for readability in scripts


def load_v4(name):
    X, y = load_study(name, "v3")
    c = _nominal()
    c = c[c.dataset == name]
    if not (c.levels >= 2).any():
        return X, y
    nominal = set(int(j) for j in c.column)
    keep = [j for j in range(X.shape[1]) if j not in nominal]
    parts = [X[:, keep]]
    for j in sorted(nominal):
        col = X[:, j]
        assert not np.isnan(col).any(), f"{name}: nominal column {j} has missing values"
        levels = np.unique(col)
        if levels.size < 2:
            continue
        parts.append((col[:, None] == levels[None, :]).astype(float))
    return np.hstack(parts), y


def clipped_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def pick_settings(result_dir, family, grid, config_name, dataset):
    """{fold: setting name} with the lowest validation log loss (grid order breaks ties)."""
    scores = {}
    for cfg in grid:
        name = config_name(cfg)
        pred = pd.read_csv(pathlib.Path(result_dir) / dataset / f"{family}__{name}_pred.csv.gz")
        val = pred[pred.part == "val"]
        for fold, g in val.groupby("fold"):
            ok = np.isfinite(g.p.to_numpy())
            scores.setdefault(int(fold), {})[name] = clipped_log_loss(g.y.to_numpy()[ok],
                                                                      g.p.to_numpy()[ok])
    return {fold: min(s, key=s.get) for fold, s in scores.items()}
