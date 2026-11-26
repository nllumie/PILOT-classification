"""Conformal study (31 datasets x 20 seeds, alpha = 0.10) with RaFFLE_FP added.

Reads R35 (run_conformal_v2 --study v3) and, for standard and per-class
(Mondrian) split conformal: mean coverage, minority coverage, set size and
two-label rate per model; mean rank of average set size (smaller is better),
Friedman test, Wilcoxon tests of RaFFLE_FP against each other model with
Holm correction. Writes R41.

    python -m experiments.classification.analyze_conformal_fp
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from experiments.classification.analyze_main_v3 import holm

SRC = pathlib.Path("report_tables/v2/R35_conformal_v3_20seeds.csv")
OUT = pathlib.Path("report_tables/v2/R41_conformal_fp.csv")
FOCUS = "RaFFLE_FP"


def main():
    d = pd.read_csv(SRC, header=[0, 1], index_col=[0, 1, 2])
    d.columns = ["_".join(c for c in col if not c.startswith("Unnamed")).strip("_")
                 for col in d.columns]
    rows = []
    for method in ("standard", "per_class"):
        s = d.xs(method, level=2)
        size = s.average_set_size_mean.unstack().dropna()
        models = size.columns.tolist()
        ranks = pd.Series(np.apply_along_axis(rankdata, 1, size.to_numpy()).mean(0), index=models)
        fp = friedmanchisquare(*[size[m] for m in models]).pvalue
        means = s.groupby(level=1)[["overall_coverage_mean", "coverage_minority_mean",
                                    "average_set_size_mean", "both_label_rate_mean"]].mean()
        others = [m for m in models if m != FOCUS]
        p, wtl = [], []
        for m in others:
            diff = size[m] - size[FOCUS]  # > 0: RaFFLE_FP gives smaller sets
            p.append(wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0)
            wtl.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
        ph = dict(zip(others, holm(np.array(p))))
        wtl = dict(zip(others, wtl))
        for m in models:
            w, t, l = wtl.get(m, (np.nan,) * 3)
            rows.append({"method": method, "model": m, "n_datasets": len(size),
                         "coverage": means.loc[m, "overall_coverage_mean"],
                         "minority_coverage": means.loc[m, "coverage_minority_mean"],
                         "set_size": means.loc[m, "average_set_size_mean"],
                         "two_label_rate": means.loc[m, "both_label_rate_mean"],
                         "set_size_rank": ranks[m], "fp_smaller": w, "ties": t,
                         "fp_larger": l, "holm_p_vs_fp": ph.get(m, np.nan),
                         "friedman_p": fp})
    out = pd.DataFrame(rows)
    out.round(5).to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
