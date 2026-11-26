"""86-dataset benchmark: RaFFLE with the paper's forest settings (RaFFLE_FP:
100 trees, max_depth 20, all features per node, forced depth 3) against
RaFFLE_F_d20_t100 (100 trees, depth 20, sampled node features), RaFFLE_F,
Random Forest, XGBoost and logistic regression.

Each dataset value is the mean over 3 seeds x 5 folds. Mean ranks, Friedman
test, and Wilcoxon signed-rank tests of RaFFLE_FP against each other model
with Holm correction; for all 86 datasets and the 65 real-world ones.

    python -m experiments.classification.analyze_fp_benchmark
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from experiments.classification.analyze_main_v3 import holm
from experiments.classification.run_benchmark_v2 import ARTIFICIAL, ARTIFICIAL_PREFIXES

PY = pathlib.Path("experiments/classification/results/benchmark_v2")
CPP = pathlib.Path("experiments/classification/results/benchmark_v2_cpp")
MODELS = ["RaFFLE_FP", "RaFFLE_F_d20_t100", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg"]
METRICS = {"roc_auc": True, "log_loss": False, "accuracy": True}
OUT = pathlib.Path("report_tables/v2/R40_fp_benchmark86.csv")


def main():
    files = (list(PY.glob("*/*.csv")) + list(CPP.glob("*/*__RaFFLE_FP.csv"))
             + list(CPP.glob("*/*__RaFFLE_F_d20_t100.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for subset in ("all", "real"):
        sub = df
        if subset == "real":
            artificial = df.dataset.str.startswith(ARTIFICIAL_PREFIXES) | df.dataset.isin(ARTIFICIAL)
            sub = df[~artificial]
        for metric, higher in METRICS.items():
            wide = sub.groupby(["dataset", "model"])[metric].mean().unstack()[MODELS].dropna()
            vals = wide.to_numpy() if higher else -wide.to_numpy()
            ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0),
                              index=MODELS)
            fp = friedmanchisquare(*[wide[m] for m in MODELS]).pvalue
            others = MODELS[1:]
            p, wtl = [], []
            for m in others:
                d = (wide.RaFFLE_FP - wide[m]) * (1 if higher else -1)
                p.append(wilcoxon(d).pvalue if np.count_nonzero(d) else 1.0)
                wtl.append(((d > 0).sum(), (d == 0).sum(), (d < 0).sum()))
            for m, ph, (w, t, l) in zip(others, holm(np.array(p)), wtl):
                rows.append({"subset": subset, "metric": metric, "n_datasets": len(wide),
                             "vs": m, "mean_raffle_fp": wide.RaFFLE_FP.mean(),
                             "mean_other": wide[m].mean(), "rank_raffle_fp": ranks.RaFFLE_FP,
                             "rank_other": ranks[m], "wins": w, "ties": t, "losses": l,
                             "holm_p": ph, "friedman_p": fp})
            print(f"{subset} {metric} (n={len(wide)}): mean rank",
                  ranks.round(2).sort_values().to_dict())
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(OUT, index=False)
    print(out[["subset", "metric", "vs", "mean_raffle_fp", "mean_other", "wins", "ties",
               "losses", "holm_p"]].round(4).to_string(index=False))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
