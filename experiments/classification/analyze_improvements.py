"""Improvement round (17 Nov): did threshold selection and the paper's forest
size improve RaFFLE-F? 31-dataset main study (5-fold CV) and, if present,
the 86-dataset benchmark.

A. Ranking and probability metrics (threshold-free): RaFFLE_FP (paper
   settings) vs RaFFLE_F, RandomForest, XGBoost, LogReg.
B. Decision metrics with every model's threshold chosen out of sample:
   RaFFLE_FP_thr, RaFFLE_F_thr, RandomForest_thr, XGBoost_thr, LogReg_thr,
   with RaFFLE_F at 0.5 as reference.
C. Step by step for RaFFLE: RaFFLE_F (0.5) -> RaFFLE_F_thr -> RaFFLE_FP_thr.
D. Benchmark: RaFFLE_FP vs RaFFLE_F, RF, XGBoost on ROC-AUC (86 datasets).

Mean ranks, Friedman p, Wilcoxon signed-rank with Holm correction.

    python -m experiments.classification.analyze_improvements
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef)

from experiments.classification.analyze_main_v3 import holm
from experiments.classification.run_main_v2 import STUDIES

ROOT = STUDIES["v3"]["out"]
DATASETS = STUDIES["v3"]["datasets"]
TABLES = pathlib.Path("report_tables/v2")
BENCH_PY = pathlib.Path("experiments/classification/results/benchmark_v2")
BENCH_CPP = pathlib.Path("experiments/classification/results/benchmark_v2_cpp")


def fold_metrics(model):
    """Per (dataset, fold) metrics from saved CV files and predictions."""
    rows = []
    for d in DATASETS:
        res = pd.read_csv(ROOT / d / f"cv__{model}.csv")
        pred = pd.read_csv(ROOT / d / f"cv__{model}_pred.csv")
        thr = dict(zip(res.fold, res.get("threshold", pd.Series(0.5, index=res.index))))
        for fold, g in pred.groupby("fold"):
            t = thr.get(fold, 0.5)
            yhat = (g.p >= t).astype(int) if t != 0.5 else (g.p > 0.5).astype(int)
            r = res[res.fold == fold].iloc[0]
            rows.append({"dataset": d, "model": model, "fold": fold,
                         "roc_auc": r.roc_auc, "log_loss": r.log_loss,
                         "pr_auc": average_precision_score(g.y, g.p),
                         "brier": brier_score_loss(g.y, g.p),
                         "accuracy": r.accuracy, "f1_positive": r.f1_positive,
                         "macro_f1": r.macro_f1,
                         "balanced_accuracy": balanced_accuracy_score(g.y, yhat),
                         "mcc": matthews_corrcoef(g.y, yhat), "threshold": t,
                         "fit_seconds": r.fit_seconds})
    return pd.DataFrame(rows)


def compare(per, models, focus, metrics, label):
    out = []
    for metric, higher in metrics.items():
        wide = per[metric].unstack()[models].dropna()
        vals = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0),
                          index=models)
        fp = friedmanchisquare(*[wide[m] for m in models]).pvalue if len(models) > 2 else np.nan
        others = [m for m in models if m != focus]
        p, wtl = [], []
        for m in others:
            diff = (wide[focus] - wide[m]) * (1 if higher else -1)
            p.append(wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0)
            wtl.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
        for m, ph, (w, t, l) in zip(others, holm(np.array(p)), wtl):
            out.append({"analysis": label, "metric": metric, "focus": focus, "vs": m,
                        "n_datasets": len(wide), "mean_focus": wide[focus].mean(),
                        "mean_other": wide[m].mean(), "rank_focus": ranks[focus],
                        "rank_other": ranks[m], "wins": w, "ties": t, "losses": l,
                        "holm_p": ph, "friedman_p": fp})
        print(f"[{label}] {metric}: mean rank", ranks.round(2).sort_values().to_dict())
    return out


def main():
    needed = ["RaFFLE_F", "RaFFLE_F_thr", "RaFFLE_FP", "RaFFLE_FP_thr", "RandomForest",
              "RandomForest_thr", "XGBoost", "XGBoost_thr", "LogReg", "LogReg_thr"]
    per = pd.concat([fold_metrics(m) for m in needed]).groupby(["dataset", "model"]).mean(
        numeric_only=True)
    rows = []
    rows += compare(per, ["RaFFLE_FP", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg"],
                    "RaFFLE_FP", {"roc_auc": True, "pr_auc": True, "log_loss": False,
                                  "brier": False}, "A_probability")
    decision = {"f1_positive": True, "macro_f1": True, "balanced_accuracy": True,
                "mcc": True, "accuracy": True}
    rows += compare(per, ["RaFFLE_FP_thr", "RaFFLE_F_thr", "RandomForest_thr", "XGBoost_thr",
                          "LogReg_thr"], "RaFFLE_FP_thr", decision, "B_decision_tuned")
    rows += compare(per, ["RaFFLE_F_thr", "RaFFLE_F"], "RaFFLE_F_thr", decision,
                    "C_threshold_step")
    rows += compare(per, ["RaFFLE_FP_thr", "RaFFLE_F_thr"], "RaFFLE_FP_thr",
                    {**decision, "roc_auc": True, "log_loss": False}, "C_size_step")
    fit = per.fit_seconds.unstack()
    print("\nmedian fit time vs RF:", (fit.div(fit.RandomForest, axis=0)).median().round(2).to_dict())
    print("mean chosen threshold:", per.threshold.unstack().mean().round(3).to_dict())

    bench = [f for f in list(BENCH_PY.glob("*/*.csv")) + list(BENCH_CPP.glob("*/*RaFFLE_FP.csv"))]
    df = pd.concat([pd.read_csv(f) for f in bench], ignore_index=True)
    if (df.model == "RaFFLE_FP").any():
        wide = df.groupby(["dataset", "model"]).roc_auc.mean().unstack()
        have = wide.RaFFLE_FP.notna().sum()
        print(f"\nbenchmark: RaFFLE_FP results on {have} datasets")
        if have == len(wide):
            rows += compare(wide.stack().rename("roc_auc").to_frame(),
                            ["RaFFLE_FP", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg"],
                            "RaFFLE_FP", {"roc_auc": True}, "D_benchmark86")
    out = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "R39_improvements.csv"
    out.round(5).to_csv(path, index=False)
    per.round(5).to_csv(TABLES / "R39b_improvements_per_dataset.csv")
    print(out[["analysis", "metric", "focus", "vs", "mean_focus", "mean_other", "wins", "ties",
               "losses", "holm_p"]].round(4).to_string(index=False))
    print("Saved:", path)



def figures():
    """CD diagrams (Nemenyi 0.05) for ROC-AUC and log loss (A) and MCC (B)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.classification.analyze_main_v3 import FIGS, Q_05, cd_diagram
    per = pd.read_csv(TABLES / "R39b_improvements_per_dataset.csv").set_index(["dataset", "model"])
    panels = [("roc_auc", True, ["RaFFLE_FP", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg"],
               "ROC-AUC, 5-fold CV"),
              ("log_loss", False, ["RaFFLE_FP", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg"],
               "Log loss, 5-fold CV"),
              ("mcc", True, ["RaFFLE_FP_thr", "RaFFLE_F_thr", "RandomForest_thr", "XGBoost_thr",
                             "LogReg_thr"], "MCC, tuned thresholds, 5-fold CV")]
    FIGS.mkdir(parents=True, exist_ok=True)
    for metric, higher, models, title in panels:
        wide = per[metric].unstack()[models].dropna()
        vals = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0), index=models)
        n, k = wide.shape
        cd = Q_05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
        fig = cd_diagram(ranks, cd, n, title)
        path = FIGS / f"fig_improve_cd_{metric}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print("Saved:", path, f"CD = {cd:.3f}")


if __name__ == "__main__":
    main()
    figures()
