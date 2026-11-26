"""Extra metrics for the 31-dataset main study from saved out-of-fold predictions.

From the 5-fold CV predictions (cv__<model>_pred.csv), per fold:
PR-AUC (average precision, class 1), balanced accuracy and Matthews
correlation (threshold 0.5), Brier score. Mean over folds per dataset, then
mean rank, Friedman p and Wilcoxon-Holm of RaFFLE_F vs each model.

    python -m experiments.classification.extra_metrics_v3
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, matthews_corrcoef)

from experiments.classification.analyze_main_v3 import MODELS, holm
from experiments.classification.run_main_v2 import STUDIES

ROOT = STUDIES["v3"]["out"]
TABLE = pathlib.Path("report_tables/v2/R38_main_v3_extra_metrics.csv")
METRICS = {"pr_auc": True, "balanced_accuracy": True, "mcc": True, "brier": False}


def main():
    rows = []
    for d in STUDIES["v3"]["datasets"]:
        for m in MODELS:
            pr = pd.read_csv(ROOT / d / f"cv__{m}_pred.csv")
            for fold, g in pr.groupby("fold"):
                pred = (g.p >= 0.5).astype(int)
                rows.append({"dataset": d, "model": m, "fold": fold,
                             "pr_auc": average_precision_score(g.y, g.p),
                             "balanced_accuracy": balanced_accuracy_score(g.y, pred),
                             "mcc": matthews_corrcoef(g.y, pred),
                             "brier": brier_score_loss(g.y, g.p)})
    per = pd.DataFrame(rows).groupby(["dataset", "model"]).mean(numeric_only=True)
    out = []
    for metric, higher in METRICS.items():
        wide = per[metric].unstack()[MODELS]
        vals = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0), index=MODELS)
        fp = friedmanchisquare(*[wide[m] for m in MODELS]).pvalue
        others = [m for m in MODELS if m != "RaFFLE_F"]
        p, wtl = [], []
        for m in others:
            diff = (wide.RaFFLE_F - wide[m]) * (1 if higher else -1)
            p.append(wilcoxon(diff).pvalue)
            wtl.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
        for m, ph, (w, t, l) in zip(others, holm(np.array(p)), wtl):
            out.append({"metric": metric, "vs": m, "rank_raffle_f": ranks.RaFFLE_F,
                        "rank_other": ranks[m], "mean_raffle_f": wide.RaFFLE_F.mean(),
                        "mean_other": wide[m].mean(), "wins": w, "ties": t, "losses": l,
                        "holm_p": ph, "friedman_p": fp})
        print(f"\n{metric}: mean rank", ranks.round(2).sort_values().to_dict())
    res = pd.DataFrame(out)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    res.round(5).to_csv(TABLE, index=False)
    print(res[["metric", "vs", "mean_raffle_f", "mean_other", "wins", "ties", "losses",
               "holm_p"]].round(4).to_string(index=False))
    print("Saved:", TABLE)


if __name__ == "__main__":
    main()
