"""Analysis of the tuning round (run_tuning_v3.py); 31 datasets, 5-fold CV.

Per outer fold and model family:
  * default = the family's untuned setting (RaFFLE default = RaFFLE_FP);
  * tuned   = the grid setting with the lowest validation log loss
              (out-of-bag for RaFFLE/RF, inner 3-fold CV for XGBoost/LogReg).
For each of F1 (positive class), MCC, balanced accuracy and accuracy, the
decision threshold is the grid value 0.05..0.95 (step 0.01) that maximises
THAT metric on the validation predictions ("matched" threshold); it is then
applied to the test fold. Threshold-free metrics (ROC-AUC, PR-AUC, log loss,
Brier) do not depend on it. Values are averaged over folds per dataset.

Tables (report_tables/v2):
  R42   statistics: (A) tuned vs default within each family, (B) the four
        default models and (C) the four tuned models compared with matched
        thresholds, (D) threshold rule for RaFFLE_FP and RaFFLE_tuned:
        matched threshold vs F1 threshold vs 0.5;
  R42b  per-dataset values;  R42c  how often each setting was chosen.
Mean ranks, Friedman test, Wilcoxon signed-rank with Holm correction.

    python -m experiments.classification.analyze_tuning_v3
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.classification.analyze_main_v3 import holm
from experiments.classification.run_tuning_v3 import DATASETS, DEFAULTS, GRIDS, OUT, config_name

TABLES = pathlib.Path("report_tables/v2")
GRID_T = np.round(np.arange(0.05, 0.951, 0.01), 2)
DECISION = ("f1", "mcc", "balanced_accuracy", "accuracy")
NAMES = {"RaFFLE": "RaFFLE_FP", "RandomForest": "RandomForest", "XGBoost": "XGBoost",
         "LogReg": "LogReg"}


def confusion(y, p, thresholds):
    """TP, FP, TN, FN for each threshold (prediction = p >= t)."""
    pred = p[None, :] >= np.asarray(thresholds)[:, None]
    pos = (y == 1)[None, :]
    tp = (pred & pos).sum(1); fp = (pred & ~pos).sum(1)
    fn = (~pred & pos).sum(1); tn = (~pred & ~pos).sum(1)
    return tp.astype(float), fp.astype(float), tn.astype(float), fn.astype(float)


def decision_scores(tp, fp, tn, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        tpr = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        tnr = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / denom, 0.0)
    acc = (tp + tn) / (tp + fp + tn + fn)
    return {"f1": f1, "mcc": mcc, "balanced_accuracy": (tpr + tnr) / 2, "accuracy": acc}


def log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fold_values(val, test):
    """All test metrics for one fitted setting on one outer fold."""
    vy, vp = val.y.to_numpy(), val.p.to_numpy()
    ok = np.isfinite(vp)
    vy, vp = vy[ok], vp[ok]
    ty, tp_ = test.y.to_numpy(), test.p.to_numpy()
    out = {"val_log_loss": log_loss(vy, vp), "roc_auc": roc_auc_score(ty, tp_),
           "pr_auc": average_precision_score(ty, tp_), "log_loss": log_loss(ty, tp_),
           "brier": float(np.mean((tp_ - ty) ** 2))}
    val_scores = decision_scores(*confusion(vy, vp, GRID_T))
    chosen = {m: float(GRID_T[int(np.argmax(val_scores[m]))]) for m in DECISION}
    # 0.5 uses arg-max of the two class probabilities, as in the main study (p > 0.5)
    at_half = decision_scores(*confusion(ty, tp_, [0.5 + 1e-12]))
    for m in DECISION:
        out[f"{m}@0.5"] = float(at_half[m][0])
        out[f"thr_{m}"] = chosen[m]
    for rule in DECISION:  # every metric under every threshold rule
        s = decision_scores(*confusion(ty, tp_, [chosen[rule]]))
        for m in DECISION:
            out[f"{m}@{rule}"] = float(s[m][0])
    return out


def collect():
    rows, picks = [], []
    for d in DATASETS:
        for family, grid in GRIDS.items():
            files = {config_name(c): OUT / d / f"{family}__{config_name(c)}_pred.csv.gz"
                     for c in grid}
            if not all(f.exists() for f in files.values()):
                continue
            per_cfg = {}
            for name, f in files.items():
                pred = pd.read_csv(f)
                per_cfg[name] = {fold: fold_values(g[g.part == "val"], g[g.part == "test"])
                                 for fold, g in pred.groupby("fold")}
            default = config_name(DEFAULTS[family])
            for fold in per_cfg[default]:
                best = min(per_cfg, key=lambda n: per_cfg[n][fold]["val_log_loss"])
                picks.append({"dataset": d, "family": family, "fold": fold, "config": best})
                for model, name in ((NAMES[family], default), (f"{family}_tuned", best)):
                    rows.append({"dataset": d, "model": model, "fold": fold, "config": name,
                                 **per_cfg[name][fold]})
    return pd.DataFrame(rows), pd.DataFrame(picks)


def compare(per, models, focus, metrics, label):
    out = []
    for col, higher in metrics.items():
        wide = per[col].unstack()
        if not set(models) <= set(wide.columns):
            continue
        wide = wide[models].dropna()
        vals = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0), index=models)
        fp = friedmanchisquare(*[wide[m] for m in models]).pvalue if len(models) > 2 else np.nan
        others = [m for m in models if m != focus]
        p, wtl = [], []
        for m in others:
            diff = (wide[focus] - wide[m]) * (1 if higher else -1)
            p.append(wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0)
            wtl.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
        for m, ph, (w, t, l) in zip(others, holm(np.array(p)), wtl):
            out.append({"analysis": label, "metric": col, "focus": focus, "vs": m,
                        "n_datasets": len(wide), "mean_focus": wide[focus].mean(),
                        "mean_other": wide[m].mean(), "rank_focus": ranks[focus],
                        "rank_other": ranks[m], "wins": w, "ties": t, "losses": l,
                        "holm_p": ph, "friedman_p": fp})
        print(f"[{label}] {col}: mean rank", ranks.round(2).sort_values().to_dict())
    return out


def main():
    folds, picks = collect()
    per = folds.groupby(["dataset", "model"]).mean(numeric_only=True)
    print(f"{per.index.get_level_values(0).nunique()} datasets, models:",
          sorted(per.index.get_level_values(1).unique()))
    prob = {"roc_auc": True, "pr_auc": True, "log_loss": False, "brier": False}
    matched = {f"{m}@{m}": True for m in DECISION}
    rows = []
    # A. does tuning help each family? (Holm over the metrics within a family)
    for family in GRIDS:
        base, tuned = NAMES[family], f"{family}_tuned"
        if (tuned not in per.index.get_level_values(1)):
            continue
        part = []
        for col, higher in {**prob, **matched}.items():
            wide = per[col].unstack()[[tuned, base]].dropna()
            diff = (wide[tuned] - wide[base]) * (1 if higher else -1)
            part.append({"analysis": "A_tuned_vs_default", "metric": col, "focus": tuned,
                         "vs": base, "n_datasets": len(wide), "mean_focus": wide[tuned].mean(),
                         "mean_other": wide[base].mean(), "wins": (diff > 0).sum(),
                         "ties": (diff == 0).sum(), "losses": (diff < 0).sum(),
                         "raw_p": wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0})
        adj = holm(np.array([r["raw_p"] for r in part]))
        for r, a in zip(part, adj):
            r["holm_p"] = a
        rows += part
    defaults = [NAMES[f] for f in GRIDS]
    tuned = [f"{f}_tuned" for f in GRIDS]
    rows += compare(per, defaults, "RaFFLE_FP", {**prob, **matched}, "B_default_models")
    rows += compare(per, tuned, "RaFFLE_tuned", {**prob, **matched}, "C_tuned_models")
    # D. threshold rule for the RaFFLE models: matched vs F1-threshold vs 0.5
    # (Holm over the 12 tests of D)
    d_rows = []
    for model in ("RaFFLE_FP", "RaFFLE_tuned"):
        for m in ("mcc", "balanced_accuracy", "accuracy"):
            for other in (f"{m}@f1", f"{m}@0.5"):
                x = per.xs(model, level=1)
                diff = x[f"{m}@{m}"] - x[other]
                d_rows.append({"analysis": "D_threshold_rule", "metric": m,
                               "focus": f"{model} {m}@{m}", "vs": f"{model} {other}",
                               "n_datasets": len(x), "mean_focus": x[f"{m}@{m}"].mean(),
                               "mean_other": x[other].mean(), "wins": (diff > 0).sum(),
                               "ties": (diff == 0).sum(), "losses": (diff < 0).sum(),
                               "raw_p": wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0})
    for r, a in zip(d_rows, holm(np.array([r["raw_p"] for r in d_rows]))):
        r["holm_p"] = a
    rows += d_rows
    out = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(TABLES / "R42_tuning.csv", index=False)
    per.round(5).to_csv(TABLES / "R42b_tuning_per_dataset.csv")
    freq = picks.groupby(["family", "config"]).size().rename("n_folds").reset_index()
    freq["share"] = freq.n_folds / freq.groupby("family").n_folds.transform("sum")
    freq.round(3).to_csv(TABLES / "R42c_tuning_chosen_settings.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["analysis", "metric", "focus", "vs", "mean_focus", "mean_other", "wins", "ties",
               "losses", "holm_p"]].round(4).to_string(index=False))
    print("\nchosen settings:\n", freq.round(3).to_string(index=False))
    fit = pd.concat([pd.read_csv(f) for f in OUT.glob("*/*.csv")])
    print("\ntotal seconds per family (all settings): fit",
          fit.groupby("family").fit_seconds.sum().round().to_dict(), "validation",
          fit.groupby("family").validation_seconds.sum().round().to_dict())
    print("Saved:", TABLES / "R42_tuning.csv")



def figures():
    """CD diagrams (Nemenyi 0.05) of the four tuned models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.classification.analyze_main_v3 import FIGS, Q_05, cd_diagram
    per = pd.read_csv(TABLES / "R42b_tuning_per_dataset.csv").set_index(["dataset", "model"])
    models = [f"{f}_tuned" for f in GRIDS]
    panels = [("roc_auc", True, "ROC-AUC, tuned models, 5-fold CV"),
              ("log_loss", False, "Log loss, tuned models, 5-fold CV"),
              ("mcc@mcc", True, "MCC (MCC-matched threshold), tuned models, 5-fold CV"),
              ("balanced_accuracy@balanced_accuracy", True,
               "Balanced accuracy (matched threshold), tuned models, 5-fold CV")]
    FIGS.mkdir(parents=True, exist_ok=True)
    for col, higher, title in panels:
        wide = per[col].unstack()[models].dropna()
        vals = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0), index=models)
        n, k = wide.shape
        cd = Q_05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
        fig = cd_diagram(ranks, cd, n, title)
        path = FIGS / f"fig_tuning_cd_{col.split('@')[0]}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print("Saved:", path, f"CD = {cd:.3f}")


if __name__ == "__main__":
    main()
    figures()
