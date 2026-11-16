"""Tables and figure for the supplementary PMLB benchmark (43 binary datasets).

Run from the repository root after run_pmlb_benchmark.py has finished:
    python -X utf8 -m experiments.classification.make_pmlb_report
Writes report_tables/R19_pmlb_summary.csv, R19b_pmlb_by_feature_type.csv,
R19c_pmlb_per_dataset.csv and report_figures/fig_pmlb_relative_auc.png.
"""

import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = pathlib.Path("experiments/classification/results/pmlb")
TAB = pathlib.Path("report_tables")
FIG = pathlib.Path("report_figures")
MODELS = ["LogReg", "DecisionTree", "RandomForest", "PILOT", "RaFFLE"]
COLORS = {"LogReg": "#2a78d6", "DecisionTree": "#eb6834", "RandomForest": "#1baf7a",
          "PILOT": "#eda100", "RaFFLE": "#e87ba4"}
METRICS = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1_positive": "F1 (positive)"}


def feature_types():
    """'continuous' if at least half of a dataset's features are continuous (PMLB metadata)."""
    import pmlb
    path = pathlib.Path(pmlb.__file__).with_name("all_summary_stats.tsv")
    with open(path, newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return {r["dataset"]: ("continuous" if int(r["n_continuous_features"]) * 2 >= int(r["n_features"])
                               else "discrete") for r in rows}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values."""
    p = pd.Series(pvalues).dropna().sort_values()
    m, running, adjusted = len(p), 0.0, {}
    for i, (name, value) in enumerate(p.items()):
        running = max(running, min(1.0, (m - i) * value))
        adjusted[name] = running
    return pd.Series(adjusted)


def summary(means, metric):
    table = means[metric].unstack()[MODELS]
    relative = table.div(table.max(axis=1), axis=0)
    ranks = table.rank(axis=1, ascending=False)
    out = pd.DataFrame({
        "relative_mean": relative.mean(), "relative_std": relative.std(),
        "mean_rank": ranks.mean(), "wins_or_ties": (ranks == 1).sum(),
    })
    raw = {}
    for other in MODELS:
        if other == "RaFFLE":
            continue
        diff = table["RaFFLE"] - table[other]
        raw[other] = wilcoxon(diff[diff != 0]).pvalue if (diff != 0).any() else np.nan
        out.loc[other, "raffle_wins"] = int((diff > 0).sum())
        out.loc[other, "raffle_losses"] = int((diff < 0).sum())
    out["wilcoxon_p"] = pd.Series(raw)
    out["holm_p"] = holm(raw)
    out.insert(0, "metric", METRICS[metric])
    return out.round(4), relative


def main():
    files = sorted(RES.glob("*_cv.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.model != "Majority"]
    means = df.groupby(["dataset", "model"])[list(METRICS) + ["recall", "fit_seconds"]].mean()
    kinds = feature_types()
    TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

    parts, rel_auc = [], None
    for metric in METRICS:
        s, rel = summary(means, metric)
        parts.append(s)
        if metric == "roc_auc":
            rel_auc = rel
    total = pd.concat(parts)
    total.to_csv(TAB / "R19_pmlb_summary.csv")
    print(f"{df.dataset.nunique()} datasets\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(total.to_string(), "\n")

    rel_auc["type"] = rel_auc.index.map(kinds)
    by_type = rel_auc.groupby("type")[MODELS].agg(["mean", "count"]).round(3)
    by_type.to_csv(TAB / "R19b_pmlb_by_feature_type.csv")
    print("Relative ROC-AUC by feature type:\n", rel_auc.groupby("type")[MODELS].mean().round(3),
          "\n", rel_auc.type.value_counts().to_string(), "\n")

    per = means.unstack()
    per.columns = [f"{m}_{k}" for k, m in per.columns]
    per["type"] = per.index.map(kinds)
    per.round(4).to_csv(TAB / "R19c_pmlb_per_dataset.csv")
    fit = df.groupby("model").fit_seconds.median()
    print("Median fit seconds:", fit.round(3).to_dict(),
          f"| RaFFLE / RF = {fit['RaFFLE'] / fit['RandomForest']:.0f}x")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, kind in zip(axes, ["continuous", "discrete"]):
        sub = rel_auc[rel_auc.type == kind]
        box = ax.boxplot([sub[m] for m in MODELS], patch_artist=True, widths=0.6,
                         medianprops={"color": "black"})
        for patch, m in zip(box["boxes"], MODELS):
            patch.set_facecolor(COLORS[m])
        ax.set_xticks(range(1, len(MODELS) + 1))
        ax.set_xticklabels(MODELS, rotation=20)
        ax.set_title(f"mostly {kind} features ({len(sub)} datasets)")
        ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("relative ROC-AUC (1 = best)")
    fig.tight_layout()
    out = FIG / "fig_pmlb_relative_auc.png"
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
