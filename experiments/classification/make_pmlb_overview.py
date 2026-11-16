"""Overall PMLB figure: mean relative scores (95% bootstrap CI) and RaFFLE's
win/tie/loss record against each model on ROC-AUC (43 binary datasets).

Run from the repository root:
    python -X utf8 -m experiments.classification.make_pmlb_overview
Writes report_figures/fig_pmlb_overview.png
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = pathlib.Path("experiments/classification/results/pmlb")
OUT = pathlib.Path("report_figures/fig_pmlb_overview.png")
MODELS = ["RandomForest", "RaFFLE", "DecisionTree", "LogReg", "PILOT"]
COLORS = {"LogReg": "#2a78d6", "DecisionTree": "#eb6834", "RandomForest": "#1baf7a",
          "PILOT": "#eda100", "RaFFLE": "#e87ba4"}
MARKERS = {"LogReg": "o", "DecisionTree": "s", "RandomForest": "^", "PILOT": "D", "RaFFLE": "*"}
METRICS = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1_positive": "F1 (positive)"}
WIN, TIE, LOSS = "#1baf7a", "#c8c8c8", "#d0453a"


def holm(p):
    p = pd.Series(p).sort_values()
    out, running = {}, 0.0
    for i, (k, v) in enumerate(p.items()):
        running = max(running, min(1.0, (len(p) - i) * v))
        out[k] = running
    return out


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("*_cv.csv"))], ignore_index=True)
    df = df[df.model != "Majority"]
    means = df.groupby(["dataset", "model"])[list(METRICS)].mean()
    n = means.index.get_level_values(0).nunique()
    rng = np.random.default_rng(0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})

    # Panel A: mean relative score per metric, 95% bootstrap CI over datasets
    offsets = np.linspace(-0.3, 0.3, len(MODELS))
    for j, metric in enumerate(METRICS):
        table = means[metric].unstack()[MODELS]
        rel = table.div(table.max(axis=1), axis=0)          # 1 = best on that dataset
        for k, model in enumerate(MODELS):
            values = rel[model].dropna().to_numpy()
            boots = [rng.choice(values, values.size).mean() for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            m = values.mean()
            big = model == "RaFFLE"
            ax1.errorbar(j + offsets[k], m, yerr=[[m - lo], [hi - m]], fmt=MARKERS[model],
                         color=COLORS[model], markersize=11 if big else 6, capsize=3,
                         markeredgecolor="black" if big else COLORS[model], markeredgewidth=0.6,
                         label=model if j == 0 else None, zorder=3 if big else 2)
    ax1.set_xticks(range(len(METRICS)))
    ax1.set_xticklabels(METRICS.values())
    ax1.set_ylabel("mean relative score (1 = best per dataset)")
    ax1.set_title(f"(a) Average over {n} datasets, 95% CI", fontsize=11)
    for i in range(len(METRICS) - 1):
        ax1.axvline(i + 0.5, color="#e5e5e5", linewidth=1, zorder=0)
    ax1.legend(ncol=3, fontsize=8, loc="lower left", frameon=False)

    # Panel B: RaFFLE win / tie / loss vs each model on ROC-AUC, Holm-adjusted p
    auc = means["roc_auc"].unstack()
    others = [m for m in ["RandomForest", "LogReg", "DecisionTree", "PILOT"]]
    rows, pvals = [], {}
    for other in others:
        diff = auc["RaFFLE"] - auc[other]
        rows.append(((diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()))
        nz = diff[diff != 0]
        pvals[other] = wilcoxon(nz).pvalue
    adj = holm(pvals)
    y = np.arange(len(others))[::-1]
    for yi, other, (w, t, l) in zip(y, others, rows):
        ax2.barh(yi, w, color=WIN, height=0.6)
        ax2.barh(yi, t, left=w, color=TIE, height=0.6)
        ax2.barh(yi, l, left=w + t, color=LOSS, height=0.6)
        ax2.text(w / 2, yi, str(w), ha="center", va="center", color="white", fontsize=9, weight="bold")
        ax2.text(w + t + l / 2, yi, str(l), ha="center", va="center", color="white", fontsize=9, weight="bold")
        ax2.text(n + 0.8, yi, f"p = {adj[other]:.3f}", va="center", fontsize=9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"vs {o}" for o in others])
    ax2.set_xlim(0, n + 9)
    ax2.set_xlabel("number of datasets (ROC-AUC)")
    ax2.set_title("(b) RaFFLE wins / ties / losses, Holm-adjusted p", fontsize=11)
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=WIN, label="RaFFLE better"), Patch(color=TIE, label="tie"),
                        Patch(color=LOSS, label="RaFFLE worse")],
               ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.18), frameon=False)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print("Saved", OUT)
    print("Wins/ties/losses on ROC-AUC:", dict(zip(others, rows)))
    print("Holm-adjusted p:", {k: round(v, 4) for k, v in adj.items()})


if __name__ == "__main__":
    main()
