"""Dot-and-whisker version of Fig. 4 (5-fold CV F1, mean ± sd), zoomed y-axis.

Run from the repository root:  python -X utf8 make_f1_dotplot.py
Reads report_tables/R4_cv_comparison.csv, writes report_figures/fig_f1_cv_dotplot.png
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAB = pathlib.Path("report_tables/R4_cv_comparison.csv")
OUT = pathlib.Path("report_figures/fig_f1_cv_dotplot.png")
DATASETS = ["synthetic_linear", "synthetic_moons", "breast_cancer", "banknote",
            "ionosphere", "pima", "spambase"]
LABELS = ["synthetic\nlinear", "synthetic\nmoons", "breast\ncancer", "banknote",
          "ionosphere", "pima", "spambase"]
MODELS = ["LogReg", "DecisionTree", "RandomForest", "PILOT", "RaFFLE"]
COLORS = {"LogReg": "#2a78d6", "DecisionTree": "#eb6834", "RandomForest": "#1baf7a",
          "PILOT": "#eda100", "RaFFLE": "#e87ba4"}
MARKERS = {"LogReg": "o", "DecisionTree": "s", "RandomForest": "^", "PILOT": "D", "RaFFLE": "*"}

df = pd.read_csv(TAB)
split = df["f1_positive"].str.split("±", expand=True).astype(float)
df["mean"], df["sd"] = split[0], split[1]

fig, ax = plt.subplots(figsize=(10, 4.2))
offsets = np.linspace(-0.28, 0.28, len(MODELS))
for k, model in enumerate(MODELS):
    sub = df[df.model == model].set_index("dataset").reindex(DATASETS)
    x = np.arange(len(DATASETS)) + offsets[k]
    big = model == "RaFFLE"
    ax.errorbar(x, sub["mean"], yerr=sub["sd"], fmt=MARKERS[model], color=COLORS[model],
                markersize=11 if big else 6, capsize=3, elinewidth=1.2,
                markeredgecolor="black" if big else COLORS[model], markeredgewidth=0.6,
                label=model, zorder=3 if big else 2)
for i in range(len(DATASETS) - 1):
    ax.axvline(i + 0.5, color="#e5e5e5", linewidth=1, zorder=0)
ax.set_xticks(range(len(DATASETS)))
ax.set_xticklabels(LABELS)
ax.set_xlim(-0.5, len(DATASETS) - 0.5)
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("F1 (positive class), 5-fold CV")
ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=300)
print("Saved", OUT)
