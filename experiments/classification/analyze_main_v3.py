"""Statistics and comparison figures for the enlarged main study (v3).

1. Re-derives the dataset list from the pre-registered rule and checks it
   equals run_main_v2.DATASETS_V3 (real-world, >= 500 rows, >= 134
   minority rows, from the 86-dataset benchmark pool).
2. For 5-fold CV (and the 80/20 hold-out) results: mean rank per model,
   Friedman test, Nemenyi critical difference (Demsar 2006), and
   Wilcoxon signed-rank tests of RaFFLE_F against every other model with
   Holm correction; wins/ties/losses per dataset.
3. Figures: critical-difference diagram (ROC-AUC, CV) and per-dataset
   ROC-AUC of RaFFLE_F against Random Forest and XGBoost.

The majority-class baseline is left out of the tests (it is constant).

    python -m experiments.classification.analyze_main_v3
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from experiments.classification.run_main_v2 import STUDIES

MODELS = ["RaFFLE_F", "RaFFLE", "RandomForest", "XGBoost", "LogReg", "PILOT", "DecisionTree"]
# Two-tailed Nemenyi critical values q_0.05 by number of models (Demsar 2006, Table 5a).
Q_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
        10: 3.164}
METRICS = {"roc_auc": True, "accuracy": True, "macro_f1": True, "f1_positive": True,
           "log_loss": False}  # True = higher is better
TABLES = pathlib.Path("report_tables/v2")
FIGS = pathlib.Path("report_figures/v2")


def select_main_v3():
    from experiments.classification.run_benchmark_v2 import (
        ARTIFICIAL, ARTIFICIAL_PREFIXES, datasets, load)
    chosen = []
    for name in datasets():
        if name.startswith(ARTIFICIAL_PREFIXES) or name in ARTIFICIAL:
            continue
        _, y = load(name)
        minority_rows = min(int(y.sum()), int(len(y) - y.sum()))
        if len(y) >= 500 and minority_rows >= 134:
            chosen.append(name)
    return chosen


def load_results(study, protocol):
    root = STUDIES[study]["out"]
    frames = [pd.read_csv(f) for f in root.glob(f"*/{protocol}__*.csv")
              if not f.stem.endswith(("_pred", "_curve"))]
    df = pd.concat(frames, ignore_index=True)
    return df[df.model.isin(MODELS)]


def holm(pvalues):
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def statistics(df, protocol):
    rows = []
    ranks_out = {}
    for metric, higher in METRICS.items():
        wide = df.groupby(["dataset", "model"])[metric].mean().unstack()[MODELS].dropna()
        values = wide.to_numpy() if higher else -wide.to_numpy()
        ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, values)
        mean_rank = pd.Series(ranks.mean(axis=0), index=MODELS)
        ranks_out[metric] = mean_rank
        n, k = wide.shape
        friedman_p = friedmanchisquare(*[wide[m] for m in MODELS]).pvalue
        cd = Q_05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
        others = [m for m in MODELS if m != "RaFFLE_F"]
        p_raw, wtl = [], []
        for m in others:
            d = wide["RaFFLE_F"] - wide[m]
            d = d if higher else -d
            p_raw.append(wilcoxon(d).pvalue if np.count_nonzero(d) else 1.0)
            wtl.append(((d > 0).sum(), (d == 0).sum(), (d < 0).sum()))
        p_holm = holm(np.array(p_raw))
        for m, p, ph, (w, t, l) in zip(others, p_raw, p_holm, wtl):
            rows.append({"protocol": protocol, "metric": metric, "n_datasets": n,
                         "friedman_p": friedman_p, "nemenyi_cd": cd,
                         "rank_raffle_f": mean_rank["RaFFLE_F"], "vs": m,
                         "rank_other": mean_rank[m],
                         "rank_gap_exceeds_cd": abs(mean_rank[m] - mean_rank["RaFFLE_F"]) > cd,
                         "mean_raffle_f": wide["RaFFLE_F"].mean(), "mean_other": wide[m].mean(),
                         "wins": w, "ties": t, "losses": l,
                         "wilcoxon_p": p, "holm_p": ph})
    return pd.DataFrame(rows), ranks_out


def cd_diagram(mean_rank, cd, n, title):
    order = mean_rank.sort_values()
    k = len(order)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * k + 1.4))
    ax.set_xlim(-1.9, k + 2.9)
    ax.set_ylim(-0.6 - 0.55 * ((k + 1) // 2 - 1) - 0.4, 1.6)
    ax.axis("off")
    ax.hlines(0, 1, k, color="black", lw=0.8)
    for r in range(1, k + 1):
        ax.vlines(r, 0, 0.12, color="black", lw=0.8)
        ax.text(r, 0.25, str(r), ha="center", fontsize=8)
    ax.hlines(1.1, 1, 1 + cd, color="black", lw=1.2)
    ax.text(1 + cd / 2, 1.25, f"CD = {cd:.2f}", ha="center", fontsize=8)
    half = (k + 1) // 2
    for i, (name, rank) in enumerate(order.items()):
        left = i < half
        level = i if left else k - 1 - i
        y = -0.6 - 0.55 * level
        x_end = 0.9 if left else k + 0.1
        ax.plot([rank, rank, x_end], [0, y, y], color="#333333", lw=0.7)
        ax.text(x_end - 0.05 if left else x_end + 0.05, y, f"{name} ({rank:.2f})",
                ha="right" if left else "left", va="center", fontsize=8)
    # groups of models whose ranks are within CD of each other (maximal runs)
    ranks = order.to_numpy()
    groups, start = [], 0
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (a, b) in enumerate(groups):
        y = -0.15 - 0.12 * g
        ax.hlines(y, ranks[a] - 0.03, ranks[b] + 0.03, color="#0072B2", lw=2.4)
    ax.set_title(f"{title} (N = {n} datasets; bars join models not significantly "
                 "different, Nemenyi 0.05)", fontsize=8)
    fig.tight_layout()
    return fig


def scatter(df):
    wide = df.groupby(["dataset", "model"]).roc_auc.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, other, colour in ((axes[0], "RandomForest", "#E69F00"), (axes[1], "XGBoost", "#009E73")):
        x, y = wide[other], wide["RaFFLE_F"]
        lo = min(x.min(), y.min()) - 0.02
        ax.plot([lo, 1], [lo, 1], color="#999999", lw=0.8, ls="--")
        ax.scatter(x, y, s=16, color=colour, edgecolor="black", linewidth=0.3)
        wins = int((y > x).sum()); losses = int((y < x).sum())
        ax.set_xlabel(f"{other} ROC-AUC", fontsize=9)
        ax.set_title(f"RaFFLE_F above the line on {wins}, below on {losses}", fontsize=8)
        ax.set_xlim(lo, 1.005); ax.set_ylim(lo, 1.005)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("RaFFLE_F ROC-AUC", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="v3")
    a = ap.parse_args()
    if a.study == "v3":
        chosen = select_main_v3()
        same = sorted(chosen) == sorted(STUDIES["v3"]["datasets"])
        print(f"selection rule gives {len(chosen)} datasets; matches DATASETS_V3: {same}")
    tables = []
    for protocol in ("cv", "holdout"):
        df = load_results(a.study, protocol)
        stats, ranks = statistics(df, protocol)
        tables.append(stats)
        print(f"\n{protocol}: mean ranks (lower is better)")
        print(pd.DataFrame(ranks).round(2).to_string())
        if protocol == "cv":
            auc = stats[stats.metric == "roc_auc"]
            fig = cd_diagram(ranks["roc_auc"], auc.nemenyi_cd.iloc[0], auc.n_datasets.iloc[0],
                             "ROC-AUC, 5-fold CV")
            FIGS.mkdir(parents=True, exist_ok=True)
            fig.savefig(FIGS / f"fig_main_{a.study}_cd_auc.png", dpi=300)
            plt.close(fig)
            fig = scatter(df)
            fig.savefig(FIGS / f"fig_main_{a.study}_auc_scatter.png", dpi=300)
            plt.close(fig)
    out = pd.concat(tables, ignore_index=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"R36_main_{a.study}_stats.csv"
    out.round(5).to_csv(path, index=False)
    show = out[out.metric.isin(["roc_auc", "log_loss", "macro_f1"])]
    print("\nRaFFLE_F vs others (Wilcoxon, Holm-corrected):")
    print(show[["protocol", "metric", "vs", "rank_raffle_f", "rank_other", "wins", "ties",
                "losses", "holm_p", "rank_gap_exceeds_cd", "friedman_p", "nemenyi_cd"]]
          .round(4).to_string(index=False))
    print("Saved:", path)


if __name__ == "__main__":
    main()
