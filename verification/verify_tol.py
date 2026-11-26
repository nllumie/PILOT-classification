"""Independent recomputation of T03, T04, T05, T10, T11, T12 from the raw run files.

Written from scratch: no project code is imported. Metrics use sklearn.metrics directly
(not the vectorised confusion-count code of the notebook); ranks, Friedman, Wilcoxon
(normal approximation) and Holm are implemented by hand.
"""
import glob
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

ROOT = pathlib.Path(sys.argv[1])
RES = ROOT / "experiments/classification/results"
TAB = ROOT / "report_tables/final"
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)

# ---------------------------------------------------------------- statistics (by hand)
TOL = 1e-12   # tie rule: |a - b| <= TOL counts as equal (same rule as the notebook, coded separately)
def avg_rank(values):
    """Average ranks, 1 = largest value."""
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty(len(values))
    sv = values[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and abs(sv[j + 1] - sv[j]) <= TOL:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def friedman(mat):
    """mat: N x k, higher = better. Returns p with tie correction (as in Friedman 1937)."""
    n, k = mat.shape
    R = np.array([avg_rank(r) for r in mat])
    rj = R.sum(0)
    ties = 0.0
    for row in R:                          # tie groups taken from the tolerance ranks
        _, c = np.unique(row, return_counts=True)
        ties += (c ** 3 - c).sum()
    stat = (12.0 / (n * k * (k + 1)) * (rj ** 2).sum() - 3 * n * (k + 1))
    stat /= 1 - ties / (n * k * (k * k - 1))
    return float(chi2.sf(stat, k - 1)), R.mean(0)


def wilcoxon_approx(d):
    d = np.asarray(d, float)
    d = d[np.abs(d) > TOL]
    n = len(d)
    if n == 0:
        return 1.0
    a = np.abs(d)
    r = avg_rank(-a)                       # ascending ranks of |d| (1 = smallest)
    tplus = r[d > 0].sum()
    _, c = np.unique(r, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (c ** 3 - c).sum() / 48.0
    z = (tplus - n * (n + 1) / 4.0) / math.sqrt(var)
    return float(2 * norm.sf(abs(z)))


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        out[idx] = run
    return out


def compare(wide, models, focus, higher):
    """Rows like the notebook's compare(): ranks, W/T/L, Holm p, Friedman p."""
    wide = wide[models].dropna()
    sign = 1 if higher else -1
    fp, mean_ranks = friedman(sign * wide.to_numpy())
    ranks = dict(zip(models, mean_ranks))
    others = [m for m in models if m != focus]
    diffs = [sign * (wide[focus] - wide[m]) for m in others]
    ph = holm([wilcoxon_approx(d) for d in diffs])
    return [{"vs": m, "rank_focus": ranks[focus], "rank_other": ranks[m],
             "W/T/L": f"{(d > TOL).sum()}/{(d.abs() <= TOL).sum()}/{(d < -TOL).sum()}",
             "holm_p": p, "friedman_p": fp} for m, d, p in zip(others, diffs, ph)]


# ---------------------------------------------------------------- main study, CV
GRIDS = {
    "RaFFLE": [f"alpha-{a}_node_frac-{f}" for a in ("0.01", "0.5", "1.0") for f in ("0.7", "1.0")],
    "RandomForest": [f"max_features-{f}_max_depth-{d}" for f in ("0.7", "1.0")
                     for d in ("6", "20", "None")] + ["max_features-sqrt_max_depth-None"],
    "XGBoost": [f"colsample_bynode-{c}_max_depth-{d}" for c in ("0.7", "1.0") for d in ("6", "20")],
    "LogReg": [f"C-{c}" for c in ("0.01", "0.1", "1.0", "10.0", "100.0")],
}
DEFAULT = {"RaFFLE": "alpha-0.5_node_frac-1.0", "RandomForest": "max_features-sqrt_max_depth-None",
           "XGBoost": "colsample_bynode-1.0_max_depth-6", "LogReg": "C-1.0"}
NAME = {"RaFFLE": ("RaFFLE-FP", "RaFFLE (tuned)"), "RandomForest": ("Random Forest", "Random Forest (tuned)"),
        "XGBoost": ("XGBoost", "XGBoost (tuned)"), "LogReg": ("LogReg", "LogReg (tuned)")}


def ll(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def best_t(y, p, fn):
    scores = [fn(y, (p >= t).astype(int)) for t in GRID]
    return float(GRID[int(np.argmax(scores))])


def fold_metrics(val, test):
    vy, vp = val.y.to_numpy(), val.p.to_numpy()
    ok = np.isfinite(vp); vy, vp = vy[ok], vp[ok]
    ty, tp = test.y.to_numpy(), test.p.to_numpy()
    t_f1 = best_t(vy, vp, lambda a, b: f1_score(a, b, zero_division=0))
    t_acc = best_t(vy, vp, accuracy_score)
    t_mcc = best_t(vy, vp, matthews_corrcoef)
    t_ba = best_t(vy, vp, balanced_accuracy_score)
    yf1 = (tp >= t_f1).astype(int)
    return {"val_ll": ll(vy, vp), "roc_auc": roc_auc_score(ty, tp), "pr_auc": average_precision_score(ty, tp),
            "log_loss": ll(ty, tp), "accuracy": accuracy_score(ty, (tp >= t_acc).astype(int)),
            "precision": precision_score(ty, yf1, zero_division=0), "recall": recall_score(ty, yf1),
            "f1": f1_score(ty, yf1), "mcc": matthews_corrcoef(ty, (tp >= t_mcc).astype(int)),
            "balanced_accuracy": balanced_accuracy_score(ty, (tp >= t_ba).astype(int))}


datasets = sorted(p.name for p in (RES / "tuning_v3").iterdir() if p.is_dir())
rows = []
for d in datasets:
    for fam, grid in GRIDS.items():
        cfg_metrics = {}
        for cfg in grid:
            pred = pd.read_csv(RES / "tuning_v3" / d / f"{fam}__{cfg}_pred.csv.gz")
            cfg_metrics[cfg] = {f: fold_metrics(g[g.part == "val"], g[g.part == "test"])
                                for f, g in pred.groupby("fold")}
        for fold in sorted(cfg_metrics[DEFAULT[fam]]):
            best = min(grid, key=lambda c: cfg_metrics[c][fold]["val_ll"])   # first minimum in grid order
            for name, cfg in zip(NAME[fam], (DEFAULT[fam], best)):
                rows.append({"dataset": d, "model": name, "fold": fold, **cfg_metrics[cfg][fold]})
cv = pd.DataFrame(rows)
per = cv.groupby(["dataset", "model"]).mean(numeric_only=True)
print(f"CV: {cv.dataset.nunique()} datasets, folds per (dataset, model):",
      cv.groupby(["dataset", "model"]).size().unique())

COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "balanced_accuracy", "pr_auc", "log_loss"]
my_t03 = per[COLS].groupby(level="model").mean()
t03 = pd.read_csv(TAB / "T03_main_cv_means.csv", index_col=0)
diff = (my_t03.loc[t03.index, COLS] - t03[COLS]).abs()
print("\n=== T03 max |recomputed - committed| per column (committed rounded to 4 dp):")
print(diff.max().to_string())
side = pd.concat({"committed": t03[["accuracy", "precision", "recall", "f1", "roc_auc"]],
                  "recomputed": my_t03.loc[t03.index, ["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4)}, axis=1)
print(side.to_string())

HIGHER = {c: c != "log_loss" for c in COLS}
STAT = ["roc_auc", "log_loss", "accuracy", "precision", "recall", "f1", "mcc", "balanced_accuracy", "pr_auc"]


def check_stats(per_df, models, focus, metrics, committed_file, label):
    mine = []
    for m in metrics:
        for r in compare(per_df[m].unstack(), models, focus, HIGHER.get(m, True)):
            mine.append({"metric": m, **r})
    mine = pd.DataFrame(mine)
    com = pd.read_csv(TAB / committed_file)
    if "subset" in com.columns:
        com = com[com.subset == label]
    j = com.merge(mine, on=["metric", "vs"], suffixes=("_c", "_r"))
    j["wtl_equal"] = j["W/T/L_c"] == j["W/T/L_r"]
    for c in ("rank_focus", "rank_other", "holm_p", "friedman_p"):
        j[f"d_{c}"] = (j[f"{c}_c"] - j[f"{c}_r"]).abs()
    print(f"\n=== {committed_file} [{label}]: {len(j)} rows matched of {len(com)} committed; "
          f"W/T/L identical: {j.wtl_equal.all()}; max |diff| rank_focus {j.d_rank_focus.max():.2e}, "
          f"rank_other {j.d_rank_other.max():.2e}, holm_p {j.d_holm_p.max():.2e}, friedman_p {j.d_friedman_p.max():.2e}")
    bad = j[(~j.wtl_equal) | (j.d_holm_p > 1e-6) | (j.d_rank_other > 1e-9)]
    if len(bad):
        print(bad[["metric", "vs", "W/T/L_c", "W/T/L_r", "holm_p_c", "holm_p_r", "rank_other_c", "rank_other_r"]].to_string())
    return j


check_stats(per, ["RaFFLE (tuned)", "Random Forest (tuned)", "XGBoost (tuned)", "LogReg (tuned)"],
            "RaFFLE (tuned)", STAT, "T04_main_cv_stats_tuned.csv", "tuned")
check_stats(per, ["RaFFLE-FP", "Random Forest", "XGBoost", "LogReg"], "RaFFLE-FP", STAT,
            "T05_main_cv_stats_default.csv", "default")

# ---------------------------------------------------------------- hold-out
HOLD = {"RaFFLE-FP": "RaFFLE_FP", "Random Forest": "RandomForest", "XGBoost": "XGBoost", "LogReg": "LogReg"}
hrows = []
for d in datasets:
    for label, m in HOLD.items():
        b = pd.read_csv(RES / "main_v3" / d / f"holdout__{m}.csv")
        t = pd.read_csv(RES / "main_v3" / d / f"holdout__{m}_thr.csv")
        hrows.append({"dataset": d, "model": label, "n_seeds": len(b), "seeds": tuple(sorted(b.seed)),
                      "thr_seeds": tuple(sorted(t.seed)),
                      **{c: b[c].mean() for c in ("accuracy", "precision", "recall", "f1_positive", "roc_auc", "log_loss")},
                      "f1_at_threshold": t.f1_positive.mean()})
hold = pd.DataFrame(hrows)
print("\nHold-out seeds per file:", hold.seeds.unique(), "| _thr seeds:", hold.thr_seeds.unique())
hm = hold.groupby("model")[["accuracy", "precision", "recall", "f1_positive", "roc_auc", "log_loss", "f1_at_threshold"]].mean()
t10 = pd.read_csv(TAB / "T10_holdout_means.csv", index_col=0)
print("\n=== T10 max |recomputed - committed| per column:")
print((hm.loc[t10.index, t10.columns] - t10).abs().max().to_string())
print(pd.concat({"committed": t10, "recomputed": hm.loc[t10.index, t10.columns].round(4)}, axis=1).to_string())
hper = hold.set_index(["dataset", "model"]).rename(columns={"f1_positive": "f1"})
HIGHER["f1_at_threshold"] = True
check_stats(hper, list(HOLD), "RaFFLE-FP", ["roc_auc", "log_loss", "accuracy", "precision", "recall", "f1",
                                            "f1_at_threshold"], "T11_holdout_stats.csv", "hold-out")

# ---------------------------------------------------------------- benchmark
PREF = ("GAMETES", "parity", "mofn", "monk", "Hill_Valley")
ART = {"mux6", "corral", "xd6", "threeOf9", "ring", "twonorm", "prnn_synth"}
files = [f for f in glob.glob(str(RES / "benchmark_v2/*/*.csv"))
         if pathlib.Path(f).stem.split("__")[1] in ("RaFFLE", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg")]
files += glob.glob(str(RES / "benchmark_v2_cpp/*/*__RaFFLE_FP.csv"))
bench = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
bench["model"] = bench.model.replace({"RaFFLE": "RaFFLE (first)", "RaFFLE_F": "RaFFLE-F", "RaFFLE_FP": "RaFFLE-FP",
                                      "RandomForest": "Random Forest"})
print("\nBenchmark rows per model:", bench.groupby("model").size().to_dict(),
      "| datasets:", bench.dataset.nunique())
bper = bench.groupby(["dataset", "model"])[["roc_auc", "log_loss", "accuracy"]].mean()
real = [d for d in bench.dataset.unique() if not (d.startswith(PREF) or d in ART)]
print("real datasets:", len(real), "| artificial:", bench.dataset.nunique() - len(real))
BM = ["RaFFLE-FP", "RaFFLE-F", "RaFFLE (first)", "Random Forest", "XGBoost", "LogReg"]
for label, idx in (("all 86", bper), ("65 real", bper.loc[real])):
    check_stats(idx, BM, "RaFFLE-FP", ["roc_auc", "log_loss", "accuracy"], "T12_benchmark_stats.csv", label)
