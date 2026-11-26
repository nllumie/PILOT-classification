"""Builds CSCI447P013.ipynb (final project notebook) from the cell list below.

    python tools/build_notebook.py            # writes CSCI447P013.ipynb
    jupyter nbconvert --to notebook --execute --inplace CSCI447P013.ipynb \
        --ExecutePreprocessor.timeout=3600
"""
import json
import pathlib

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# ----------------------------------------------------------------------------
md(r"""
# CSCI447P013 — RaFFLE for binary classification

**Project.** RaFFLE [1] is a random forest of PILOT linear model trees [2], published for
regression only. This project extends it to **binary classification**:

* a **PILOT logistic tree**: every node fits a penalised logistic model of one of five kinds
  (`con`, `lin`, `pcon`, `plogit`, or stop) and keeps it only if it lowers a BIC-type criterion;
* a **forced top split** (first 3 split levels) so the trees can model interactions;
* a **RaFFLE classification forest** with the paper's forest settings, a **C++ core**, and
  a decision threshold chosen on out-of-bag data;
* **split conformal prediction sets** (standard and per-class/Mondrian).

**What this notebook does** (each step is explained in a markdown cell before the code):

| Section | Content | Data used |
|---|---|---|
| 1 | Setup | — |
| 2 | Method and equations | — |
| 3 | Methodology block diagram and system architecture | — |
| 4 | Datasets (31-dataset main study, 86-dataset benchmark) | data cache |
| 5 | Live demo, 80/20 split: metrics, **training curves**, **confusion matrices**, **ROC curves** | fitted live |
| 6 | Live demo, 5-fold cross-validation, and a reproducibility check | fitted live |
| 7 | Main study, 31 datasets × 5-fold CV: default vs tuned models, thresholds, statistics | saved predictions |
| 8 | Main study, 80/20 hold-out (3 seeds) | saved results |
| 9 | 86-dataset benchmark and ablation (forced split, forest size) | saved results |
| 10 | Conformal prediction sets | saved results |
| 11 | C++ backend check | saved results |
| 12 | Summary of findings | computed above |

Sections 5–6 refit models (a few minutes). Sections 7–11 recompute every table and figure from
the saved per-fold predictions and result files of the full experiment runs (those runs take
hours; the scripts are listed in each section). All figures are written to
`report_figures/final/` at 300 DPI and all tables to `report_tables/final/`.

**Final models reported** (everything else tried during development is left out):

| Name | Definition |
|---|---|
| RaFFLE-FP | RaFFLE classifier, default settings: 100 trees, max depth 20, all features per node, min leaf 5, α = 0.5, forced split depth 3 |
| RaFFLE (tuned) | as RaFFLE-FP, α ∈ {0.01, 0.5, 1} and features per node ∈ {70 %, all} chosen per fold on out-of-bag log loss |
| Random Forest, XGBoost, LogReg | scikit-learn / XGBoost defaults, and tuned on the grids of the RaFFLE paper (Table 1 of [1]) |
""")

md(r"""
## 1. Setup

Run the notebook from the repository root (`D:\raffle_project\PILOT`). The C++ core
(`pilot_classification/cpp`) must be built once with `python -m pilot_classification.build_cpp`.
XGBoost is optional for the live demo (Sections 5–6); the saved results always include it.
""")

code(r"""
# --- standard libraries -------------------------------------------------------
import pathlib
import time
import warnings

# --- scientific stack ---------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from IPython.display import Image, Markdown, display

# --- project modules ----------------------------------------------------------
from pilot_classification import _cpp                                    # C++ core loader
from experiments.classification.run_main_v2 import STUDIES, CV_SEED, SEEDS, load_study
from experiments.classification.run_tuning_v3 import (GRIDS, DEFAULTS, OUT as TUNING_OUT,
                                                      build as build_model, config_name,
                                                      validation_proba)
from experiments.classification.run_benchmark_v2 import (ARTIFICIAL, ARTIFICIAL_PREFIXES,
                                                         datasets as benchmark_datasets)
from experiments.classification.analyze_main_v3 import Q_05, cd_diagram, holm

warnings.filterwarnings("ignore")          # convergence warnings of LogReg on wide data
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# Output folders for the report
FIG = pathlib.Path("report_figures/final"); FIG.mkdir(parents=True, exist_ok=True)
TAB = pathlib.Path("report_tables/final");  TAB.mkdir(parents=True, exist_ok=True)
RESULTS = pathlib.Path("experiments/classification/results")

# Plot style: serif font, 300 DPI on save
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
COLORS = {"RaFFLE": "#0072B2", "RandomForest": "#E69F00", "XGBoost": "#009E73",
          "LogReg": "#CC79A7"}
LABEL = {"RaFFLE": "RaFFLE-FP", "RandomForest": "Random Forest", "XGBoost": "XGBoost",
         "LogReg": "LogReg"}

try:                                        # XGBoost is optional for the live demo
    import xgboost  # noqa: F401
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
FAMILIES = ["RaFFLE", "RandomForest", "XGBoost", "LogReg"]
LIVE_FAMILIES = FAMILIES if HAS_XGB else [f for f in FAMILIES if f != "XGBoost"]

def show(fig, path):
    # Save the figure at 300 DPI for the report, then embed that PNG in the notebook output.
    # (Embedding the saved file works with any Matplotlib backend, including the one
    # nbconvert uses when the notebook is executed from the command line.)
    fig.savefig(path)
    plt.close(fig)
    display(Image(filename=str(path), width=760))


# Tie rule used by every comparison in this notebook. Two per-dataset scores are tied when
# they differ by at most TIE_TOL. Per-dataset scores are means over folds (and seeds), so the
# same predictions can give values that differ in the last bits depending on summation order;
# an exact == test then counts a tie on one machine and a win on another. 1e-12 is far above
# that rounding noise (~1e-16); the smallest non-zero difference is printed in section 7.3.
TIE_TOL = 1e-12


def snap_ties(d):
    # Differences within TIE_TOL are set to exactly 0 (a tie).
    d = np.asarray(d, dtype=float).copy()
    d[np.abs(d) <= TIE_TOL] = 0.0
    return d


def snap_rows(wide):
    # Within each dataset (row), give scores that are within TIE_TOL of each other the same
    # value, so ranks, the Friedman test, W/T/L and Wilcoxon all see the same ties.
    vals = wide.to_numpy(dtype=float).copy()
    for row in vals:
        order = np.argsort(row, kind="stable")
        for a, b in zip(order[:-1], order[1:]):
            if row[b] - row[a] <= TIE_TOL:
                row[b] = row[a]
    return pd.DataFrame(vals, index=wide.index, columns=wide.columns)


def wtl(d):
    # Wins / ties / losses of the focus model, d = focus minus other (higher is better).
    d = snap_ties(d)
    return f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"


def tie_gaps(per, models, metrics):
    # Evidence for TIE_TOL: the largest per-dataset difference treated as a tie and the
    # smallest one treated as a real difference, over all model pairs and metrics.
    gaps = []
    for metric in metrics:
        w = per[metric].unstack()[models].dropna().to_numpy(dtype=float)
        for i in range(w.shape[1]):
            for j in range(i + 1, w.shape[1]):
                gaps.append(np.abs(w[:, i] - w[:, j]))
    g = np.concatenate(gaps)
    tied, real = g[(g > 0) & (g <= TIE_TOL)], g[g > TIE_TOL]
    return {"nonzero_diffs_treated_as_ties": int(tied.size),
            "largest_tied_diff": float(tied.max()) if tied.size else 0.0,
            "smallest_real_diff": float(real.min())}


def mean_ranks(vals, columns):
    # Mean rank over rows (1 = best) of an array where higher is better; ties share ranks.
    return pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, vals).mean(0), index=columns)


def signed_rank_p(d):
    # Two-sided Wilcoxon signed-rank p-value with the normal approximation (recommended by
    # Demsar 2006 for N > 25 datasets). Set explicitly because SciPy's default switches
    # between exact and approximate p-values at different N in different versions.
    # Ties (|d| <= TIE_TOL) are zero differences; SciPy's default zero_method drops them.
    d = snap_ties(d)
    if not np.count_nonzero(d):
        return 1.0
    try:
        return float(wilcoxon(d, method="approx").pvalue)      # SciPy >= 1.9
    except TypeError:
        return float(wilcoxon(d, mode="approx").pvalue)        # older SciPy

print("C++ core available:", _cpp.available())
print("XGBoost installed:", HAS_XGB, "| live-demo models:", LIVE_FAMILIES)
""")

# ----------------------------------------------------------------------------
md(r"""
## 2. Method

### 2.1 PILOT logistic tree
Let $s_i$ be the current log-odds score of row $i$ in a node (the parent's prediction) and
$y_i\in\{0,1\}$. A candidate node model adds an increment $D\beta$ to the scores, where $D$
depends on the node type:

| type | increment | degrees of freedom $v$ |
|---|---|---|
| `con` | $\beta_0$ | 1 |
| `lin` | $\beta_0+\beta_1 x_j$ | 2 |
| `pcon` | $\beta_L\,[x_j\le c]+\beta_R\,[x_j>c]$ | 5 |
| `plogit` | separate lines left and right of $c$ | 7 |

The coefficients minimise the penalised Bernoulli deviance

$$\hat\beta=\arg\min_\beta\; 2\,\mathrm{NLL}(s+D\beta)+\sum_k\lambda_k\beta_k^2,
\qquad \mathrm{NLL}(s)=-\sum_i\big[y_i s_i-\log(1+e^{s_i})\big],$$

solved by Newton's method with a backtracking line search. A candidate is accepted only if

$$\Delta = 2\,\mathrm{NLL}(s+D\hat\beta)-2\,\mathrm{NLL}(s)+\sum_k\lambda_k\hat\beta_k^2
+\big(1+\alpha(v-1)\big)\log n \;<\;0 ,$$

i.e. a BIC-type penalty in which $\alpha$ sets how much more the richer types cost; the
best accepted candidate (smallest $\Delta$) is used. Split candidates are screened with one
closed-form Newton step and the top 3 per type are refitted exactly (*Newton screening*).

### 2.2 Forced top split
On interaction-only data (XOR, parity) no single split lowers $\Delta$, so a plain tree
stops at the root. In the first 3 split levels, a node that would stop (no accepted
candidate, or only a `con` correction) takes its best `pcon`/`plogit` candidate even if its
$\Delta\ge 0$. Deeper nodes keep the original rule.

### 2.3 RaFFLE forest and decision threshold
Each of $M=100$ trees is grown on a bootstrap sample; the forest probability is the average
$\hat p(x)=\frac1M\sum_m \hat p_m(x)$. A row's **out-of-bag (OOB)** probability averages only the
trees whose bootstrap sample did not contain it. The decision threshold for a metric $Q$
(F1, MCC, balanced accuracy or accuracy) is chosen on the training data only:

$$t^*_Q=\arg\max_{t\in\{0.05,0.06,\dots,0.95\}} Q\big(y,\;[\hat p_{\text{OOB}}\ge t]\big).$$

Baselines use their own out-of-sample predictions (Random Forest: OOB; XGBoost and LogReg:
inner 3-fold CV). With well-calibrated probabilities the accuracy-optimal threshold is 0.5.

### 2.4 Split conformal prediction sets
With calibration rows $(x_i,y_i)$ and score $s_i=1-\hat p_{y_i}(x_i)$, the set for a new $x$ is
$C(x)=\{y:\,1-\hat p_y(x)\le \hat q\}$, where $\hat q$ is the
$\lceil (n+1)(1-\alpha)\rceil$-th smallest calibration score ($\alpha=0.10$). *Standard*
conformal uses one $\hat q$ from all calibration rows; *per-class (Mondrian)* conformal uses
one $\hat q$ per true class, which targets $1-\alpha$ coverage within each class.
""")

# ----------------------------------------------------------------------------
md(r"""
## 3. Methodology block diagram and system architecture

The two figures below are drawn with Matplotlib and saved for the report.
""")

code(r"""
def flow_diagram(rows, path, title, width=7.2, connect=True, links=()):
    # Draw a left-to-right block diagram and save it.
    # rows    : lanes (top to bottom); each lane is a list of (text, colour) boxes or None (gap);
    #           boxes next to each other in a lane are joined by arrows.
    # connect : join the end of each lane to the start of the next with an elbow arrow.
    # links   : extra vertical arrows ((lane, col) -> (lane, col)).
    n_cols = max(len(r) for r in rows)
    fig, ax = plt.subplots(figsize=(width, 1.25 * len(rows) + 0.4))
    ax.set_xlim(0, n_cols); ax.set_ylim(0, len(rows)); ax.axis("off")
    arrow = dict(arrowstyle="-|>", lw=0.9, color="#333333")
    ymid = lambda r: len(rows) - r - 0.5
    for r, lane in enumerate(rows):
        y = ymid(r)
        for c, box in enumerate(lane):
            if box is None:
                continue
            text, colour = box
            ax.add_patch(FancyBboxPatch((c + 0.06, y - 0.36), 0.88, 0.72,
                                        boxstyle="round,pad=0.02", fc=colour, ec="#333333", lw=0.8))
            ax.text(c + 0.5, y, text, ha="center", va="center", fontsize=7.2)
            if c < len(lane) - 1 and lane[c + 1] is not None:
                ax.annotate("", xy=(c + 1.06, y), xytext=(c + 0.94, y), arrowprops=arrow)
        if connect and r < len(rows) - 1:          # elbow arrow to the first box of the next lane
            last = len(lane) - 1 + 0.5
            ax.plot([last, last, 0.5], [y - 0.38, y - 0.5, y - 0.5], color="#333333", lw=0.9)
            ax.annotate("", xy=(0.5, y - 0.62), xytext=(0.5, y - 0.5), arrowprops=arrow)
    for (r1, c1), (r2, c2) in links:
        ax.annotate("", xy=(c2 + 0.5, ymid(r2) + 0.38), xytext=(c1 + 0.5, ymid(r1) - 0.38),
                    arrowprops=arrow)
    ax.set_title(title, fontsize=9)
    show(fig, path)

DATA, MODEL, EVAL, OUTC = "#E8F1FA", "#FDF0DC", "#E5F4E4", "#F3E8F7"
flow_diagram(
    [[("86 binary datasets\n(PMLB, OpenML-CC18)", DATA), ("Selection rule\n≥500 rows, ≥134\nminority rows, real", DATA),
      ("31-dataset\nmain study", DATA), ("Median imputation\n(fit on training rows)", DATA)],
     [("Outer split\n5-fold CV (seed 42)\n80/20 hold-out (3 seeds)", EVAL), ("Fit RaFFLE (PILOT\nlogistic trees) and\nbaselines per setting", MODEL),
      ("Validation probs\n(OOB / inner 3-fold)", MODEL), ("Choose setting\n(min log loss)\n& threshold per metric", MODEL)],
     [("Test-fold\npredictions", EVAL), ("Metrics: Acc, Prec,\nRec, F1, ROC-AUC,\nMCC, BA, log loss", EVAL),
      ("Friedman, Wilcoxon\n+ Holm, Nemenyi CD", EVAL), ("Split conformal sets\nstandard vs per-class\n(own 4-way split)", OUTC)]],
    FIG / "fig01_methodology.png", "Proposed methodology (workflow)")

flow_diagram(
    [[("Data loaders\nPMLB / OpenML cache\n(run_benchmark_v2.load)", DATA),
      ("Experiment runners\nrun_main_v2\nrun_tuning_v3\nrun_benchmark_v2\nrun_conformal_v2", EVAL),
      ("Result files\nper-fold CSV +\npredictions (.csv.gz)", EVAL),
      ("Analysis scripts\n+ this notebook\n(tables, 300-DPI figures)", OUTC)],
     [None, ("RaFFLEClassifier\nPython API\n(scikit-learn style)", MODEL),
      ("PILOTClassifier\none tree per\nbootstrap sample", MODEL),
      ("C++17 core\npilot_cls.dll / .so\nloaded with ctypes", MODEL)]],
    FIG / "fig02_architecture.png", "System architecture", connect=False, links=[((0, 1), (1, 1))])
""")

# ----------------------------------------------------------------------------
md(r"""
## 4. Datasets

**Benchmark (86 datasets).** All binary PMLB classification datasets that load cleanly plus 19
binary OpenML-CC18 datasets with at most 10,000 rows. 21 of them are artificial (GAMETES,
parity, mofn, monk, Hill-Valley, mux6, corral, xd6, threeOf9, ring, twonorm, prnn_synth).

**Main study (31 datasets).** Selected from the 86 by a rule fixed before the main runs: real
data, at least 500 rows and at least 134 minority-class rows (so each of 5 test folds holds
≥ 26 minority rows). The table lists their size and class balance.
""")

code(r"""
MAIN = STUDIES["v3"]["datasets"]                      # the 31 main-study datasets
rows = []
for name in MAIN:
    X, y = load_study(name, "v3")                     # features (float) and labels (0/1)
    rows.append({"dataset": name, "rows": len(y), "features": X.shape[1],
                 "minority_rows": int(min(y.sum(), len(y) - y.sum())),
                 "minority_share": round(min(y.mean(), 1 - y.mean()), 3),
                 "missing_values": int(np.isnan(X).sum())})
data_table = pd.DataFrame(rows).sort_values("rows").reset_index(drop=True)
data_table.to_csv(TAB / "T01_main_study_datasets.csv", index=False)
display(data_table)

bench = benchmark_datasets()
artificial = [d for d in bench if d.startswith(ARTIFICIAL_PREFIXES) or d in ARTIFICIAL]
print(f"Benchmark: {len(bench)} datasets, {len(artificial)} artificial, "
      f"{len(bench) - len(artificial)} real; {sum(d.startswith('openml_') for d in bench)} from OpenML-CC18")
""")

# ----------------------------------------------------------------------------
md(r"""
## 5. Live demo: 80/20 train–test split

Two datasets from the main study are refitted here so the whole pipeline is visible:
**Pima diabetes** (768 rows, 8 features) and **Spambase** (4,601 rows, 57 features).
For each dataset:

1. a stratified 80/20 split (seed 42);
2. every model is fitted with its **default** settings (`build_model`, same code as the
   experiments) on the 80 %;
3. validation probabilities for the training rows (OOB, or inner 3-fold CV) give the
   F1-matched threshold;
4. the 20 % test rows give Accuracy, Precision, Recall, F1 and ROC-AUC at 0.5 and at the
   F1-matched threshold.
""")

code(r"""
DEMO = ["main_pima", "spambase"]
GRID_T = np.round(np.arange(0.05, 0.951, 0.01), 2)    # threshold grid used everywhere


def f1_threshold(y, p):
    # Threshold in GRID_T that maximises F1 of class 1 on (y, p); first maximum wins.
    ok = np.isfinite(p)
    scores = [f1_score(y[ok], (p[ok] >= t).astype(int), zero_division=0) for t in GRID_T]
    return float(GRID_T[int(np.argmax(scores))])


def decision_row(y, p, t):
    # Threshold-dependent metrics for labels y, probabilities p and threshold t.
    yhat = (p > 0.5).astype(int) if t == 0.5 else (p >= t).astype(int)
    return {"accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat)}


demo = {}                                             # fitted models and predictions
rows = []
for name in DEMO:
    X, y = load_study(name, "v3")
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    for fam in LIVE_FAMILIES:
        model = build_model(fam, DEFAULTS[fam], X.shape[1])
        t0 = time.perf_counter()
        model.fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t0
        p_val = validation_proba(fam, model, X[tr], y[tr])      # training rows only
        thr = f1_threshold(y[tr], p_val)
        p_test = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        demo[(name, fam)] = dict(model=model, X=X, y=y, tr=tr, te=te, p=p_test, thr=thr)
        rows.append({"dataset": name, "model": LABEL[fam], "fit_s": round(fit_s, 1),
                     "roc_auc": roc_auc_score(y[te], p_test), "log_loss": log_loss(y[te], p_test),
                     **{f"{k}@0.5": v for k, v in decision_row(y[te], p_test, 0.5).items()},
                     "threshold": thr,
                     **{f"{k}@F1thr": v for k, v in decision_row(y[te], p_test, thr).items()}})
demo_table = pd.DataFrame(rows)
demo_table.to_csv(TAB / "T02_demo_holdout.csv", index=False)
display(demo_table.round(3))
""")

md(r"""
### 5.1 Training curves: loss and accuracy vs number of trees

A forest has no epochs; its training curve is the ensemble size. The forest is **not**
refitted for each size: the probabilities of the first *k* trees are averaged, on the
training rows and on the test rows, for k = 1…100. RaFFLE-FP and Random Forest are shown.
""")

code(r"""
def tree_probabilities(fam, model, X):
    # Positive-class probability of every tree of a fitted forest: array (n_trees, n_rows).
    Xi = model.named_steps["imputer"].transform(X)          # same preprocessing as the forest
    forest = model.named_steps["model"]
    if fam == "RaFFLE":
        return np.array([est.predict_proba(Xi[:, feats])[:, 1]
                         for est, feats in zip(forest.estimators_, forest.estimators_features_)])
    return np.array([est.predict_proba(Xi)[:, 1] for est in forest.estimators_])


fig, axes = plt.subplots(len(DEMO), 2, figsize=(7.2, 2.6 * len(DEMO)))
curve_rows = []                                       # the plotted values, saved as T17
for r, name in enumerate(DEMO):
    for fam in ("RaFFLE", "RandomForest"):
        d = demo[(name, fam)]
        for part, idx, style in (("train", d["tr"], "--"), ("test", d["te"], "-")):
            probs = tree_probabilities(fam, d["model"], d["X"][idx])
            cum = np.cumsum(probs, axis=0) / np.arange(1, len(probs) + 1)[:, None]  # first k trees
            yk = d["y"][idx]
            loss = [log_loss(yk, np.clip(c, 1e-6, 1 - 1e-6)) for c in cum]
            acc = [accuracy_score(yk, (c > 0.5).astype(int)) for c in cum]
            k = np.arange(1, len(cum) + 1)
            curve_rows += [{"dataset": name, "model": LABEL[fam], "part": part, "n_trees": int(i),
                            "log_loss": l, "accuracy": a} for i, l, a in zip(k, loss, acc)]
            axes[r, 0].plot(k, loss, style, color=COLORS[fam], lw=1, label=f"{LABEL[fam]} {part}")
            axes[r, 1].plot(k, acc, style, color=COLORS[fam], lw=1, label=f"{LABEL[fam]} {part}")
        # sanity check: averaging all trees reproduces the forest's own probabilities
        assert np.allclose(cum[-1], d["p"], atol=1e-9)
    axes[r, 0].set_ylabel(f"{name}\nlog loss"); axes[r, 1].set_ylabel("accuracy (0.5)")
for ax in axes[-1]:
    ax.set_xlabel("number of trees k")
axes[0, 0].legend(fontsize=7); axes[0, 0].set_title("Log loss"); axes[0, 1].set_title("Accuracy")
fig.suptitle("Training curves: train (dashed) and test (solid) vs ensemble size", fontsize=9)
fig.tight_layout()
show(fig, FIG / "fig03_training_curves.png")
training_curves = pd.DataFrame(curve_rows)
training_curves.to_csv(TAB / "T17_training_curves.csv", index=False)
display(training_curves[training_curves.n_trees.isin([1, 10, 50, 100])].round(4))
""")

md(r"""
### 5.2 Confusion matrices (test rows, 80/20 split)

Rows are true classes, columns are predictions; class 1 is the positive class. The top row
uses the 0.5 cut-off and the bottom row uses each model's F1-matched threshold (chosen on the
training rows), which trades some true negatives for more true positives.
""")

code(r"""
cm_rows = []                                          # the plotted counts, saved as T18
for name in DEMO:
    fig, axes = plt.subplots(2, len(LIVE_FAMILIES), figsize=(1.8 * len(LIVE_FAMILIES) + 0.4, 3.9))
    for c, fam in enumerate(LIVE_FAMILIES):
        d = demo[(name, fam)]
        yt = d["y"][d["te"]]
        for r, (t, tag) in enumerate(((0.5, "t = 0.5"), (d["thr"], f"t = {d['thr']:.2f}"))):
            yhat = (d["p"] > 0.5).astype(int) if t == 0.5 else (d["p"] >= t).astype(int)
            cm = confusion_matrix(yt, yhat, labels=[0, 1])
            cm_rows.append({"dataset": name, "model": LABEL[fam],
                            "threshold_rule": "0.5" if t == 0.5 else "F1-matched (training rows)",
                            "threshold": t, "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]})
            ax = axes[r, c]
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_title(f"{LABEL[fam]}\n{tag}", fontsize=7.5)
            if c == 0:
                ax.set_ylabel("true class")
            if r == 1:
                ax.set_xlabel("predicted class")
    fig.suptitle(f"Confusion matrices, {name}, 20 % test rows", fontsize=9)
    fig.tight_layout()
    show(fig, FIG / f"fig04_confusion_{name}.png")
confusion_demo = pd.DataFrame(cm_rows)
confusion_demo.to_csv(TAB / "T18_confusion_demo.csv", index=False)
display(confusion_demo)
""")

md(r"""
### 5.3 ROC curves (test rows, 80/20 split)
""")

code(r"""
fig, axes = plt.subplots(1, len(DEMO), figsize=(7.2, 3.3))
for ax, name in zip(axes, DEMO):
    for fam in LIVE_FAMILIES:
        d = demo[(name, fam)]
        fpr, tpr, _ = roc_curve(d["y"][d["te"]], d["p"])
        ax.plot(fpr, tpr, color=COLORS[fam], lw=1.2, label=f"{LABEL[fam]} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set_title(name); ax.set_xlabel("false positive rate"); ax.legend(fontsize=7, loc="lower right")
axes[0].set_ylabel("true positive rate")
fig.suptitle("ROC curves on the 20 % test rows", fontsize=9)
fig.tight_layout()
show(fig, FIG / "fig05_roc_demo.png")
""")

md(r"""
### 5.4 What the trees look like

Share of each node type over all 100 trees of the fitted RaFFLE-FP forests. `lin` and
`plogit` nodes carry a fitted logistic slope, which is where the linear extensions are used.
""")

code(r"""
KINDS = {1: "con", 2: "lin", 3: "pcon", 4: "plogit"}     # codes of the C++ core (0 = terminal)
rows = []
for name in DEMO:
    forest = demo[(name, "RaFFLE")]["model"].named_steps["model"]
    kinds = np.concatenate([est._cpp_nodes["kind"] for est in forest.estimators_])
    counts = {KINDS[k]: int((kinds == k).sum()) for k in KINDS}
    total = sum(counts.values())
    rows.append({"dataset": name, "model nodes": total,
                 **{k: f"{v / total:.1%}" for k, v in counts.items()}})
display(pd.DataFrame(rows))
""")

# ----------------------------------------------------------------------------
md(r"""
## 6. Live demo: 5-fold cross-validation strategy

**Strategy.** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`: each row is a
test row exactly once and every fold keeps the class ratio. Inside each training fold, all
choices (setting, threshold, imputation medians) use the training rows only — RaFFLE and
Random Forest through out-of-bag predictions, XGBoost and LogReg through an inner stratified
3-fold CV — so the test fold never influences the model (nested evaluation). The same folds
are used for every model, which makes the per-dataset comparisons paired.

The cell refits the default models on Pima and compares the test probabilities with the saved
predictions of the full experiment (`results/tuning_v3`), so Section 7 uses exactly this
procedure. On the machine that produced the runs, only the 6-digit rounding of the saved
files should differ (about 1e-6). With another compiler, operating system or library version,
floating-point differences can occasionally change a split or an optimiser's end point (we
saw up to 2e-3 for RaFFLE on Linux vs Windows, 3e-4 for LogReg with a newer scikit-learn).
""")

code(r"""
name = "main_pima"
X, y = load_study(name, "v3")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
rows = []
for fam in LIVE_FAMILIES:
    saved = pd.read_csv(TUNING_OUT / name / f"{fam}__{config_name(DEFAULTS[fam])}_pred.csv.gz")
    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        model = build_model(fam, DEFAULTS[fam], X.shape[1]).fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        ref = saved[(saved.fold == fold) & (saved.part == "test")].sort_values("row")
        diff = float(np.abs(p - ref.p.to_numpy()).max())   # te is sorted; saved with 6 digits
        thr = f1_threshold(y[tr], validation_proba(fam, model, X[tr], y[tr]))
        rows.append({"model": LABEL[fam], "fold": fold, "roc_auc": roc_auc_score(y[te], p),
                     **decision_row(y[te], p, thr), "threshold": thr, "max_abs_diff_vs_saved": diff})
cv_demo = pd.DataFrame(rows)
display(cv_demo.groupby("model")[["roc_auc", "accuracy", "precision", "recall", "f1", "threshold"]]
        .agg(["mean", "std"]).round(3))
print("Largest |p_refit - p_saved| per model:",
      cv_demo.groupby("model").max_abs_diff_vs_saved.max().map("{:.1e}".format).to_dict())
""")

# ----------------------------------------------------------------------------
md(r"""
## 7. Main study: 31 datasets × 5-fold CV (default and tuned models)

**Source.** `python -m experiments.classification.run_tuning_v3 --workers 4` fitted every grid
setting of every family on each outer training fold and saved validation (training-row) and
test probabilities. Grids follow Table 1 of [1]; each family's default is part of its grid:

| family | grid | settings |
|---|---|---|
| RaFFLE | α ∈ {0.01, 0.5, 1} × features per node ∈ {70 %, all} | 6 |
| Random Forest | max_features ∈ {0.7, 1.0} × max_depth ∈ {6, 20, None} + default (√p, None) | 7 |
| XGBoost | colsample_bynode ∈ {0.7, 1.0} × max_depth ∈ {6, 20} | 4 |
| LogReg | C ∈ {0.01, 0.1, 1, 10, 100} | 5 |

**Per outer fold**: *default* = the default setting; *tuned* = the setting with the lowest
validation log loss. **Thresholds** are matched to the metric: accuracy at the
accuracy-optimal threshold, precision/recall/F1 at the F1-optimal threshold, MCC at the
MCC-optimal one, balanced accuracy at its own, all chosen on validation predictions.
""")

code(r"""
def confusion_counts(y, p, thresholds):
    # TP, FP, TN, FN for each threshold in `thresholds` (prediction = p >= t).
    pred = p[None, :] >= np.asarray(thresholds)[:, None]
    pos = (y == 1)[None, :]
    return [a.sum(1).astype(float) for a in (pred & pos, pred & ~pos, ~pred & ~pos, ~pred & pos)]


def scores_from_counts(tp, fp, tn, fn):
    # Vectorised decision metrics from confusion counts.
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        tnr = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
    return {"accuracy": (tp + tn) / (tp + fp + tn + fn), "precision": prec, "recall": rec,
            "f1": f1, "mcc": mcc, "balanced_accuracy": (rec + tnr) / 2}


def clipped_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate_fold(val, test):
    # All metrics of one fitted setting on one outer fold (val = training rows, test = test rows).
    vy, vp = val.y.to_numpy(), val.p.to_numpy()
    ok = np.isfinite(vp); vy, vp = vy[ok], vp[ok]            # rows with an OOB prediction
    ty, tp_ = test.y.to_numpy(), test.p.to_numpy()
    v = scores_from_counts(*confusion_counts(vy, vp, GRID_T))
    thr = {m: float(GRID_T[int(np.argmax(v[m]))]) for m in ("f1", "mcc", "balanced_accuracy", "accuracy")}
    at = lambda t: {k: float(s[0]) for k, s in scores_from_counts(*confusion_counts(ty, tp_, [t])).items()}
    half = at(0.5 + 1e-12)                                     # 0.5 = arg-max of the two classes
    f1t, acct = at(thr["f1"]), at(thr["accuracy"])
    return {"val_log_loss": clipped_log_loss(vy, vp),
            # threshold-free
            "roc_auc": roc_auc_score(ty, tp_), "pr_auc": average_precision_score(ty, tp_),
            "log_loss": clipped_log_loss(ty, tp_), "brier": float(np.mean((tp_ - ty) ** 2)),
            # metric-matched thresholds
            "accuracy": acct["accuracy"], "precision": f1t["precision"], "recall": f1t["recall"],
            "f1": f1t["f1"], "mcc": at(thr["mcc"])["mcc"],
            "balanced_accuracy": at(thr["balanced_accuracy"])["balanced_accuracy"],
            # other threshold rules, for Section 7.5
            **{f"{k}@0.5": half[k] for k in ("accuracy", "mcc", "balanced_accuracy", "f1")},
            **{f"{k}@F1thr": f1t[k] for k in ("accuracy", "mcc", "balanced_accuracy")},
            **{f"thr_{k}": t for k, t in thr.items()}}


t0 = time.perf_counter()
fold_rows, picks = [], []
for d in MAIN:
    for fam, grid in GRIDS.items():
        per_cfg = {}
        for cfg in grid:
            pred = pd.read_csv(TUNING_OUT / d / f"{fam}__{config_name(cfg)}_pred.csv.gz")
            per_cfg[config_name(cfg)] = {f: evaluate_fold(g[g.part == "val"], g[g.part == "test"])
                                         for f, g in pred.groupby("fold")}
        default = config_name(DEFAULTS[fam])
        for fold in per_cfg[default]:
            best = min(per_cfg, key=lambda n: per_cfg[n][fold]["val_log_loss"])  # tuning rule
            picks.append({"dataset": d, "family": fam, "fold": fold, "setting": best})
            for variant, cfg in (("default", default), ("tuned", best)):
                fold_rows.append({"dataset": d, "family": fam, "variant": variant, "fold": fold,
                                  "setting": cfg, **per_cfg[cfg][fold]})
folds = pd.DataFrame(fold_rows)
folds["model"] = folds.family.map(LABEL).where(folds.variant == "default",
                                                folds.family.map(LABEL).str.replace("RaFFLE-FP", "RaFFLE") + " (tuned)")
picks = pd.DataFrame(picks)
per = folds.groupby(["dataset", "model"]).mean(numeric_only=True)   # mean over the 5 folds
print(f"{folds.dataset.nunique()} datasets x {folds.fold.nunique()} folds, "
      f"{folds.model.nunique()} models; computed in {time.perf_counter() - t0:.0f} s")
""")

md(r"""
### 7.1 Comparison table (mean over 31 datasets)

Accuracy, Precision, Recall, F1 and ROC-AUC are the required metrics; MCC, balanced accuracy,
PR-AUC and log loss are added because accuracy is misleading on imbalanced data (the minority
share goes down to 6 % here) and log loss measures probability quality.
""")

code(r"""
DEFAULT_MODELS = [LABEL[f] for f in FAMILIES]
TUNED_MODELS = ["RaFFLE (tuned)", "Random Forest (tuned)", "XGBoost (tuned)", "LogReg (tuned)"]
COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "balanced_accuracy",
        "pr_auc", "log_loss"]
summary = per[COLS].groupby(level="model").mean().loc[DEFAULT_MODELS + TUNED_MODELS]
summary.round(4).to_csv(TAB / "T03_main_cv_means.csv")
display(summary.round(4))
""")

md(r"""
### 7.2 Performance chart
""")

code(r"""
REQ = ["accuracy", "precision", "recall", "f1", "roc_auc"]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
width = 0.2
for i, (m, fam) in enumerate(zip(TUNED_MODELS, FAMILIES)):
    vals = summary.loc[m, REQ]
    ax.bar(np.arange(len(REQ)) + (i - 1.5) * width, vals, width, color=COLORS[fam], label=m,
           edgecolor="white", lw=0.5)
ax.set_xticks(np.arange(len(REQ)))
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
ax.set_ylim(0, 1.0); ax.set_ylabel("mean over 31 datasets")
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
# no in-figure title: the report caption describes the chart
show(fig, FIG / "fig06_performance_tuned.png")
""")

md(r"""
### 7.3 Statistical comparison (Demšar 2006)

Mean ranks over datasets (1 = best), the **Friedman** test across the four models, and
two-sided **Wilcoxon signed-rank** tests of RaFFLE against each other model with **Holm**
correction (within a metric). W/T/L counts the datasets RaFFLE wins, ties and loses.
**Tie rule:** two per-dataset scores are tied when they differ by at most $10^{-12}$
(`TIE_TOL`); tied scores share a rank, count as T, and are zero differences (dropped) in the
Wilcoxon test. Without this rule, fold means of identical predictions summed in a different
order could count as a win on one machine and a tie on another.
The Nemenyi critical difference for k = 4 models and N = 31 datasets is
$CD=q_{0.05}\sqrt{k(k+1)/(6N)}=2.569\sqrt{20/186}=0.84$.
""")

code(r"""
HIGHER = {"accuracy": True, "precision": True, "recall": True, "f1": True, "roc_auc": True,
          "mcc": True, "balanced_accuracy": True, "pr_auc": True, "log_loss": False}


def compare(per, models, focus, metrics):
    # Mean ranks, Friedman p, and Wilcoxon-Holm of `focus` vs every other model, per metric.
    out = []
    for metric in metrics:
        wide = snap_rows(per[metric].unstack()[models].dropna())     # tie rule, see TIE_TOL
        vals = wide.to_numpy() if HIGHER[metric] else -wide.to_numpy()
        ranks = mean_ranks(vals, models)
        fried = friedmanchisquare(*[wide[m] for m in models]).pvalue
        others = [m for m in models if m != focus]
        diffs = [(wide[focus] - wide[m]) * (1 if HIGHER[metric] else -1) for m in others]
        raw = [signed_rank_p(d) for d in diffs]
        for m, d, ph in zip(others, diffs, holm(np.array(raw))):
            out.append({"metric": metric, "vs": m, "rank_focus": ranks[focus], "rank_other": ranks[m],
                        "W/T/L": wtl(d),
                        "holm_p": ph, "friedman_p": fried})
    return pd.DataFrame(out)


STAT_METRICS = ["roc_auc", "log_loss", "accuracy", "precision", "recall", "f1", "mcc",
                "balanced_accuracy", "pr_auc"]
stats_tuned = compare(per, TUNED_MODELS, "RaFFLE (tuned)", STAT_METRICS)
stats_default = compare(per, DEFAULT_MODELS, "RaFFLE-FP", STAT_METRICS)
print("tie rule check (31 datasets, all models and metrics):",
      tie_gaps(per, TUNED_MODELS + DEFAULT_MODELS, STAT_METRICS))
stats_tuned.to_csv(TAB / "T04_main_cv_stats_tuned.csv", index=False)
stats_default.to_csv(TAB / "T05_main_cv_stats_default.csv", index=False)

def rank_table(stats, focus):
    # Mean-rank table: one row per model, one column per metric.
    t = stats.pivot(index="vs", columns="metric", values="rank_other")
    t.loc[focus] = stats.groupby("metric").rank_focus.first()
    return t.loc[[focus] + list(stats.vs.unique()), STAT_METRICS].round(2)

display(Markdown("**Mean ranks, tuned models**")); display(rank_table(stats_tuned, "RaFFLE (tuned)"))
display(Markdown("**RaFFLE (tuned) vs each tuned model**"))
display(stats_tuned.round(4))
display(Markdown("**Mean ranks, default models**")); display(rank_table(stats_default, "RaFFLE-FP"))
display(Markdown("**RaFFLE-FP vs each default model**"))
display(stats_default.round(4))
""")

code(r"""
# Critical-difference diagrams for the tuned models (saved for the report)
for metric, title in (("roc_auc", "ROC-AUC"), ("log_loss", "Log loss"),
                      ("balanced_accuracy", "Balanced accuracy (matched threshold)"),
                      ("mcc", "MCC (matched threshold)")):
    wide = snap_rows(per[metric].unstack()[TUNED_MODELS].dropna())
    vals = wide.to_numpy() if HIGHER[metric] else -wide.to_numpy()
    ranks = mean_ranks(vals, TUNED_MODELS)
    n, k = wide.shape
    cd = Q_05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
    fig = cd_diagram(ranks, cd, n, f"{title}, tuned models, 5-fold CV")
    show(fig, FIG / f"fig07_cd_{metric}.png")
""")

md(r"""
### 7.4 Does tuning help each family?

Tuned vs default within each family; Wilcoxon signed-rank with Holm correction over the
metrics of that family. The second table shows how often each setting was chosen.
""")

code(r"""
rows = []
for fam in FAMILIES:
    base = LABEL[fam]
    tuned = TUNED_MODELS[FAMILIES.index(fam)]
    part = []
    for metric in ["roc_auc", "log_loss", "accuracy", "f1", "mcc", "balanced_accuracy"]:
        wide = per[metric].unstack()[[tuned, base]].dropna()
        d = (wide[tuned] - wide[base]) * (1 if HIGHER[metric] else -1)
        part.append({"family": base, "metric": metric, "default": wide[base].mean(),
                     "tuned": wide[tuned].mean(), "W/T/L": wtl(d),
                     "raw_p": signed_rank_p(d)})
    for r, ph in zip(part, holm(np.array([r["raw_p"] for r in part]))):
        r["holm_p"] = ph
    rows += part
tuning_effect = pd.DataFrame(rows)
tuning_effect.to_csv(TAB / "T06_tuning_effect.csv", index=False)
display(tuning_effect.round(4))

chosen = (picks.groupby(["family", "setting"]).size().rename("folds").reset_index())
chosen["share"] = (chosen.folds / chosen.groupby("family").folds.transform("sum")).round(3)
chosen.to_csv(TAB / "T07_chosen_settings.csv", index=False)
display(chosen)
""")

md(r"""
### 7.5 Which threshold for which metric

For RaFFLE the same predictions are scored under three threshold rules: the metric's own
(matched) threshold, the F1-optimal threshold, and 0.5. Holm correction over the 12 tests.
""")

code(r"""
rows = []
for model in ("RaFFLE-FP", "RaFFLE (tuned)"):
    x = per.xs(model, level="model")
    for metric in ("mcc", "balanced_accuracy", "accuracy"):
        for rule in ("F1thr", "0.5"):
            d = x[metric] - x[f"{metric}@{rule}"]
            rows.append({"model": model, "metric": metric, "matched": x[metric].mean(),
                         "other_rule": rule, "other": x[f"{metric}@{rule}"].mean(),
                         "W/T/L": wtl(d),
                         "raw_p": signed_rank_p(d)})
thr_rule = pd.DataFrame(rows)
thr_rule["holm_p"] = holm(thr_rule.raw_p.to_numpy())
thr_rule.to_csv(TAB / "T08_threshold_rule.csv", index=False)
display(thr_rule.round(4))
print("Mean chosen thresholds (tuned models):",
      folds[folds.variant == "tuned"].groupby("model")[["thr_f1", "thr_accuracy"]].mean().round(3).to_dict())
""")

md(r"""
### 7.6 Confusion matrices and ROC curves across the main study

Confusion matrices cannot be added across datasets of different sizes, so each dataset's
row-normalised matrix (rates) is averaged over the 31 datasets (tuned models, F1-matched
threshold, test folds). ROC curves are drawn from the out-of-fold predictions on four
datasets fixed in advance: the two demo datasets, the widest dataset (Bioresponse, 1,776
features) and the dataset where RaFFLE is weakest (tic-tac-toe).
""")

code(r"""
def tuned_oof(d, fam):
    # Out-of-fold test predictions of the tuned setting of `fam` on dataset d.
    parts = []
    for fold, setting in picks[(picks.dataset == d) & (picks.family == fam)][["fold", "setting"]].values:
        pred = pd.read_csv(TUNING_OUT / d / f"{fam}__{setting}_pred.csv.gz")
        parts.append(pred[(pred.fold == fold) & (pred.part == "test")])
    return pd.concat(parts)

fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2))
rate_rows = []                                        # the plotted rates, saved as T19
for ax, fam, model in zip(axes, FAMILIES, TUNED_MODELS):
    rates = []
    for d in MAIN:
        oof = tuned_oof(d, fam)
        thr = folds[(folds.dataset == d) & (folds.model == model)].set_index("fold").thr_f1
        yhat = (oof.p.to_numpy() >= oof.fold.map(thr).to_numpy()).astype(int)
        rates.append(confusion_matrix(oof.y, yhat, labels=[0, 1], normalize="true"))
    cm = np.mean(rates, axis=0)
    rate_rows.append({"model": model, "n_datasets": len(rates), "TNR": cm[0, 0], "FPR": cm[0, 1],
                      "FNR": cm[1, 0], "TPR": cm[1, 1]})
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_title(model, fontsize=7.5)
    ax.set_xlabel("predicted")
axes[0].set_ylabel("true")
fig.suptitle("Mean row-normalised confusion matrix over 31 datasets (tuned, F1-matched threshold)", fontsize=8.5)
fig.tight_layout()
show(fig, FIG / "fig08_confusion_main.png")
confusion_main = pd.DataFrame(rate_rows)
confusion_main.to_csv(TAB / "T19_confusion_main_rates.csv", index=False)
display(confusion_main.round(4))

ROC_SETS = ["main_pima", "spambase", "openml_Bioresponse", "tic_tac_toe"]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
for ax, d in zip(axes, ROC_SETS):
    for fam, model in zip(FAMILIES, TUNED_MODELS):
        oof = tuned_oof(d, fam)
        fpr, tpr, _ = roc_curve(oof.y, oof.p)
        ax.plot(fpr, tpr, color=COLORS[fam], lw=1, label=f"{model.split(' (')[0]} {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.7)
    ax.set_title(d, fontsize=7.5); ax.set_xlabel("FPR"); ax.legend(fontsize=5.5, loc="lower right")
axes[0].set_ylabel("TPR")
fig.suptitle("Out-of-fold ROC curves, tuned models (legend: pooled AUC)", fontsize=8.5)
fig.tight_layout()
show(fig, FIG / "fig09_roc_main.png")
""")

md(r"""
### 7.7 The building block: one PILOT logistic tree vs one CART tree

Same 31 datasets and folds, default settings, 0.5 threshold (`results/main_v3`, run by
`run_main_v2 --study v3`).
""")

code(r"""
rows = []
for d in MAIN:
    for m in ("PILOT", "DecisionTree"):
        r = pd.read_csv(RESULTS / "main_v3" / d / f"cv__{m}.csv")
        rows.append({"dataset": d, "model": m, **r[["roc_auc", "accuracy", "f1_positive", "log_loss"]].mean()})
single = pd.DataFrame(rows).set_index(["dataset", "model"])
out = []
for metric, hi in (("roc_auc", True), ("accuracy", True), ("f1_positive", True), ("log_loss", False)):
    w = single[metric].unstack()
    d = (w.PILOT - w.DecisionTree) * (1 if hi else -1)
    out.append({"metric": metric, "PILOT": w.PILOT.mean(), "CART": w.DecisionTree.mean(),
                "W/T/L": wtl(d), "wilcoxon_p": signed_rank_p(d)})
single_tree = pd.DataFrame(out)
single_tree.to_csv(TAB / "T09_pilot_vs_cart.csv", index=False)
display(single_tree.round(4))
""")

# ----------------------------------------------------------------------------
md(r"""
## 8. Main study: 80/20 train–test split (3 seeds)

Same 31 datasets, stratified 80/20 split with seeds 42, 52 and 62, default models
(`run_main_v2 --study v3 --protocols holdout`). Metrics at 0.5, plus F1 at the F1 threshold
chosen on the training rows (`*_thr` runs). Values are averaged over the seeds per dataset.
The RaFFLE-FP hold-out run on Bioresponse was computed on the Linux workspace (same code and
seeds); all other runs on the project laptop. The cell ends with the hold-out performance chart
(`fig12_performance_holdout.png`).
""")

code(r"""
HOLD = {"RaFFLE-FP": "RaFFLE_FP", "Random Forest": "RandomForest", "XGBoost": "XGBoost", "LogReg": "LogReg"}
rows = []
for d in MAIN:
    for label, m in HOLD.items():
        base = pd.read_csv(RESULTS / "main_v3" / d / f"holdout__{m}.csv")
        thr = pd.read_csv(RESULTS / "main_v3" / d / f"holdout__{m}_thr.csv")
        rows.append({"dataset": d, "model": label,
                     **base[["accuracy", "precision", "recall", "f1_positive", "roc_auc", "log_loss"]].mean(),
                     "f1_at_threshold": thr.f1_positive.mean(), "n_seeds": len(base)})
hold = pd.DataFrame(rows).set_index(["dataset", "model"])
assert (hold.n_seeds == 3).all()
hold_means = hold.drop(columns="n_seeds").groupby(level="model").mean().loc[list(HOLD)]
hold_means.round(4).to_csv(TAB / "T10_holdout_means.csv")
display(hold_means.round(4))

hold_per = hold.rename(columns={"f1_positive": "f1"})
HIGHER["f1_at_threshold"] = True
stats_hold = compare(hold_per, list(HOLD), "RaFFLE-FP",
                     ["roc_auc", "log_loss", "accuracy", "precision", "recall", "f1", "f1_at_threshold"])
print("tie rule check (hold-out):", tie_gaps(hold_per, list(HOLD),
      ["roc_auc", "log_loss", "accuracy", "precision", "recall", "f1", "f1_at_threshold"]))
stats_hold.to_csv(TAB / "T11_holdout_stats.csv", index=False)
display(stats_hold.round(4))

# Performance chart for the hold-out protocol (default models, metrics at 0.5 + tuned-threshold F1)
cols = ["accuracy", "precision", "recall", "f1_positive", "f1_at_threshold", "roc_auc"]
names = ["Accuracy", "Precision", "Recall", "F1 (0.5)", "F1 (tuned t)", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
width = 0.2
for i, (label, fam) in enumerate(zip(HOLD, FAMILIES)):
    ax.bar(np.arange(len(cols)) + (i - 1.5) * width, hold_means.loc[label, cols], width,
           color=COLORS[fam], label=label, edgecolor="white", lw=0.5)
ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(names)
ax.set_ylim(0, 1.0); ax.set_ylabel("mean over 31 datasets x 3 seeds")
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
show(fig, FIG / "fig12_performance_holdout.png")
""")

# ----------------------------------------------------------------------------
md(r"""
## 9. Benchmark on 86 datasets and ablation

5-fold CV repeated with seeds 42, 52, 62 (`run_benchmark_v2`; RaFFLE-FP with
`--backend cpp`). The ablation follows the development of the classifier, each step
changing one thing:

| model | trees | max depth | features per node | forced split |
|---|---|---|---|---|
| RaFFLE (first version) | 30 | 4 | ≤ 7 | no |
| RaFFLE-F | 30 | 4 | ≤ 7 | depth 3 |
| RaFFLE-FP | 100 | 20 | all | depth 3 |
""")

code(r"""
files = [f for f in (RESULTS / "benchmark_v2").glob("*/*.csv")
         if f.stem.split("__")[1] in ("RaFFLE", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg",
                                       "DecisionTree", "PILOT")]
files += list((RESULTS / "benchmark_v2_cpp").glob("*/*__RaFFLE_FP.csv"))
bench_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
bench_df["model"] = bench_df.model.replace({"RaFFLE": "RaFFLE (first)", "RaFFLE_F": "RaFFLE-F",
                                            "RaFFLE_FP": "RaFFLE-FP", "RandomForest": "Random Forest",
                                            "DecisionTree": "CART", "PILOT": "PILOT (one tree)"})
B_MODELS = ["RaFFLE-FP", "RaFFLE-F", "RaFFLE (first)", "Random Forest", "XGBoost", "LogReg"]
bench_df["real"] = ~bench_df.dataset.map(lambda n: n.startswith(ARTIFICIAL_PREFIXES) or n in ARTIFICIAL)
bper = bench_df.groupby(["dataset", "model"])[["roc_auc", "log_loss", "accuracy", "f1_positive"]].mean()
real_sets = bench_df[bench_df.real].dataset.unique()
runs = bench_df.groupby("model").size()
print("runs per model:", runs.to_dict())
missing = [m for m in B_MODELS if runs.get(m, 0) != 86 * 3 * 5]
assert not missing, f"benchmark result files missing for {missing} (expected 86 datasets x 3 seeds x 5 folds)"

tables = []
for subset, idx in (("all 86", bper), ("65 real", bper.loc[list(real_sets)])):
    s = compare(idx, B_MODELS, "RaFFLE-FP", ["roc_auc", "log_loss", "accuracy"])
    s.insert(0, "subset", subset)
    tables.append(s)
bench_stats = pd.concat(tables)
print("tie rule check (86 datasets):", tie_gaps(bper, B_MODELS, ["roc_auc", "log_loss", "accuracy"]))
bench_stats.to_csv(TAB / "T12_benchmark_stats.csv", index=False)
display(bper.groupby(level="model").mean().loc[B_MODELS].round(4))
display(bench_stats.round(4))
""")

code(r"""
# Ablation: one change at a time (Wilcoxon signed-rank over the 86 datasets)
steps = [("RaFFLE (first)", "RaFFLE-F", "forced top split"),
         ("RaFFLE-F", "RaFFLE-FP", "paper forest size (100 trees, depth 20, all features)")]
rows = []
for a, b, change in steps:
    for metric, hi in (("roc_auc", True), ("log_loss", False), ("accuracy", True)):
        w = bper[metric].unstack()
        d = (w[b] - w[a]) * (1 if hi else -1)
        rows.append({"step": f"{a} -> {b}", "change": change, "metric": metric,
                     "before": w[a].mean(), "after": w[b].mean(),
                     "W/T/L": wtl(d), "wilcoxon_p": signed_rank_p(d)})
ablation = pd.DataFrame(rows)
ablation.to_csv(TAB / "T13_ablation.csv", index=False)
display(ablation.round(4))

# Performance chart: mean ROC-AUC rank on the benchmark
ranks = bench_stats[(bench_stats.subset == "all 86") & (bench_stats.metric == "roc_auc")]
r = pd.Series(dict(zip(ranks.vs, ranks.rank_other)))
r["RaFFLE-FP"] = ranks.rank_focus.iloc[0]
r = r.sort_values()
fig, ax = plt.subplots(figsize=(4.8, 2.4))
ax.barh(r.index[::-1], r.values[::-1], color=["#0072B2" if "RaFFLE" in m else "#999999" for m in r.index[::-1]])
ax.set_xlabel("mean ROC-AUC rank over 86 datasets (lower is better)")
ax.set_title("Benchmark ranks, 5-fold CV x 3 seeds", fontsize=8.5)
show(fig, FIG / "fig10_benchmark_ranks.png")
""")

md(r"""
### 9.1 Comparison with the state of the art in the RaFFLE paper's own measure

The RaFFLE paper [1] summarises its regression benchmark by a *relative* score: on each
dataset every method's score is divided by the best score of any method on that dataset, so
1 means "best on this dataset"; the relative scores are then averaged over datasets. The
same normalisation is applied here to ROC-AUC. Because a random classifier already reaches
AUC 0.5, relative AUC values are compressed towards 1 compared with relative R². The second
table gives the training cost: the median over the 31 datasets of each default model's fit
time divided by Random Forest's (5 folds, same machine, one process per job).
""")

code(r"""
def relative(wide):
    # Paper-style relative score: divide by the best model on each dataset, then average.
    rel = wide.div(wide.max(axis=1), axis=0)
    return rel.agg(["mean", "std"]).T.round(3)

rel_bench = relative(bper.roc_auc.unstack()[["RaFFLE-FP", "Random Forest", "XGBoost", "LogReg",
                                             "CART", "PILOT (one tree)"]])
rel_main_t = relative(per.roc_auc.unstack()[TUNED_MODELS])
rel_main_d = relative(per.roc_auc.unstack()[DEFAULT_MODELS])
display(Markdown("**Relative ROC-AUC, 86-dataset benchmark (default models)**")); display(rel_bench)
display(Markdown("**Relative ROC-AUC, 31-dataset main study, tuned models**")); display(rel_main_t)
display(Markdown("**Relative ROC-AUC, 31-dataset main study, default models**")); display(rel_main_d)

times = pd.concat([pd.read_csv(f) for f in TUNING_OUT.glob("*/*.csv")])
times = times[times.apply(lambda r: r.config == config_name(DEFAULTS[r.family]), axis=1)]
fit = times.groupby(["dataset", "family"]).fit_seconds.sum().unstack()
cost = pd.DataFrame({"median_fit_time_vs_RF": fit.div(fit.RandomForest, axis=0).median(),
                     "total_fit_seconds_31_datasets": fit.sum()}).rename(index=LABEL).round(2)
display(Markdown("**Training cost of the default models (5-fold CV, 31 datasets)**")); display(cost)

pd.concat({"benchmark86_default": rel_bench, "main31_tuned": rel_main_t,
           "main31_default": rel_main_d}).to_csv(TAB / "T15_relative_auc.csv")
cost.to_csv(TAB / "T16_fit_cost.csv")
""")

# ----------------------------------------------------------------------------
md(r"""
## 10. Conformal prediction sets

`run_conformal_v2 --study v3`: each of the 31 datasets gets a stratified four-way split of
about 50/15/15/20 % (train / validation, unused here / calibration / test) for each of 20
seeds (42, 52, …, 232). Models are fitted on the train part only; target coverage
1 − α = 0.90. The table compares standard and per-class (Mondrian)
conformal for the final models. *Set size* is the mean number of labels per set (1 or 2);
smaller is better at equal coverage.
""")

code(r"""
c = pd.read_csv(TAB.parent / "v2" / "R35_conformal_v3_20seeds.csv", header=[0, 1], index_col=[0, 1, 2])
c.columns = ["_".join(x for x in col if not x.startswith("Unnamed")).strip("_") for col in c.columns]
c = c[c.index.get_level_values(1).isin(["RaFFLE_FP", "RandomForest", "XGBoost", "LogReg"])]
c = c.rename(index={"RaFFLE_FP": "RaFFLE-FP", "RandomForest": "Random Forest"}, level=1)
conf_summary = (c.groupby(level=[2, 1])[["overall_coverage_mean", "coverage_minority_mean",
                                         "coverage_majority_mean", "average_set_size_mean"]].mean())
below = (c.coverage_minority_mean < 0.85).groupby(level=[2, 1]).sum().rename("datasets_minority_cov<0.85")
conf_summary = conf_summary.join(below)
conf_summary.round(3).to_csv(TAB / "T14_conformal.csv")
display(conf_summary.round(3))

for method in ("per_class", "standard"):
    size = c.xs(method, level=2).average_set_size_mean.unstack()
    HIGHER["set_size"] = False
    s = compare(size.stack().rename("set_size").to_frame(), list(size.columns.drop("RaFFLE-FP").insert(0, "RaFFLE-FP")),
                "RaFFLE-FP", ["set_size"])
    display(Markdown(f"**Set size, {method} conformal (RaFFLE-FP vs others)**")); display(s.round(4))

fig, ax = plt.subplots(figsize=(6.0, 2.6))
models = ["RaFFLE-FP", "Random Forest", "XGBoost", "LogReg"]
for i, method in enumerate(("standard", "per_class")):
    vals = [c.xs((m, method), level=[1, 2]).coverage_minority_mean.to_numpy() for m in models]
    bp = ax.boxplot(vals, positions=np.arange(4) * 2.6 + i, widths=0.8, patch_artist=True,
                    medianprops=dict(color="black"))
    for patch in bp["boxes"]:
        patch.set_facecolor("#D55E00" if method == "standard" else "#0072B2"); patch.set_alpha(0.6)
ax.axhline(0.9, ls="--", color="grey", lw=0.8)
ax.set_xticks(np.arange(4) * 2.6 + 0.5); ax.set_xticklabels(models)
ax.set_ylabel("minority-class coverage")
ax.legend([plt.Rectangle((0, 0), 1, 1, fc="#D55E00", alpha=0.6), plt.Rectangle((0, 0), 1, 1, fc="#0072B2", alpha=0.6)],
          ["standard", "per-class (Mondrian)"], fontsize=7, loc="lower right")
ax.set_title("Minority-class coverage over 31 datasets (target 0.90)", fontsize=8.5)
show(fig, FIG / "fig11_conformal_minority.png")
""")

# ----------------------------------------------------------------------------
md(r"""
## 11. C++ backend check

The C++ core must give the same model as the Python reference implementation. 86 datasets ×
3 seeds × 5 folds were fitted with both backends (`compare_backends.py`); the table shows
how many folds give an identical ROC-AUC and the speed-up of the C++ backend.
""")

code(r"""
cpp = pd.read_csv(TAB.parent / "v2" / "R31_cpp_vs_python.csv")
display(cpp[["model", "n_folds", "folds_identical_auc", "max_abs_fold_auc_diff", "mean_auc_python",
             "mean_auc_cpp", "median_speedup", "total_fit_hours_python", "total_fit_hours_cpp"]].round(4))
""")

# ----------------------------------------------------------------------------
md(r"""
## 12. Summary of findings

The numbers below are read from the tables computed above.
""")

code(r"""
def get(stats, metric, vs):
    r = stats[(stats.metric == metric) & (stats.vs == vs)].iloc[0]
    return f"W/T/L {r['W/T/L']}, Holm p = {r.holm_p:.3f}"

lines = [
    f"* Tuned RaFFLE mean ranks (31 datasets, CV): " +
    ", ".join(f"{m} {v:.2f}" for m, v in rank_table(stats_tuned, 'RaFFLE (tuned)').loc['RaFFLE (tuned)'].items()),
    f"* ROC-AUC, tuned RaFFLE vs tuned Random Forest: {get(stats_tuned, 'roc_auc', 'Random Forest (tuned)')}; "
    f"vs tuned XGBoost: {get(stats_tuned, 'roc_auc', 'XGBoost (tuned)')}",
    f"* Log loss vs tuned Random Forest: {get(stats_tuned, 'log_loss', 'Random Forest (tuned)')}; "
    f"vs tuned XGBoost: {get(stats_tuned, 'log_loss', 'XGBoost (tuned)')}",
    f"* Accuracy vs tuned XGBoost: {get(stats_tuned, 'accuracy', 'XGBoost (tuned)')}; "
    f"F1 vs tuned XGBoost: {get(stats_tuned, 'f1', 'XGBoost (tuned)')}",
    f"* Tuning effect on RaFFLE ROC-AUC: {summary.loc['RaFFLE-FP', 'roc_auc']:.4f} -> {summary.loc['RaFFLE (tuned)', 'roc_auc']:.4f}",
    f"* Hold-out (80/20, default models) ROC-AUC means: " +
    ", ".join(f"{m} {v:.4f}" for m, v in hold_means.roc_auc.items()),
    f"* Benchmark (86) ROC-AUC, RaFFLE-FP vs Random Forest: "
    f"{get(bench_stats[bench_stats.subset == 'all 86'], 'roc_auc', 'Random Forest')}",
    f"* Conformal: standard minority coverage {conf_summary.xs('standard').coverage_minority_mean.min():.2f}-"
    f"{conf_summary.xs('standard').coverage_minority_mean.max():.2f}; per-class "
    f"{conf_summary.xs('per_class').coverage_minority_mean.min():.2f}-{conf_summary.xs('per_class').coverage_minority_mean.max():.2f}",
]
display(Markdown("\n".join(lines)))
""")

md(r"""
**Limitations.** Settings for RaFFLE and Random Forest are chosen from out-of-bag predictions,
for XGBoost and LogReg from inner 3-fold CV. The XGBoost grid follows [1] and keeps the
learning rate and number of rounds fixed. Holm correction is applied within each metric.
**Grid asymmetry:** RaFFLE was tuned over 6 settings (alpha × features per node) with
max_depth fixed at 20, while Random Forest and XGBoost were tuned over their full grids from
[1] (max_depth included); RaFFLE's grid in [1] also tunes max_depth. This favours the
competitors, not RaFFLE. Tic-tac-toe (pure categorical interactions) remains the clearest
weakness. RaFFLE-FP is by far the slowest model to fit (T16). Consistency theory for the classifier and a human
study of the explanations were not done (future work).

**References.** [1] RaFFLE: A Powerful Random Forest Featuring Linear Extensions (arXiv preprint).
[2] J. Raymaekers, P. J. Rousseeuw, T. Verdonck, R. Yao, "Fast linear model trees by PILOT,"
*Machine Learning*, vol. 113, pp. 6561–6610, 2024. [3] J. Demšar, "Statistical comparisons of
classifiers over multiple data sets," *JMLR*, vol. 7, pp. 1–30, 2006.
""")


def to_nb(cells):
    nb_cells = []
    for i, (kind, src) in enumerate(cells):
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb_cells.append(cell)
    return {"cells": nb_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = pathlib.Path("CSCI447P013.ipynb")
    out.write_text(json.dumps(to_nb(CELLS), indent=1, ensure_ascii=False), encoding="utf-8")
    script = pathlib.Path("tools/_notebook_as_script.py")       # for testing without Jupyter
    script.write_text("\n\n".join(s for k, s in CELLS if k == "code"), encoding="utf-8")
    print(f"wrote {out} ({len(CELLS)} cells) and {script}")
