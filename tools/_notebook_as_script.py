# --- standard libraries -------------------------------------------------------
import pathlib
import time
import warnings

# --- scientific stack ---------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, confusion_matrix, log_loss,
                             accuracy_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from IPython.display import Image, Markdown, display

# --- project modules ----------------------------------------------------------
from pilot_classification import _cpp                                    # C++ core loader
from experiments.classification.run_main_v2 import STUDIES, CV_SEED, load_study
from experiments.classification.run_tuning_v3 import (GRIDS, DEFAULTS, OUT as TUNING_V3,
                                                      build as build_model, config_name)
from experiments.classification.run_tuning_v4 import OUT as TUNING_V4
from experiments.classification.data_v4 import changed_datasets, load_v4
from experiments.classification.run_benchmark_v2 import (ARTIFICIAL, ARTIFICIAL_PREFIXES,
                                                         datasets as benchmark_datasets)
from experiments.classification.analyze_main_v3 import holm
from experiments.classification.run_xgb_es import (GRID as XGB_ES_GRID, OUT as XGB_ES_OUT,
                                                   config_name as es_config_name)
from experiments.classification.run_lgbm_es import (GRID as LGBM_GRID, OUT as LGBM_OUT,
                                                    config_name as lgbm_config_name)

warnings.filterwarnings("ignore")          # convergence warnings of LogReg on wide data
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

FIG = pathlib.Path("report_figures/final"); FIG.mkdir(parents=True, exist_ok=True)
TAB = pathlib.Path("report_tables/final");  TAB.mkdir(parents=True, exist_ok=True)
EXP = pathlib.Path("report_tables/experiments")
RESULTS = pathlib.Path("experiments/classification/results")
for old in list(FIG.glob("*.png")) + list(TAB.glob("*.csv")):
    old.unlink()                           # outputs of earlier versions must not linger

plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
COLORS = {"RaFFLE": "#0072B2", "RandomForest": "#E69F00", "XGBoostES": "#009E73",
          "XGBoost": "#009E73", "LightGBM": "#56B4E9", "LogReg": "#CC79A7"}
MAIN = STUDIES["v3"]["datasets"]                         # the 31 main-study datasets
# LightGBM joins the main comparison only if its run is complete (run_lgbm_es.py)
HAS_LGBM = all((LGBM_OUT / d / f"LightGBM__{lgbm_config_name(c)}_pred.csv.gz").exists()
               for d in MAIN for c in LGBM_GRID)
FAMILIES = ["RaFFLE", "RandomForest", "XGBoostES"] + (["LightGBM"] if HAS_LGBM else []) + ["LogReg"]
NAME = {"RaFFLE": "RaFFLE", "RandomForest": "Random Forest", "XGBoostES": "XGBoost",
        "LightGBM": "LightGBM", "LogReg": "LogReg"}
TUNED = [NAME[f] for f in FAMILIES]                      # model labels of the main comparison
BASELINES = TUNED[1:]
CHANGED = changed_datasets()                             # datasets whose columns changed in v4


def show(fig, path):
    # Save the figure at 300 DPI for the report and embed the saved PNG.
    fig.savefig(path)
    plt.close(fig)
    display(Image(filename=str(path), width=760))


TIE_TOL = 1e-12
BOOT_N, BOOT_SEED = 10_000, 447


def snap_ties(d):
    d = np.asarray(d, dtype=float).copy()
    d[np.abs(d) <= TIE_TOL] = 0.0
    return d


def wtl(d):
    # Wins / ties / losses of RaFFLE; d = RaFFLE minus other, oriented so that > 0 is better.
    d = snap_ties(d)
    return f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"


def signed_rank_p(d):
    # Two-sided Wilcoxon signed-rank p-value, normal approximation; tied pairs are dropped.
    d = snap_ties(d)
    if not np.count_nonzero(d):
        return 1.0
    try:
        return float(wilcoxon(d, method="approx").pvalue)      # SciPy >= 1.9
    except TypeError:
        return float(wilcoxon(d, mode="approx").pvalue)        # older SciPy


def median_ci(d):
    # Median paired difference and its 95 % percentile bootstrap CI over datasets.
    d = snap_ties(d)
    rng = np.random.default_rng(BOOT_SEED)                    # same resamples for every call
    idx = rng.integers(0, len(d), size=(BOOT_N, len(d)))
    meds = np.median(d[idx], axis=1)
    return float(np.median(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


HIGHER = {"accuracy": True, "precision": True, "recall": True, "f1": True, "roc_auc": True,
          "mcc": True, "balanced_accuracy": True, "pr_auc": True, "log_loss": False,
          "brier": False, "log_loss_platt": False, "brier_platt": False, "log_loss_iso": False,
          "brier_iso": False, "f1_at_threshold": True, "f1_positive": True}
TESTED = ["log_loss", "log_loss_platt", "log_loss_iso", "roc_auc", "brier"]


def paired(per, focus, others, metrics, tested=TESTED):
    # RaFFLE (focus) vs each model in `others`: means, W/T/L, median difference + bootstrap CI,
    # and (for metrics in `tested`) Wilcoxon p with Holm correction over `others`.
    out = []
    for metric in metrics:
        wide = per[metric].unstack()[[focus] + others].dropna()
        rows = []
        for o in others:
            raw = (wide[focus] - wide[o]).to_numpy()                 # focus minus other
            better = raw if HIGHER[metric] else -raw                 # > 0: focus better
            med, lo, hi = median_ci(raw)
            rows.append({"metric": metric, "vs": o, "focus_mean": wide[focus].mean(),
                         "other_mean": wide[o].mean(), "W/T/L": wtl(better),
                         "median_diff": med, "ci_low": lo, "ci_high": hi,
                         "mean_diff": float(raw.mean()), "n_datasets": len(raw),
                         "raw_p": signed_rank_p(better) if metric in tested else np.nan})
        if metric in tested:
            for r, ph in zip(rows, holm(np.array([r["raw_p"] for r in rows]))):
                r["holm_p"] = ph
        for r in rows:
            r.setdefault("holm_p", np.nan)
            # mean-vs-median discordance: the mean and the median difference point different ways
            r["mean_median_discordant"] = bool(np.sign(r["mean_diff"]) * np.sign(r["median_diff"]) < 0)
        out += rows
    return pd.DataFrame(out)


import importlib.metadata, platform
versions = {"python": platform.python_version()}
for key, dist in (("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"), ("scipy", "scipy"),
                  ("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("matplotlib", "matplotlib"),
                  ("pmlb", "pmlb"), ("nbconvert", "nbconvert")):
    try:
        versions[key] = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        versions[key] = "not installed"
pd.Series(versions, name="version").to_csv(TAB / "T00_versions.csv")
print(versions)
print("C++ core available:", _cpp.available())
print("Datasets whose columns change in data version 4:", CHANGED)

def flow_diagram(rows, path, width=7.2):
    # Left-to-right block diagram; boxes in a lane are joined by arrows, lanes by elbow arrows
    # except the last (implementation) lane.
    n_cols = max(len(r) for r in rows)
    fig, ax = plt.subplots(figsize=(width, 1.05 * len(rows) + 0.2))
    ax.set_xlim(0, n_cols); ax.set_ylim(0, len(rows)); ax.axis("off")
    arrow = dict(arrowstyle="-|>", lw=0.9, color="#333333")
    for r, lane in enumerate(rows):
        y = len(rows) - r - 0.5
        for c, (text, colour) in enumerate(lane):
            ax.add_patch(FancyBboxPatch((c + 0.06, y - 0.36), 0.88, 0.72,
                                        boxstyle="round,pad=0.02", fc=colour, ec="#333333", lw=0.8))
            ax.text(c + 0.5, y, text, ha="center", va="center", fontsize=6.9)
            if c < len(lane) - 1:
                ax.annotate("", xy=(c + 1.06, y), xytext=(c + 0.94, y), arrowprops=arrow)
        if r < len(rows) - 2:
            last = len(lane) - 1 + 0.5
            ax.plot([last, last, 0.5], [y - 0.38, y - 0.5, y - 0.5], color="#333333", lw=0.9)
            ax.annotate("", xy=(0.5, y - 0.62), xytext=(0.5, y - 0.5), arrowprops=arrow)
    ax.plot([0.05, n_cols - 0.05], [1.0, 1.0], ls="--", color="#999999", lw=0.7)
    show(fig, path)

DATA, MODEL, EVAL, OUTC, IMPL = "#E8F1FA", "#FDF0DC", "#E5F4E4", "#F3E8F7", "#EEEEEE"
flow_diagram(
    [[("86 binary datasets\n(PMLB, OpenML-CC18,\nUCI, scikit-learn)", DATA),
      ("Selection rule\nreal, ≥500 rows,\n≥134 minority rows", DATA),
      ("31 datasets; one-hot\nnominal features;\nmedian imputation", DATA),
      ("5-fold stratified CV\n(seed 42) and 80/20\nhold-out (3 seeds)", EVAL)],
     [("Fit every grid setting\nRaFFLE, RF, XGBoost,\n" + ("LightGBM, " if HAS_LGBM else "") + "LogReg", MODEL),
      ("Validation probs of\ntraining rows (OOB /\ninner 3-fold CV)", MODEL),
      ("Choose setting (lowest\nvalidation log loss)\nand threshold", MODEL),
      ("Test-fold\nprobabilities", EVAL)],
     [("Metrics: accuracy,\nprecision, recall, F1,\nROC-AUC, log loss", EVAL),
      ("Per dataset: wins/\nties/losses, median\ndifference + CI", EVAL),
      ("Wilcoxon test + Holm\n(log loss, ROC-AUC)", EVAL),
      ("Conformal sets:\nstandard vs\nper-class", OUTC)],
     [("Experiment runners\n→ result files\n(.csv, .csv.gz)", IMPL),
      ("RaFFLEClassifier\n(scikit-learn API)", IMPL),
      ("PILOT logistic tree\nper bootstrap sample", IMPL),
      ("C++17 core via ctypes;\nthis notebook builds\nall tables and figures", IMPL)]],
    FIG / "fig01_methodology.png")

REG = pd.read_csv("Output/reduced_run/results_10k.csv")
REG["family"] = REG.model.str.split(" - ").str[0]
reg_per = REG.groupby(["id", "family", "model"]).r2.mean().reset_index()
reg_best = reg_per.loc[reg_per.groupby(["id", "family"]).r2.idxmax()].copy()
reg_best["r2c"] = reg_best.r2.clip(lower=0)
reg_best["denom"] = reg_best.groupby("id").r2c.transform("max")
reg_used = reg_best[reg_best.denom > 0].copy()
reg_used["rel"] = reg_used.r2c / reg_used.denom
FAM = {"CPF": "RaFFLE", "CPILOT": "PILOT", "RF": "Random Forest", "XGB": "XGBoost",
       "CART": "CART", "Ridge": "Ridge", "Lasso": "Lasso"}
PAPER_T2 = {"RaFFLE": (0.99, 0.02), "PILOT": (0.91, 0.15), "Random Forest": (0.92, 0.09),   # RaFFLE paper,
            "XGBoost": (0.90, 0.15), "CART": (0.64, 0.28), "Ridge": (0.59, 0.33),          # Table 2
            "Lasso": (0.58, 0.31)}
rr = reg_used.groupby("family").rel.agg(["mean", "std", "count"])
rr.index = [FAM[i] for i in rr.index]
rr["paper_mean"] = [PAPER_T2[i][0] for i in rr.index]
rr["paper_sd"] = [PAPER_T2[i][1] for i in rr.index]
rr["rank_ours"] = rr["mean"].rank(ascending=False, method="min").astype(int)
rr["rank_paper"] = rr["paper_mean"].rank(ascending=False, method="min").astype(int)
rr = rr.sort_values("mean", ascending=False)
rr.index.name = "method"
rr.attrs = {}
reg_info = pd.Series({"datasets_in_file": REG.id.nunique(), "datasets_used": reg_used.id.nunique(),
                      "pmlb": sum(i.startswith("pmlb") for i in reg_used.id.unique()),
                      "uci": sum(i.startswith("uci") for i in reg_used.id.unique()),
                      "max_rows": int(REG.n_samples.max()), "folds": REG.fold.nunique()})
rr.to_csv(TAB / "T27_regression_reproduction.csv")
reg_info.to_csv(TAB / "T27b_regression_reproduction_info.csv", header=["value"])
display(rr.round(3)); display(reg_info)

sel = pd.read_csv(EXP / "dataset_selection_counts.csv")
def source_of(n):
    if n.startswith("openml_"):
        return "OpenML-CC18"
    return {"main_pima": "OpenML (Pima)", "main_banknote": "UCI", "main_breast_cancer_wdbc": "scikit-learn"}.get(n, "PMLB")
sel["source"] = sel.dataset.map(source_of)
sel["step1_real"] = ~sel.artificial
sel["step2_rows"] = sel.step1_real & (sel.rows >= 500)
sel["step3_minority"] = sel.step2_rows & (sel.minority >= 134)
inclusion = sel.groupby("source")[["dataset", "step1_real", "step2_rows", "step3_minority"]].agg(
    {"dataset": "count", "step1_real": "sum", "step2_rows": "sum", "step3_minority": "sum"})
inclusion.loc["total"] = inclusion.sum()
inclusion.columns = ["candidates", "real", "real, >=500 rows", "and >=134 minority rows"]
inclusion.to_csv(TAB / "T01b_inclusion_counts.csv")
display(inclusion)
assert set(sel[sel.step3_minority].dataset) == set(MAIN)

rows = []
for name in MAIN:
    X, y = load_v4(name)
    X3, _ = load_study(name, "v3")
    rows.append({"dataset": name, "rows": len(y), "features_v3": X3.shape[1], "features": X.shape[1],
                 "minority_rows": int(min(y.sum(), len(y) - y.sum())),
                 "minority_share": round(min(y.mean(), 1 - y.mean()), 3),
                 "missing_values": int(np.isnan(X).sum())})
data_table = pd.DataFrame(rows).sort_values("rows").reset_index(drop=True)
nominal = pd.read_csv(EXP / "nominal_features.csv")
data_table = data_table.merge(nominal[["dataset", "source", "nominal", "reviewed", "encoding_v3", "encoding_v4"]],
                              on="dataset")
data_table.to_csv(TAB / "T01_main_study_datasets.csv", index=False)
display(data_table)

GRID_T = np.round(np.arange(0.05, 0.951, 0.01), 2)


def confusion_counts(y, p, thresholds):
    pred = p[None, :] >= np.asarray(thresholds)[:, None]
    pos = (y == 1)[None, :]
    return [a.sum(1).astype(float) for a in (pred & pos, pred & ~pos, ~pred & ~pos, ~pred & pos)]


def scores_from_counts(tp, fp, tn, fn):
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


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recalibrated(vy, vp, tp_):
    # Platt and isotonic maps fitted on the validation (training-row) predictions only.
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(vp)[:, None], vy)
    p_platt = platt.predict_proba(logit(tp_)[:, None])[:, 1]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(vp, vy)
    return p_platt, iso.predict(tp_)


def evaluate_fold(val, test):
    vy, vp = val.y.to_numpy(), val.p.to_numpy()
    ok = np.isfinite(vp); vy, vp = vy[ok], vp[ok]            # rows with an OOB prediction
    ty, tp_ = test.y.to_numpy(), test.p.to_numpy()
    p_platt, p_iso = recalibrated(vy, vp, tp_)
    v = scores_from_counts(*confusion_counts(vy, vp, GRID_T))
    thr = {m: float(GRID_T[int(np.argmax(v[m]))]) for m in ("f1", "mcc", "balanced_accuracy", "accuracy")}
    at = lambda t: {k: float(s[0]) for k, s in scores_from_counts(*confusion_counts(ty, tp_, [t])).items()}
    f1t, acct = at(thr["f1"]), at(thr["accuracy"])
    half = at(0.5 + 1e-12)
    return {"val_log_loss": clipped_log_loss(vy, vp),
            "roc_auc": roc_auc_score(ty, tp_), "pr_auc": average_precision_score(ty, tp_),
            "log_loss": clipped_log_loss(ty, tp_), "brier": float(np.mean((tp_ - ty) ** 2)),
            "log_loss_platt": clipped_log_loss(ty, p_platt), "brier_platt": float(np.mean((p_platt - ty) ** 2)),
            "log_loss_iso": clipped_log_loss(ty, p_iso), "brier_iso": float(np.mean((p_iso - ty) ** 2)),
            "accuracy": acct["accuracy"], "precision": f1t["precision"], "recall": f1t["recall"],
            "f1": f1t["f1"], "mcc": at(thr["mcc"])["mcc"],
            "balanced_accuracy": at(thr["balanced_accuracy"])["balanced_accuracy"],
            **{f"{k}@0.5": half[k] for k in ("accuracy", "f1", "recall", "precision")},
            **{f"thr_{k}": t for k, t in thr.items()}}


def result_dir(fam, d):
    # Where the predictions of family `fam` on dataset `d` live (data version 4).
    if fam == "XGBoostES":
        return XGB_ES_OUT
    if fam == "LightGBM":
        return LGBM_OUT
    return TUNING_V4 if d in CHANGED else TUNING_V3


# (family, grid, file-name function, default setting, tuned label, default label)
SOURCES = [
    ("RaFFLE", GRIDS["RaFFLE"], config_name, DEFAULTS["RaFFLE"], "RaFFLE", "RaFFLE (default)"),
    ("RandomForest", GRIDS["RandomForest"], config_name, DEFAULTS["RandomForest"], "Random Forest",
     "Random Forest (default)"),
    ("XGBoostES", XGB_ES_GRID, es_config_name, None, "XGBoost", None),
    ("LogReg", GRIDS["LogReg"], config_name, DEFAULTS["LogReg"], "LogReg", "LogReg (default)"),
    ("XGBoost", GRIDS["XGBoost"], config_name, DEFAULTS["XGBoost"], "XGBoost (300 rounds, tuned)",
     "XGBoost (default)"),
] + ([("LightGBM", LGBM_GRID, lgbm_config_name, None, "LightGBM", None)] if HAS_LGBM else [])
print("LightGBM in the main comparison:", HAS_LGBM)
missing = [str(result_dir(fam, d) / d / f"{fam}__{name(cfg)}_pred.csv.gz")
           for fam, grid, name, *_ in SOURCES for d in MAIN for cfg in grid
           if not (result_dir(fam, d) / d / f"{fam}__{name(cfg)}_pred.csv.gz").exists()]
assert not missing, f"{len(missing)} result files missing, e.g. {missing[:2]}"

t0 = time.perf_counter()
fold_rows, picks = [], []
for d in MAIN:
    for fam, grid, name, default_cfg, tuned_label, default_label in SOURCES:
        per_cfg = {}
        for cfg in grid:
            pred = pd.read_csv(result_dir(fam, d) / d / f"{fam}__{name(cfg)}_pred.csv.gz")
            per_cfg[name(cfg)] = {f: evaluate_fold(g[g.part == "val"], g[g.part == "test"])
                                  for f, g in pred.groupby("fold")}
        for fold in sorted(next(iter(per_cfg.values()))):
            best = min(per_cfg, key=lambda n: per_cfg[n][fold]["val_log_loss"])   # tuning rule
            picks.append({"dataset": d, "family": fam, "fold": fold, "setting": best})
            variants = [("tuned", best, tuned_label)]
            if default_cfg is not None:
                variants.append(("default", name(default_cfg), default_label))
            for variant, cfg, label in variants:
                fold_rows.append({"dataset": d, "family": fam, "variant": variant, "fold": fold,
                                  "setting": cfg, "model": label, **per_cfg[cfg][fold]})
folds = pd.DataFrame(fold_rows)
picks = pd.DataFrame(picks)
per = folds.groupby(["dataset", "model"]).mean(numeric_only=True)
print(f"{folds.dataset.nunique()} datasets x {folds.fold.nunique()} folds, {folds.model.nunique()} models; "
      f"{time.perf_counter() - t0:.0f} s")

def tuned_oof(d, fam):
    # Out-of-fold test predictions of the tuned setting of `fam` on dataset d.
    parts = []
    for fold, setting in picks[(picks.dataset == d) & (picks.family == fam)][["fold", "setting"]].values:
        pred = pd.read_csv(result_dir(fam, d) / d / f"{fam}__{setting}_pred.csv.gz")
        parts.append(pred[(pred.fold == fold) & (pred.part == "test")])
    return pd.concat(parts)


def tuned_oof_platt(d, fam):
    # The same predictions after the fold's Platt map (fitted on that fold's validation rows).
    parts = []
    for fold, setting in picks[(picks.dataset == d) & (picks.family == fam)][["fold", "setting"]].values:
        pred = pd.read_csv(result_dir(fam, d) / d / f"{fam}__{setting}_pred.csv.gz")
        val, test = pred[(pred.fold == fold) & (pred.part == "val")], pred[(pred.fold == fold) & (pred.part == "test")].copy()
        ok = np.isfinite(val.p.to_numpy())
        test["p"] = recalibrated(val.y.to_numpy()[ok], val.p.to_numpy()[ok], test.p.to_numpy())[0]
        parts.append(test)
    return pd.concat(parts)


def calibration_stats(y, p, bins=10):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
              for b in range(bins) if (idx == b).any())
    return {"cal_slope": float(lr.coef_[0, 0]), "cal_intercept": float(lr.intercept_[0]), "ece": float(ece)}


OOF = {(d, fam): tuned_oof(d, fam) for d in MAIN for fam in FAMILIES}
OOF_PLATT = {(d, fam): tuned_oof_platt(d, fam) for d in MAIN for fam in FAMILIES}
cal = pd.DataFrame([{"dataset": d, "model": NAME[fam],
                     **calibration_stats(OOF[(d, fam)].y.to_numpy(), OOF[(d, fam)].p.to_numpy())}
                    for d in MAIN for fam in FAMILIES]).set_index(["dataset", "model"])
cal.to_csv(TAB / "T20c_calibration_per_dataset.csv")

COLS = ["log_loss", "log_loss_platt", "log_loss_iso", "roc_auc", "brier", "brier_platt", "brier_iso",
        "accuracy", "precision", "recall", "f1", "mcc", "balanced_accuracy", "pr_auc",
        "accuracy@0.5", "f1@0.5", "recall@0.5", "precision@0.5"]
ALL = TUNED + ["XGBoost (300 rounds, tuned)", "RaFFLE (default)", "Random Forest (default)",
               "XGBoost (default)", "LogReg (default)"]
means = per[COLS].groupby(level="model").mean().loc[ALL]
sds = per[COLS].groupby(level="model").std().loc[ALL]

# fit time of the chosen setting per fold (final fit only)
time_files = [(fam, f) for fam, *_ in SOURCES for d in MAIN
              for f in (result_dir(fam, d) / d).glob(f"{fam}__*.csv") if not f.name.endswith("_pred.csv.gz")]
times = pd.concat([pd.read_csv(f).assign(family=fam) for fam, f in time_files], ignore_index=True)
times["setting"] = times.config
chosen_t = picks.merge(times[["dataset", "family", "fold", "setting", "fit_seconds"]],
                       on=["dataset", "family", "fold", "setting"], how="left")
assert chosen_t.fit_seconds.notna().all()
fit_t = chosen_t.groupby(["dataset", "family"]).fit_seconds.sum().unstack()
cost = pd.DataFrame({"median_fit_time_vs_RF": fit_t.div(fit_t.RandomForest, axis=0).median(),
                     "total_fit_seconds": fit_t.sum()})
cost.index = [NAME.get(f, "XGBoost (300 rounds, tuned)") for f in cost.index]
cost.to_csv(TAB / "T16_fit_cost_tuned.csv")

main_table = pd.DataFrame(index=TUNED)
for c in ["log_loss", "log_loss_platt", "log_loss_iso", "roc_auc", "brier", "accuracy", "precision", "recall", "f1"]:
    main_table[c + "_mean"] = means.loc[TUNED, c]
    main_table[c + "_sd"] = sds.loc[TUNED, c]
slope = cal.cal_slope.groupby(level="model")
main_table["cal_slope_median"] = slope.median().loc[TUNED]
main_table["cal_slope_q1"] = slope.quantile(0.25).loc[TUNED]
main_table["cal_slope_q3"] = slope.quantile(0.75).loc[TUNED]
main_table["ece_mean"] = cal.ece.groupby(level="model").mean().loc[TUNED]
main_table["fit_time_vs_RF"] = cost.loc[TUNED, "median_fit_time_vs_RF"]
main_table.to_csv(TAB / "T03_main_results.csv")
means.to_csv(TAB / "T03b_all_models_means.csv")
sds.to_csv(TAB / "T03c_all_models_sd.csv")
display(main_table.round(3).T)

EXPLORATORY = ["accuracy", "precision", "recall", "f1", "mcc", "balanced_accuracy", "pr_auc",
               "accuracy@0.5", "f1@0.5", "recall@0.5", "precision@0.5"]
for k in ("accuracy@0.5", "f1@0.5", "recall@0.5", "precision@0.5"):
    HIGHER[k] = True
stats_tuned = paired(per, "RaFFLE", BASELINES, TESTED + EXPLORATORY)
stats_tuned.to_csv(TAB / "T04_stats_tuned.csv", index=False)
display(stats_tuned[stats_tuned.metric.isin(TESTED)].round(4))
display(Markdown("**Exploratory metrics (no test)**"))
display(stats_tuned[~stats_tuned.metric.isin(TESTED)].drop(columns=["raw_p", "holm_p"]).round(4))

# calibration slope: median paired difference only (descriptive)
w = cal.cal_slope.unstack()
slope_rows = [{"vs": o, "median_diff": median_ci((w["RaFFLE"] - w[o]).to_numpy())[0],
               "ci_low": median_ci((w["RaFFLE"] - w[o]).to_numpy())[1],
               "ci_high": median_ci((w["RaFFLE"] - w[o]).to_numpy())[2]} for o in BASELINES]
display(Markdown("**Calibration slope, RaFFLE minus baseline**")); display(pd.DataFrame(slope_rows).round(3))

diff_rows = []
for metric in TESTED:
    wide = per[metric].unstack()
    for o in BASELINES:
        for d, v in (wide["RaFFLE"] - wide[o]).items():
            diff_rows.append({"metric": metric, "vs": o, "dataset": d, "diff": float(v)})
per_diff = pd.DataFrame(diff_rows)
per_diff.to_csv(TAB / "T03d_paired_per_dataset.csv", index=False)
ext = per_diff[per_diff.metric == "log_loss"].loc[lambda t: t["diff"].abs().groupby(t.vs).transform("max") == t["diff"].abs()]
display(Markdown("**Largest absolute log-loss difference per baseline**")); display(ext.round(4))

drv = []
for _, r in stats_tuned[stats_tuned.metric.isin(TESTED) & stats_tuned.mean_median_discordant].iterrows():
    g = per_diff[(per_diff.metric == r.metric) & (per_diff.vs == r.vs)].set_index("dataset")["diff"]
    top = g.idxmax() if r.mean_diff > 0 else g.idxmin()
    rest = g.drop(top)
    drv.append({"metric": r.metric, "vs": r.vs, "mean_diff": r.mean_diff, "median_diff": r.median_diff,
                "driver": top, "driver_diff": float(g[top]), "mean_diff_without_driver": float(rest.mean()),
                "median_diff_without_driver": float(rest.median()),
                "agrees_without_driver": bool(np.sign(rest.mean()) == np.sign(r.median_diff))})
drivers = pd.DataFrame(drv)
drivers.to_csv(TAB / "T04c_discordance_drivers.csv", index=False)
display(drivers.round(4))

times["total_seconds"] = times.fit_seconds + times.validation_seconds.fillna(0)
tot = times.groupby(["dataset", "family"]).total_seconds.sum().unstack()
ratio = tot.div(tot.RandomForest, axis=0)
same = [d for d in MAIN if d not in CHANGED]
cost_all = pd.DataFrame({"median_total_vs_RF_31": ratio.median(),
                         "median_total_vs_RF_23_laptop": ratio.loc[same].median(),
                         "total_seconds_31": tot.sum(),
                         "settings": pd.Series({fam: len(grid) for fam, grid, *_ in SOURCES})})
cost_all.index = [NAME.get(f, "XGBoost (300 rounds, tuned)") for f in cost_all.index]
cost_all.to_csv(TAB / "T16b_cost_with_tuning.csv")
display(cost_all.round(3))

# RaFFLE's time relative to each family, per dataset: final fit of the chosen setting only, and
# with tuning (all settings, fit + validation); medians over datasets
rel = pd.DataFrame({"median_RaFFLE_fit_over_family": fit_t.rdiv(fit_t.RaFFLE, axis=0).median(),
                    "median_RaFFLE_total_over_family_31": tot.rdiv(tot.RaFFLE, axis=0).median(),
                    "median_RaFFLE_total_over_family_23_laptop": tot.loc[same].rdiv(tot.loc[same].RaFFLE, axis=0).median()})
rel.index = [NAME.get(f, "XGBoost (300 rounds, tuned)") for f in rel.index]
rel.to_csv(TAB / "T16c_raffle_time_ratio.csv")
display(rel.round(2))

LEAF_OUT = RESULTS / "rf_leaf_check"
def rf_leaf_tuned(d):
    names = []
    for leaf in (5, 10, 20):
        for cfg in GRIDS["RandomForest"]:
            n = config_name(cfg)
            path = (result_dir("RandomForest", d) / d / f"RandomForest__{n}_pred.csv.gz" if leaf == 5
                    else LEAF_OUT / d / f"RandomForest__{n}_leaf-{leaf}_pred.csv.gz")
            names.append((f"{n}_leaf-{leaf}", pd.read_csv(path)))
    rows, picks = [], []
    for fold in range(1, 6):
        best = min(names, key=lambda t: clipped_log_loss(*(lambda v: (v.y.to_numpy()[np.isfinite(v.p.to_numpy())],
                   v.p.to_numpy()[np.isfinite(v.p.to_numpy())]))(t[1][(t[1].fold == fold) & (t[1].part == "val")])))
        g = best[1][(best[1].fold == fold) & (best[1].part == "test")]
        ty, tp_ = g.y.to_numpy(), g.p.to_numpy()
        rows.append({"log_loss": clipped_log_loss(ty, tp_), "roc_auc": roc_auc_score(ty, tp_),
                     "brier": float(np.mean((tp_ - ty) ** 2))})
        picks.append(int(best[0].split("leaf-")[1]))
    return pd.DataFrame(rows).mean(), picks

if LEAF_OUT.exists():
    leaf_rows, leaf_picks = [], []
    for d in MAIN:
        m_, pk = rf_leaf_tuned(d)
        leaf_rows.append({"dataset": d, "model": "Random Forest (leaf tuned)", **m_.to_dict()})
        leaf_picks += pk
    lf = pd.DataFrame(leaf_rows).set_index(["dataset", "model"])
    both = pd.concat([per[["log_loss", "roc_auc", "brier"]].xs("RaFFLE", level="model", drop_level=False), lf])
    leaf_tab = paired(both, "RaFFLE", ["Random Forest (leaf tuned)"], ["log_loss", "roc_auc", "brier"], tested=[])
    picks_s = pd.Series(leaf_picks).value_counts().sort_index()
    leaf_tab["folds_leaf5"], leaf_tab["folds_leaf10"], leaf_tab["folds_leaf20"] = picks_s.get(5, 0), picks_s.get(10, 0), picks_s.get(20, 0)
    leaf_tab.to_csv(TAB / "T26_rf_leaf_check.csv", index=False)
    display(leaf_tab.round(4))
else:
    print("results/rf_leaf_check not found: run experiments/classification/run_rf_leaf_check.py first")

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
rng_j = np.random.default_rng(0)                           # horizontal jitter only
PAIR_BASE = ["Random Forest", "XGBoost"] + (["LightGBM"] if HAS_LGBM else [])
clip_rows = []
for ax, metric, title in zip(axes, ("log_loss", "roc_auc"), ("Log loss (lower is better)", "ROC-AUC (higher is better)")):
    wide = per[metric].unstack()
    dl = {o: (wide["RaFFLE"] - wide[o]) for o in PAIR_BASE}
    # axis rule: if one dataset lies more than 3x further from 0 (largest |difference| over the
    # baselines) than every other dataset, the axis is cut at 1.25x the next dataset's largest
    # |difference|; that dataset's points are drawn at the axis edge (triangles) and labelled
    by_ds = pd.concat(dl, axis=1).abs().max(axis=1).sort_values(ascending=False)
    lim = by_ds.iloc[0] * 1.08
    if by_ds.iloc[0] > 3 * by_ds.iloc[1]:
        lim = by_ds.iloc[1] * 1.25
    for i, o in enumerate(PAIR_BASE):
        v = dl[o]
        inside = v.abs() <= lim
        x = i + rng_j.uniform(-0.15, 0.15, len(v))
        ax.scatter(x[inside.to_numpy()], v[inside], s=9, color=COLORS["RaFFLE"], alpha=0.7, lw=0)
        for (d, val), xx in zip(v[~inside].items(), x[~inside.to_numpy()]):
            yy = np.sign(val) * lim * 0.97
            ax.scatter([xx], [yy], marker="v" if val < 0 else "^", s=22, color=COLORS["RaFFLE"])
            ax.annotate(f"{d}\n{val:+.3f}", (xx, yy), xytext=(4, 4 if val < 0 else -14), textcoords="offset points", fontsize=6)
            clip_rows.append({"metric": metric, "vs": o, "dataset": d, "diff": float(val), "axis_limit": lim})
        med, lo, hi = median_ci(v.to_numpy())
        ax.errorbar(i + 0.32, med, yerr=[[med - lo], [hi - med]], fmt="D", color="black", ms=4, capsize=3, lw=1)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(PAIR_BASE))); ax.set_xticklabels([f"− {o.replace('Random Forest', 'RF')}" for o in PAIR_BASE], fontsize=8)
    ax.set_title(title, fontsize=9); ax.set_xlim(-0.5, len(PAIR_BASE) - 0.4)
axes[0].set_ylabel("RaFFLE minus baseline, per dataset")
fig.tight_layout()
pd.DataFrame(clip_rows, columns=["metric", "vs", "dataset", "diff", "axis_limit"]).to_csv(TAB / "T03e_fig2_clipped_points.csv", index=False)
show(fig, FIG / "fig02_paired_differences.png")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
rel_rows = []
for ax, source, tag in zip(axes, (OOF, OOF_PLATT), ("before calibration", "after Platt scaling")):
    for fam in FAMILIES:
        pooled = pd.concat([source[(d, fam)] for d in MAIN])
        p_, y_ = pooled.p.to_numpy(), pooled.y.to_numpy()
        idx = np.clip(np.digitize(p_, np.linspace(0, 1, 11)) - 1, 0, 9)
        pts = [(p_[idx == b].mean(), y_[idx == b].mean(), int((idx == b).sum())) for b in range(10) if (idx == b).any()]
        rel_rows += [{"panel": tag, "model": NAME[fam], "bin": b, "mean_pred": a, "observed": o, "rows": n}
                     for b, (a, o, n) in enumerate(pts)]
        ax.plot([a for a, _, _ in pts], [o for _, o, _ in pts], "o-", ms=2.5, lw=1, color=COLORS[fam], label=NAME[fam])
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set_title(tag, fontsize=8.5); ax.set_xlabel("mean predicted probability")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("observed frequency"); axes[0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
show(fig, FIG / "fig03_reliability.png")
pd.DataFrame(rel_rows).to_csv(TAB / "T20b_reliability_bins.csv", index=False)

fig, axes = plt.subplots(1, len(FAMILIES), figsize=(7.2, 1.9))
rate_rows, count_rows = [], []
for ax, fam in zip(axes, FAMILIES):
    rates, total = [], np.zeros((2, 2))
    for d in MAIN:
        oof = OOF[(d, fam)]
        thr = folds[(folds.dataset == d) & (folds.model == NAME[fam])].set_index("fold").thr_f1
        yhat = (oof.p.to_numpy() >= oof.fold.map(thr).to_numpy()).astype(int)
        cm = confusion_matrix(oof.y, yhat, labels=[0, 1])
        total += cm
        rates.append(cm / cm.sum(axis=1, keepdims=True))
    cm = np.mean(rates, axis=0)
    rate_rows.append({"model": NAME[fam], "TNR": cm[0, 0], "FPR": cm[0, 1], "FNR": cm[1, 0], "TPR": cm[1, 1]})
    count_rows.append({"model": NAME[fam], "TN": int(total[0, 0]), "FP": int(total[0, 1]),
                       "FN": int(total[1, 0]), "TP": int(total[1, 1])})
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_title(NAME[fam], fontsize=9); ax.set_xlabel("predicted", fontsize=8)
axes[0].set_ylabel("true")
fig.tight_layout()
show(fig, FIG / "fig04_confusion_main.png")
pd.DataFrame(rate_rows).to_csv(TAB / "T19_confusion_rates.csv", index=False)
pd.DataFrame(count_rows).to_csv(TAB / "T18_confusion_counts.csv", index=False)
display(pd.DataFrame(rate_rows).round(3)); display(pd.DataFrame(count_rows))

dll = (per.log_loss.unstack()["RaFFLE"] - per.log_loss.unstack()["Random Forest"]).sort_values()
MEDIAN_SET = dll.index[len(dll) // 2]                       # 31 datasets: the 16th of the sorted differences
print("Dataset with the median RaFFLE - RF log-loss difference:", MEDIAN_SET, f"({dll[MEDIAN_SET]:+.4f})")
ROC_SETS = [MEDIAN_SET, "tic_tac_toe"]
pd.DataFrame({"role": ["median RaFFLE-RF log-loss difference", "weakest dataset (chosen after results)"],
              "dataset": ROC_SETS}).to_csv(TAB / "T21_roc_datasets.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, d, tag in zip(axes, ROC_SETS, ("median log-loss difference", "weakest dataset, chosen after seeing results")):
    for fam in FAMILIES:
        oof = OOF[(d, fam)]
        fpr, tpr, _ = roc_curve(oof.y, oof.p)
        ax.plot(fpr, tpr, color=COLORS[fam], lw=1, label=f"{NAME[fam]} {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.7)
    ax.set_title(f"{d} ({tag})", fontsize=8); ax.set_xlabel("false positive rate"); ax.legend(fontsize=8, loc="lower right", title="AUC", title_fontsize=8)
axes[0].set_ylabel("true positive rate")
fig.tight_layout()
show(fig, FIG / "fig05_roc.png")

ABL = RESULTS / "nodetype_ablation_v4"
VARS = ["full", "conpcon", "noforced"]
VNAME = {"full": "RaFFLE", "conpcon": "RaFFLE, con/pcon only", "noforced": "RaFFLE, no forced split"}
missing = [d for d in MAIN for v in VARS if not (ABL / d / f"RaFFLE__{v}.csv").exists()]
assert not missing, f"ablation results missing for {missing[:3]}"
rows = []
for d in MAIN:
    for v in VARS:
        pred = pd.read_csv(ABL / d / f"RaFFLE__{v}_pred.csv.gz")
        for f, g in pred.groupby("fold"):
            rows.append({"dataset": d, "model": VNAME[v], "fold": f,
                         **evaluate_fold(g[g.part == "val"], g[g.part == "test"])})
abl = pd.DataFrame(rows).groupby(["dataset", "model"]).mean(numeric_only=True)
mech = paired(abl, "RaFFLE", [VNAME["conpcon"], VNAME["noforced"]],
              ["log_loss", "roc_auc", "brier", "log_loss_platt", "accuracy", "f1"],
              tested=["log_loss", "roc_auc", "brier", "log_loss_platt"])
mech.to_csv(TAB / "T23_mechanism_ablation.csv", index=False)
display(mech.round(4))

# Does RaFFLE without lin/plogit still beat RF? con/pcon-only (workspace refit) vs tuned RF of
# Section 5 (laptop). Added after review; descriptive only, no test.
both = pd.concat([abl.xs(VNAME["conpcon"], level="model", drop_level=False),
                  per.xs("Random Forest", level="model", drop_level=False)])
mech_rf = paired(both, VNAME["conpcon"], ["Random Forest"], ["log_loss", "log_loss_platt", "roc_auc", "brier"], tested=[])
mech_rf.to_csv(TAB / "T23c_conpcon_vs_rf.csv", index=False)
display(Markdown("**RaFFLE, con/pcon only vs Random Forest (descriptive)**")); display(mech_rf.round(4))

# which datasets carry the forced-split effect (full minus no forced split, log loss; < 0 favours full)
fs = []
for metric in ("log_loss", "log_loss_platt"):
    w_ = abl[metric].unstack()
    for d, v in (w_["RaFFLE"] - w_[VNAME["noforced"]]).items():
        fs.append({"metric": metric, "dataset": d, "diff": float(v)})
fs = pd.DataFrame(fs)
fs["share_of_total"] = fs["diff"] / fs.groupby("metric")["diff"].transform("sum")
fs = fs.sort_values(["metric", "diff"])
fs.to_csv(TAB / "T23d_forced_split_per_dataset.csv", index=False)
display(fs.groupby("metric").head(4).round(4))

info = pd.concat([pd.read_csv(ABL / d / f"RaFFLE__{v}.csv") for d in MAIN for v in VARS])
full = info[info.variant == "full"]
# the refit used the same tuned setting as Section 5 in every fold
mine = picks[picks.family == "RaFFLE"].rename(columns={"setting": "picked"})
chk = full.merge(mine, on=["dataset", "fold"])
assert (chk.setting == chk.picked).all(), "ablation settings differ from the notebook's tuning picks"
KINDS = ["con", "lin", "pcon", "plogit"]
counts = full.groupby("dataset")[[f"nodes_{k}" for k in KINDS]].sum()
counts.columns = KINDS
counts["total"] = counts.sum(axis=1)
for k in KINDS:
    counts[f"share_{k}"] = counts[k] / counts.total
counts["share_linear"] = counts.share_lin + counts.share_plogit
counts.to_csv(TAB / "T23b_node_type_counts.csv")
display(counts.round(3))
display(counts[[f"share_{k}" for k in KINDS] + ["share_linear"]].describe().round(3))

lap = per.xs("RaFFLE", level="model")
ws = abl.xs("RaFFLE", level="model")
xplat = pd.DataFrame({"abs_auc_diff": (lap.roc_auc - ws.roc_auc).abs(),
                      "abs_logloss_diff": (lap.log_loss - ws.log_loss).abs(),
                      "changed_data": lap.index.isin(CHANGED)})
xplat.to_csv(TAB / "T25b_cross_platform.csv")
display(xplat.groupby("changed_data")[["abs_auc_diff", "abs_logloss_diff"]].max())

enc_rows = []
for fam in ("RaFFLE", "RandomForest", "XGBoost", "LogReg"):
    for d in CHANGED:
        for version, out in (("integer codes", TUNING_V3), ("one-hot", TUNING_V4)):
            per_cfg = {}
            for cfg in GRIDS[fam]:
                pred = pd.read_csv(out / d / f"{fam}__{config_name(cfg)}_pred.csv.gz")
                per_cfg[config_name(cfg)] = {f: evaluate_fold(g[g.part == "val"], g[g.part == "test"])
                                             for f, g in pred.groupby("fold")}
            fl = [per_cfg[min(per_cfg, key=lambda n: per_cfg[n][f]["val_log_loss"])][f] for f in range(1, 6)]
            enc_rows.append({"family": fam, "dataset": d, "encoding": version,
                             "log_loss": np.mean([r["log_loss"] for r in fl]),
                             "roc_auc": np.mean([r["roc_auc"] for r in fl])})
enc = pd.DataFrame(enc_rows).pivot_table(index=["family", "dataset"], columns="encoding", values=["log_loss", "roc_auc"])
enc.to_csv(TAB / "T24_encoding.csv")
display(enc.round(4))

DEF = ["RaFFLE (default)", "Random Forest (default)", "XGBoost (default)", "LogReg (default)"]
stats_default = paired(per, "RaFFLE (default)", DEF[1:], ["log_loss", "roc_auc", "brier", "accuracy", "precision", "recall", "f1"],
                       tested=["log_loss", "roc_auc", "brier"])
stats_default.to_csv(TAB / "T05_stats_default.csv", index=False)
display(stats_default.round(4))

# tuning effect within each family: tuned minus default, Holm over the four families per metric
pairs_t = [("RaFFLE", "RaFFLE (default)"), ("Random Forest", "Random Forest (default)"),
           ("XGBoost (300 rounds, tuned)", "XGBoost (default)"), ("XGBoost", "XGBoost (default)"),
           ("LogReg", "LogReg (default)")]
rows = []
for metric in ("log_loss", "roc_auc", "brier"):
    part = []
    for tuned, base in pairs_t:
        wide = per[metric].unstack()[[tuned, base]].dropna()
        raw = (wide[tuned] - wide[base]).to_numpy()
        med, lo, hi = median_ci(raw)
        part.append({"metric": metric, "tuned": tuned, "default": base, "default_mean": wide[base].mean(),
                     "tuned_mean": wide[tuned].mean(), "W/T/L": wtl(raw if HIGHER[metric] else -raw),
                     "median_diff": med, "ci_low": lo, "ci_high": hi,
                     "raw_p": signed_rank_p(raw if HIGHER[metric] else -raw)})
    for r, ph in zip(part, holm(np.array([r["raw_p"] for r in part]))):
        r["holm_p"] = ph
    rows += part
tuning_effect = pd.DataFrame(rows)
tuning_effect.to_csv(TAB / "T06_tuning_effect.csv", index=False)
display(tuning_effect.round(4))

chosen = picks.groupby(["family", "setting"]).size().rename("folds").reset_index()
chosen["share"] = (chosen.folds / chosen.groupby("family").folds.transform("sum")).round(3)
chosen.to_csv(TAB / "T07_chosen_settings.csv", index=False)
display(chosen[chosen.family == "RaFFLE"])

stats_x300 = paired(per, "RaFFLE", ["XGBoost (300 rounds, tuned)"], TESTED + ["accuracy", "f1"])
stats_x300.to_csv(TAB / "T04b_stats_xgb300.csv", index=False)
display(stats_x300.round(4))

tf = folds[folds.model.isin(TUNED)]
edge = pd.DataFrame({f"{k}_at_edge": tf.groupby("model")[f"thr_{k}"].apply(
    lambda t: int(((t <= GRID_T[0]) | (t >= GRID_T[-1])).sum())) for k in ("f1", "accuracy", "balanced_accuracy")})
edge["folds"] = tf.groupby("model").size()
edge.loc[TUNED].to_csv(TAB / "T22_threshold_edges.csv")
display(edge.loc[TUNED])

REQ = ["accuracy", "precision", "recall", "f1", "roc_auc"]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
width = 0.16
for i, fam in enumerate(FAMILIES):
    ax.bar(np.arange(len(REQ)) + (i - (len(FAMILIES) - 1) / 2) * width, means.loc[NAME[fam], REQ], width, color=COLORS[fam],
           label=NAME[fam], edgecolor="white", lw=0.5)
ax.set_xticks(np.arange(len(REQ))); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
ax.set_ylim(0, 1.0); ax.set_ylabel("mean over 31 datasets")
ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
show(fig, FIG / "figA1_performance_chart.png")

HOLD = {"RaFFLE (default)": "RaFFLE_FP", "Random Forest": "RandomForest", "XGBoost": "XGBoost", "LogReg": "LogReg"}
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
hold_means.to_csv(TAB / "T10_holdout_means.csv")
stats_hold = paired(hold.drop(columns="n_seeds"), "RaFFLE (default)", list(HOLD)[1:],
                    ["log_loss", "roc_auc", "accuracy", "precision", "recall", "f1_positive", "f1_at_threshold"],
                    tested=["log_loss", "roc_auc"])
stats_hold.to_csv(TAB / "T11_holdout_stats.csv", index=False)
display(hold_means.round(3)); display(stats_hold.round(4))

files = [f for f in (RESULTS / "benchmark_v2").glob("*/*.csv")
         if f.stem.split("__")[1] in ("RaFFLE", "RaFFLE_F", "RandomForest", "XGBoost", "LogReg")]
files += list((RESULTS / "benchmark_v2_cpp").glob("*/*__RaFFLE_FP.csv"))
bench_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
bench_df["model"] = bench_df.model.replace({"RaFFLE": "RaFFLE (30 trees, no forced split)",
                                            "RaFFLE_F": "RaFFLE (30 trees, forced split)",
                                            "RaFFLE_FP": "RaFFLE (default)", "RandomForest": "Random Forest"})
bench_df["real"] = ~bench_df.dataset.map(lambda n: n.startswith(ARTIFICIAL_PREFIXES) or n in ARTIFICIAL)
bper = bench_df.groupby(["dataset", "model"])[["roc_auc", "log_loss", "accuracy"]].mean()
runs = bench_df.groupby("model").size()
assert (runs == 86 * 3 * 5).all(), runs.to_dict()
real_sets = list(bench_df[bench_df.real].dataset.unique())
art_sets = [d for d in bench_df.dataset.unique() if d not in set(real_sets)]
tables = []
for subset, idx in (("all 86", bper), ("65 real", bper.loc[real_sets])):
    s = paired(idx, "RaFFLE (default)", ["Random Forest", "XGBoost", "LogReg"], ["log_loss", "roc_auc"],
               tested=["log_loss", "roc_auc"])
    s.insert(0, "subset", subset)
    tables.append(s)
bench_stats = pd.concat(tables)
bench_stats.to_csv(TAB / "T12_benchmark_stats.csv", index=False)
display(bench_stats.round(4))

steps = [("RaFFLE (30 trees, no forced split)", "RaFFLE (30 trees, forced split)", "forced top split only"),
         ("RaFFLE (30 trees, forced split)", "RaFFLE (default)", "4 settings: trees 30->100, depth 4->20, features <=7->all, min leaf 10->5")]
rows = []
for a, b, change in steps:
    for subset, sets in (("65 real", real_sets), ("21 artificial", art_sets), ("all 86", None)):
        for metric in ("log_loss", "roc_auc"):
            w = bper[metric].unstack()
            w = w if sets is None else w.loc[sets]
            raw = (w[b] - w[a]).to_numpy()
            med, lo, hi = median_ci(raw)
            rows.append({"step": change, "subset": subset, "metric": metric, "before": w[a].mean(), "after": w[b].mean(),
                         "W/T/L": wtl(raw if HIGHER[metric] else -raw), "median_diff": med, "ci_low": lo, "ci_high": hi,
                         "wilcoxon_p": signed_rank_p(raw if HIGHER[metric] else -raw)})
devsteps = pd.DataFrame(rows)
devsteps.to_csv(TAB / "T13_forced_split_and_steps.csv", index=False)
display(devsteps.round(4))

rows = []
for d in MAIN:
    for m in ("PILOT", "DecisionTree"):
        r = pd.read_csv(RESULTS / "main_v3" / d / f"cv__{m}.csv")
        rows.append({"dataset": d, "model": m, **r[["roc_auc", "accuracy", "f1_positive", "log_loss"]].mean()})
single = pd.DataFrame(rows).set_index(["dataset", "model"])
single_tree = paired(single, "PILOT", ["DecisionTree"], ["log_loss", "roc_auc", "accuracy", "f1_positive"],
                     tested=["log_loss", "roc_auc"])
single_tree.to_csv(TAB / "T09_pilot_vs_cart.csv", index=False)
display(single_tree.round(4))

X, y = load_v4(MEDIAN_SET)
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
curve_rows = []
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for fam in ("RaFFLE", "RandomForest"):
    model = build_model(fam, DEFAULTS[fam], X.shape[1]).fit(X[tr], y[tr])
    forest = model.named_steps["model"]
    for part, idx, style in (("train (OOB)", tr, "--"), ("test", te, "-")):
        Xi = model.named_steps["imputer"].transform(X[idx])
        if fam == "RaFFLE":
            probs = np.array([e.predict_proba(Xi[:, f])[:, 1] for e, f in zip(forest.estimators_, forest.estimators_features_)])
            bags = forest.bootstrap_indices_
        else:
            probs = np.array([e.predict_proba(Xi)[:, 1] for e in forest.estimators_])
            bags = (forest.estimators_samples_ if hasattr(forest, "estimators_samples_") else
                    [np.random.RandomState(e.random_state).randint(0, len(tr), len(tr)) for e in forest.estimators_])
        if part == "test":
            weight = np.ones_like(probs)
        else:
            inbag = np.zeros_like(probs, dtype=bool)
            for t_, rows_t in enumerate(bags):
                inbag[t_, rows_t] = True
            weight = (~inbag).astype(float)
            if fam == "RandomForest":                      # must match scikit-learn's own OOB
                ref = clone(model).set_params(model__oob_score=True).fit(X[tr], y[tr])
                ok = weight.sum(0) > 0
                assert np.allclose((probs * weight).sum(0)[ok] / weight.sum(0)[ok],
                                   ref.named_steps["model"].oob_decision_function_[ok, 1], atol=1e-9)
        num, den = np.cumsum(probs * weight, axis=0), np.cumsum(weight, axis=0)
        for k in range(len(probs)):
            ok = den[k] > 0
            p = num[k][ok] / den[k][ok]
            curve_rows.append({"dataset": MEDIAN_SET, "model": "RaFFLE (default)" if fam == "RaFFLE" else "Random Forest (default)",
                               "part": part, "n_trees": k + 1,
                               "log_loss": log_loss(y[idx][ok], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
                               "accuracy": accuracy_score(y[idx][ok], (p > 0.5).astype(int))})
tc = pd.DataFrame(curve_rows)
for (model, part), g in tc.groupby(["model", "part"]):
    fam = "RaFFLE" if model.startswith("RaFFLE") else "RandomForest"
    for ax, col in zip(axes, ("log_loss", "accuracy")):
        ax.plot(g.n_trees, g[col], "--" if part != "test" else "-", color=COLORS[fam], lw=1, label=f"{model.split(' (')[0]} {part}")
axes[0].set_ylabel("log loss"); axes[1].set_ylabel("accuracy (0.5)")
for ax in axes:
    ax.set_xlabel("number of trees k")
axes[0].legend(fontsize=6.5)
fig.tight_layout()
show(fig, FIG / "figA2_training_curves.png")
tc.to_csv(TAB / "T17_training_curves.csv", index=False)
display(tc[tc.n_trees.isin([1, 10, 100])].round(3))

CONF = RESULTS / "conformal_v4"
cs = pd.concat([pd.read_csv(f) for f in CONF.glob("*/*__seed*.csv")], ignore_index=True)
cs["model"] = cs.model.replace({"RaFFLE_FP": "RaFFLE (default)", "RandomForest": "Random Forest"})
CMODELS = ["RaFFLE (default)", "Random Forest", "XGBoost", "LogReg"]
minority = np.where(cs.test_count_class_1 <= cs.test_count_class_0, 1, 0)
cs["minority_cov"] = np.where(minority == 1, cs.coverage_class_1, cs.coverage_class_0)
cs["minority_cal_rows"] = np.where(minority == 1, cs.calibration_count_class_1, cs.calibration_count_class_0)
cs["singleton_rate"] = 1 - cs.empty_set_rate - cs.both_label_rate
g = cs.groupby(["method", "model", "dataset"])
per_ds = pd.DataFrame({"seeds": g.size(), "overall_cov": g.overall_coverage.mean(),
                       "minority_cov_mean": g.minority_cov.mean(), "minority_cov_min": g.minority_cov.min(),
                       "minority_cov_median": g.minority_cov.median(), "minority_cov_max": g.minority_cov.max(),
                       "set_size": g.average_set_size.mean(), "empty": g.empty_set_rate.mean(),
                       "singleton": g.singleton_rate.mean(), "both": g.both_label_rate.mean(),
                       "minority_cal_rows": g.minority_cal_rows.median()})
assert (per_ds.seeds == 20).all() and per_ds.reset_index().dataset.nunique() == 31
s = per_ds.groupby(level=["method", "model"])
conformal = pd.DataFrame({
    "overall_coverage": s.overall_cov.mean(), "minority_coverage": s.minority_cov_mean.mean(),
    "minority_min_over_seeds_median_ds": s.minority_cov_min.median(),
    "minority_median_over_seeds_median_ds": s.minority_cov_median.median(),
    "minority_max_over_seeds_median_ds": s.minority_cov_max.median(),
    "minority_min_over_seeds_worst_ds": s.minority_cov_min.min(),
    "datasets_minority_below_0.85": s.minority_cov_mean.apply(lambda v: int((v < 0.85).sum())),
    "set_size": s.set_size.mean(), "singleton_rate": s.singleton.mean(),
    "empty_rate": s.empty.mean(), "two_label_rate": s.both.mean()})
conformal = conformal.reindex(pd.MultiIndex.from_product([["standard", "per_class"], CMODELS]))
conformal.to_csv(TAB / "T14_conformal.csv")
per_ds.to_csv(TAB / "T14b_conformal_per_dataset.csv")
display(conformal.round(3))
print("smallest median minority calibration count:",
      per_ds.minority_cal_rows.groupby(level="dataset").min().sort_values().head(3).to_dict())

r31 = pd.read_csv(TAB.parent / "v2" / "R31_cpp_vs_python.csv")
display(r31[["model", "n_folds", "folds_identical_auc", "max_abs_fold_auc_diff", "median_speedup"]].round(4))
te_ = pd.read_csv(EXP / "tie_equivalence.csv")
te_["identical_auc"] = (te_.auc_cpp - te_.auc_python).abs() < 1e-9
ties = te_.groupby("rule").agg(folds=("fold", "size"), datasets=("dataset", "nunique"),
                               folds_identical_auc=("identical_auc", "sum"),
                               max_abs_fold_auc_diff=("auc_cpp", lambda s: float((s - te_.loc[s.index, "auc_python"]).abs().max())),
                               max_abs_prob_diff=("max_abs_prob_diff", "max"),
                               median_prob_diff=("max_abs_prob_diff", "median"))
ties["agreement_rate"] = ties.folds_identical_auc / ties.folds
speed = te_.assign(s=te_.fit_seconds_python / te_.fit_seconds_cpp).groupby("rule").s.median()
ties["median_speedup"] = speed
ties.to_csv(TAB / "T25_tie_equivalence.csv")
display(ties)

def line(t, metric, vs):
    r = t[(t.metric == metric) & (t.vs == vs)].iloc[0]
    p = "" if pd.isna(r.holm_p) else f", Holm p = {r.holm_p:.3g}"
    return f"W/T/L {r['W/T/L']}, median diff {r.median_diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]{p}"

lines = ["**Primary: log loss, tuned models, 31 datasets.**"]
lines += [f"* vs {o}: {line(stats_tuned, 'log_loss', o)}" for o in BASELINES]
lines += ["**After Platt recalibration.**"] + [f"* vs {o}: {line(stats_tuned, 'log_loss_platt', o)}" for o in BASELINES]
lines += ["**ROC-AUC.**"] + [f"* vs {o}: {line(stats_tuned, 'roc_auc', o)}" for o in BASELINES]
lines += ["**Decisions (exploratory).**"] + [f"* F1 vs {o}: {line(stats_tuned, 'f1', o)}" for o in BASELINES]
lines += [f"* Mechanism, con/pcon only, log loss: {line(mech, 'log_loss', VNAME['conpcon'])}",
          f"* Mechanism, no forced split, log loss: {line(mech, 'log_loss', VNAME['noforced'])}",
          f"* Median fit time vs RF: " + ", ".join(f"{m} {v:.2f}" for m, v in cost.median_fit_time_vs_RF.items())]
display(Markdown("\n".join(lines)))