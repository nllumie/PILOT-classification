"""Print every number/table/figure needed for the report and slides.

Usage (from the PILOT folder, venv active):
    python report_numbers.py R3          # one section
    python report_numbers.py R3 R4 R11   # several
    python report_numbers.py all         # everything
Each section prints a readable table and saves it to report_tables/<section>.csv.
Charts are saved to report_figures/ at 300 DPI. Nothing here refits a model.
"""
import glob
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)

ROOT = pathlib.Path(__file__).parent
RES = ROOT / "experiments/classification/results"
OUTC = ROOT / "experiments/classification/outputs"
TAB = ROOT / "report_tables"; TAB.mkdir(exist_ok=True)
FIG = ROOT / "report_figures"; FIG.mkdir(exist_ok=True)

DATASETS = ["synthetic_linear", "synthetic_moons", "breast_cancer", "banknote", "ionosphere", "pima", "spambase"]
MODELS = ["Majority", "LogReg", "DecisionTree", "RandomForest", "PILOT", "RaFFLE"]
METRICS = ["accuracy", "precision", "recall", "f1_positive", "roc_auc", "log_loss"]
# fixed colour per model (validated categorical palette, light mode); colour follows the model everywhere
COLORS = {"LogReg": "#2a78d6", "DecisionTree": "#eb6834", "RandomForest": "#1baf7a",
          "PILOT": "#eda100", "RaFFLE": "#e87ba4"}
# RaFFLE paper Table 2 (p.14): relative R2 over 136 datasets
PAPER = {"CART": (0.64, 0.28), "PILOT": (0.91, 0.15), "RF": (0.92, 0.09), "RaFFLE": (0.99, 0.02),
         "dRaFFLE": (0.96, 0.10), "XGB": (0.90, 0.15), "Ridge": (0.59, 0.33), "Lasso": (0.58, 0.31)}
FAMILY_NAME = {"CPF": "RaFFLE", "CPILOT": "PILOT", "RF": "RF", "XGB": "XGB",
               "CART": "CART", "Ridge": "Ridge", "Lasso": "Lasso"}


def header(code, title):
    print("\n" + "=" * 100 + f"\n{code}: {title}\n" + "=" * 100)


def save(df, name):
    df.to_csv(TAB / f"{name}.csv")
    print(f"[saved report_tables/{name}.csv]")


def mean_sd(df, keys, cols, digits=3):
    g = df.groupby(keys)[cols]
    m, s = g.mean(), g.std()
    out = pd.DataFrame(index=m.index)
    for c in cols:
        out[c] = m[c].map(lambda v: f"{v:.{digits}f}") + " ± " + s[c].fillna(0).map(lambda v: f"{v:.{digits}f}")
    out["n"] = g.size()
    return out


def order_models(df):
    df = df.reset_index()
    if "model" in df:
        df["model"] = pd.Categorical(df["model"], [m for m in MODELS if m in set(df["model"])] +
                                     sorted(set(df["model"]) - set(MODELS)), ordered=True)
    if "dataset" in df:
        ds = [d for d in DATASETS if d in set(df["dataset"])] + sorted(set(df["dataset"]) - set(DATASETS))
        df["dataset"] = pd.Categorical(df["dataset"], ds, ordered=True)
    return df.sort_values([c for c in ["dataset", "model"] if c in df]).set_index(
        [c for c in ["dataset", "model"] if c in df])


def load_split():
    return pd.concat([pd.read_csv(f) for d in DATASETS for f in sorted(RES.glob(f"{d}_split_seed*.csv"))],
                     ignore_index=True)


def load_cv():
    return pd.concat([pd.read_csv(RES / f"{d}_cv.csv") for d in DATASETS if (RES / f"{d}_cv.csv").exists()],
                     ignore_index=True)


# ----------------------------------------------------------------------------------------------
def R0():
    header("R0", "Integrity checks (run first: if anything here is off, the other numbers are not reportable)")
    rows = []
    for d in DATASETS:
        for f in sorted(RES.glob(f"{d}_split_seed*.csv")):
            x = pd.read_csv(f); rows.append((f.name, len(x), "6 expected", int(x.nonconverged_candidates.sum())))
        f = RES / f"{d}_cv.csv"
        if f.exists():
            x = pd.read_csv(f); rows.append((f.name, len(x), "30 expected", int(x.nonconverged_candidates.sum())))
    s = RES / "spambase_all_seeds.csv"
    if s.exists():
        x = pd.read_csv(s); rows.append((s.name, len(x), "15 expected", int(x.nonconverged_candidates.sum())))
    for f in sorted(OUTC.glob("summary_*_seed*.csv")):
        rows.append((f.name, len(pd.read_csv(f)), "3 expected", None))
    p = OUTC / "synthetic_balance/per_class_summary.csv"
    if p.exists():
        rows.append((p.name, len(pd.read_csv(p)), "36 expected", None))
    df = pd.DataFrame(rows, columns=["file", "rows", "expected", "discarded_candidates"])
    print(df.to_string(index=False))
    print("\nTotal discarded logistic candidates:", int(df.discarded_candidates.fillna(0).sum()))
    save(df.set_index("file"), "R0_integrity")


def _regression_best():
    df = pd.read_csv(ROOT / "Output/reduced_run/results_10k.csv")
    df["family"] = df.model.str.split(" - ").str[0]
    per = df.groupby(["id", "family", "model"]).r2.mean().reset_index()
    best = per.loc[per.groupby(["id", "family"]).r2.idxmax()].copy()
    best["r2c"] = best.r2.clip(lower=0)
    best["denom"] = best.groupby("id").r2c.transform("max")
    return df, per, best


def R1():
    header("R1", "Regression reproduction: relative R2 (ours, reduced grid, <=10k rows) vs RaFFLE paper Table 2")
    df, per, best = _regression_best()
    excluded = sorted(best.loc[best.denom == 0, "id"].unique())
    b = best[best.denom > 0].copy()
    b["rel"] = b.r2c / b.denom
    ours = b.groupby("family").rel.agg(["mean", "std", "median", "count"])
    ours.index = [FAMILY_NAME.get(i, i) for i in ours.index]
    out = pd.DataFrame({"ours_mean": ours["mean"].round(3), "ours_std": ours["std"].round(3),
                        "ours_median": ours["median"].round(3), "n_datasets": ours["count"]})
    out["paper_mean"] = [PAPER.get(i, (np.nan, np.nan))[0] for i in out.index]
    out["paper_std"] = [PAPER.get(i, (np.nan, np.nan))[1] for i in out.index]
    out = out.sort_values("ours_mean", ascending=False)
    print(out.to_string())
    print("\nDatasets in results file:", df.id.nunique(), "| used for relative R2:", b.id.nunique(),
          "| excluded (every method's best R2 <= 0):", excluded)
    for e in excluded:
        print(f"  {e}: best mean R2 per family =",
              best[best.id == e].set_index("family").r2.round(3).to_dict())
    print("Paper dRaFFLE (0.96 ± 0.10) has no counterpart: the reduced grid has no depth-20 default configuration.")
    save(out, "R1_regression_relative_r2")


def R2():
    header("R2", "Step 4 fixed-setting regression benchmark (4 datasets, 5-fold CV)")
    files = sorted(glob.glob(str(ROOT / "step4_results_*_30trees_depth8.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = mean_sd(df, ["dataset", "model"], ["r2", "rmse", "mae", "seconds"])
    print(t.to_string())
    best = df.groupby(["dataset", "model"]).r2.mean().reset_index()
    print("\nBest mean R2 per dataset:")
    print(best.loc[best.groupby("dataset").r2.idxmax()].to_string(index=False))
    save(t, "R2_step4_regression")


def R3():
    header("R3", "Classification, stratified 80/20 train-test, mean ± SD over seeds 42/52/62")
    df = load_split()
    t = order_models(mean_sd(df, ["dataset", "model"], METRICS))
    print(t.to_string())
    save(t, "R3_split_comparison")
    _best_per_metric(df, "R3")


def _best_per_metric(df, code):
    m = df[df.model != "Majority"].groupby(["dataset", "model"])[METRICS].mean().reset_index()
    rows = []
    for d, g in m.groupby("dataset"):
        r = {"dataset": d}
        for c in METRICS:
            i = g[c].idxmin() if c == "log_loss" else g[c].idxmax()
            r[c] = f"{g.loc[i, 'model']} ({g.loc[i, c]:.3f})"
        rows.append(r)
    b = pd.DataFrame(rows).set_index("dataset")
    print(f"\nBest model per dataset and metric ({code}, Majority excluded; log loss = lowest):")
    print(b.to_string())
    save(b, f"{code}_best_per_metric")


def R4():
    header("R4", "Classification, stratified 5-fold CV (seed 42), mean ± SD over folds")
    df = load_cv()
    t = order_models(mean_sd(df, ["dataset", "model"], METRICS))
    print(t.to_string())
    save(t, "R4_cv_comparison")
    _best_per_metric(df, "R4")
    print("\nPer-fold accuracy (template Table VII layout):")
    pf = df.pivot_table(index=["dataset", "model"], columns="fold", values="accuracy")
    pf.columns = [f"fold{c}" for c in pf.columns]
    pf["mean ± sd"] = pf.mean(axis=1).map("{:.3f}".format) + " ± " + pf.iloc[:, :5].std(axis=1).map("{:.3f}".format)
    pf = order_models(pf.round(3))
    print(pf.to_string())
    save(pf, "R4_cv_per_fold_accuracy")


def R5():
    header("R5", "Performance charts (ROC-AUC chart exists; F1 chart generated here)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print("Existing:", RES / "roc_auc_by_dataset.png", "exists =", (RES / "roc_auc_by_dataset.png").exists())
    df = load_cv()
    df = df[df.model != "Majority"]
    g = df.groupby(["dataset", "model"]).f1_positive.agg(["mean", "std"]).reset_index()
    models = [m for m in MODELS if m in set(g.model)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(models)
    x = np.arange(len(DATASETS))
    for i, m in enumerate(models):
        s = g[g.model == m].set_index("dataset").reindex(DATASETS)
        ax.bar(x + (i - (len(models) - 1) / 2) * w, s["mean"], w * 0.92, yerr=s["std"], capsize=2,
               color=COLORS[m], label=m, error_kw={"elinewidth": 0.8, "ecolor": "#52514e"})
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", "\n") for d in DATASETS], fontsize=8)
    ax.set_ylabel("F1 (positive class), 5-fold CV", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    out = FIG / "fig_f1_cv_by_dataset.png"
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, "(error bars = SD over 5 folds; Majority omitted, its F1 is 0 or trivial)")


def R6_R7_R8():
    header("R6/R7/R8", "Confusion matrices, ROC curves, RaFFLE tree curves: files and resolution check")
    try:
        from PIL import Image
    except ImportError:
        Image = None
    rows = []
    for f in sorted(RES.glob("*_figures/*.png")) + [RES / "roc_auc_by_dataset.png"] + sorted(FIG.glob("*.png")):
        if not f.exists():
            continue
        size, dpi = "", ""
        if Image:
            im = Image.open(f); size = f"{im.size[0]}x{im.size[1]}"; dpi = im.info.get("dpi", "")
        rows.append((str(f.relative_to(ROOT)), size, dpi))
    print(pd.DataFrame(rows, columns=["file", "pixels", "dpi"]).to_string(index=False))
    print("\nR6 = *_confusion.png, R7 = *_roc.png, R8 = *_raffle_tree_curve.png (seed 42, 80/20 split).")


def R9():
    header("R9", "Runtime: fit time per model (seconds)")
    sp, cv = load_split(), load_cv()
    a = sp.groupby(["dataset", "model"]).fit_seconds.median().rename("split_median_s")
    b = cv.groupby(["dataset", "model"]).fit_seconds.median().rename("cv_median_s")
    t = order_models(pd.concat([a, b], axis=1).round(3))
    print(t.to_string())
    r = (sp[sp.model == "RaFFLE"].groupby("dataset").fit_seconds.median() /
         sp[sp.model == "RandomForest"].groupby("dataset").fit_seconds.median()).round(0)
    print("\nRaFFLE / RandomForest fit-time ratio (split, median):"); print(r.to_string())
    save(t, "R9_runtime")


def R10():
    header("R10", "Supplementary Spambase (3 seeds; 60/20/20 split; RaFFLE 30 trees, max_features_node=7)")
    df = pd.read_csv(RES / "spambase_all_seeds.csv")
    cols = [c for c in METRICS + ["macro_f1", "fit_seconds"] if c in df.columns]
    t = order_models(mean_sd(df, ["model"], cols))
    print(t.to_string())
    missing = [c for c in METRICS if c not in df.columns]
    if missing:
        print("NOTE: not recorded in this run:", missing, "-> table cannot show them unless Spambase is rerun.")
    save(t, "R10_spambase")


def R11():
    header("R11", "Conformal prediction on real datasets (alpha=0.10, 50/15/15/20 split), mean ± SD over 3 seeds")
    df = pd.concat([pd.read_csv(f) for f in sorted(OUTC.glob("summary_*_seed*.csv"))], ignore_index=True)
    cols = ["overall_coverage", "average_set_size", "empty_set_rate", "both_label_rate",
            "coverage_class_0", "coverage_class_1"]
    t = mean_sd(df, ["dataset", "model"], cols)
    counts = df.groupby(["dataset", "model"])[["test_count", "test_count_class_0", "test_count_class_1",
                                               "calibration_count"]].first()
    t = order_models(t.join(counts))
    print(t.to_string())
    print("\nLowest single-seed overall coverage per dataset/model:")
    print(order_models(df.groupby(["dataset", "model"]).overall_coverage.min().round(3).to_frame()).to_string())
    save(t, "R11_conformal_real")


def R12():
    header("R12", "Conformal, balanced (50/50) vs imbalanced (90/10) synthetic data, per class, 3 seeds")
    df = pd.read_csv(OUTC / "synthetic_balance/summary_all_conditions.csv")
    g = df.groupby(["dataset", "model"])
    t = pd.DataFrame({
        "overall_cov_mean": g.overall_coverage.mean(),
        "cov_class0_mean": g.coverage_class_0.mean(), "cov_class0_min": g.coverage_class_0.min(),
        "cov_class0_max": g.coverage_class_0.max(),
        "cov_class1_mean": g.coverage_class_1.mean(), "cov_class1_min": g.coverage_class_1.min(),
        "cov_class1_max": g.coverage_class_1.max(),
        "empty_rate_mean": g.empty_set_rate.mean(), "both_rate_mean": g.both_label_rate.mean(),
        "set_size_mean": g.average_set_size.mean(),
        "n_test_class0": g.test_count_class_0.first(), "n_test_class1": g.test_count_class_1.first(),
        "n_calibration": g.calibration_count.first()}).round(3)
    print(t.to_string())
    pc = pd.read_csv(OUTC / "synthetic_balance/per_class_summary.csv")
    print("\nEmpty-set rate by true class (mean over seeds):")
    print(pc.groupby(["dataset", "model", "true_class"]).empty_rate.mean().unstack().round(3).to_string())
    save(t, "R12_conformal_balance")
    _plot_R12(df)


def _plot_R12(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in ["LogReg", "RandomForest", "RaFFLE"] if m in set(df.model)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, cond in zip(axes, ["synthetic_balanced", "synthetic_imbalanced"]):
        d = df[df.dataset == cond]
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            s = d[d.model == m]
            for j, col in enumerate(["coverage_class_0", "coverage_class_1"]):
                v = s[col]
                xpos = j + (i - (len(models) - 1) / 2) * w
                ax.bar(xpos, v.mean(), w * 0.92, color=COLORS[m], label=m if j == 0 else None)
                ax.errorbar(xpos, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]],
                            fmt="none", ecolor="#52514e", elinewidth=0.8, capsize=2)
        ax.axhline(0.90, color="#0b0b0b", linestyle="--", linewidth=1)
        ax.text(1.45, 0.915, "target 0.90", fontsize=7, ha="right", color="#52514e")
        n0, n1 = int(d.test_count_class_0.iloc[0]), int(d.test_count_class_1.iloc[0])
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"class 0 (n={n0})", f"class 1 (n={n1})"], fontsize=8)
        ax.set_title("balanced 50/50" if "balanced" == cond.split("_")[1] else "imbalanced 90/10", fontsize=9)
        ax.set_ylim(0, 1.05); ax.grid(axis="y", color="#e6e5e0", linewidth=0.6); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("coverage of true class", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    out = FIG / "fig_conformal_per_class_coverage.png"
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, "(bars = mean over 3 seeds, whiskers = min-max)")


def R13():
    header("R13", "Ablations available without new runs")
    cv = load_cv()
    p = cv[cv.model == "PILOT"].set_index(["dataset", "fold"])
    r = cv[cv.model == "RaFFLE"].set_index(["dataset", "fold"])
    rows = []
    for d in DATASETS:
        if d not in p.index.get_level_values(0):
            continue
        row = {"dataset": d}
        for c in ["accuracy", "f1_positive", "roc_auc", "log_loss"]:
            diff = r.loc[d, c] - p.loc[d, c]
            wins = int((diff < 0).sum()) if c == "log_loss" else int((diff > 0).sum())
            row[f"Δ{c} (RaFFLE−PILOT)"] = round(diff.mean(), 3)
            row[f"{c} folds won"] = f"{wins}/5"
        rows.append(row)
    a = pd.DataFrame(rows).set_index("dataset")
    print("(a) Single tree -> forest (same 5 CV folds; for log loss lower is better):")
    print(a.to_string())
    save(a, "R13a_pilot_vs_raffle")

    df, per, best = _regression_best()
    denom = best.groupby("id").r2c.max()
    per = per[per.id.isin(denom[denom > 0].index)].copy()
    per["rel"] = per.r2.clip(lower=0) / per.id.map(denom)
    cfg = per[per.family.isin(["CPF", "RF", "XGB"])].groupby("model").rel.agg(["mean", "std", "count"]).round(3)
    print("\n(b) Regression forest configurations, relative R2 per fixed configuration (no per-dataset tuning):")
    print(cfg.sort_values("mean", ascending=False).to_string())
    save(cfg, "R13b_regression_configs")
    print("\n(c) Ensemble size: see *_raffle_tree_curve.png (R8). No numeric table: the curve was computed in make_figures.py.")


def R14():
    header("R14", "Comparison with the state of the art")
    print("(a) Regression: see R1 (ours vs RaFFLE paper Table 2, p.14).")
    cv = load_cv()
    cv = cv[cv.model != "Majority"]
    m = cv.groupby(["dataset", "model"])[["roc_auc", "f1_positive", "accuracy"]].mean()
    rank = m.groupby(level=0).rank(ascending=False, method="min")
    t = rank.xs("RaFFLE", level=1).astype(int).rename(columns=lambda c: f"RaFFLE rank by {c} (1=best of 5)")
    print("\n(b) Classification, RaFFLE rank among the 5 non-trivial models (CV means):")
    print(t.to_string())
    save(t, "R14_raffle_ranks")
    print("\n(c) Published classification results: take them from the cited papers yourself; "
          "this script does not invent literature numbers.")


def R15():
    header("R15", "Dataset table: rows, features, class counts (from the run logs)")
    lines = []
    for f in sorted(ROOT.glob("*.log")):
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for ln in txt.splitlines():
            if ln.startswith("Dataset:") or "spam fraction" in ln:
                lines.append(ln.strip())
    for ln in dict.fromkeys(lines):
        print(" ", ln)
    if not lines:
        print("No 'Dataset:' lines found in *.log. Rerun e.g. "
              "python -m experiments.classification.run_classification --summary-only does NOT print them; "
              "instead check bc.log / ion_pima.log / rest.log exist.")
    print("\nConformal partition sizes (50/15/15/20), seed 42:")
    for f in sorted(OUTC.glob("split_indices_*_seed42.csv")):
        s = pd.read_csv(f)
        print(" ", f.name, s.partition.value_counts().to_dict())


def R16():
    header("R16", "Technology stack and hardware")
    print("OS:", platform.platform(), "| Python:", platform.python_version())
    print("CPU:", platform.processor())
    try:
        import psutil
        print("RAM (GB):", round(psutil.virtual_memory().total / 1e9, 1), "| logical CPUs:", psutil.cpu_count())
    except ImportError:
        pass
    env = ROOT / "environment.txt"
    keys = ["numpy", "scipy", "scikit-learn", "pandas", "numba", "llvmlite", "xgboost", "matplotlib",
            "ucimlrepo", "pmlb", "pybind11", "cmake", "pytest", "joblib", "networkx"]
    if env.exists():
        for ln in env.read_text(encoding="utf-16" if env.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
                                else "utf-8", errors="ignore").splitlines():
            name = ln.split("==")[0].strip().lower()
            if name in keys:
                print(" ", ln.strip())
    print("C++ build (not in pip): MSVC 14.44 (VS Build Tools 2022), CMake, vcpkg Armadillo + OpenBLAS, carma, pybind11")


def R17():
    header("R17", "Timeline evidence (git commits + file dates)")
    try:
        out = subprocess.run(["git", "log", "--all", "--date=short", "--format=%ad | %s"],
                             cwd=ROOT, capture_output=True, text=True).stdout
        print(out)
    except FileNotFoundError:
        print("git not found")
    import datetime
    for pat in ["*.log", "step4_results_*.csv", "Output/reduced_run/results.csv",
                "experiments/classification/results/*_cv.csv", "experiments/classification/outputs/summary_*.csv"]:
        for f in sorted(ROOT.glob(pat)):
            print(f"  {datetime.datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M}  {f.relative_to(ROOT)}")


def R18():
    header("R18", "Unit tests")
    out = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:warnings"],
                         cwd=ROOT, capture_output=True, text=True)
    print(out.stdout.strip().splitlines()[-1] if out.stdout else out.stderr[-500:])
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        n = f.read_text(encoding="utf-8").count("def test_")
        print(f"  {f.name}: {n} test functions")


SECTIONS = {"R0": R0, "R1": R1, "R2": R2, "R3": R3, "R4": R4, "R5": R5, "R6": R6_R7_R8, "R7": R6_R7_R8,
            "R8": R6_R7_R8, "R9": R9, "R10": R10, "R11": R11, "R12": R12, "R13": R13, "R14": R14,
            "R15": R15, "R16": R16, "R17": R17, "R18": R18}

if __name__ == "__main__":
    want = sys.argv[1:] or ["R0"]
    if want == ["all"]:
        want = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R9", "R10", "R11", "R12", "R13", "R14",
                "R15", "R16", "R17", "R18"]
    done = set()
    for w in want:
        f = SECTIONS[w.upper()]
        if f in done:
            continue
        done.add(f)
        try:
            f()
        except Exception as e:  # keep going so one missing file does not hide the rest
            print(f"!! {w} failed: {type(e).__name__}: {e}")
