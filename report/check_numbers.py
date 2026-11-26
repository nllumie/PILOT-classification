"""Check every number written in the report prose against the source artifacts.

    python check_numbers.py main.tex source_tables R31_cpp_vs_python.csv

Prose = everything between \\begin{abstract} and the bibliography, minus generated
table rows (\\inputtab), labels, references, citations and LaTeX commands.

1. W/T/L strings (e.g. 63/4/19) must occur verbatim in a W/T/L column of a T-table.
2. Decimals must equal some value of a source CSV rounded to the same number of decimals
   (mantissas of p-values written as a x 10^-k are checked as a x 10^-k).
3. Integers must occur as a value in some source CSV, or be listed in KNOWN below with the
   place they come from. Anything else is printed as UNMATCHED and must be checked by hand.
"""
import glob
import re
import sys

import numpy as np
import pandas as pd

TEX, SRC, R31 = sys.argv[1], sys.argv[2], sys.argv[3]

# Integers that are settings, constants or counts documented outside the T-tables.
KNOWN = {
    # protocol and model settings (run_tuning_v3.py, run_main_v2.py, run_benchmark_v2.py)
    3: "folds/seeds/forced depth/top-3 screening", 5: "folds, min leaf", 6: "settings in RaFFLE grid",
    7: "max features per node in ablation / RF grid size", 10: "min leaf / min samples fit",
    12: "settings in the paper's RaFFLE grid (paper Table 1)", 20: "max depth / conformal seeds",
    30: "trees in first RaFFLE; minority rows per fold (151/5)", 42: "seed", 52: "seed", 62: "seed",
    100: "trees / max model depth", 232: "last conformal seed (42 + 19*10)", 300: "XGBoost rounds",
    80: "hold-out split", 50: "conformal split %", 15: "conformal split %",
    4: "number of models / two-sided tables", 8: "features of Pima", 9: "metrics / tic-tac-toe positions",
    2: "generic", 1: "generic", 0: "generic",
    134: "selection rule (notebook section 4)", 500: "selection rule", 10000: "OpenML size cap",
    9822: "largest main-study dataset (T01 max rows)",
    # dataset collection (benchmark_v2_cpp directory listing)
    86: "benchmark datasets", 64: "PMLB datasets", 19: "OpenML-CC18 datasets / differing RaFFLE folds (R31)",
    65: "real benchmark datasets", 21: "artificial datasets", 31: "main-study datasets",
    # R31 and the divergence note
    1290: "folds per model (R31)", 1289: "R31 PILOT identical folds", 1271: "R31 RaFFLE identical folds",
    1128: "R31 RaFFLE-F identical folds", 17: "uninspected differing folds (19 - 2)",
    # source papers
    136: "RaFFLE paper datasets", 25: "PILOT paper datasets",
    # dates in the timeline
    16: "date", 18: "date", 11: "date", 14: "date", 2026: "year",
    # derived counts
    155: "31 x 5 outer folds", 154: "Pima test rows (sum of T18 counts)",
    921: "Spambase test rows (sum of T18 counts)", 84: "T07: 34 + 50 folds with alpha=0.01",
    23: "T07: 14 + 9 folds with alpha=1", 22: "T14 datasets below 0.85",
    768: "Pima rows (T01)", 4601: "Spambase rows (T01)", 57: "Spambase features (T01)",
    1776: "Bioresponse features (T01)",
}


def numbers_in(path):
    d = pd.read_csv(path)
    vals, wtl = [], set()
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            vals += list(d[c].dropna().astype(float))
        else:
            for x in d[c].astype(str):
                if re.fullmatch(r"\d+/\d+/\d+", x):
                    wtl.add(x)
                    vals += [float(t) for t in x.split("/")]
    return vals, wtl


vals, wtls = [], set()
for f in glob.glob(SRC + "/*.csv") + [R31]:
    v, w = numbers_in(f)
    vals += v
    wtls |= w
vals = np.array(vals)

tex = open(TEX).read()
body = tex[tex.index(r"\begin{abstract}"):tex.index(r"\begin{thebibliography}")]
body = re.sub(r"\\inputtab\{[^}]*\}", " ", body)
body = re.sub(r"\\(label|ref|cite|includegraphics|texttt|begin|end)(\[[^\]]*\])?\{[^}]*\}", " ", body)
body = re.sub(r"\\[A-Za-z]+", " ", body)
body = re.sub(r"%[^\n]*", " ", body)

problems = []
# 1. W/T/L
for s in sorted(set(re.findall(r"(?<![\d./])\d+/\d+/\d+(?![\d./])", body))):
    if s not in wtls:
        problems.append(("W/T/L", s))
body_nowtl = re.sub(r"\d+/\d+/\d+(/\d+)?", " ", body)
body_nowtl = re.sub(r"\d+\.\d+\s*10\^\{-?\d+\}", " ", body_nowtl)   # p-value mantissas, checked below
# 2. decimals, including mantissas a\times10^{-k}
for m, e in re.findall(r"(\d+\.\d+)\s*\\?times\s*10\^\{(-\d+)\}", tex):
    x = float(m) * 10 ** int(e)
    if not np.any(np.isclose(vals, x, rtol=6e-3, atol=0)):
        problems.append(("p-value", f"{m}e{e}"))
for t in sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", body_nowtl)), key=float):
    d = len(t.split(".")[1])
    if not np.any(np.abs(np.round(vals, d) - float(t)) < 1e-9):
        problems.append(("decimal", t))
# 3. integers
ints = set(int(t.replace(",", "")) for t in re.findall(r"(?<![\w.,/^{-])\d{1,3}(?:,\d{3})+(?![\w.])|(?<![\w.,/^{-])\d+(?![\w.,/}])", body_nowtl))
for i in sorted(ints):
    if i in KNOWN:
        continue
    if np.any(vals == i):
        continue
    problems.append(("integer", str(i)))

# Values documented outside the CSV files (see MANIFEST.md, "Numbers in the text ...").
EXPECTED = {
    ("p-value", "2.2e-16"): "notebook output 'tie rule check'",
    ("p-value", "1.9e-8"): "notebook output 'tie rule check' (main study)",
    ("p-value", "9.3e-7"): "notebook output 'tie rule check' (hold-out)",
    ("p-value", "1.2e-7"): "notebook output 'tie rule check' (benchmark)",
    ("decimal", "0.107"): "T14: 1.206 - 1.099 (RaFFLE-FP set size, per-class minus standard)",
    ("decimal", "0.58"): "RaFFLE paper Table 2 (Lasso relative R2)",
    ("decimal", "2.569"): "Nemenyi q_0.05 for k = 4 (Demsar 2006, Table 5)",
    ("decimal", "0.9997"): "mean fold AUC of default XGBoost on tic_tac_toe, results/tuning_v3 predictions",
    ("W/T/L", "0/1/2"): "not a W/T/L: the board codes of tic-tac-toe (Data/pmlb_classification)",
    ("decimal", "4.8"): "T01 minimum minority share 0.048, written as a percentage",
}
expected = [p for p in problems if p in EXPECTED]
problems = [p for p in problems if p not in EXPECTED]
for p in expected:
    print("expected  ", p[0], p[1], "<-", EXPECTED[p])
print(f"W/T/L strings checked: {len(set(re.findall(r'(?<![0-9.])[0-9]+/[0-9]+/[0-9]+', body)))}; "
      f"integers checked: {len(ints)}")
for kind, s in problems:
    print("UNMATCHED", kind, s)
print("done;", len(problems), "unmatched")
