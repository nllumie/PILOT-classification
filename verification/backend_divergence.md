# Why some folds differ between the Python and C++ cores (R31)

Source: report_tables/v2/R31_cpp_vs_python.csv, built by
experiments/classification/compare_backends.py from results/benchmark_v2 (Python)
and results/benchmark_v2_cpp (C++). "Identical" means |AUC_cpp - AUC_py| < 1e-9.

| model | folds | identical AUC | differing | datasets with a difference |
|---|---|---|---|---|
| PILOT (one tree) | 1290 | 1289 | 1 | 1 |
| RaFFLE (first) | 1290 | 1271 | 19 | 11 |
| RaFFLE-F | 1290 | 1128 | 162 | 47 |
| RaFFLE-FP | not compared (only a C++ run exists) | | | |

## Reproduced cases (workspace, 18 Nov; scripts in verification/diverge/)

Both folds were refitted with each core. The test AUCs match the stored results exactly.

1. appendicitis, seed 62, fold 4, RaFFLE (first): Python AUC 0.897059, C++ 0.823529.
   - 29 of 30 trees differ in predicted probability by at most 2.2e-7, and keep the same structure.
   - Tree 13 differs in structure at the root. Python chose a `pcon` split on feature 0 at 0.378;
     C++ chose a `pcon` split on feature 2 at 0.402.
   - On that tree's bootstrap rows, both splits give the same class counts: left 38 rows (18
     positive), right 47 rows (3 positive). So both candidates have exactly the same penalised
     deviance and the same fitted coefficients: an exact tie.
2. analcatdata_fraud, seed 52, fold 2, RaFFLE (first): Python AUC 0.805556, C++ 0.833333.
   - Tree 16 differs in structure at the root. Python chose `lin` on feature 6, C++ chose `lin`
     on feature 7, with identical coefficients.
   - Both features are binary and have the same counts on the bootstrap rows: 27 rows with value
     0 (4 positive) and 6 rows with value 1 (4 positive). Again an exact tie.

## Mechanism

- Both cores keep the first candidate whose criterion is strictly smaller
  (`candidate.delta < current.delta` in tree.py `_better_split`; the same test in
  cpp/pilot_cls.cpp `better_split`).
- The two cores compute the Newton-fitted deviance with different floating-point operation
  order, so values differ in the last bits. This is the same order of difference as the 1e-8
  probability differences seen in the unaffected trees.
- When two candidates tie exactly, as above, those last bits decide which one is kept. A
  different split then changes that tree's whole subtree, and so the forest's probabilities
  on that fold.
- With no exact tie, the two cores choose the same tree. Their probabilities then differ only
  at the ~1e-7 level.

The mechanism was confirmed on 2 of the 19 differing RaFFLE folds. The other 17, and the 162
RaFFLE-F folds, were not inspected individually.
RaFFLE-F differs more often: the forced split at depth < 3 makes the trees split nodes that
the acceptance rule would otherwise leave as leaves. Those are small nodes, where such ties
are more likely. This explanation has not been checked.

## Speed-up scope

- The R31 speed-ups come from the fit_seconds of results/benchmark_v2 (Python) and
  results/benchmark_v2_cpp (C++).
- They hold only for PILOT, RaFFLE (first) and RaFFLE-F: median speed-ups 5.43, 9.18 and 13.34.
- Both runs used the Linux workspace, at different times: Python on 16–17 Nov, C++ on 17 Nov
  between 15:00 and 16:00. Whether the hardware was identical across those sessions was not
  recorded.
- RaFFLE-FP was never run with the Python core, so no speed-up or equivalence claim applies
  to it.
