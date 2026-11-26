# CSCI447P013: Extending RaFFLE to Classification

Nurly Abikenova (202140770), CSCI 447 Machine Learning: Theory and Practice, Nazarbayev University.

Repository: https://github.com/nllumie/PILOT-classification/tree/csci447-final

## Contents

| Path | What it is |
|---|---|
| `CSCI447P013.ipynb` | Builds every table (`report_tables/final/`) and figure (`report_figures/final/`) of the report from the saved results |
| `pilot_classification/` | The RaFFLE classifier: logistic PILOT tree (`tree.py`), forest (`forest.py`), C++ core (`cpp/pilot_cls.cpp`) |
| `experiments/classification/` | Experiment scripts; `results/` holds the saved results the notebook reads |
| `Data/main_cache`, `Data/openml_cache`, `Data/pmlb_classification` | Cached arrays of the 31 classification datasets (no download needed) |
| `Output/reduced_run/results_10k.csv` | Results of the regression rerun (original RaFFLE code) |
| `DATASETS.md` | Source links of all datasets |

## 1. Set up (environment used: Windows, Python 3.10.11)

Run all commands from the repository root.

```
git clone -b csci447-final https://github.com/nllumie/PILOT-classification.git
cd PILOT-classification
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements_csci447.txt
python -m pilot_classification.build_cpp --compiler zig
```

On Linux or macOS use `python3.10 -m venv .venv` and `source .venv/bin/activate`.
The last command compiles the C++ core (`pilot_cls.dll` on Windows, `libpilot_cls.so` on
Linux) and checks it against the Python implementation.

## 2. Reproduce the report's tables and figures

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 CSCI447P013.ipynb
```

or open the notebook in Jupyter and choose *Restart & Run All*. The notebook reads the saved
results; it does not rerun the full experiments. Outputs go to `report_tables/final/` and
`report_figures/final/`.

## 3. Rerun the experiments (optional, takes hours)

The usage of each script is described in its docstring (top of the file). The result folders
the notebook reads come from:

| Result folder (`experiments/classification/results/`) | Script |
|---|---|
| `main_v3` | `run_main_v2.py --study v3` |
| `tuning_v3`, `tuning_v4` | `run_tuning_v3.py`, `run_tuning_v4.py` |
| `xgb_es_v4`, `lgbm_es` | `run_xgb_es.py`, `run_lgbm_es.py` |
| `conformal_v4` | `run_conformal_v4.py` |
| `nodetype_ablation_v4` | `run_nodetype_ablation_v4.py` |
| `rf_leaf_check` | `run_rf_leaf_check.py` |
| `benchmark_v2`, `benchmark_v2_cpp`, `pmlb_v2` | `run_benchmark_v2.py`, `download_pmlb_v2.py` |

Scripts are run as modules from the repository root, e.g.
`python -m experiments.classification.run_rf_leaf_check`.

The regression rerun uses the original RaFFLE code (`benchmark.py`, `download_data.py`), which
needs the authors' C++ wrapper; see `README.md` for its build steps.

## Troubleshooting

* `pilot_cls.dll` / `libpilot_cls.so` not found: run the `build_cpp` command of step 1.
* `FileNotFoundError` for a results or data file: start Jupyter (or the command) from the
  repository root.
* Errors inside NumPy or scikit-learn: install the exact versions in
  `requirements_csci447.txt` in a fresh environment; newer versions were not tested.
