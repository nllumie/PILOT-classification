# step5_interpret.py
import pilot  # must load before numpy/sklearn on this machine
import numpy as np
from sklearn.datasets import load_diabetes
from pilot.c_ensemble import CPILOTWrapper
from pilot import DEFAULT_DF_SETTINGS

X, y = load_diabetes(return_X_y=True)
names = load_diabetes().feature_names

def main():
    tree = CPILOTWrapper(
        feature_idx=np.arange(X.shape[1]),
        df_settings=list(DEFAULT_DF_SETTINGS.values()),
        min_sample_leaf=5, min_sample_alpha=5, min_sample_fit=10,
        max_depth=3, max_model_depth=100,
        max_features=X.shape[1], max_pivot=None,
        rel_tolerance=0.01, precision_scale=1e-10,
    )
    tree.train(X, y, np.zeros(X.shape[1], dtype=int))
    summary = tree.tree_summary(feature_names=names)
    print(summary.to_string())
    summary.to_csv("step5_pilot_tree_diabetes.csv", index=False)

if __name__ == "__main__":
    main()