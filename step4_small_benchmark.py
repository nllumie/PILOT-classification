import pilot
from pilot import CPILOT, DEFAULT_DF_SETTINGS
from pilot.c_ensemble import RandomForestCPilot

import csv
import sys
import time
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from pilot import CPILOT, DEFAULT_DF_SETTINGS
from pilot.c_ensemble import RandomForestCPilot


# Keep these settings fixed for every dataset.
N_TREES = 30
MAX_DEPTH = 8

UCI_IDS = {
    "energy": 242,
    "concrete": 165,
    "power_plant": 294,
    "airfoil": 291,       # backup
    "real_estate": 477,   # backup
}
DEFAULT_DATASETS = ["diabetes", "energy", "concrete", "power_plant"]

arguments = sys.argv[1:]
use_xgboost = "--xgb" in arguments
names = [arg for arg in arguments if arg != "--xgb"] or DEFAULT_DATASETS

if use_xgboost:
    from xgboost import XGBRegressor


def load_dataset(name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True)
    else:
        from ucimlrepo import fetch_ucirepo

        if name not in UCI_IDS:
            raise ValueError(f"Unknown dataset: {name}")

        dataset = fetch_ucirepo(id=UCI_IDS[name])
        X = dataset.data.features
        targets = dataset.data.targets

        # Energy has two targets. Its first target is heating load.
        y = targets.iloc[:, 0]

    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64).ravel()

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"{name}: unexpected feature/target shapes")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: missing or non-finite values; inspect the download")

    return X, y


def make_pilot(number_of_features):
    return CPILOT(
        [1, 2, 5, 5, 7, 5],  # standalone PILOT node settings
        5, 5, 5,             # minimum sample settings
        MAX_DEPTH, 100,      # split depth and total model depth
        number_of_features,
        0, 0.01, 1e-10,
    )


def make_raffle(seed):
    # Approximate the paper's default forest setting:
    # alpha = 0.5, with the "blin" node type disabled.
    forest_settings = {
        name: 1 + 0.5 * (value - 1)
        for name, value in DEFAULT_DF_SETTINGS.items()
    }
    forest_settings["blin"] = -1

    return RandomForestCPilot(
        n_estimators=N_TREES,
        max_depth=MAX_DEPTH,
        n_features_node=1.0,
        df_settings=forest_settings,
        random_state=seed,
    )


results = []

for dataset_name in names:
    X, y = load_dataset(dataset_name)
    print(f"\n{dataset_name}: {X.shape[0]} rows, {X.shape[1]} features")

    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold_number, (train_idx, test_idx) in enumerate(folds.split(X), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        models = [
            ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
            ("CART", DecisionTreeRegressor(
                max_depth=MAX_DEPTH, random_state=42
            )),
            ("Random Forest", RandomForestRegressor(
                n_estimators=N_TREES,
                max_depth=MAX_DEPTH,
                random_state=42,
                n_jobs=-1,
            )),
            ("PILOT", make_pilot(X.shape[1])),
            ("RaFFLE", make_raffle(42 + fold_number)),
        ]

        if use_xgboost:
            models.append(("XGBoost", XGBRegressor(
                n_estimators=N_TREES,
                max_depth=4,
                learning_rate=0.1,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=2,
                random_state=42,
            )))

        for model_name, model in models:
            started = time.perf_counter()

            if model_name == "PILOT":
                # Zero flags: all selected features are treated as numerical.
                model.train(
                    X_train, y_train,
                    np.zeros(X.shape[1], dtype=int),
                )
            elif model_name == "RaFFLE":
                model.fit(
                    X_train, y_train,
                    categorical_idx=np.array([], dtype=int),
                )
            else:
                model.fit(X_train, y_train)

            predictions = np.asarray(model.predict(X_test)).ravel()
            seconds = time.perf_counter() - started

            if len(predictions) != len(y_test):
                raise ValueError(f"{model_name}: wrong number of predictions")

            row = {
                "dataset": dataset_name,
                "rows": len(X),
                "features": X.shape[1],
                "fold": fold_number,
                "model": model_name,
                "r2": r2_score(y_test, predictions),
                "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
                "mae": mean_absolute_error(y_test, predictions),
                "seconds": seconds,
                "n_trees": N_TREES,
                "max_depth": MAX_DEPTH,
            }
            results.append(row)
            print(
                f"  Fold {fold_number} | {model_name:14s}"
                f" | R2={row['r2']:.3f}"
                f" | RMSE={row['rmse']:.3f}"
            )

    print("  Mean over five test folds:")
    model_names = list(dict.fromkeys(
        row["model"] for row in results if row["dataset"] == dataset_name
    ))
    for model_name in model_names:
        scores = [
            row for row in results
            if row["dataset"] == dataset_name and row["model"] == model_name
        ]
        print(
            f"    {model_name:14s}"
            f" R2={np.mean([r['r2'] for r in scores]):.3f}"
            f" RMSE={np.mean([r['rmse'] for r in scores]):.3f}"
            f" MAE={np.mean([r['mae'] for r in scores]):.3f}"
        )

output_name = f"step4_results_{'_'.join(names)}_{N_TREES}trees_depth{MAX_DEPTH}.csv"
with open(output_name, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved every fold's result to {output_name}")