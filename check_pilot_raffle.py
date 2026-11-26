# pilot must be imported before numpy/scipy/sklearn on this machine
from pilot.c_ensemble import RandomForestCPilot, CPILOTWrapper
from pilot import DEFAULT_DF_SETTINGS

import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def report(name, actual, predicted):
    r2 = r2_score(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    print(f"\n{name}", flush=True)
    print("First five predictions:", np.round(predicted[:5], 2), flush=True)
    print(f"R2:   {r2:.3f}", flush=True)
    print(f"RMSE: {rmse:.3f}", flush=True)
    print(f"MAE:  {mae:.3f}", flush=True)


def main():
    X, y = make_regression(
        n_samples=400, n_features=5, n_informative=4, noise=10, random_state=42
    )
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print("Training rows:", len(X_train), flush=True)
    print("Test rows:", len(X_test), flush=True)

    # One PILOT tree, same settings the forest uses for each tree
    single = CPILOTWrapper(
        feature_idx=np.arange(X.shape[1]),
        df_settings=list(DEFAULT_DF_SETTINGS.values()),
        min_sample_leaf=5,
        min_sample_alpha=5,
        min_sample_fit=10,
        max_depth=5,
        max_model_depth=100,
        max_features=X.shape[1],
        max_pivot=None,
        rel_tolerance=0.01,
        precision_scale=1e-10,
    )
    single.train(X_train, y_train, np.zeros(X.shape[1], dtype=int))
    report("One PILOT tree", y_test, single.predict(X_test))

    # RaFFLE forest, unchanged from before
    raffle = RandomForestCPilot(n_estimators=10, max_depth=5, random_state=42)
    raffle.fit(X_train, y_train, categorical_idx=np.array([], dtype=int))
    report("RaFFLE forest", y_test, raffle.predict(X_test))


if __name__ == "__main__":
    main()