# pilot must be imported before numpy/scipy/sklearn on this machine
from pilot.c_ensemble import RandomForestCPilot

import numpy as np
from sklearn.metrics import r2_score


def main():
    rng = np.random.default_rng(0)
    X = rng.random((300, 4))
    y = 2 * X[:, 0] + X[:, 1] + rng.normal(0, 0.05, 300)

    print("Fitting", flush=True)
    model = RandomForestCPilot(n_estimators=5, max_depth=6)
    model.fit(X, y)
    print("Fit done", flush=True)

    pred = model.predict(X)
    print("R2 on train data:", round(r2_score(y, pred), 3), flush=True)


if __name__ == "__main__":
    main()