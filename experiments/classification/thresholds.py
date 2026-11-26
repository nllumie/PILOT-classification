"""Decision-threshold selection for the baseline models (improvement step 1).

RaFFLE chooses its threshold from out-of-bag predictions
(RaFFLEClassifier(decision_threshold="oob_f1")). For a fair comparison the
baselines get the same rule, F1 of class 1 maximised on the grid
0.05-0.95 (step 0.01), using predictions the training rows were not fitted
on:
  * Random Forest: its own out-of-bag probabilities (oob_score=True);
  * XGBoost, LogReg: 3-fold stratified cross-validated probabilities on the
    training data, then a refit on all training rows.
predict_proba is unchanged, so ranking and probability metrics are too.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_f1_threshold(y_pos: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in GRID:
        pred = p >= t
        tp = np.sum(pred & y_pos)
        denom = pred.sum() + y_pos.sum()
        f1 = 2.0 * tp / denom if denom else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


class TunedThreshold(ClassifierMixin, BaseEstimator):
    """Wrap a binary classifier; pick its F1 threshold out of sample."""

    def __init__(self, estimator=None, method="cv", cv=3, random_state=0):
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("TunedThreshold needs exactly two classes")
        positive = y == self.classes_[1]
        if self.method == "oob":
            self.estimator_ = clone(self.estimator).fit(X, y)
            forest = self.estimator_.steps[-1][1] if hasattr(self.estimator_, "steps") else self.estimator_
            p = forest.oob_decision_function_[:, 1]
            ok = np.isfinite(p)
            self.threshold_ = best_f1_threshold(positive[ok], p[ok])
        else:
            folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            p = cross_val_predict(clone(self.estimator), X, y, cv=folds,
                                  method="predict_proba")[:, 1]
            self.threshold_ = best_f1_threshold(positive, p)
            self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        if self.threshold_ == 0.5:
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return np.where(p >= self.threshold_, self.classes_[1], self.classes_[0])
