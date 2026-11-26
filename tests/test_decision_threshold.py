"""RaFFLEClassifier(decision_threshold=...): default unchanged, OOB F1 rule."""

import unittest

import numpy as np
from sklearn.base import clone

from pilot_classification import RaFFLEClassifier


def data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + rng.normal(size=n) > 1.2).astype(int)
    return X, y


class DecisionThresholdTests(unittest.TestCase):
    kw = dict(n_estimators=8, max_depth=3, min_samples_leaf=10, split_search="newton",
              random_state=3)

    def test_default_keeps_argmax_and_probabilities(self):
        X, y = data()
        a = RaFFLEClassifier(**self.kw).fit(X, y)
        b = RaFFLEClassifier(decision_threshold="oob_f1", **self.kw).fit(X, y)
        self.assertEqual(a.threshold_, 0.5)
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
        np.testing.assert_array_equal(
            a.predict(X), a.classes_[np.argmax(a.predict_proba(X), axis=1)])

    def test_oob_threshold_is_on_grid_and_used(self):
        X, y = data()
        m = RaFFLEClassifier(decision_threshold="oob_f1", **self.kw).fit(X, y)
        self.assertTrue(0.05 <= m.threshold_ <= 0.95)
        self.assertEqual(m.oob_proba_.shape, (X.shape[0],))
        p = m.predict_proba(X)[:, 1]
        expected = np.where(p >= m.threshold_, 1, 0) if m.threshold_ != 0.5 else \
            np.argmax(m.predict_proba(X), axis=1)
        np.testing.assert_array_equal(m.predict(X), expected)
        self.assertLess(m.threshold_, 0.5)  # rare positive class -> lower threshold

    def test_fixed_threshold_and_validation(self):
        X, y = data()
        m = RaFFLEClassifier(decision_threshold=0.3, **self.kw).fit(X, y)
        self.assertEqual(m.threshold_, 0.3)
        for bad in (0.0, 1.0, "f1", True):
            with self.assertRaises((ValueError, TypeError)):
                RaFFLEClassifier(decision_threshold=bad, **self.kw).fit(X, y)
        self.assertEqual(clone(m).get_params()["decision_threshold"], 0.3)


if __name__ == "__main__":
    unittest.main()
