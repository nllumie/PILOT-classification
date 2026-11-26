"""Compiled backend (backend="cpp") against the Python reference."""

import pickle
import unittest

import numpy as np
from sklearn.base import clone

from pilot_classification import PILOTClassifier, RaFFLEClassifier, _cpp

HAVE_CPP = _cpp.available()


def structure(node, out=None):
    out = [] if out is None else out
    out.append((node.kind, node.feature,
                None if node.threshold is None else round(node.threshold, 12)))
    for child in (node.left, node.right):
        if child is not None:
            structure(child, out)
    return out


def data(n=300, p=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] + 0.6 * X[:, 1] ** 2 - 0.5 + rng.normal(size=n) > 0).astype(int)
    return X, y


@unittest.skipUnless(HAVE_CPP, "compiled library not built")
class CppBackendTests(unittest.TestCase):
    def assert_same_tree(self, **kw):
        X, y = data()
        py = PILOTClassifier(backend="python", **kw).fit(X, y)
        cpp = PILOTClassifier(backend="cpp", **kw).fit(X, y)
        self.assertEqual(structure(py.tree_), structure(cpp.tree_))
        np.testing.assert_allclose(cpp.predict_proba(X), py.predict_proba(X), atol=1e-6)
        np.testing.assert_allclose(cpp._training_scores, py._training_scores, atol=1e-5)
        return py, cpp

    def test_exact_search_matches_python(self):
        self.assert_same_tree(max_depth=3, min_samples_leaf=10, random_state=1)

    def test_newton_search_matches_python(self):
        for features in (None, 2):
            self.assert_same_tree(max_depth=4, min_samples_leaf=10, split_search="newton",
                                  max_features_node=features, random_state=2)

    def test_forced_split_matches_python(self):
        self.assert_same_tree(max_depth=4, min_samples_leaf=10, split_search="newton",
                              forced_split_depth=3, random_state=3)

    def test_coefficients_match(self):
        py, cpp = self.assert_same_tree(max_depth=3, min_samples_leaf=10,
                                        split_search="newton", random_state=4)
        np.testing.assert_allclose(cpp.tree_.coefficients, py.tree_.coefficients, atol=1e-5)

    def test_forest_matches_and_threads_are_deterministic(self):
        X, y = data(n=250)
        kw = dict(n_estimators=6, max_depth=3, min_samples_leaf=10, max_features_node=3,
                  split_search="newton", random_state=7)
        py = RaFFLEClassifier(backend="python", **kw).fit(X, y)
        cpp1 = RaFFLEClassifier(backend="cpp", **kw).fit(X, y)
        cpp2 = RaFFLEClassifier(backend="cpp", n_jobs=2, **kw).fit(X, y)
        np.testing.assert_allclose(cpp1.predict_proba(X), py.predict_proba(X), atol=1e-6)
        np.testing.assert_array_equal(cpp1.predict_proba(X), cpp2.predict_proba(X))

    def test_one_class_and_tiny_nodes(self):
        X, y = data(n=40)
        for labels in (np.zeros(40, dtype=int), y):
            labels = labels.copy()
            labels[0] = 1 - labels[0]  # keep two global classes
            for kw in (dict(min_samples_fit=50), dict(max_model_depth=0), dict()):
                py = PILOTClassifier(backend="python", random_state=0, **kw).fit(X, labels)
                cpp = PILOTClassifier(backend="cpp", random_state=0, **kw).fit(X, labels)
                self.assertEqual(structure(py.tree_), structure(cpp.tree_))

    def test_pickle_clone_and_params(self):
        X, y = data()
        model = PILOTClassifier(backend="cpp", split_search="newton", random_state=0).fit(X, y)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict_proba(X), model.predict_proba(X))
        self.assertEqual(clone(model).get_params()["backend"], "cpp")
        with self.assertRaises(ValueError):
            PILOTClassifier(backend="fortran")


if __name__ == "__main__":
    unittest.main()
