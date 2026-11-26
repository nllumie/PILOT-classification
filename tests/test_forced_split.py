"""Tests for the forced top-level split option (forced_split_depth)."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from pilot_classification import PILOTClassifier, RaFFLEClassifier


def xor_data(n=600, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, p))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


def count_nodes(node):
    if node is None or node.kind == "terminal":
        return 0
    return 1 + count_nodes(node.left) + count_nodes(node.right)


class ForcedSplitTests(unittest.TestCase):
    def test_default_is_off_and_unchanged(self):
        X, y = xor_data()
        for mode in ("exact", "newton"):
            a = PILOTClassifier(max_depth=3, random_state=1, split_search=mode).fit(X, y)
            b = PILOTClassifier(max_depth=3, random_state=1, split_search=mode,
                                forced_split_depth=0).fit(X, y)
            np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))

    def test_xor_root_stops_without_forcing(self):
        X, y = xor_data()
        tree = PILOTClassifier(max_depth=3, random_state=1, split_search="newton").fit(X, y)
        self.assertLess(roc_auc_score(y, tree.predict_proba(X)[:, 1]), 0.7)

    def test_forcing_makes_root_split(self):
        X, y = xor_data()
        for mode in ("exact", "newton"):
            tree = PILOTClassifier(max_depth=3, random_state=1, split_search=mode,
                                   forced_split_depth=1).fit(X, y)
            self.assertIn(tree.tree_.kind, ("pcon", "plogit"))

    def test_forced_forest_recovers_xor(self):
        X, y = xor_data()
        Xt, yt = xor_data(seed=1)
        auc = {}
        for depth in (0, 2):
            forest = RaFFLEClassifier(n_estimators=30, max_depth=4, random_state=0,
                                      split_search="newton",
                                      forced_split_depth=depth).fit(X, y)
            auc[depth] = roc_auc_score(yt, forest.predict_proba(Xt)[:, 1])
        self.assertGreater(auc[2], 0.95)
        self.assertGreater(auc[2], auc[0])

    def test_validation_and_forest_pass_through(self):
        with self.assertRaises(ValueError):
            PILOTClassifier(forced_split_depth=-1)
        with self.assertRaises(TypeError):
            PILOTClassifier(forced_split_depth=1.5)
        forest = RaFFLEClassifier(n_estimators=3, forced_split_depth=2, random_state=0)
        self.assertEqual(clone(forest).get_params()["forced_split_depth"], 2)
        X, y = xor_data(n=300)
        forest.fit(X, y)
        self.assertTrue(all(t.forced_split_depth == 2 for t in forest.estimators_))


if __name__ == "__main__":
    unittest.main()
