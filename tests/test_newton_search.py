"""Tests for the Newton (second-order) split search in PILOTClassifier."""

import unittest

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from pilot_classification import PILOTClassifier, RaFFLEClassifier


def make_problem(seed, n=120, p=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X[:, -1] = np.round(X[:, -1])  # one feature with ties
    logit = 1.5 * X[:, 0] - np.abs(X[:, 1]) + 0.5 * (X[:, 2] > 0)
    y = (rng.random(n) < expit(logit)).astype(int)
    return X, y


def brute_force_delta(model, design, scores, labels, penalties, kind):
    """-(D'g)'(D'HD + L)^-1(D'g) + complexity, built from explicit matrices."""
    p = expit(scores)
    g = p - labels
    H = np.diag(p * (1 - p))
    b = design.T @ g
    A = design.T @ H @ design + np.diag(penalties)
    return float(-b @ np.linalg.solve(A, b)) + model._complexity_penalty(
        kind, labels.size
    )


class NewtonSearchTests(unittest.TestCase):
    def fitted_state(self, seed=0):
        X, y = make_problem(seed)
        model = PILOTClassifier(
            max_depth=3, min_samples_leaf=5, random_state=seed,
            split_search="newton", lambda_0=0.7, lambda_1=1.3,
        )
        rng = np.random.default_rng(seed + 100)
        scores = rng.normal(scale=0.8, size=y.size)
        model._X = X
        model._n_approx_candidates = 0
        return model, X, y.astype(float), scores

    def test_closed_form_matches_explicit_matrices(self):
        for seed in range(5):
            model, X, y, scores = self.fitted_state(seed)
            p = expit(scores)
            g, h = p - y, p * (1 - p)
            for feature in range(X.shape[1]):
                values = X[:, feature]
                _, _, z = model._standardize(values)
                pool = model._approx_split_candidates(values, z, g, h, feature)
                self.assertTrue(pool)
                for delta, kind, feat, threshold in pool:
                    left = values <= threshold
                    if kind == "pcon":
                        D = np.column_stack((left, ~left)).astype(float)
                        pen = np.array([model.lambda_0] * 2)
                    else:
                        D = np.column_stack(
                            (left, left * z, ~left, ~left * z)
                        ).astype(float)
                        pen = np.array([model.lambda_0, model.lambda_1] * 2)
                    expected = brute_force_delta(model, D, scores, y, pen, kind)
                    self.assertAlmostEqual(delta, expected, delta=1e-8)

    def test_linear_closed_form_matches_explicit_matrices(self):
        for seed in range(5):
            model, X, y, scores = self.fitted_state(seed)
            p = expit(scores)
            for feature in range(X.shape[1]):
                _, _, z = model._standardize(X[:, feature])
                delta, kind, feat, _ = model._approx_linear_candidate(
                    z, p - y, p * (1 - p), feature
                )
                D = np.column_stack((np.ones(y.size), z))
                pen = np.array([model.lambda_0, model.lambda_1])
                expected = brute_force_delta(model, D, scores, y, pen, "lin")
                self.assertEqual((kind, feat), ("lin", feature))
                self.assertAlmostEqual(delta, expected, delta=1e-8)

    def test_thresholds_respect_min_samples_leaf(self):
        model, X, y, scores = self.fitted_state(1)
        p = expit(scores)
        for feature in range(X.shape[1]):
            values = X[:, feature]
            _, _, z = model._standardize(values)
            for _, _, _, threshold in model._approx_split_candidates(
                values, z, p - y, p * (1 - p), feature
            ):
                n_left = int(np.sum(values <= threshold))
                self.assertGreaterEqual(n_left, model.min_samples_leaf)
                self.assertGreaterEqual(y.size - n_left, model.min_samples_leaf)

    def test_unbounded_top_k_reproduces_exact_tree(self):
        for seed in range(3):
            X, y = make_problem(seed, n=80, p=3)
            common = dict(max_depth=2, min_samples_leaf=6, random_state=seed)
            exact = PILOTClassifier(**common).fit(X, y)
            newton = PILOTClassifier(
                split_search="newton", newton_top_k=10**6, **common
            ).fit(X, y)
            np.testing.assert_allclose(
                exact.predict_proba(X), newton.predict_proba(X), atol=1e-12
            )

    def test_newton_uses_far_fewer_exact_fits(self):
        X, y = make_problem(3, n=150)
        common = dict(max_depth=3, min_samples_leaf=5, random_state=3)
        exact = PILOTClassifier(**common).fit(X, y)
        newton = PILOTClassifier(split_search="newton", **common).fit(X, y)
        self.assertLess(newton._n_exact_fits * 10, exact._n_exact_fits)
        proba = newton.predict_proba(X)
        self.assertTrue(np.isfinite(proba).all())
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_default_is_exact_and_parameters_validate(self):
        self.assertEqual(PILOTClassifier().split_search, "exact")
        self.assertEqual(RaFFLEClassifier().split_search, "exact")
        with self.assertRaises(ValueError):
            PILOTClassifier(split_search="fast")
        with self.assertRaises(ValueError):
            PILOTClassifier(newton_top_k=0)
        with self.assertRaises(ValueError):
            RaFFLEClassifier(split_search="fast").fit(*make_problem(0, n=40))

    def test_sklearn_pipeline_clone_and_forest(self):
        X, y = make_problem(4, n=90)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", PILOTClassifier(max_depth=2, min_samples_leaf=8,
                                      random_state=0)),
        ])
        cloned = clone(pipe).set_params(model__split_search="newton")
        cloned.fit(X, y)
        self.assertEqual(cloned.named_steps["model"].split_search, "newton")
        forest = RaFFLEClassifier(
            n_estimators=3, max_depth=2, min_samples_leaf=8, random_state=0,
            split_search="newton", newton_top_k=2,
        ).fit(X, y)
        self.assertTrue(
            all(tree.split_search == "newton" for tree in forest.estimators_)
        )
        self.assertTrue(
            all(tree.newton_top_k == 2 for tree in forest.estimators_)
        )


if __name__ == "__main__":
    unittest.main()
