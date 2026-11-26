"""Bootstrap ensemble of additive-logistic PILOT classification trees."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .tree import PILOTClassifier


class RaFFLEClassifier(ClassifierMixin, BaseEstimator):
    """Random forest of binary ``PILOTClassifier`` trees.

    Rows are sampled with replacement for each tree. Optional tree-level
    feature sampling is followed by each tree's node-level feature sampling.
    Forest probabilities are the mean of tree probabilities.

    ``backend="cpp"`` grows every tree with the compiled implementation;
    with it, ``n_jobs > 1`` fits trees in parallel threads (the compiled code
    releases the GIL). All random draws are made up front in the same order
    as the sequential loop, so results do not depend on ``n_jobs``.

    ``decision_threshold`` sets how ``predict`` turns probabilities into
    labels (binary problems). The default 0.5 keeps the arg-max rule.
    ``"oob_f1"`` chooses, after fitting, the threshold on the positive-class
    probability (grid 0.05-0.95, step 0.01) that maximises F1 of
    ``classes_[1]`` on out-of-bag predictions: each training row is scored
    only by the trees whose bootstrap sample did not contain it, so no
    extra fits or held-out data are needed. ``predict_proba`` is unchanged.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        random_state: Optional[int] = None,
        max_features_tree: Optional[int] = None,
        max_features_node: Optional[int] = None,
        lambda_0: float = 1.0,
        lambda_1: float = 1.0,
        alpha: float = 0.5,
        max_depth: int = 5,
        max_model_depth: int = 10,
        min_samples_fit: int = 10,
        min_samples_leaf: int = 5,
        split_search: str = "exact",
        newton_top_k: int = 3,
        forced_split_depth: int = 0,
        backend: str = "python",
        n_jobs: int = 1,
        decision_threshold: object = 0.5,
        node_types: Optional[tuple] = None,
        tie_break: Optional[str] = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.max_features_tree = max_features_tree
        self.max_features_node = max_features_node
        self.lambda_0 = lambda_0
        self.lambda_1 = lambda_1
        self.alpha = alpha
        self.max_depth = max_depth
        self.max_model_depth = max_model_depth
        self.min_samples_fit = min_samples_fit
        self.min_samples_leaf = min_samples_leaf
        self.split_search = split_search
        self.newton_top_k = newton_top_k
        self.forced_split_depth = forced_split_depth
        self.backend = backend
        self.n_jobs = n_jobs
        self.decision_threshold = decision_threshold
        self.node_types = node_types          # None = all node types (see PILOTClassifier)
        self.tie_break = tie_break            # None = original tie rule (see PILOTClassifier)

    @staticmethod
    def _validate_count(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be a positive integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return int(value)

    def _validate_parameters(self) -> None:
        self._validate_count("n_estimators", self.n_estimators)
        self._validate_count("n_jobs", self.n_jobs)
        threshold = self.decision_threshold
        if isinstance(threshold, str):
            if threshold != "oob_f1":
                raise ValueError("decision_threshold must be a number in (0, 1) or 'oob_f1'")
        elif isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
            raise TypeError("decision_threshold must be a number in (0, 1) or 'oob_f1'")
        elif not 0.0 < float(threshold) < 1.0:
            raise ValueError("decision_threshold must be strictly between 0 and 1")
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, (int, np.integer))
        ):
            raise TypeError("random_state must be an integer or None")
        for name in ("max_features_tree", "max_features_node"):
            value = getattr(self, name)
            if value is not None:
                self._validate_count(name, value)

        # Reuse the tree's public parameter validation rather than duplicating it.
        PILOTClassifier(
            lambda_0=self.lambda_0,
            lambda_1=self.lambda_1,
            alpha=self.alpha,
            max_depth=self.max_depth,
            max_model_depth=self.max_model_depth,
            min_samples_fit=self.min_samples_fit,
            min_samples_leaf=self.min_samples_leaf,
            split_search=self.split_search,
            newton_top_k=self.newton_top_k,
            forced_split_depth=self.forced_split_depth,
            backend=self.backend,
            node_types=self.node_types,
            tie_break=self.tie_break,
        )._validate_parameters()

    def fit(self, X: object, y: object) -> "RaFFLEClassifier":
        """Fit trees to bootstrap samples while retaining global label order."""
        self._validate_parameters()
        values = PILOTClassifier._validate_X(X)
        labels, classes = PILOTClassifier._validate_y(y, values.shape[0])
        n_samples, n_features = values.shape
        if (
            self.max_features_tree is not None
            and self.max_features_tree > n_features
        ):
            raise ValueError(
                "max_features_tree cannot exceed the number of input features"
            )
        if (
            self.max_features_node is not None
            and self.max_features_node > n_features
        ):
            raise ValueError(
                "max_features_node cannot exceed the number of input features"
            )

        rng = np.random.default_rng(self.random_state)
        self.classes_ = classes.copy()
        self.n_features_in_ = n_features
        self.estimators_ = []
        self.estimators_features_ = []
        jobs = []

        for _ in range(self.n_estimators):
            bootstrap_indices = rng.integers(0, n_samples, size=n_samples)
            if self.max_features_tree is None:
                feature_indices = np.arange(n_features, dtype=np.int64)
            else:
                feature_indices = np.sort(
                    rng.choice(
                        n_features, size=self.max_features_tree, replace=False
                    )
                )

            node_feature_count = self.max_features_node
            if node_feature_count is not None:
                node_feature_count = min(node_feature_count, feature_indices.size)
            estimator = PILOTClassifier(
                lambda_0=self.lambda_0,
                lambda_1=self.lambda_1,
                alpha=self.alpha,
                max_depth=self.max_depth,
                max_model_depth=self.max_model_depth,
                min_samples_fit=self.min_samples_fit,
                min_samples_leaf=self.min_samples_leaf,
                max_features_node=node_feature_count,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
                split_search=self.split_search,
                newton_top_k=self.newton_top_k,
                forced_split_depth=self.forced_split_depth,
                backend=self.backend,
                node_types=self.node_types,
                tie_break=self.tie_break,
            )
            jobs.append((estimator, bootstrap_indices, feature_indices))

        def fit_one(job):
            estimator, bootstrap_indices, feature_indices = job
            estimator._fit_with_global_classes(
                values[np.ix_(bootstrap_indices, feature_indices)],
                labels[bootstrap_indices],
                self.classes_,
            )
            estimator.feature_indices_ = feature_indices.copy()
            return estimator

        if self.n_jobs > 1 and self.backend == "cpp":
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                fitted = list(pool.map(fit_one, jobs))
        else:
            fitted = [fit_one(job) for job in jobs]

        # Bootstrap rows of each tree (for out-of-bag curves); does not affect the fit.
        self.bootstrap_indices_ = [b.copy() for (_, b, _) in jobs]
        for estimator, (_, _, feature_indices) in zip(fitted, jobs):
            self.estimators_.append(estimator)
            self.estimators_features_.append(feature_indices.copy())

        self._set_threshold(values, labels, jobs)
        return self

    _THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)

    def _set_threshold(self, values, labels, jobs) -> None:
        """Store ``threshold_`` (and ``oob_proba_`` for 'oob_f1')."""
        if not isinstance(self.decision_threshold, str):
            self.threshold_ = float(self.decision_threshold)
            return
        if self.classes_.size != 2:
            raise ValueError("decision_threshold='oob_f1' needs exactly two classes")
        n = values.shape[0]
        total = np.zeros(n)
        count = np.zeros(n)
        for estimator, bootstrap_indices, feature_indices in jobs:
            out_of_bag = np.ones(n, dtype=bool)
            out_of_bag[bootstrap_indices] = False
            if not out_of_bag.any():
                continue
            proba = estimator.predict_proba(values[np.ix_(out_of_bag, feature_indices)])
            total[out_of_bag] += proba[:, 1]
            count[out_of_bag] += 1
        scored = count > 0
        oob = np.full(n, np.nan)
        oob[scored] = total[scored] / count[scored]
        self.oob_proba_ = oob
        positive = labels[scored] == self.classes_[1]
        p = oob[scored]
        best_t, best_f1 = 0.5, -1.0
        for t in self._THRESHOLD_GRID:
            pred = p >= t
            tp = np.sum(pred & positive)
            denom = pred.sum() + positive.sum()
            f1 = 2.0 * tp / denom if denom else 0.0
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        self.threshold_ = best_t

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "estimators_") or not self.estimators_:
            raise ValueError("This RaFFLEClassifier instance is not fitted yet")

    def predict_proba(self, X: object) -> np.ndarray:
        """Average tree probabilities, keeping columns in ``classes_`` order."""
        self._check_is_fitted()
        values = PILOTClassifier._validate_X(
            X, expected_features=self.n_features_in_
        )
        predictions = [
            estimator.predict_proba(values[:, feature_indices])
            for estimator, feature_indices in zip(
                self.estimators_, self.estimators_features_
            )
        ]
        return np.mean(predictions, axis=0)

    def predict(self, X: object) -> np.ndarray:
        """Return the most probable class for each observation."""
        probabilities = self.predict_proba(X)
        threshold = getattr(self, "threshold_", 0.5)
        if threshold == 0.5 or self.classes_.size != 2:
            return self.classes_[np.argmax(probabilities, axis=1)]
        return np.where(probabilities[:, 1] >= threshold, self.classes_[1], self.classes_[0])
