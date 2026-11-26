
"""Binary PILOT-style classification tree with additive logistic corrections."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


_BASE_COMPLEXITY = {
    "con": 1.0,
    "lin": 2.0,
    "pcon": 5.0,
    "plogit": 7.0,
}


@dataclass
class _Node:
    kind: str
    feature: Optional[int] = None
    threshold: Optional[float] = None
    mean: Optional[float] = None
    scale: Optional[float] = None
    coefficients: Optional[np.ndarray] = None
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None


@dataclass
class _Candidate:
    kind: str
    delta: float
    correction: np.ndarray
    coefficients: np.ndarray
    feature: Optional[int] = None
    threshold: Optional[float] = None
    mean: Optional[float] = None
    scale: Optional[float] = None


_SPLIT_SEARCH_MODES = ("exact", "newton")
_TIE_TOL = 1e-9                     # relative tolerance for tie_break="index"
_KIND_ORDER = {"con": 1, "lin": 2, "pcon": 3, "plogit": 4}


def _tie_key(c):
    return (-1 if c.feature is None else int(c.feature),
            -np.inf if c.threshold is None else float(c.threshold), _KIND_ORDER[c.kind])
_BACKENDS = ("python", "cpp")
_KIND_NAMES = ("terminal", "con", "lin", "pcon", "plogit")
_N_COEFFICIENTS = {"con": 1, "lin": 2, "pcon": 2, "plogit": 4}


class PILOTClassifier(ClassifierMixin, BaseEstimator):
    """Greedy binary classification tree using additive logistic corrections.

    The implementation supports numerical features only. Its local complexity
    penalties are experimental heuristics and do not inherit regression PILOT
    or RaFFLE theoretical guarantees.

    ``split_search="exact"`` (default, the original behaviour) fits every
    piecewise candidate with L-BFGS-B. ``split_search="newton"`` ranks all
    piecewise candidates with a closed-form second-order (Newton) approximation
    of the penalised log loss and refits only the ``newton_top_k`` best of each
    kind (``lin``, ``pcon``, ``plogit``) exactly; the acceptance rule and stored
    coefficients are unchanged.

    ``backend="cpp"`` grows the same tree with the compiled implementation in
    ``cpp/pilot_cls.cpp`` (same candidates, order and tie-breaking; each
    correction is fitted by Newton's method instead of L-BFGS-B, which reach
    the same unique optimum of the convex fit). Build the library once with
    ``python -m pilot_classification.build_cpp``.
    """

    def __init__(
        self,
        lambda_0: float = 1.0,
        lambda_1: float = 1.0,
        alpha: float = 0.5,
        max_depth: int = 5,
        max_model_depth: int = 10,
        min_samples_fit: int = 10,
        min_samples_leaf: int = 5,
        max_features_node: Optional[int] = None,
        random_state: Optional[int] = None,
        split_search: str = "exact",
        newton_top_k: int = 3,
        forced_split_depth: int = 0,
        backend: str = "python",
        node_types: Optional[tuple] = None,
        tie_break: Optional[str] = None,
    ) -> None:
        self.lambda_0 = lambda_0
        self.lambda_1 = lambda_1
        self.alpha = alpha
        self.max_depth = max_depth
        self.max_model_depth = max_model_depth
        self.min_samples_fit = min_samples_fit
        self.min_samples_leaf = min_samples_leaf
        self.max_features_node = max_features_node
        self.random_state = random_state
        self.split_search = split_search
        self.newton_top_k = newton_top_k
        self.forced_split_depth = forced_split_depth
        self.backend = backend
        # Node types that may be fitted besides `con` (None = all: lin, pcon, plogit).
        # Only for ablations; the default reproduces the published behaviour exactly.
        self.node_types = node_types
        # Candidate ties (review of 22 Nov 2026). None = the original rule: the first candidate
        # with a strictly smaller delta wins, so mathematically equal deltas are decided by
        # floating-point noise and evaluation order. "index" = deltas within a relative
        # tolerance of _TIE_TOL are ties, broken by the smaller feature index, then the smaller
        # threshold, then the node type (con < lin < pcon < plogit); the Newton screening pool
        # is sorted by (approximate delta, feature, threshold).
        self.tie_break = tie_break
        self._validate_parameters()

    @staticmethod
    def _positive_finite_parameter(name: str, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a finite positive number")
        result = float(value)
        if not np.isfinite(result) or result <= 0:
            raise ValueError(f"{name} must be finite and strictly positive")
        return result

    @staticmethod
    def _nonnegative_integer(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
        return int(value)

    @staticmethod
    def _positive_integer(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be a positive integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return int(value)

    def _validate_parameters(self) -> None:
        self._positive_finite_parameter("lambda_0", self.lambda_0)
        self._positive_finite_parameter("lambda_1", self.lambda_1)

        if isinstance(self.alpha, bool) or not isinstance(self.alpha, Real):
            raise TypeError("alpha must be a finite number in [0, 1]")
        if not np.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be finite and in [0, 1]")

        self._nonnegative_integer("max_depth", self.max_depth)
        self._nonnegative_integer("max_model_depth", self.max_model_depth)
        self._positive_integer("min_samples_fit", self.min_samples_fit)
        self._positive_integer("min_samples_leaf", self.min_samples_leaf)

        if self.max_features_node is not None:
            self._positive_integer("max_features_node", self.max_features_node)

        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, (int, np.integer))
        ):
            raise TypeError("random_state must be an integer or None")

        if self.split_search not in _SPLIT_SEARCH_MODES:
            raise ValueError(
                f"split_search must be one of {_SPLIT_SEARCH_MODES}"
            )
        self._positive_integer("newton_top_k", self.newton_top_k)
        self._nonnegative_integer("forced_split_depth", self.forced_split_depth)
        if self.node_types is not None and not set(self.node_types) <= {"lin", "pcon", "plogit"}:
            raise ValueError("node_types must be a subset of ('lin', 'pcon', 'plogit')")
        if self.backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}")
        if self.tie_break not in (None, "index"):
            raise ValueError("tie_break must be None or 'index'")

    @staticmethod
    def _validate_X(
        X: object,
        expected_features: Optional[int] = None,
    ) -> np.ndarray:
        try:
            values = np.asarray(X)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "X must be a two-dimensional numerical matrix"
            ) from exc

        if values.ndim != 2:
            raise ValueError(
                f"X must be two-dimensional; received {values.ndim} dimensions"
            )
        if values.shape[0] == 0:
            raise ValueError("X must contain at least one observation")
        if values.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if np.iscomplexobj(values):
            raise TypeError("X must contain real-valued numerical features")
        if values.dtype.kind in "US":
            raise TypeError("X must contain only numerical features")

        try:
            values = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("X must contain only numerical features") from exc

        if not np.isfinite(values).all():
            raise ValueError("X must contain only finite feature values")

        if expected_features is not None and values.shape[1] != expected_features:
            raise ValueError(
                f"X has {values.shape[1]} features; the fitted model expects "
                f"{expected_features}"
            )

        return values

    @staticmethod
    def _validate_y(
        y: object,
        n_samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            labels = np.asarray(y)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "y must be a one-dimensional array of class labels"
            ) from exc

        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        elif labels.ndim != 1:
            raise ValueError(
                "y must be one-dimensional or a single-column array"
            )

        if labels.shape[0] != n_samples:
            raise ValueError(
                f"X and y have mismatched sample counts "
                f"({n_samples} and {labels.shape[0]})"
            )

        if labels.size == 0:
            raise ValueError("y must contain at least one class label")

        if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
            raise ValueError("y must not contain NaN or infinite labels")

        try:
            classes = np.unique(labels)
        except (TypeError, ValueError) as exc:
            raise TypeError("y labels must be mutually comparable") from exc

        if classes.size != 2:
            raise ValueError(
                f"y must contain exactly two global classes; found {classes.size}"
            )

        return labels, classes

    @staticmethod
    def _standardize(
        values: np.ndarray,
    ) -> tuple[float, float, Optional[np.ndarray]]:
        """Return a stable node-local mean, scale, and standardized values."""
        magnitude = float(np.max(np.abs(values)))

        if magnitude == 0.0:
            return 0.0, 0.0, None

        mean = float(magnitude * np.mean(values / magnitude))
        deviations = values - mean
        deviation_scale = float(np.max(np.abs(deviations)))

        if deviation_scale == 0.0:
            return mean, 0.0, None

        scale = float(
            deviation_scale
            * np.sqrt(np.mean(np.square(deviations / deviation_scale)))
        )

        if not np.isfinite(scale) or scale <= 0.0:
            return mean, 0.0, None

        return mean, scale, deviations / scale

    @staticmethod
    def _twice_negative_log_likelihood(
        scores: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        return float(
            2.0 * np.sum(
                np.logaddexp(0.0, scores) - labels * scores
            )
        )

    def _fit_coefficients(
        self,
        design: np.ndarray,
        current_scores: np.ndarray,
        labels: np.ndarray,
        penalties: np.ndarray,
    ) -> Optional[tuple[np.ndarray, float]]:
        """Fit one correction. Return None if the candidate is not admissible."""

        self._n_exact_fits += 1

        def objective(
            coefficients: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            scores = current_scores + design @ coefficients
            loss = self._twice_negative_log_likelihood(scores, labels)
            loss += float(np.dot(penalties, np.square(coefficients)))

            gradient = (
                2.0 * design.T @ (expit(scores) - labels)
                + 2.0 * penalties * coefficients
            )

            return loss, gradient

        result = minimize(
            objective,
            np.zeros(design.shape[1], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-12},
        )

        coefficients = np.asarray(result.x, dtype=np.float64)

        if (
            not np.isfinite(coefficients).all()
            or not np.isfinite(result.fun)
        ):
            self._nonconverged_candidates += 1
            return None

        if not result.success:
            # Line-search failure is accepted only at a genuine stationary point.
            if (
                not np.isfinite(result.jac).all()
                or float(np.max(np.abs(result.jac))) > 1e-4
            ):
                self._nonconverged_candidates += 1
                return None

        return coefficients, float(result.fun)

    def _complexity_penalty(self, kind: str, n_samples: int) -> float:
        degrees_of_freedom = (
            1.0 + self.alpha * (_BASE_COMPLEXITY[kind] - 1.0)
        )
        return float(degrees_of_freedom * np.log(n_samples))

    def _make_candidate(
        self,
        kind,
        design,
        current_scores,
        labels,
        penalties,
        baseline_loss,
        feature=None,
        threshold=None,
        mean=None,
        scale=None,
    ) -> Optional[_Candidate]:
        if (kind != "con" and self.node_types is not None
                and kind not in self.node_types):
            return None                                  # node type switched off (ablation)

        fitted = self._fit_coefficients(
            design,
            current_scores,
            labels,
            penalties,
        )

        if fitted is None:
            return None

        coefficients, penalized_objective = fitted

        delta = (
            penalized_objective
            - baseline_loss
            + self._complexity_penalty(kind, labels.size)
        )

        return _Candidate(
            kind=kind,
            delta=delta,
            correction=design @ coefficients,
            coefficients=coefficients,
            feature=feature,
            threshold=threshold,
            mean=mean,
            scale=scale,
        )

    def _best_candidate(
        self,
        indices: np.ndarray,
        split_depth: int,
    ) -> Optional[_Candidate]:

        scores = self._training_scores[indices]
        labels = self._binary_y[indices]
        n_samples = indices.size

        baseline_loss = self._twice_negative_log_likelihood(
            scores,
            labels,
        )

        best: Optional[_Candidate] = None

        # A constant correction is always available, including at max_depth.
        intercept_design = np.ones(
            (n_samples, 1),
            dtype=np.float64,
        )

        best = self._make_candidate(
            "con",
            intercept_design,
            scores,
            labels,
            np.array([self.lambda_0]),
            baseline_loss,
        )

        if best is None:
            return None

        if np.all(labels == labels[0]):
            return best if best.delta < 0.0 else None

        usable_features = np.flatnonzero(
            np.any(
                self._X[indices] != self._X[indices][0:1, :],
                axis=0,
            )
        )

        if usable_features.size == 0:
            return best if best.delta < 0.0 else None

        feature_limit = self.max_features_node

        if feature_limit is None:
            feature_limit = self._X.shape[1]

        feature_limit = min(feature_limit, usable_features.size)

        considered = self._rng.choice(
            usable_features,
            size=feature_limit,
            replace=False,
        )

        can_split = split_depth < self.max_depth
        # Best piecewise (pcon/plogit) candidate, kept even if delta >= 0, so
        # that it can be forced at shallow depth (forced_split_depth).
        best_split: Optional[_Candidate] = None

        if self.split_search == "newton":
            probabilities = expit(scores)
            gradients = probabilities - labels
            hessians = probabilities * (1.0 - probabilities)
            approx_pool: list[tuple[float, str, int, float]] = []

        for feature in considered:

            values = self._X[indices, feature]
            mean, scale, standardized = self._standardize(values)

            # Linear candidate (newton mode: screened, refit later)
            if standardized is not None and self.split_search == "newton":
                approx_pool.append(
                    self._approx_linear_candidate(
                        standardized, gradients, hessians, int(feature)
                    )
                )
            elif standardized is not None:
                linear_design = np.column_stack(
                    (
                        np.ones(n_samples, dtype=np.float64),
                        standardized,
                    )
                )

                candidate = self._make_candidate(
                    "lin",
                    linear_design,
                    scores,
                    labels,
                    np.array([self.lambda_0, self.lambda_1]),
                    baseline_loss,
                    feature=int(feature),
                    mean=mean,
                    scale=scale,
                )

                if self._beats(candidate, best):
                    best = candidate

            if not can_split:
                continue

            if self.split_search == "newton":
                approx_pool.extend(
                    self._approx_split_candidates(
                        values, standardized, gradients, hessians, int(feature)
                    )
                )
                continue

            order = np.argsort(values, kind="mergesort")
            sorted_values = values[order]

            boundaries = (
                np.flatnonzero(
                    sorted_values[:-1] < sorted_values[1:]
                )
                + 1
            )

            for left_count in boundaries:
                right_count = n_samples - int(left_count)

                if (
                    left_count < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue

                threshold = float(sorted_values[left_count - 1])

                left_mask = values <= threshold
                right_mask = ~left_mask

                # Piecewise constant candidate
                pcon_design = np.column_stack(
                    (left_mask, right_mask)
                ).astype(np.float64)

                candidate = self._make_candidate(
                    "pcon",
                    pcon_design,
                    scores,
                    labels,
                    np.array([self.lambda_0, self.lambda_0]),
                    baseline_loss,
                    feature=int(feature),
                    threshold=threshold,
                )

                best_split = self._better_split(best_split, candidate)
                if self._beats(candidate, best):
                    best = candidate

                # Piecewise logistic candidate
                if standardized is not None:
                    plogit_design = np.column_stack(
                        (
                            left_mask,
                            left_mask * standardized,
                            right_mask,
                            right_mask * standardized,
                        )
                    ).astype(np.float64)

                    candidate = self._make_candidate(
                        "plogit",
                        plogit_design,
                        scores,
                        labels,
                        np.array(
                            [
                                self.lambda_0,
                                self.lambda_1,
                                self.lambda_0,
                                self.lambda_1,
                            ]
                        ),
                        baseline_loss,
                        feature=int(feature),
                        threshold=threshold,
                        mean=mean,
                        scale=scale,
                    )

                    best_split = self._better_split(best_split, candidate)
                    if self._beats(candidate, best):
                        best = candidate

        if self.split_search == "newton":
            for candidate in self._refit_top_candidates(
                approx_pool, indices, scores, labels, baseline_loss
            ):
                if candidate.kind in ("pcon", "plogit"):
                    best_split = self._better_split(best_split, candidate)
                if self._beats(candidate, best):
                    best = candidate

        accepted = best if best is not None and best.delta < 0.0 else None

        # Forced split (default off): at split depth < forced_split_depth, a
        # node that would otherwise stop (no accepted candidate, or only a
        # terminal constant) takes its best piecewise candidate instead. This
        # lets the tree reach interactions that have no marginal signal
        # (XOR/parity-type structure), where every single split has gain ~0.
        if (
            best_split is not None
            and split_depth < self.forced_split_depth
            and (accepted is None or accepted.kind == "con")
        ):
            return best_split

        return accepted

    def _beats(self, candidate: Optional[_Candidate], best: Optional[_Candidate]) -> bool:
        # Does `candidate` replace `best`? Without an incumbent it must have delta < 0.
        if candidate is None:
            return False
        if best is None:
            return candidate.delta < 0.0
        return self._less(candidate, best)

    def _less(self, a: _Candidate, b: _Candidate) -> bool:
        if self.tie_break is None:
            return a.delta < b.delta
        tol = _TIE_TOL * max(1.0, abs(a.delta), abs(b.delta))
        if a.delta < b.delta - tol:
            return True
        if a.delta > b.delta + tol:
            return False
        return _tie_key(a) < _tie_key(b)

    def _better_split(
        self,
        current: Optional[_Candidate],
        candidate: Optional[_Candidate],
    ) -> Optional[_Candidate]:
        if candidate is None:
            return current
        if current is None or self._less(candidate, current):
            return candidate
        return current

    # ------------------------------------------------------------------
    # Newton (second-order) candidate screening
    # ------------------------------------------------------------------
    def _approx_split_candidates(
        self,
        values: np.ndarray,
        standardized: Optional[np.ndarray],
        gradients: np.ndarray,
        hessians: np.ndarray,
        feature: int,
    ) -> list[tuple[float, str, int, float]]:
        """Score every admissible threshold of one feature in closed form.

        With g = p - y and h = p(1 - p) at the current scores, the penalised
        objective 2*NLL(s + D b) + b' L b is approximated to second order by
        2*NLL(s) + 2 g'D b + b'(D'HD + L) b, whose minimum lies
        g'D (D'HD + L)^-1 D'g below 2*NLL(s). The approximate delta is minus
        that gain plus the usual complexity penalty.
        """
        n_samples = values.size
        order = np.argsort(values, kind="mergesort")
        sorted_values = values[order]
        boundaries = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
        keep = (boundaries >= self.min_samples_leaf) & (
            n_samples - boundaries >= self.min_samples_leaf
        )
        left_counts = boundaries[keep]
        if left_counts.size == 0:
            return []

        g = gradients[order]
        h = hessians[order]
        last = left_counts - 1
        G_left = np.cumsum(g)[last]
        H_left = np.cumsum(h)[last]
        G_right = g.sum() - G_left
        H_right = h.sum() - H_left
        thresholds = sorted_values[last]

        lam0, lam1 = float(self.lambda_0), float(self.lambda_1)
        out: list[tuple[float, str, int, float]] = []

        pcon_gain = G_left ** 2 / (H_left + lam0) + G_right ** 2 / (H_right + lam0)
        pcon_delta = -pcon_gain + self._complexity_penalty("pcon", n_samples)
        out.extend(
            (float(d), "pcon", feature, float(t))
            for d, t in zip(pcon_delta, thresholds)
        )

        if standardized is not None:
            z = standardized[order]
            Gz_cum, Hz_cum, Hzz_cum = (
                np.cumsum(g * z), np.cumsum(h * z), np.cumsum(h * z * z)
            )
            Gz_left, Hz_left, Hzz_left = Gz_cum[last], Hz_cum[last], Hzz_cum[last]
            sides = (
                (G_left, H_left, Gz_left, Hz_left, Hzz_left),
                (G_right, H_right, Gz_cum[-1] - Gz_left,
                 Hz_cum[-1] - Hz_left, Hzz_cum[-1] - Hzz_left),
            )
            plogit_gain = np.zeros_like(pcon_gain)
            for G, H, Gz, Hz, Hzz in sides:
                a = H + lam0
                b = Hz
                d = Hzz + lam1
                det = a * d - b * b
                plogit_gain += (d * G * G - 2.0 * b * G * Gz + a * Gz * Gz) / det
            plogit_delta = -plogit_gain + self._complexity_penalty(
                "plogit", n_samples
            )
            out.extend(
                (float(d), "plogit", feature, float(t))
                for d, t in zip(plogit_delta, thresholds)
            )

        self._n_approx_candidates += len(out)
        return out

    def _approx_linear_candidate(
        self,
        standardized: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        feature: int,
    ) -> tuple[float, str, int, float]:
        """Second-order delta of the ``lin`` candidate (same formula as plogit)."""
        z = standardized
        G, Gz = gradients.sum(), np.dot(gradients, z)
        a = hessians.sum() + float(self.lambda_0)
        b = np.dot(hessians, z)
        d = np.dot(hessians, z * z) + float(self.lambda_1)
        gain = (d * G * G - 2.0 * b * G * Gz + a * Gz * Gz) / (a * d - b * b)
        self._n_approx_candidates += 1
        return (
            float(-gain + self._complexity_penalty("lin", z.size)),
            "lin",
            feature,
            float("nan"),
        )

    def _refit_top_candidates(
        self,
        approx_pool: list[tuple[float, str, int, float]],
        indices: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        baseline_loss: float,
    ) -> list[_Candidate]:
        """Refit exactly the ``newton_top_k`` best approximations per kind."""
        refitted: list[_Candidate] = []
        for kind in ("lin", "pcon", "plogit"):
            pool = [entry for entry in approx_pool if entry[1] == kind]
            # Stable sort keeps feature/threshold order for exact ties.
            if self.tie_break is None:
                pool.sort(key=lambda entry: entry[0])
            else:   # deterministic order for exact ties in the approximation
                pool.sort(key=lambda entry: (entry[0], entry[2],
                                             -np.inf if entry[3] is None else entry[3]))
            for _, _, feature, threshold in pool[: self.newton_top_k]:
                values = self._X[indices, feature]
                if kind == "lin":
                    mean, scale, standardized = self._standardize(values)
                    candidate = self._make_candidate(
                        "lin",
                        np.column_stack(
                            (np.ones(values.size, dtype=np.float64), standardized)
                        ),
                        scores,
                        labels,
                        np.array([self.lambda_0, self.lambda_1]),
                        baseline_loss,
                        feature=feature,
                        mean=mean,
                        scale=scale,
                    )
                    if candidate is not None:
                        refitted.append(candidate)
                    continue
                left_mask = values <= threshold
                right_mask = ~left_mask
                if kind == "pcon":
                    candidate = self._make_candidate(
                        "pcon",
                        np.column_stack((left_mask, right_mask)).astype(np.float64),
                        scores,
                        labels,
                        np.array([self.lambda_0, self.lambda_0]),
                        baseline_loss,
                        feature=feature,
                        threshold=threshold,
                    )
                else:
                    mean, scale, standardized = self._standardize(values)
                    candidate = self._make_candidate(
                        "plogit",
                        np.column_stack(
                            (
                                left_mask,
                                left_mask * standardized,
                                right_mask,
                                right_mask * standardized,
                            )
                        ).astype(np.float64),
                        scores,
                        labels,
                        np.array(
                            [self.lambda_0, self.lambda_1,
                             self.lambda_0, self.lambda_1]
                        ),
                        baseline_loss,
                        feature=feature,
                        threshold=threshold,
                        mean=mean,
                        scale=scale,
                    )
                if candidate is not None:
                    refitted.append(candidate)
        return refitted

    def _grow(
        self,
        indices: np.ndarray,
        split_depth: int,
        model_depth: int,
    ) -> _Node:

        if model_depth >= self.max_model_depth:
            return _Node("terminal")

        if indices.size < self.min_samples_fit:
            return _Node("terminal")

        labels = self._binary_y[indices]
        is_one_class = np.all(labels == labels[0])

        candidate = self._best_candidate(indices, split_depth)

        if candidate is None:
            return _Node("terminal")

        # Every selected correction is added to the node's current logits.
        self._training_scores[indices] += candidate.correction

        node = _Node(
            kind=candidate.kind,
            feature=candidate.feature,
            threshold=candidate.threshold,
            mean=candidate.mean,
            scale=candidate.scale,
            coefficients=candidate.coefficients,
        )

        if candidate.kind == "con" or is_one_class:
            return node

        if candidate.kind == "lin":
            node.left = self._grow(
                indices,
                split_depth,
                model_depth + 1,
            )
            return node

        values = self._X[indices, candidate.feature]
        left_mask = values <= candidate.threshold

        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        next_depth = split_depth + 1
        next_model_depth = model_depth + 1

        node.left = self._grow(
            left_indices,
            next_depth,
            next_model_depth,
        )

        node.right = self._grow(
            right_indices,
            next_depth,
            next_model_depth,
        )

        return node

    def fit(self, X: object, y: object) -> "PILOTClassifier":
        """Fit a binary classifier to numerical features."""
        self._validate_parameters()

        values = self._validate_X(X)
        labels, classes = self._validate_y(y, values.shape[0])

        return self._fit_validated(values, labels, classes)

    def _fit_with_global_classes(
        self,
        X: object,
        y: object,
        classes: np.ndarray,
    ) -> "PILOTClassifier":
        """Fit bootstrap data while retaining the forest's global class order."""
        self._validate_parameters()

        values = self._validate_X(X)
        labels = np.asarray(y)

        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        elif labels.ndim != 1:
            raise ValueError("bootstrap y must be one-dimensional")

        if labels.shape[0] != values.shape[0]:
            raise ValueError(
                "bootstrap X and y must have matching sample counts"
            )

        global_classes = np.asarray(classes)

        if global_classes.ndim != 1 or global_classes.size != 2:
            raise ValueError(
                "global classes must contain exactly two labels"
            )

        if not np.isin(labels, global_classes).all():
            raise ValueError(
                "bootstrap labels must belong to the global classes"
            )

        return self._fit_validated(
            values,
            labels,
            global_classes,
        )

    def _fit_validated(
        self,
        values: np.ndarray,
        labels: np.ndarray,
        classes: np.ndarray,
    ) -> "PILOTClassifier":

        if (
            self.max_features_node is not None
            and self.max_features_node > values.shape[1]
        ):
            raise ValueError(
                "max_features_node cannot exceed the number of input features"
            )

        self._X = values
        self._binary_y = (labels == classes[1]).astype(np.float64)

        positive_rate = (
            float(np.sum(self._binary_y)) + 0.5
        ) / (values.shape[0] + 1.0)

        self._initial_score = float(
            np.log(positive_rate / (1.0 - positive_rate))
        )

        self._training_scores = np.full(
            values.shape[0],
            self._initial_score,
            dtype=np.float64,
        )

        # Count candidates whose logistic fits are discarded.
        self._nonconverged_candidates = 0
        # Diagnostics: number of L-BFGS fits and of Newton-scored candidates.
        self._n_exact_fits = 0
        self._n_approx_candidates = 0

        self._rng = np.random.default_rng(self.random_state)

        self.n_features_in_ = values.shape[1]
        self._n_features_in = self.n_features_in_

        self._cpp_nodes = None
        if self.backend == "cpp":
            self._fit_cpp()
        else:
            root_indices = np.arange(
                values.shape[0],
                dtype=np.int64,
            )

            self.tree_ = self._grow(
                root_indices,
                split_depth=0,
                model_depth=0,
            )

        # The training matrix is only needed while growing; keeping it would
        # store one copy per tree in a forest (n x p x n_estimators floats).
        self._X = None

        self.classes_ = classes.copy()

        return self

    def _fit_cpp(self) -> None:
        """Grow the tree with the compiled backend (same RNG stream)."""
        from . import _cpp

        rng = self._rng

        def choose(usable: np.ndarray, size: int) -> np.ndarray:
            return rng.choice(usable, size=size, replace=False)

        params = {
            name: getattr(self, name)
            for name in (
                "lambda_0", "lambda_1", "alpha", "max_depth", "max_model_depth",
                "min_samples_fit", "min_samples_leaf", "max_features_node",
                "split_search", "newton_top_k", "forced_split_depth", "node_types", "tie_break",
            )
        }
        result = _cpp.fit_tree(
            self._X, self._binary_y, params, self._initial_score, choose
        )
        nodes = result["nodes"]
        self._training_scores = result["scores"]
        (self._n_exact_fits, self._n_approx_candidates,
         self._nonconverged_candidates) = (int(v) for v in result["stats"])
        self._cpp_nodes = nodes
        self.tree_ = self._node_from_arrays(nodes, 0)

    @staticmethod
    def _node_from_arrays(nodes: dict, index: int) -> _Node:
        kind = _KIND_NAMES[int(nodes["kind"][index])]
        if kind == "terminal":
            return _Node("terminal")
        feature = int(nodes["feature"][index])
        node = _Node(
            kind=kind,
            feature=None if feature < 0 else feature,
            threshold=(float(nodes["threshold"][index])
                       if kind in ("pcon", "plogit") else None),
            mean=(float(nodes["mean"][index])
                  if kind in ("lin", "plogit") else None),
            scale=(float(nodes["scale"][index])
                   if kind in ("lin", "plogit") else None),
            coefficients=nodes["coef"][index, : _N_COEFFICIENTS[kind]].copy(),
        )
        left, right = int(nodes["left"][index]), int(nodes["right"][index])
        if left >= 0:
            node.left = PILOTClassifier._node_from_arrays(nodes, left)
        if right >= 0:
            node.right = PILOTClassifier._node_from_arrays(nodes, right)
        return node

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "tree_") or not hasattr(self, "classes_"):
            raise ValueError(
                "This PILOTClassifier instance is not fitted yet"
            )

    def predict_proba(self, X: object) -> np.ndarray:
        """Return probabilities in the column order given by classes_."""
        self._check_is_fitted()

        values = self._validate_X(
            X,
            expected_features=self._n_features_in,
        )

        probabilities = np.empty(
            (values.shape[0], 2),
            dtype=np.float64,
        )

        if getattr(self, "_cpp_nodes", None) is not None:
            from . import _cpp

            positive = _cpp.predict_positive(
                self._cpp_nodes, values, self._initial_score
            )
            probabilities[:, 0] = 1.0 - positive
            probabilities[:, 1] = positive
            return probabilities

        for row_index, row in enumerate(values):
            score = self._initial_score
            node = self.tree_

            while node.kind != "terminal":
                coefficients = node.coefficients

                if node.kind == "con":
                    score += float(coefficients[0])
                    break

                if node.kind == "lin":
                    standardized = (
                        row[node.feature] - node.mean
                    ) / node.scale

                    score += float(
                        coefficients[0]
                        + coefficients[1] * standardized
                    )

                    node = node.left
                    continue

                is_left = row[node.feature] <= node.threshold

                if node.kind == "pcon":
                    side = 0 if is_left else 1
                    score += float(coefficients[side])

                else:
                    side_offset = 0 if is_left else 2

                    standardized = (
                        row[node.feature] - node.mean
                    ) / node.scale

                    score += float(
                        coefficients[side_offset]
                        + coefficients[side_offset + 1] * standardized
                    )

                node = node.left if is_left else node.right

            positive_probability = float(expit(score))

            probabilities[row_index, 0] = (
                1.0 - positive_probability
            )
            probabilities[row_index, 1] = positive_probability

        return probabilities

    def predict(self, X: object) -> np.ndarray:
        """Predict labels, resolving exact probability ties to classes_[0]."""
        probabilities = self.predict_proba(X)

        return self.classes_[np.argmax(probabilities, axis=1)]
