"""Classical ML candidates for risk prediction from structured data (Member 3).

Four algorithms from the project statement are compared with 5-fold
stratified cross-validation (macro F1) on the TRAINING split only; the best
one is refitted on the whole training split and evaluated once on the test
split.

* logistic_regression: linear baseline, well-calibrated probabilities.
* decision_tree: readable rules, but high variance.
* random_forest: many trees -> lower variance, handles thresholds in vitals
  (e.g. SBP <= 90) and mixed binary/continuous features without scaling.
* knn: non-parametric, needs scaled features, sensitive to irrelevant ones.

class_weight="balanced" (when available) compensates class imbalance:
critical patients are rarer but matter most.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _logistic_regression(seed: int) -> ClassifierMixin:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)),
        ]
    )


def _decision_tree(seed: int) -> ClassifierMixin:
    return DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=seed
    )


def _random_forest(seed: int) -> ClassifierMixin:
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,  # deterministic and Windows-friendly
    )


def _knn(seed: int) -> ClassifierMixin:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ]
    )


CANDIDATES: dict[str, Callable[[int], ClassifierMixin]] = {
    "logistic_regression": _logistic_regression,
    "decision_tree": _decision_tree,
    "random_forest": _random_forest,
    "knn": _knn,
}


def build_model(name: str, seed: int) -> ClassifierMixin:
    if name not in CANDIDATES:
        raise ValueError(f"unknown ML model {name!r}; expected one of {sorted(CANDIDATES)}")
    return CANDIDATES[name](seed)


def cross_validate_candidates(
    X: np.ndarray, y: np.ndarray, seed: int, folds: int = 5
) -> dict[str, dict[str, float]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    results = {}
    for name in CANDIDATES:
        scores = cross_val_score(
            build_model(name, seed), X, y, cv=splitter, scoring="f1_macro"
        )
        results[name] = {"cv_f1_macro_mean": float(scores.mean()), "cv_f1_macro_std": float(scores.std())}
    return results


def select_best(cv_results: dict[str, dict[str, float]]) -> str:
    return max(cv_results, key=lambda name: cv_results[name]["cv_f1_macro_mean"])
