"""Pure-NumPy scalers, Isolation Forest, and binary classification metrics.

Avoids Windows Application Control issues on Cython .pyd extensions while remaining
mathematically exact and fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class NumpyStandardScaler:
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyStandardScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("NumpyStandardScaler must be fitted first.")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.scale_


@dataclass
class NumpyRobustScaler:
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyRobustScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        self.center_ = np.median(X_arr, axis=0)
        q75 = np.percentile(X_arr, 75, axis=0)
        q25 = np.percentile(X_arr, 25, axis=0)
        iqr = q75 - q25
        std_fallback = np.std(X_arr, axis=0)
        scale = np.where(iqr > 1e-6, iqr, np.where(std_fallback > 1e-6, std_fallback, 1.0))
        self.scale_ = scale
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("NumpyRobustScaler must be fitted first.")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.center_) / self.scale_


def _c_factor(n: int) -> float:
    """Average path length of unsuccessful search in a BST (Liu et al., Isolation Forest)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - (2.0 * (n - 1.0) / n)


@dataclass
class _IsolationNode:
    is_leaf: bool
    size: int = 0
    feature: int = -1
    split: float = 0.0
    left: "_IsolationNode | None" = None
    right: "_IsolationNode | None" = None


def _build_itree(X: np.ndarray, height: int, max_height: int, rng: np.random.Generator) -> _IsolationNode:
    n, d = X.shape
    if height >= max_height or n <= 1:
        return _IsolationNode(is_leaf=True, size=n)

    # Pick a feature with non-zero range
    feat_candidates = rng.permutation(d)
    for feat in feat_candidates:
        col = X[:, feat]
        lo = float(np.min(col))
        hi = float(np.max(col))
        if hi > lo + 1e-9:
            split = float(rng.uniform(lo, hi))
            left_mask = col < split
            return _IsolationNode(
                is_leaf=False,
                feature=int(feat),
                split=split,
                left=_build_itree(X[left_mask], height + 1, max_height, rng),
                right=_build_itree(X[~left_mask], height + 1, max_height, rng),
            )
    return _IsolationNode(is_leaf=True, size=n)


def _path_lengths_batch(node: _IsolationNode, X: np.ndarray, depth: int = 0) -> np.ndarray:
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if node.is_leaf:
        return np.full(n, float(depth) + _c_factor(node.size), dtype=np.float64)

    mask = X[:, node.feature] < node.split
    out = np.empty(n, dtype=np.float64)
    if np.any(mask):
        out[mask] = _path_lengths_batch(node.left, X[mask], depth + 1)  # type: ignore[arg-type]
    if np.any(~mask):
        out[~mask] = _path_lengths_batch(node.right, X[~mask], depth + 1)  # type: ignore[arg-type]
    return out


@dataclass
class PureIsolationForest:
    """Pure-NumPy Isolation Forest (Liu et al. 2008) for unsupervised anomaly scoring."""

    n_estimators: int = 120
    max_samples: int = 256
    random_seed: int = 42
    trees: List[_IsolationNode] = field(default_factory=list)
    sample_size_: int = 256

    def fit(self, X: np.ndarray) -> "PureIsolationForest":
        rng = np.random.default_rng(self.random_seed)
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        self.sample_size_ = min(self.max_samples, n)
        max_height = int(np.ceil(np.log2(max(2, self.sample_size_))))

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=self.sample_size_, replace=False)
            self.trees.append(_build_itree(X_arr[idx], 0, max_height, rng))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return Isolation Forest anomaly score s(x, n) in [0, 1] (higher = more anomalous)."""
        if not self.trees:
            raise RuntimeError("PureIsolationForest must be fitted first.")
        X_arr = np.asarray(X, dtype=np.float64)
        depths = np.mean([_path_lengths_batch(t, X_arr) for t in self.trees], axis=0)
        c_n = max(1e-6, _c_factor(self.sample_size_))
        return np.power(2.0, -depths / c_n)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via trapezoidal rule over sorted scores."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0

    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    tpr = np.concatenate(([0.0], tps / n_pos))
    fpr = np.concatenate(([0.0], fps / n_neg))
    return float(np.trapezoid(tpr, fpr))


def average_precision_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (PR-AUC step integral)."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    if n_pos == 0:
        return 0.0

    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tps = np.cumsum(y_sorted == 1)
    ranks = np.arange(1, len(y_sorted) + 1)
    precisions = tps / ranks
    return float(np.sum(precisions[y_sorted == 1]) / n_pos)


def classification_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    return tn, fp, fn, tp


def binary_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_t = np.asarray(y_true, dtype=int)
    y_p = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(int)
    tn, fp, fn, tp = classification_counts(y_t, y_p)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "roc_auc": round(roc_auc_score_np(y_t, y_prob), 4),
        "pr_auc": round(average_precision_score_np(y_t, y_prob), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
