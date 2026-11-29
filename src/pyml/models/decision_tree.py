from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass
class _TreeNode:
    feature_index: int | None = None
    threshold: float | None = None
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None
    value: int | float | None = None


class DecisionTreeClassifier:
    """CART Decision Tree classifier using Gini impurity."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root_: _TreeNode | None = None

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs**2))

    @staticmethod
    def _majority_class(y: np.ndarray):
        counts = Counter(y.tolist())
        return counts.most_common(1)[0][0]

    def _best_split(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None]:
        n_samples, n_features = x.shape
        best_gini = float("inf")
        best_feature: int | None = None
        best_threshold: float | None = None

        for feature_idx in range(n_features):
            thresholds = np.unique(x[:, feature_idx])
            for threshold in thresholds:
                left_mask = x[:, feature_idx] < threshold
                right_mask = ~left_mask
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n_samples

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = float(threshold)

        return best_feature, best_threshold

    def _build_tree(self, x: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n_samples = len(y)
        n_classes = len(np.unique(y))

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or n_classes == 1
        ):
            return _TreeNode(value=self._majority_class(y))

        feature_idx, threshold = self._best_split(x, y)
        if feature_idx is None or threshold is None:
            return _TreeNode(value=self._majority_class(y))

        left_mask = x[:, feature_idx] < threshold
        right_mask = ~left_mask
        left_child = self._build_tree(x[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(x[right_mask], y[right_mask], depth + 1)
        return _TreeNode(
            feature_index=feature_idx,
            threshold=threshold,
            left=left_child,
            right=right_child,
        )

    def fit(
        self,
        x: np.ndarray | list[list[float]],
        y: np.ndarray | list[int],
    ) -> "DecisionTreeClassifier":
        """Build the decision tree classifier from training set (X, y)."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y)
        self.root_ = self._build_tree(x_arr, y_arr, depth=0)
        return self

    def _predict_row(self, node: _TreeNode, row: np.ndarray):
        while node.value is None:
            if node.feature_index is not None and node.threshold is not None:
                if row[node.feature_index] < node.threshold:
                    if node.left is not None:
                        node = node.left
                else:
                    if node.right is not None:
                        node = node.right
        return node.value

    def predict(self, x: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict class labels for samples in X."""
        if self.root_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            return np.array([self._predict_row(self.root_, x_arr)])
        return np.array([self._predict_row(self.root_, row) for row in x_arr])
