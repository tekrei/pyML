from collections import Counter

import numpy as np

from pyml.utils.metrics import euclidean


class KNearestNeighbors:
    """k-Nearest Neighbors classifier using Euclidean distance."""

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.x_train: np.ndarray = np.empty((0, 0))
        self.y_train: np.ndarray = np.empty(0)

    def fit(
        self,
        x: np.ndarray | list[list[float]],
        y: np.ndarray | list[int],
    ) -> "KNearestNeighbors":
        """Store training samples and labels."""
        self.x_train = np.asarray(x, dtype=float)
        self.y_train = np.asarray(y)
        return self

    def _predict_single(self, sample: np.ndarray) -> int | float:
        distances = [
            (euclidean(sample, train_sample), label)
            for train_sample, label in zip(self.x_train, self.y_train, strict=True)
        ]
        distances.sort(key=lambda item: item[0])
        k_labels = [label for _, label in distances[: self.k]]
        most_common = Counter(k_labels).most_common(1)
        return most_common[0][0]

    def predict(self, x: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict class labels for samples in X."""
        if self.x_train.size == 0:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            return np.array([self._predict_single(x_arr)])
        return np.array([self._predict_single(row) for row in x_arr])
