import numpy as np


class KMeans:
    """K-Means clustering algorithm using Lloyd's iterative refinement."""

    def __init__(
        self,
        n_clusters: int = 2,
        max_iter: int = 300,
        tol: float = 1e-6,
        random_state: int | None = None,
    ):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_: np.ndarray = np.empty((0, 0))
        self.labels_: np.ndarray = np.empty(0, dtype=int)
        self.inertia_: float = 0.0

    def _assign_clusters(self, x: np.ndarray) -> np.ndarray:
        # Compute squared Euclidean distances to every centroid
        diff = x[:, np.newaxis, :] - self.cluster_centers_[np.newaxis, :, :]
        dist_sq = np.sum(diff**2, axis=2)
        return np.argmin(dist_sq, axis=1)

    def _compute_inertia(self, x: np.ndarray, labels: np.ndarray) -> float:
        assigned_centers = self.cluster_centers_[labels]
        return float(np.sum((x - assigned_centers) ** 2))

    def fit(self, x: np.ndarray | list[list[float]]) -> "KMeans":
        """Compute K-Means clustering on data matrix X."""
        x_arr = np.asarray(x, dtype=float)
        n_samples = x_arr.shape[0]
        if n_samples < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters")

        rng = np.random.default_rng(self.random_state)
        init_indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
        self.cluster_centers_ = x_arr[init_indices].copy()

        labels = np.zeros(n_samples, dtype=int)
        for _ in range(self.max_iter):
            labels = self._assign_clusters(x_arr)
            new_centers = np.zeros_like(self.cluster_centers_)
            for k in range(self.n_clusters):
                members = x_arr[labels == k]
                if len(members) > 0:
                    new_centers[k] = members.mean(axis=0)
                else:
                    reinit_idx = int(rng.integers(0, n_samples))
                    new_centers[k] = x_arr[reinit_idx]

            shift = float(np.linalg.norm(new_centers - self.cluster_centers_))
            self.cluster_centers_ = new_centers
            if shift <= self.tol:
                break

        self.labels_ = self._assign_clusters(x_arr)
        self.inertia_ = self._compute_inertia(x_arr, self.labels_)
        return self

    def predict(self, x: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict the closest cluster index for each sample in X."""
        if self.cluster_centers_.size == 0:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[np.newaxis, :]
        return self._assign_clusters(x_arr)
