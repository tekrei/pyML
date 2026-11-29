import numpy as np


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier for continuous features."""

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray = np.empty(0)
        self.class_priors_: dict = {}
        self.means_: dict = {}
        self.vars_: dict = {}

    def fit(
        self,
        x: np.ndarray | list[list[float]],
        y: np.ndarray | list[int],
    ) -> "GaussianNaiveBayes":
        """Estimate per-class Gaussian mean, variance, and prior probability."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        epsilon = self.var_smoothing * float(np.var(x_arr, axis=0).max())

        self.class_priors_ = {}
        self.means_ = {}
        self.vars_ = {}

        n_samples = len(x_arr)
        for cls in self.classes_:
            x_cls = x_arr[y_arr == cls]
            self.class_priors_[cls] = len(x_cls) / n_samples
            self.means_[cls] = np.mean(x_cls, axis=0)
            self.vars_[cls] = np.var(x_cls, axis=0) + epsilon

        return self

    def _log_likelihood(self, x: np.ndarray, cls) -> np.ndarray:
        mean = self.means_[cls]
        var = self.vars_[cls]
        log_prob = -0.5 * np.sum(np.log(2.0 * np.pi * var))
        log_prob -= 0.5 * np.sum(((x - mean) ** 2) / var, axis=1)
        return log_prob + np.log(self.class_priors_[cls])

    def predict(self, x: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict class labels for samples in X."""
        if self.classes_.size == 0:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[np.newaxis, :]

        posteriors = np.column_stack(
            [self._log_likelihood(x_arr, cls) for cls in self.classes_]
        )
        best_indices = np.argmax(posteriors, axis=1)
        return self.classes_[best_indices]
