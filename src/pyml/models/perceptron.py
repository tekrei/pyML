import numpy as np


class Perceptron:
    """Single-layer Perceptron classifier supporting arbitrary input dimensions."""

    def __init__(self, verbose: bool = False, random_state: int | None = None):
        self.verbose = verbose
        self.random_state = random_state
        self.weights: np.ndarray = np.zeros(0)

    def initialize(self, n_features: int) -> None:
        """Initialize weights (n_features) + bias (1) with small random values."""
        rng = np.random.default_rng(self.random_state)
        self.weights = rng.uniform(0.0, 0.5, size=n_features + 1)

    def feedforward(self, inputs: np.ndarray | list[float]) -> int:
        """Compute step-activated output for a single sample."""
        x = np.asarray(inputs, dtype=float)
        total_sum = float(np.dot(x, self.weights[:-1]) + self.weights[-1])
        return 1 if total_sum >= 0.0 else 0

    def fit(
        self,
        x: np.ndarray | list[list[float]],
        y: np.ndarray | list[int],
        learning_rate: float = 0.1,
        max_iter: int = 100,
    ) -> list[float]:
        """Train perceptron on feature matrix X and binary targets y (0 or 1)."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self.initialize(x_arr.shape[1])

        errors_history: list[float] = []
        for current in range(max_iter):
            iteration_error = 0.0
            if self.verbose:
                print(f"Current iteration: {current}")
            for xi, desired in zip(x_arr, y_arr, strict=True):
                output = self.feedforward(xi)
                error = int(desired - output)
                if self.verbose:
                    print(f"\t{xi.tolist()} -> {output} (expected {desired})")
                self.weights[:-1] += learning_rate * error * xi
                self.weights[-1] += learning_rate * error
                iteration_error += error * error
            errors_history.append(iteration_error)
            if self.verbose:
                print(f"Iteration error: {iteration_error}")
            if iteration_error <= 0:
                break
        return errors_history

    def predict(self, x: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict binary class labels (0 or 1) for samples in X."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            return np.array([self.feedforward(x_arr)])
        return np.array([self.feedforward(row) for row in x_arr])
