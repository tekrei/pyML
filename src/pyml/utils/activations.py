import numpy as np
from scipy.special import expit


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable sigmoid activation function."""
    return expit(x)


def sigmoid_prime(z: np.ndarray | float) -> np.ndarray | float:
    """Derivative of the sigmoid function with respect to pre-activation z."""
    s = sigmoid(z)
    return s * (1.0 - s)


def logistic_function(x: np.ndarray | float) -> np.ndarray | float:
    """Alternative tanh-based logistic function."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class QuadraticCost:
    @staticmethod
    def fn(a: np.ndarray, y: np.ndarray) -> float:
        """Return quadratic cost associated with output `a` and target `y`."""
        return float(0.5 * np.linalg.norm(a - y) ** 2)

    @staticmethod
    def delta(z: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the error delta from the output layer."""
        return (a - y) * sigmoid_prime(z)


class CrossEntropyCost:
    @staticmethod
    def fn(a: np.ndarray, y: np.ndarray) -> float:
        """Return cross-entropy cost associated with output `a` and target `y`."""
        a_clipped = np.clip(a, 1e-15, 1.0 - 1e-15)
        loss = -y * np.log(a_clipped) - (1.0 - y) * np.log(1.0 - a_clipped)
        return float(np.sum(loss))

    @staticmethod
    def delta(z: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the error delta from the output layer."""
        return a - y
