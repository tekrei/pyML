from enum import Enum

import numpy as np

from pyml.utils.activations import sigmoid


class Methods(Enum):
    GD = 0
    SGD = 1


class LogisticRegression:
    """Binary Logistic Regression supporting Batch GD and Mini-Batch SGD."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.weights: np.ndarray = np.zeros(0)

    @staticmethod
    def log_loss(p: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        return float((-y * np.log(p) - (1.0 - y) * np.log(1.0 - p)).mean())

    @staticmethod
    def sse_loss(p: np.ndarray, y: np.ndarray) -> float:
        return float(np.sum((p - y) ** 2))

    @staticmethod
    def next_batch(x: np.ndarray, y: np.ndarray, batch_size: int):
        for i in range(0, x.shape[0], batch_size):
            yield x[i : i + batch_size], y[i : i + batch_size]

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        method: Methods = Methods.GD,
        lr: float = 0.05,
        epochs: int = 10000,
        batch_size: int = 100,
        tolerance: float = 1e-6,
    ) -> list[float]:
        if method is Methods.GD:
            return self.gd(x, y, lr=lr, epochs=epochs, tolerance=tolerance)
        return self.sgd(
            x,
            y,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            tolerance=tolerance,
        )

    def sgd(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lr: float,
        epochs: int,
        batch_size: int,
        tolerance: float = 1e-6,
    ) -> list[float]:
        self.weights = np.zeros(x.shape[1])
        loss_values: list[float] = []

        for i in range(epochs):
            epoch_loss = []
            for bx, by in self.next_batch(x, y, batch_size):
                yp = self.calculate(bx)
                error = yp - by
                gradient = np.dot(bx.T, error) / by.size
                self.weights -= lr * gradient

                yp_new = self.calculate(bx)
                loss = self.log_loss(yp_new, by)
                epoch_loss.append(loss)

            avg_loss = float(np.mean(epoch_loss))
            if self.verbose and i % 1000 == 0:
                print(f"loss in iteration {i} -> {avg_loss:.6f}")

            if loss_values and abs(loss_values[-1] - avg_loss) < tolerance:
                loss_values.append(avg_loss)
                break
            loss_values.append(avg_loss)

        return loss_values

    def gd(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lr: float,
        epochs: int = 10000,
        tolerance: float = 1e-6,
    ) -> list[float]:
        self.weights = np.zeros(x.shape[1])
        loss_values: list[float] = []

        for i in range(epochs):
            yp = self.calculate(x)
            error = yp - y
            gradient = np.dot(x.T, error) / y.size
            self.weights -= lr * gradient

            yp_new = self.calculate(x)
            loss = self.log_loss(yp_new, y)

            if self.verbose and i % 1000 == 0:
                print(f"loss in iteration {i} -> {loss:.6f}")

            if loss_values and abs(loss_values[-1] - loss) < tolerance:
                loss_values.append(loss)
                break
            loss_values.append(loss)

        return loss_values

    def calculate(self, x: np.ndarray) -> np.ndarray:
        z = np.dot(x, self.weights)
        return np.asarray(sigmoid(z))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.calculate(x).round().astype(int)
