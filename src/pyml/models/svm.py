import numpy as np


class SVM:
    """Linear Support Vector Machine using Hinge Loss and L2 regularization."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.weights: np.ndarray = np.zeros(0)
        self._zero_one_labels: bool = False

    @staticmethod
    def cost(x: np.ndarray, y: np.ndarray, w: np.ndarray, re: float) -> float:
        n = x.shape[0]
        distances = np.maximum(0.0, 1.0 - y * np.dot(x, w))
        hinge_loss = re * (np.sum(distances) / n)
        return float(0.5 * np.dot(w, w) + hinge_loss)

    @staticmethod
    def cost_gradient(
        bx: np.ndarray, by: np.ndarray, w: np.ndarray, re: float
    ) -> np.ndarray:
        distances = 1.0 - (by * np.dot(bx, w))
        dw = np.zeros(len(w))
        for ind, d in enumerate(distances):
            if d <= 0:
                dw += w
            else:
                dw += w - (re * by[ind] * bx[ind])
        return dw / len(by)

    @staticmethod
    def next_batch(x: np.ndarray, y: np.ndarray, batch_size: int):
        for i in range(0, x.shape[0], batch_size):
            yield x[i : i + batch_size], y[i : i + batch_size]

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lr: float = 0.001,
        epochs: int = 1000,
        batch_size: int = 100,
        e: float = 1e-6,
        re: float = 100.0,
    ) -> list[float]:
        """Train linear SVM. Accepts labels in {-1, 1} or {0, 1}."""
        y_arr = np.asarray(y, dtype=float)
        unique_labels = set(np.unique(y_arr))
        if unique_labels.issubset({0.0, 1.0}):
            self._zero_one_labels = True
            y_signed = np.where(y_arr == 0.0, -1.0, 1.0)
        else:
            self._zero_one_labels = False
            y_signed = y_arr

        self.weights = np.zeros(x.shape[1])
        loss_values: list[float] = []

        for i in range(epochs):
            epoch_loss = []
            for bx, by in self.next_batch(x, y_signed, batch_size):
                gradient = self.cost_gradient(bx, by, self.weights, re)
                self.weights -= lr * gradient
                loss = self.cost(bx, by, self.weights, re)
                epoch_loss.append(loss)

            avg_loss = float(np.mean(epoch_loss))
            if self.verbose and i % 200 == 0:
                print(f"loss in epoch {i} -> {avg_loss:.6f}")

            if loss_values and abs(loss_values[-1] - avg_loss) < e:
                loss_values.append(avg_loss)
                break
            loss_values.append(avg_loss)

        return loss_values

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.dot(x, self.weights)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict labels matching input convention ({0, 1} or {-1, 1})."""
        scores = self.decision_function(x)
        preds = np.where(scores >= 0.0, 1, -1)
        if self._zero_one_labels:
            return np.where(preds == -1, 0, 1)
        return preds
