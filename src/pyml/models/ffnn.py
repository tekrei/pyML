import json
import random
from pathlib import Path
from time import time

import numpy as np

from pyml.utils.activations import (
    CrossEntropyCost,
    QuadraticCost,
    sigmoid,
    sigmoid_prime,
)
from pyml.utils.data import vectorized_result


class Network:
    """Multi-layer Feedforward Neural Network with Mini-Batch SGD and L2."""

    def __init__(self, sizes: list[int], cost=CrossEntropyCost):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.cost = cost
        self.biases: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.default_weight_initializer()

    def default_weight_initializer(self) -> None:
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [
            np.random.randn(y, x) / np.sqrt(x)
            for x, y in zip(self.sizes[:-1], self.sizes[1:], strict=True)
        ]

    def large_weight_initializer(self) -> None:
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [
            np.random.randn(y, x)
            for x, y in zip(self.sizes[:-1], self.sizes[1:], strict=True)
        ]

    def feedforward(self, a: np.ndarray) -> np.ndarray:
        for b, w in zip(self.biases, self.weights, strict=True):
            a = np.asarray(sigmoid(np.dot(w, a) + b))
        return a

    def SGD(
        self,
        training_data: list[tuple[np.ndarray, np.ndarray]],
        epochs: int,
        mini_batch_size: int,
        eta: float,
        lmbda: float = 0.0,
        evaluation_data: list[tuple[np.ndarray, int]] | None = None,
        monitor_evaluation_cost: bool = False,
        monitor_evaluation_accuracy: bool = False,
        monitor_training_cost: bool = False,
        monitor_training_accuracy: bool = False,
        verbose: bool = True,
    ):
        n_data = len(evaluation_data) if evaluation_data else 0
        n = len(training_data)
        evaluation_cost, evaluation_accuracy = [], []
        training_cost, training_accuracy = [], []

        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k : k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            start = time()
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta, lmbda, n)
            if verbose:
                print(f"Epoch {j + 1}/{epochs} completed in {time() - start:.3f}s")

            if monitor_training_cost:
                cost = self.total_cost(training_data, lmbda)
                training_cost.append(cost)
                if verbose:
                    print(f"  Cost on training data: {cost:.4f}")
            if monitor_training_accuracy:
                accuracy = self.accuracy(training_data, convert=True)
                training_accuracy.append(accuracy)
                if verbose:
                    print(f"  Accuracy on training data: {accuracy} / {n}")
            if monitor_evaluation_cost and evaluation_data:
                cost = self.total_cost(evaluation_data, lmbda, convert=True)
                evaluation_cost.append(cost)
                if verbose:
                    print(f"  Cost on evaluation data: {cost:.4f}")
            if monitor_evaluation_accuracy and evaluation_data:
                accuracy = self.accuracy(evaluation_data)
                evaluation_accuracy.append(accuracy)
                if verbose:
                    print(f"  Accuracy on evaluation data: {accuracy} / {n_data}")

        return evaluation_cost, evaluation_accuracy, training_cost, training_accuracy

    def update_mini_batch(
        self,
        mini_batch: list[tuple[np.ndarray, np.ndarray]],
        eta: float,
        lmbda: float,
        n: int,
    ) -> None:
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [
                nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b, strict=True)
            ]
            nabla_w = [
                nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w, strict=True)
            ]

        scale = 1.0 - eta * (lmbda / n)
        step = eta / len(mini_batch)
        self.weights = [
            scale * w - step * nw
            for w, nw in zip(self.weights, nabla_w, strict=True)
        ]
        self.biases = [
            b - step * nb for b, nb in zip(self.biases, nabla_b, strict=True)
        ]

    def backprop(self, x: np.ndarray, y: np.ndarray):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        activation = x
        activations = [x]
        zs = []
        for b, w in zip(self.biases, self.weights, strict=True):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = np.asarray(sigmoid(z))
            activations.append(activation)

        delta = self.cost.delta(zs[-1], activations[-1], y)
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for layer_idx in range(2, self.num_layers):
            z = zs[-layer_idx]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-layer_idx + 1].transpose(), delta) * sp
            nabla_b[-layer_idx] = delta
            nabla_w[-layer_idx] = np.dot(delta, activations[-layer_idx - 1].transpose())

        return nabla_b, nabla_w

    def accuracy(self, data, convert: bool = False) -> int:
        if convert:
            results = [
                (np.argmax(self.feedforward(x)), np.argmax(y)) for (x, y) in data
            ]
        else:
            results = [(np.argmax(self.feedforward(x)), y) for (x, y) in data]
        return sum(int(x == y) for (x, y) in results)

    def total_cost(self, data, lmbda: float, convert: bool = False) -> float:
        cost = 0.0
        num_classes = self.sizes[-1]
        for x, y in data:
            a = self.feedforward(x)
            if convert:
                y = vectorized_result(int(y), num_classes=num_classes)
            cost += self.cost.fn(a, y) / len(data)
        reg = 0.5 * (lmbda / len(data)) * sum(
            np.linalg.norm(w) ** 2 for w in self.weights
        )
        return float(cost + reg)

    def save(self, filename: str | Path) -> None:
        """Save the neural network parameters to a JSON file."""
        data = {
            "sizes": self.sizes,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "cost": str(self.cost.__name__),
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filename: str | Path) -> "Network":
        """Load a saved neural network from a JSON file."""
        with open(filename, encoding="utf-8") as f:
            data = json.load(f)
        cost_map = {
            "CrossEntropyCost": CrossEntropyCost,
            "QuadraticCost": QuadraticCost,
        }
        cost = cost_map.get(data["cost"], CrossEntropyCost)
        net = cls(data["sizes"], cost=cost)
        net.weights = [np.array(w) for w in data["weights"]]
        net.biases = [np.array(b) for b in data["biases"]]
        return net
