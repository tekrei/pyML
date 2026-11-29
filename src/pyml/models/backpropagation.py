from time import time

import numpy as np

from pyml.utils.activations import sigmoid, sigmoid_prime


class Backpropagation:
    """Single hidden-layer Neural Network trained via online backpropagation."""

    def __init__(
        self,
        dataset: np.ndarray,
        target: np.ndarray,
        n_hidden: int = 25,
        random_state: int | None = None,
    ):
        self.dataset = np.asarray(dataset, dtype=float)
        self.target = np.asarray(target, dtype=float)
        self.count = len(self.dataset)
        n_input = self.dataset.shape[1]
        n_output = self.target.shape[1]

        self.rng = np.random.default_rng(random_state)
        self.inputs = np.ones(n_input + 1)
        self.hidden = np.ones(n_hidden + 1)
        self.hidden_z = np.zeros(n_hidden)
        self.outputs = np.zeros(n_output)
        self.output_z = np.zeros(n_output)

        self.weights_hidden_input = self.rng.uniform(
            -0.5, 0.5, size=(n_hidden, n_input + 1)
        )
        self.weights_output_hidden = self.rng.uniform(
            -0.5, 0.5, size=(n_output, n_hidden + 1)
        )

    def feed_forward(self, data: np.ndarray) -> int:
        """Forward pass for a single input sample, returning argmax class index."""
        self.inputs[:-1] = data
        self.inputs[-1] = 1.0  # bias input

        self.hidden_z = np.dot(self.weights_hidden_input, self.inputs)
        self.hidden[:-1] = sigmoid(self.hidden_z)
        self.hidden[-1] = 1.0  # bias unit

        self.output_z = np.dot(self.weights_output_hidden, self.hidden)
        self.outputs = np.asarray(sigmoid(self.output_z))

        return int(np.argmax(self.outputs))

    def backpropagate(self, target: np.ndarray, learning_rate: float) -> None:
        """Backpropagate output error using pre-activation z values."""
        err_out = (target - self.outputs) * sigmoid_prime(self.output_z)

        # Hidden layer error (excluding bias unit)
        w_out = self.weights_output_hidden[:, :-1]
        err_hid = np.dot(w_out.T, err_out) * sigmoid_prime(self.hidden_z)

        # Update weights
        self.weights_output_hidden += learning_rate * np.outer(err_out, self.hidden)
        self.weights_hidden_input += learning_rate * np.outer(err_hid, self.inputs)

    def train(
        self,
        max_iter: int = 30000,
        training_rate: float = 0.05,
        verbose: bool = True,
    ) -> float:
        """Train network using stochastic sampling."""
        start = time()
        for _ in range(max_iter):
            idx = int(self.rng.integers(0, self.count))
            self.feed_forward(self.dataset[idx])
            self.backpropagate(self.target[idx], training_rate)
        elapsed = time() - start
        if verbose:
            print(f"Training finished in {elapsed:.3f} seconds")
        return elapsed

    def evaluate(self, verbose: bool = False) -> float:
        """Evaluate classification accuracy across the full dataset."""
        correct = 0
        for i in range(self.count):
            result = self.feed_forward(self.dataset[i])
            if verbose:
                expected = np.argmax(self.target[i])
                print(f"#{i} classified as {result} (expected {expected})")
            if self.target[i][result] == 1:
                correct += 1
        rate = correct / self.count
        if verbose:
            print(f"Classification rate: {rate:.4f}")
        return rate
