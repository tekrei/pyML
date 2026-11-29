# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-11-29

### Added
- **Modular Package Structure (`src/pyml`):** Reorganized flat script files into dedicated `models/` (`perceptron`, `logistic`, `svm`, `backpropagation`, `ffnn`) and `utils/` (`activations`, `data`, `metrics`) subpackages.
- **Model Persistence (`Network.load`):** Added class method to deserialize and restore saved neural network weights, biases, and cost functions from JSON files.
- **Automated Test Suite (`tests/test_models.py`):** Added `pytest` unit tests covering Perceptron, Logistic Regression, SVM, Backpropagation, FFNN serialization, and utility functions.
- **Runnable Examples (`examples/`):** Added standalone example scripts (`run_perceptron.py`, `run_svm.py`) configured for the new package layout.
- **Modern `uv` & Ruff Tooling:** Added `[dependency-groups]` (`pytest`, `ruff`), optional `notebooks` extras (`jupyterlab`, `plotly`, `dash`), and `ruff` linter/formatter rules in `pyproject.toml`.

### Changed
- **General-Purpose `Perceptron`:** Refactored `Perceptron` from a hardcoded 2-input `OR` gate solver into a general binary classifier (`fit(X, y)` / `predict(X)`) supporting arbitrary feature dimensions.
- **Vectorized `Backpropagation`:** Replaced nested Python loops in forward and backward passes with NumPy matrix/outer-product operations for faster execution.
- **Consistent Loss Tracking in `LogisticRegression`:** Unified `sgd()` and `gd()` to track `log_loss` and respect early-stopping `tolerance` thresholds.
- **Updated `README.md`:** Expanded documentation with directory tree overview and `uv` workflows (`uv sync`, `uv run`, `uv add`, `uv lock`).

### Fixed
- **`ffnn.py` Missing Import:** Added missing `import json` in `Network.save()` and replaced manual file open/close with a `with open(...)` context manager.
- **`perceptron.py` Bias Index Bug:** Fixed `feedforward()` indexing `self.weights[i]` (the last feature weight) instead of `self.weights[-1]` (the bias term).
- **`backpropagation.py` Derivative Bug:** Passed pre-activation values (`output_z`, `hidden_z`) instead of already-activated outputs to `sigmoid_prime()` during backpropagation.
- **`svm.py` Label Alignment:** Fixed `predict()` returning `{0, 1}` via sigmoid rounding regardless of `{-1, 1}` hinge-loss training labels; `predict()` now preserves the input label convention (`{0, 1}` or `{-1, 1}`).
- **`utils/metrics.py` Euclidean Distance:** Fixed `euclidean(x, y)` computing `sum(sqrt((x - y)^2))` (L1 norm) instead of true L2 Euclidean norm `np.linalg.norm(x - y)`.
- **`utils/data.py` Dataset Split Off-by-One:** Fixed `split_dataset()` omitting the final sample (`range(len(dataset) - 1)`) and replaced it with permutation-based indexing.

## [0.1.0] - 2024-01-01

### Added
- Initial educational implementations of Perceptron, Logistic Regression, SVM, Backpropagation, Feedforward Neural Network, and supporting Jupyter notebooks.
