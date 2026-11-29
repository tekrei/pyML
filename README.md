# pyML

An educational and reference Python library providing clean, from-scratch implementations of foundational Machine Learning algorithms.

## Project Structure

```text
pyml/
├── .devcontainer/
│   └── devcontainer.json        # VS Code Dev Container configuration powered by uv
├── src/
│   └── pyml/
│       ├── __init__.py          # Top-level package exports
│       ├── models/              # Machine Learning model implementations
│       │   ├── __init__.py
│       │   ├── perceptron.py    # Single-layer Perceptron classifier
│       │   ├── logistic.py      # Logistic Regression (Batch GD & Mini-Batch SGD)
│       │   ├── svm.py           # Linear Support Vector Machine (Hinge Loss + L2)
│       │   ├── backpropagation.py # Single hidden-layer backpropagation neural network
│       │   └── ffnn.py          # Multi-layer Feedforward Neural Network
│       └── utils/               # Utility modules
│           ├── __init__.py
│           ├── activations.py   # Sigmoid, derivative, and cost functions
│           ├── data.py          # Dataset loading, splitting, and MNIST preparation
│           └── metrics.py       # Accuracy, ROC-AUC, and confusion matrix plotting
├── notebooks/                   # Interactive Jupyter Notebooks for tutorials & benchmarks
│   ├── backpropagation.ipynb
│   ├── decision_tree.ipynb
│   ├── feedforward.ipynb
│   ├── kmeans.ipynb
│   ├── knn.ipynb
│   ├── linear_regression.ipynb
│   ├── logistic_regression.ipynb
│   ├── model_comparison.ipynb
│   ├── naive_bayes.ipynb
│   ├── optimization.ipynb
│   ├── perceptron.ipynb
│   └── svm.ipynb
├── examples/                    # Standalone runnable example scripts
│   ├── run_perceptron.py
│   └── run_svm.py
├── tests/                       # Automated unit tests (pytest)
│   └── test_models.py
├── data/                        # Sample CSV datasets
├── CHANGELOG.md                 # Version history and release notes
├── LICENSE                      # Apache-2.0 license
├── LICENSE.spdx                 # SPDX license identifier
├── pyproject.toml               # Project metadata and dependency configuration
└── README.md
```

## Installation & `uv` Workflow

This project uses **[uv](https://docs.astral.sh/uv/)** for fast Python environment and dependency management.

### 1. Clone the Repository & Sync Dependencies

Install core dependencies along with development tools (`pytest`, `ruff`) in a single command:

```bash
uv sync
```

To also install optional packages required to run the Jupyter notebooks (`jupyterlab`, `plotly`, `dash`):

```bash
uv sync --extra notebooks
```

### 2. Running Examples & Notebooks

Use `uv run` to execute commands inside the managed environment without manually activating a virtual environment:

```bash
# Run the Perceptron (OR gate) example
uv run python examples/run_perceptron.py

# Run the SVM benchmark on the Banknote dataset
uv run python examples/run_svm.py

# Launch JupyterLab
uv run jupyter lab
```

### 3. Testing & Code Quality (Linting / Formatting)

```bash
# Run unit tests
uv run pytest

# Run linter and code formatter
uv run ruff check .
uv run ruff format .
```

### 4. Managing Dependencies

```bash
# Add a runtime dependency
uv add <package-name>

# Add a development dependency
uv add --dev <package-name>

# Upgrade lockfile dependencies
uv lock --upgrade
```

## Highlights of v0.2.0 Improvements

* **`src/pyml` Package Architecture:** Separated models (`models/`) and utilities (`utils/`) by responsibility, and organized all interactive notebooks under `notebooks/`.
* **`ffnn.py`:** Added the missing `import json` statement, converted file operations to `with open(...)` context managers, and added `Network.load()` for model deserialization.
* **`perceptron.py`:** Fixed the bias weight indexing bug (`weights[-1]` instead of `weights[i]`) and generalized training/prediction (`fit(X, y)` / `predict(X)`) to support arbitrary binary classification datasets rather than a hardcoded 2-input `OR` gate.
* **`backpropagation.py`:** Fixed derivative computation by passing pre-activation values (`output_z`, `hidden_z`) rather than already-activated outputs to `sigmoid_prime()`, and vectorized forward/backward passes with NumPy.
* **`svm.py`:** Aligned `predict()` output labels with the input label convention (`{0, 1}` or `{-1, 1}`) and stabilized epoch-level early stopping.
* **`utils/metrics.py` & `utils/data.py`:** Fixed `euclidean()` to compute true L2 norm (`np.linalg.norm(x - y)`) and fixed the off-by-one sample omission in `split_dataset()`.
