# pyml-primer

**Python Machine Learning Primer** — An educational and reference Python library providing clean, from-scratch implementations of foundational Machine Learning algorithms, accompanied by interactive Jupyter notebooks.

[![CI, Ruff & Security](https://github.com/tekrei/pyml-primer/actions/workflows/ci-security.yml/badge.svg)](https://github.com/tekrei/pyml-primer/actions/workflows/ci-security.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

## Project Structure

```text
pyml-primer/
├── .devcontainer/
│   └── devcontainer.json          # VS Code Dev Container configuration powered by uv
├── .github/
│   ├── workflows/
│   │   └── ci-security.yml        # Ruff, Pytest coverage, Notebook smoke tests & Bandit/pip-audit
│   └── dependabot.yml             # Automated weekly dependency updates for uv, Actions & Dev Containers
├── src/
│   └── pyml/
│       ├── __init__.py            # Top-level package exports
│       ├── models/                # Machine Learning model implementations
│       │   ├── __init__.py
│       │   ├── perceptron.py      # Single-layer Perceptron classifier
│       │   ├── logistic.py        # Logistic Regression (Batch GD & Mini-Batch SGD)
│       │   ├── svm.py             # Linear Support Vector Machine (Hinge Loss + L2)
│       │   ├── knn.py             # k-Nearest Neighbors classifier
│       │   ├── kmeans.py          # K-Means clustering algorithm
│       │   ├── naive_bayes.py     # Gaussian Naive Bayes classifier
│       │   ├── decision_tree.py   # CART Decision Tree classifier (Gini impurity)
│       │   ├── backpropagation.py # Single hidden-layer backpropagation neural network
│       │   └── ffnn.py            # Multi-layer Feedforward Neural Network
│       └── utils/                 # Utility modules
│           ├── __init__.py
│           ├── activations.py     # Sigmoid, derivative, and cost functions
│           ├── data.py            # Dataset loading, splitting, and safe .npz MNIST loader
│           └── metrics.py       # Accuracy, ROC-AUC, and confusion matrix plotting
├── notebooks/                     # Interactive Jupyter Notebooks for tutorials & benchmarks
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
├── examples/                      # Standalone runnable example scripts
│   ├── run_perceptron.py
│   └── run_svm.py
├── tests/                         # Automated unit tests (pytest)
│   └── test_models.py
├── data/                          # Sample CSV datasets
├── .pre-commit-config.yaml        # Local pre-commit hooks for Ruff & Bandit
├── CHANGELOG.md                   # Version history and release notes
├── LICENSE                        # Apache-2.0 license
├── LICENSE.spdx                   # SPDX license identifier
├── pyproject.toml                 # Project metadata, dependencies & tool configurations
└── README.md
```

## Installation & `uv` Workflow

This project uses **[uv](https://docs.astral.sh/uv/)** for fast Python environment and dependency management.

### 1. Clone the Repository & Sync Dependencies

```bash
git clone https://github.com/tekrei/pyml-primer.git
cd pyml-primer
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

### 3. Testing, Linting & Security Checks

```bash
# Run unit tests with code coverage
uv run pytest -v --cov=pyml --cov-report=term-missing

# Run linter and code formatter
uv run ruff check .
uv run ruff format .

# Run static security scan (Bandit)
uv run bandit -r src/ -c pyproject.toml

# Install local git pre-commit hooks
uv run pre-commit install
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
