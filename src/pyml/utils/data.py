import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import label_binarize


def check_and_download(data_file: str | Path, data_url: str) -> None:
    """Download file from URL if it does not already exist locally."""
    path = Path(data_file)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{path} doesn't exist, downloading...")
        response = requests.get(data_url, timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)
        print(f"Downloaded data file to {path}")


def binarize_labels(actual: np.ndarray | pd.Series) -> np.ndarray:
    """Binarize multi-class labels into one-hot / binary format."""
    classes = sorted(set(actual))
    return label_binarize(actual, classes=classes)


def load_dataset(
    data_file: str | Path,
    split: bool = True,
    binarize: bool = False,
    has_header: bool = False,
    random_state: int | None = None,
):
    """Load a CSV dataset, shuffle rows, and optionally split features/target."""
    header = 0 if has_header else None
    dataset = (
        pd.read_csv(data_file, sep=",", header=header)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    if not split:
        return np.asarray(dataset)

    target = dataset.iloc[:, -1].to_numpy()
    if binarize:
        target = binarize_labels(target)
    features = dataset.iloc[:, :-1].to_numpy(dtype=float)
    return features, target


def split_dataset(
    dataset: np.ndarray,
    target: np.ndarray,
    split_factor: float = 0.75,
    random_state: int | None = None,
):
    """Split features and targets into train and test sets by split_factor."""
    rng = np.random.default_rng(random_state)
    n_samples = len(dataset)
    indices = rng.permutation(n_samples)
    split_idx = int(n_samples * split_factor)

    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    return (
        np.asarray(dataset[train_idx]),
        np.asarray(target[train_idx]),
        np.asarray(dataset[test_idx]),
        np.asarray(target[test_idx]),
    )


def vectorized_result(j: int, num_classes: int = 10) -> np.ndarray:
    """Return a unit column vector with 1.0 in the j-th position."""
    e = np.zeros((num_classes, 1))
    e[j] = 1.0
    return e


def load_mnist(data_dir: str | Path = "./data"):
    """Load the MNIST dataset as (training_data, validation_data, test_data)."""
    data_file = Path(data_dir) / "mnist.pkl.gz"
    url = (
        "https://github.com/mnielsen/neural-networks-and-deep-learning/"
        "raw/master/data/mnist.pkl.gz"
    )
    check_and_download(data_file, url)
    with gzip.open(data_file, "rb") as f:
        training_data, validation_data, test_data = pickle.load(f, encoding="latin1")
    return training_data, validation_data, test_data


def prepare_mnist(data_dir: str | Path = "./data"):
    """Prepare MNIST data formatted for Network training and evaluation."""
    tr_d, va_d, te_d = load_mnist(data_dir=data_dir)
    training_inputs = [np.reshape(x, (784, 1)) for x in tr_d[0]]
    training_results = [vectorized_result(y) for y in tr_d[1]]
    training_data = list(zip(training_inputs, training_results, strict=True))

    validation_inputs = [np.reshape(x, (784, 1)) for x in va_d[0]]
    validation_data = list(zip(validation_inputs, va_d[1], strict=True))

    test_inputs = [np.reshape(x, (784, 1)) for x in te_d[0]]
    test_data = list(zip(test_inputs, te_d[1], strict=True))
    return training_data, validation_data, test_data
