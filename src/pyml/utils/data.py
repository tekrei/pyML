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
    """Load MNIST safely from compressed NumPy (.npz) format without pickle."""
    data_file = Path(data_dir) / "mnist.npz"
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    check_and_download(data_file, url)
    with np.load(data_file, allow_pickle=False) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]

    # Normalize pixel values to [0, 1] and split 50k train / 10k validation
    x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
    x_test = x_test.reshape(-1, 784).astype(np.float32) / 255.0

    training_data = (x_train[:50000], y_train[:50000])
    validation_data = (x_train[50000:], y_train[50000:])
    test_data = (x_test, y_test)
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
