from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
from sklearn.preprocessing import label_binarize


def euclidean(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the Euclidean (L2) distance between two vectors."""
    return float(np.linalg.norm(np.asarray(x) - np.asarray(y)))


def get_accuracy(
    actual: np.ndarray, predictions: np.ndarray, verbose: bool = True
) -> float:
    """Calculate classification accuracy percentage."""
    actual_arr = np.asarray(actual)
    pred_arr = np.asarray(predictions)
    total_count = len(actual_arr)
    wrong_count = int((actual_arr != pred_arr).sum())
    if verbose:
        print(
            f"Number of mislabeled points out of {total_count} points: {wrong_count}"
        )
    return (total_count - wrong_count) / total_count * 100.0


def roc_auc(
    actual: np.ndarray, predictions: np.ndarray, average: str = "weighted"
) -> float:
    """Compute ROC AUC score supporting binary and multi-class targets."""
    classes = sorted(set(actual))
    if len(classes) == 2:
        return float(metrics.roc_auc_score(y_true=actual, y_score=predictions))
    return float(
        metrics.roc_auc_score(
            y_true=label_binarize(y=actual, classes=classes),
            y_score=label_binarize(y=predictions, classes=classes),
            average=average,
        )
    )


def plot_confusion_matrix(
    actual: np.ndarray,
    predictions: np.ndarray,
    save: str | None = None,
    normalize: bool = False,
    title: str = "Confusion matrix",
) -> np.ndarray:
    """Print and plot the confusion matrix."""
    cm = metrics.confusion_matrix(y_true=actual, y_pred=predictions)
    classes = sorted(set(actual))
    plt.figure()
    plt.imshow(cm, interpolation="nearest", cmap=plt.get_cmap("Blues"))
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    threshold = cm.max() / 2.0
    for i, j in product(range(cm.shape[0]), range(cm.shape[1])):
        val = f"{cm[i, j]:.2f}" if normalize else f"{cm[i, j]}"
        plt.text(
            j,
            i,
            val,
            horizontalalignment="center",
            color="white" if cm[i, j] > threshold else "black",
        )
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    if save:
        plt.savefig(save)
    else:
        plt.show()
    return cm.ravel()


def display(
    actual: np.ndarray, predictions: np.ndarray, save: str | None = None
) -> list[float]:
    """Print standard classification metrics and plot confusion matrix."""
    acc = metrics.accuracy_score(actual, predictions)
    prec = metrics.precision_score(
        actual, predictions, average="weighted", zero_division=0
    )
    rec = metrics.recall_score(
        actual, predictions, average="weighted", zero_division=0
    )
    f1 = metrics.f1_score(actual, predictions, average="weighted", zero_division=0)
    roc = roc_auc(actual, predictions)

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(f"ROC AUC:   {roc:.4f}")

    plot_confusion_matrix(actual, predictions, save=save)
    return [float(f1), float(roc)]


def plot_scores(
    scores: list | np.ndarray, names: list[str], save: str | None = None
) -> None:
    """Scatter plot of F1 vs ROC AUC scores for model comparison."""
    scores_arr = np.asarray(scores)
    plt.figure()
    plt.scatter(scores_arr[:, 0], scores_arr[:, 1])
    for i, txt in enumerate(names):
        plt.annotate(txt, (scores_arr[i, 0], scores_arr[i, 1]))
    plt.xlim(right=1.05)
    plt.ylim(top=1.05)
    plt.xlabel("F1 score")
    plt.ylabel("ROC AUC Score")
    plt.tight_layout()
    if save:
        plt.savefig(save)
    else:
        plt.show()
