from pathlib import Path

from sklearn.svm import SVC

from pyml.models import SVM
from pyml.utils import get_accuracy, load_dataset, split_dataset


def main():
    data_path = Path(__file__).resolve().parent.parent / "data" / "banknote.csv"
    X, y = load_dataset(data_path, random_state=42)
    train_x, train_y, test_x, test_y = split_dataset(
        X, y, split_factor=0.75, random_state=42
    )

    custom_svm = SVM(verbose=True)
    custom_svm.fit(train_x, train_y, lr=0.001, epochs=1000, re=100.0)
    custom_preds = custom_svm.predict(test_x)
    print(f"Custom SVM Accuracy: {get_accuracy(test_y, custom_preds):.2f}%")

    sk_svm = SVC()
    sk_svm.fit(train_x, train_y)
    sk_preds = sk_svm.predict(test_x)
    print(f"Scikit-Learn SVC Accuracy: {get_accuracy(test_y, sk_preds):.2f}%")


if __name__ == "__main__":
    main()
