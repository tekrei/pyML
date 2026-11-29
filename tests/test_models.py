import numpy as np

from pyml.models import (
    SVM,
    Backpropagation,
    DecisionTreeClassifier,
    GaussianNaiveBayes,
    KMeans,
    KNearestNeighbors,
    LogisticRegression,
    Methods,
    Network,
    Perceptron,
)
from pyml.utils import euclidean, split_dataset


def test_perceptron_or_gate():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 1])
    clf = Perceptron(random_state=42)
    clf.fit(X, y, learning_rate=0.1, max_iter=50)
    assert np.array_equal(clf.predict(X), y)


def test_logistic_regression_gd():
    X = np.array([[1.0, 0.1], [1.0, 0.2], [1.0, 0.9], [1.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    clf = LogisticRegression()
    clf.fit(X, y, method=Methods.GD, lr=0.5, epochs=2000)
    assert np.array_equal(clf.predict(X), y)


def test_svm_linear_separable():
    X = np.array([[-2.0, -1.0], [-1.5, -2.0], [2.0, 1.0], [1.5, 2.0]])
    y = np.array([0, 0, 1, 1])
    clf = SVM()
    clf.fit(X, y, lr=0.01, epochs=500, re=10.0)
    assert np.array_equal(clf.predict(X), y)


def test_backpropagation_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)
    nn = Backpropagation(X, y, n_hidden=6, random_state=42)
    nn.train(max_iter=15000, training_rate=0.2, verbose=False)
    assert nn.evaluate() == 1.0


def test_ffnn_save_and_load(tmp_path):
    net = Network([2, 3, 2])
    sample = np.array([[0.5], [-0.2]])
    out_before = net.feedforward(sample)

    save_file = tmp_path / "net.json"
    net.save(save_file)
    loaded = Network.load(save_file)
    out_after = loaded.feedforward(sample)
    assert np.allclose(out_before, out_after)


def test_knn_classifier():
    X_train = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9]])
    y_train = np.array([0, 0, 1, 1])
    clf = KNearestNeighbors(k=2).fit(X_train, y_train)
    preds = clf.predict(np.array([[0.1, 0.0], [5.1, 5.1]]))
    assert np.array_equal(preds, np.array([0, 1]))


def test_kmeans_clustering():
    X = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.2, 9.9]])
    km = KMeans(n_clusters=2, random_state=42).fit(X)
    assert km.labels_[0] == km.labels_[1]
    assert km.labels_[2] == km.labels_[3]
    assert km.labels_[0] != km.labels_[2]
    assert km.inertia_ < 0.1


def test_gaussian_naive_bayes():
    X = np.array([[-2.0, -2.1], [-1.8, -1.9], [2.0, 2.1], [1.9, 2.2]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes().fit(X, y)
    assert np.array_equal(gnb.predict(X), y)


def test_decision_tree_classifier():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    dt = DecisionTreeClassifier(max_depth=3).fit(X, y)
    assert np.array_equal(dt.predict(X), y)


def test_utils_euclidean_and_split():
    assert np.isclose(euclidean(np.array([0, 0]), np.array([3, 4])), 5.0)
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    trx, _, tex, _ = split_dataset(X, y, split_factor=0.8, random_state=1)
    assert len(trx) + len(tex) == 10
