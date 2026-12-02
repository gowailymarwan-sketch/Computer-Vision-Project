import numpy as np
import pytest

from src import knn

rng = np.random.default_rng(1)


def brute_force_knn(Q, X, k, metric):
    out = []
    for q in Q:                                   # deliberately slow reference
        if metric == "euclidean":
            d = np.array([np.sqrt(((q - x) ** 2).sum()) for x in X])
        else:
            d = np.array([1 - q @ x / (np.linalg.norm(q) * np.linalg.norm(x)) for x in X])
        out.append(np.argsort(d, kind="stable")[:k])
    return np.array(out)


@pytest.mark.parametrize("metric", knn.METRICS)
def test_neighbours_match_brute_force(metric):
    X = rng.normal(size=(60, 7)).astype(np.float32)
    Q = rng.normal(size=(15, 7)).astype(np.float32)
    idx, d = knn.nearest_neighbours(Q, X, 5, metric, batch=4)
    np.testing.assert_array_equal(idx, brute_force_knn(Q, X, 5, metric))
    assert np.all(np.diff(d, axis=1) >= -1e-6)


def test_pairwise_distances_values():
    Q = np.array([[0.0, 0.0], [1.0, 0.0]])
    X = np.array([[3.0, 4.0], [0.0, 2.0]])
    np.testing.assert_allclose(knn.pairwise_distances(Q, X, "euclidean"), [[5, 2], [np.sqrt(20), np.sqrt(5)]], rtol=1e-6)
    np.testing.assert_allclose(knn.pairwise_distances(np.array([[1.0, 0.0]]), np.array([[2.0, 0.0], [0.0, 1.0]]), "cosine"),
                               [[0, 1]], atol=1e-6)


def test_majority_vote_and_tie_break():
    labels = np.array([
        [2, 1, 1, 0, 0],   # 1 wins (2 votes vs 0 with 2 votes) -> tie 1/0, nearest of them is 1
        [0, 3, 3, 3, 0],   # 3 wins outright
        [4, 5, 6, 7, 8],   # all tied -> nearest = 4
        [5, 6, 6, 5, 7],   # tie 5/6 -> nearest is 5
    ])
    np.testing.assert_array_equal(knn.majority_vote(labels, 9), [1, 3, 4, 5])


def test_standardiser_uses_train_stats():
    Xtr = np.array([[1.0, 5.0], [3.0, 5.0]])
    s = knn.Standardiser().fit(Xtr)
    np.testing.assert_allclose(s.transform(Xtr), [[-1, 0], [1, 0]])
    np.testing.assert_allclose(s.transform(np.array([[5.0, 6.0]])), [[3, 1]])


def test_one_nn_perfect_on_train():
    X = rng.normal(size=(30, 4))
    y = rng.integers(0, 3, 30)
    clf = knn.NearestNeighbourClassifier(1).fit(X, y)
    np.testing.assert_array_equal(clf.predict(X), y)


def test_metrics():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 2])
    assert knn.accuracy(y, p) == pytest.approx(0.8)
    cm = knn.confusion_matrix(y, p, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    # F1: class0 = 2/3, class1 = 0.8, class2 = 1
    assert knn.macro_f1(y, p, 3) == pytest.approx((2 / 3 + 0.8 + 1) / 3)
