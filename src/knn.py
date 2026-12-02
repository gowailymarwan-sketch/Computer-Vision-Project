"""1-NN / K-NN classifiers and evaluation metrics, NumPy only (no scikit-learn neighbours).

* Every feature is standardised with TRAIN mean / std (constant features get std = 1).
* Distances are computed for a whole batch of query images at once (matrix products);
  the only Python loop is over query batches, never over (query, train) pairs.
* K-NN: uniform majority vote over the K nearest TRAIN images; ties between classes are
  broken by the nearest neighbour, i.e. the tied class whose closest member ranks first.
"""
from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "cosine")


class Standardiser:
    def fit(self, X: np.ndarray) -> "Standardiser":
        X = np.asarray(X, np.float64)
        self.mean_ = X.mean(0)
        sd = X.std(0)
        self.std_ = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, np.float64) - self.mean_) / self.std_).astype(np.float32)


def pairwise_distances(Q: np.ndarray, X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Distance matrix (len(Q), len(X)), fully vectorised."""
    Q = Q.astype(np.float32, copy=False)
    X = X.astype(np.float32, copy=False)
    if metric == "euclidean":
        d2 = (Q * Q).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2.0 * Q @ X.T
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
        xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return 1.0 - qn @ xn.T
    raise ValueError(metric)


def nearest_neighbours(Q: np.ndarray, X: np.ndarray, k: int, metric: str = "euclidean", batch: int = 512):
    """Indices and distances of the k nearest rows of X for every row of Q, sorted ascending."""
    k = min(k, X.shape[0])
    idx_out = np.empty((Q.shape[0], k), np.int64)
    d_out = np.empty((Q.shape[0], k), np.float32)
    for s in range(0, Q.shape[0], batch):
        D = pairwise_distances(Q[s:s + batch], X, metric)
        part = np.argpartition(D, k - 1, axis=1)[:, :k] if k < X.shape[0] else np.tile(np.arange(X.shape[0]), (D.shape[0], 1))
        dp = np.take_along_axis(D, part, 1)
        order = np.lexsort((part, dp), axis=1)          # by distance, then by train index (deterministic)
        idx_out[s:s + batch] = np.take_along_axis(part, order, 1)
        d_out[s:s + batch] = np.take_along_axis(dp, order, 1)
    return idx_out, d_out


def majority_vote(neigh_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Uniform vote over each row of sorted neighbour labels (n, K); ties -> nearest neighbour."""
    n, K = neigh_labels.shape
    counts = np.zeros((n, n_classes), np.int64)
    np.add.at(counts, (np.repeat(np.arange(n), K), neigh_labels.ravel()), 1)
    winners = counts == counts.max(1, keepdims=True)                     # (n, C) tied top classes
    is_winner = np.take_along_axis(winners, neigh_labels, 1)             # (n, K) neighbour in a top class?
    first = np.argmax(is_winner, axis=1)                                 # nearest such neighbour
    return neigh_labels[np.arange(n), first]


class NearestNeighbourClassifier:
    """K-NN with K=1 and metric='euclidean' is the 1-NN classifier."""

    def __init__(self, k: int = 1, metric: str = "euclidean"):
        self.k, self.metric = k, metric

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestNeighbourClassifier":
        self.scaler_ = Standardiser().fit(X)
        self.X_ = self.scaler_.transform(X)
        self.y_ = np.asarray(y)
        self.n_classes_ = int(self.y_.max()) + 1
        return self

    def kneighbors(self, X: np.ndarray, k: int | None = None, metric: str | None = None):
        return nearest_neighbours(self.scaler_.transform(X), self.X_, k or self.k, metric or self.metric)

    def predict_from_neighbours(self, idx: np.ndarray, k: int) -> np.ndarray:
        labs = self.y_[idx[:, :k]]
        return labs[:, 0] if k == 1 else majority_vote(labs, self.n_classes_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx, _ = self.kneighbors(X)
        return self.predict_from_neighbours(idx, self.k)


# ============================================================================ metrics


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def macro_f1(y_true, y_pred, n_classes: int | None = None) -> float:
    n_classes = n_classes or int(max(np.max(y_true), np.max(y_pred))) + 1
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = cm.sum(1) > 0
    return float(f1[present].mean())


def grid_search(Xtr, ytr, Xva, yva, Ks=(3, 5, 9, 15), metrics=METRICS):
    """VAL accuracy for every (K, metric).  One distance computation per metric; each K re-uses
    the prefix of the sorted neighbour list.  Also returns 1-NN (Euclidean) VAL accuracy."""
    clf = NearestNeighbourClassifier().fit(Xtr, ytr)
    rows = []
    for m in metrics:
        idx, _ = clf.kneighbors(Xva, k=max(Ks), metric=m)
        if m == "euclidean":
            rows.append({"K": 1, "metric": m, "val_acc": accuracy(yva, clf.predict_from_neighbours(idx, 1))})
        for K in Ks:
            rows.append({"K": K, "metric": m, "val_acc": accuracy(yva, clf.predict_from_neighbours(idx, K))})
    return rows
