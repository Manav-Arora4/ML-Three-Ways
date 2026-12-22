"""CART classification tree with Gini impurity.

Split search per node and feature: sort once, sweep cumulative class counts, score
every threshold between two different neighbouring values in one vectorised step.
Ties go to the first feature / lowest threshold, so the Rust port can match exactly.
"""
import numpy as np

LEAF = -1


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def _best_split(self, X, y):
        n, C = len(y), self.n_classes_
        onehot = np.eye(C)[y]
        total = onehot.sum(0)
        n_left = np.arange(1, n, dtype=np.float64)
        n_right = n - n_left
        best = (np.inf, None, None)
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            left = np.cumsum(onehot[order], axis=0)[:-1]
            right = total - left
            gini_l = 1.0 - ((left / n_left[:, None]) ** 2).sum(1)
            gini_r = 1.0 - ((right / n_right[:, None]) ** 2).sum(1)
            score = (n_left * gini_l + n_right * gini_r) / n
            score[xs[:-1] == xs[1:]] = np.inf  # can't split between equal values
            i = int(np.argmin(score))
            if score[i] < best[0] - 1e-12:
                best = (score[i], f, (xs[i] + xs[i + 1]) / 2.0)
        return best[1], best[2]

    def _build(self, X, y, depth):
        node = len(self.feature)
        counts = np.bincount(y, minlength=self.n_classes_)
        self.feature.append(LEAF)
        self.threshold.append(0.0)
        self.left.append(LEAF)
        self.right.append(LEAF)
        self.value.append(counts)
        if depth >= self.max_depth or len(y) < self.min_samples_split or (counts > 0).sum() == 1:
            return node
        f, t = self._best_split(X, y)
        if f is None:
            return node
        mask = X[:, f] <= t
        self.feature[node], self.threshold[node] = f, t
        self.left[node] = self._build(X[mask], y[mask], depth + 1)
        self.right[node] = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def fit(self, X, y):
        y = y.astype(np.int64)
        self.n_classes_ = int(y.max()) + 1
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []
        self._build(X, y, 0)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.value = np.array(self.value)
        self.n_nodes_ = len(self.feature)
        return self

    def predict(self, X):
        node = np.zeros(len(X), dtype=np.int64)
        for _ in range(self.max_depth + 1):  # walk every sample down one level at a time
            f = self.feature[node]
            inner = f != LEAF
            if not inner.any():
                break
            go_left = X[np.arange(len(X)), np.where(inner, f, 0)] <= self.threshold[node]
            node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
        return self.value[node].argmax(1).astype(np.float64)
