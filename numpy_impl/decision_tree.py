"""CART classification tree with Gini impurity.

Every feature is sorted once, at the root. Each node keeps, per feature, its rows in
sorted order. A split partitions those lists stably, so the children stay sorted and
nothing is ever re-sorted (the old version re-sorted every feature at every node, and
argsort was 40% of fit). Each node then scores every threshold between two different
neighbouring values in one vectorised sweep.

Ties go to the first feature / lowest threshold, and rows with equal values stay in
row order, so the Rust port builds exactly the same tree.
"""
import numpy as np

LEAF = -1


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def _best_split(self, orders, total):
        """orders: (n_features, n_node) row ids, each row sorted by that feature."""
        n = orders.shape[1]
        n_left = np.arange(1, n, dtype=np.float64)
        n_right = n - n_left
        best = (np.inf, None, None)
        for f in range(orders.shape[0]):
            o = orders[f]
            xs = self._Xt[f, o]
            left = np.cumsum(self._onehot[o], axis=0)[:-1]
            right = total - left
            # Weighted Gini, n_l*gini_l + n_r*gini_r, simplified with
            # n_l*gini_l = n_l - sum(left^2)/n_l, so no (rows x classes) division is needed.
            sq_l = np.einsum("ij,ij->i", left, left)
            sq_r = np.einsum("ij,ij->i", right, right)
            score = (n - sq_l / n_left - sq_r / n_right) / n
            score[xs[:-1] == xs[1:]] = np.inf  # can't split between equal values
            i = int(np.argmin(score))
            if score[i] < best[0] - 1e-12:
                best = (score[i], f, (xs[i] + xs[i + 1]) / 2.0)
        return best[1], best[2]

    def _build(self, orders, depth):
        node = len(self.feature)
        rows = orders[0]  # any feature's list holds the node's rows
        counts = np.bincount(self._y[rows], minlength=self.n_classes_)
        self.feature.append(LEAF)
        self.threshold.append(0.0)
        self.left.append(LEAF)
        self.right.append(LEAF)
        self.value.append(counts)
        if depth >= self.max_depth or len(rows) < self.min_samples_split or (counts > 0).sum() == 1:
            return node
        f, t = self._best_split(orders, counts.astype(np.float64))
        if f is None:
            return node
        # Mark which rows go left, then split every feature's sorted list by that mark.
        # Boolean indexing keeps order, and every list has the same rows, so reshape works.
        self._goes_left[rows] = self._Xt[f, rows] <= t
        mask = self._goes_left[orders]
        d = orders.shape[0]
        left_orders = orders[mask].reshape(d, -1)
        right_orders = orders[~mask].reshape(d, -1)
        del orders, mask
        self.feature[node], self.threshold[node] = f, t
        self.left[node] = self._build(left_orders, depth + 1)
        self.right[node] = self._build(right_orders, depth + 1)
        return node

    def fit(self, X, y):
        y = y.astype(np.int64)
        self.n_classes_ = int(y.max()) + 1
        self._y = y
        self._onehot = np.eye(self.n_classes_)[y]
        self._Xt = np.ascontiguousarray(X.T)  # feature-major: each feature's values contiguous
        self._goes_left = np.zeros(len(X), dtype=bool)
        orders = np.argsort(self._Xt, axis=1, kind="stable")  # sort once, at the root
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []
        self._build(orders, 0)
        del self._y, self._onehot, self._Xt, self._goes_left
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
