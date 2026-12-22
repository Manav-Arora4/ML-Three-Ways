"""K-Means (Lloyd's algorithm). Stops when the centres stop moving."""
import numpy as np


def squared_distances(X, C):
    # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, clipped at 0 for rounding error
    d = (X**2).sum(1)[:, None] - 2.0 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0.0)


class KMeans:
    def __init__(self, n_clusters=4, max_iter=300, tol=1e-4, seed=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def fit(self, X, y=None, init=None):
        if init is None:
            idx = np.random.default_rng(self.seed).choice(len(X), self.n_clusters, replace=False)
            init = X[idx]
        centers = np.array(init, dtype=np.float64, copy=True)
        tol = self.tol * np.mean(np.var(X, axis=0))  # same scaling sklearn uses
        self.n_iter_ = 0
        for it in range(self.max_iter):
            labels = squared_distances(X, centers).argmin(1)
            new = centers.copy()
            for k in range(self.n_clusters):
                members = labels == k
                if members.any():
                    new[k] = X[members].mean(0)
            shift = ((new - centers) ** 2).sum()
            centers = new
            self.n_iter_ = it + 1
            if shift <= tol:
                break
        self.cluster_centers_ = centers
        d = squared_distances(X, centers)
        self.labels_ = d.argmin(1)
        self.inertia_ = float(d.min(1).sum())
        return self

    def predict(self, X):
        return squared_distances(X, self.cluster_centers_).argmin(1).astype(np.float64)
