"""One place that knows how to build every (model, version) pair.

Every object returned by `build` has fit(X, y) and predict(X). K-Means and the
neural network get identical starting points in all versions (loaded from data/,
or generated from the seed for datasets that have no saved start).
"""
import copy

import numpy as np

from . import data as D
from .config import load_config

TASKS = [
    ("linear_regression", "housing"),
    ("logistic_regression", "breast_cancer"),
    ("kmeans", "blobs"),
    ("decision_tree", "breast_cancer"),
    ("decision_tree", "iris"),
    ("neural_network", "digits"),
]

VERSIONS = {
    "linear_regression": ["numpy", "sklearn", "sklearn_sgd", "rust"],
    "logistic_regression": ["numpy", "sklearn", "sklearn_sgd", "rust"],
    "kmeans": ["numpy", "sklearn", "rust"],
    "decision_tree": ["numpy", "sklearn", "rust"],
    "neural_network": ["numpy", "sklearn", "rust"],
}

METRIC = {
    "linear_regression": "rmse",
    "logistic_regression": "accuracy",
    "kmeans": "inertia",
    "decision_tree": "accuracy",
    "neural_network": "accuracy",
}


def rust_available():
    try:
        import ml_rust  # noqa: F401
        return True
    except ImportError:
        return False


def _kmeans_init(X, k, dataset, seed):
    if dataset == "blobs":
        init = D.load_kmeans_init(dataset)
        if init.shape == (k, X.shape[1]):
            return init
    idx = np.random.default_rng(seed).choice(len(X), k, replace=False)
    return X[idx].copy()


def _nn_init(sizes, dataset, seed):
    saved = D.load_nn_init(dataset, sizes) if dataset else None
    if saved is not None:
        return saved
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    for fi, fo in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(6.0 / (fi + fo))
        Ws.append(rng.uniform(-bound, bound, (fi, fo)))
        bs.append(rng.uniform(-bound, bound, fo))
    return Ws, bs


class Model:
    """Uniform wrapper: hides per-version constructor and init differences."""

    def __init__(self, name, version, dataset=None, overrides=None, threads=0):
        cfg = copy.deepcopy(load_config())
        for key, vals in (overrides or {}).items():
            cfg[key].update(vals)
        self.name, self.version, self.dataset, self.cfg = name, version, dataset, cfg
        self.threads = threads
        self.impl = self._make()

    def _make(self):
        n, v, cfg = self.name, self.version, self.cfg
        c = cfg.get(n, {})
        if v == "numpy":
            import numpy_impl as M
            return {
                "linear_regression": lambda: M.LinearRegression(c["learning_rate"], c["epochs"],
                                                                c.get("track_loss", True)),
                "logistic_regression": lambda: M.LogisticRegression(c["learning_rate"], c["epochs"],
                                                                    c.get("track_loss", True)),
                "kmeans": lambda: M.KMeans(c["n_clusters"], c["max_iter"], c["tol"], cfg["seed"]),
                "decision_tree": lambda: M.DecisionTree(c["max_depth"], c["min_samples_split"]),
                "neural_network": lambda: M.NeuralNetwork(c["hidden_layers"], c["learning_rate"],
                                                          c["epochs"], c["batch_size"], cfg["seed"]),
            }[n]()
        if v in ("sklearn", "sklearn_sgd"):
            from sklearn_impl import models as S
            sgd = v == "sklearn_sgd"
            return {
                "linear_regression": lambda: S.linear_regression(cfg, sgd),
                "logistic_regression": lambda: S.logistic_regression(cfg, sgd),
                "kmeans": lambda: S.KMeans(c["n_clusters"], c["max_iter"], c["tol"]),
                "decision_tree": lambda: S.decision_tree(cfg),
                "neural_network": lambda: S.MLP(c["hidden_layers"], c["learning_rate"],
                                                c["epochs"], c["batch_size"]),
            }[n]()
        if v == "rust":
            import ml_rust as R
            t = self.threads
            return {
                "linear_regression": lambda: R.LinearRegression(c["learning_rate"], c["epochs"], t,
                                                                c.get("track_loss", True)),
                "logistic_regression": lambda: R.LogisticRegression(c["learning_rate"], c["epochs"], t,
                                                                    c.get("track_loss", True)),
                "kmeans": lambda: R.KMeans(c["n_clusters"], c["max_iter"], c["tol"], t),
                "decision_tree": lambda: R.DecisionTree(c["max_depth"], c["min_samples_split"], t),
                "neural_network": lambda: R.NeuralNetwork(list(c["hidden_layers"]), c["learning_rate"],
                                                          c["epochs"], c["batch_size"], t),
            }[n]()
        raise ValueError(f"unknown version {v!r}")

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        if self.name == "kmeans":
            init = _kmeans_init(X, self.cfg["kmeans"]["n_clusters"], self.dataset, self.cfg["seed"])
            self.impl.fit(X, y, init=np.ascontiguousarray(init))
        elif self.name == "neural_network":
            n_classes = int(y.max()) + 1
            sizes = [X.shape[1], *self.cfg["neural_network"]["hidden_layers"], n_classes]
            Ws, bs = _nn_init(sizes, self.dataset, self.cfg["seed"])
            self.impl.fit(X, y, init=([np.ascontiguousarray(W) for W in Ws],
                                      [np.ascontiguousarray(b) for b in bs]))
        else:
            self.impl.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.impl.predict(np.ascontiguousarray(X, dtype=np.float64)), dtype=np.float64)

    @property
    def loss_curve(self):
        lc = getattr(self.impl, "loss_curve_", None)
        if lc is None and self.version == "rust":
            lc = getattr(self.impl, "loss_curve", None)
        return None if lc is None else list(lc)

    def score(self, X, y):
        """Metric for this model: RMSE (regression), accuracy, or inertia (K-Means, on X)."""
        metric = METRIC[self.name]
        if metric == "inertia":
            return float(self.impl.inertia_ if self.version != "rust" else self.impl.inertia)
        pred = self.predict(X)
        if metric == "rmse":
            return float(np.sqrt(np.mean((pred - y) ** 2)))
        return float(np.mean(pred == y))


def build(name, version, dataset=None, overrides=None, threads=0):
    return Model(name, version, dataset, overrides, threads)
