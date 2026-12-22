"""scikit-learn versions of the 5 models, configured to match the from-scratch ones.

sklearn adds extras by default; they are switched off here:
  * LogisticRegression: L2 penalty -> C=inf (no penalty)
  * MLPClassifier: L2 alpha -> 0, Adam -> plain SGD, no momentum, no shuffling,
    no early stopping, and it starts from the same saved weights
  * KMeans: k-means++ with 10 restarts -> the same saved starting centres, 1 run
"""
import warnings

import numpy as np
from sklearn import cluster, linear_model, neural_network, tree
from sklearn.exceptions import ConvergenceWarning


def linear_regression(cfg, sgd=False):
    if sgd:
        return linear_model.SGDRegressor(
            loss="squared_error", penalty=None, learning_rate="constant",
            eta0=cfg["sgd"]["regressor_learning_rate"], max_iter=cfg["sgd"]["epochs"],
            tol=None, shuffle=False, random_state=cfg["seed"])
    return linear_model.LinearRegression()


def logistic_regression(cfg, sgd=False):
    if sgd:
        return linear_model.SGDClassifier(
            loss="log_loss", penalty=None, learning_rate="constant",
            eta0=cfg["sgd"]["classifier_learning_rate"], max_iter=cfg["sgd"]["epochs"],
            tol=None, shuffle=False, random_state=cfg["seed"])
    return linear_model.LogisticRegression(C=np.inf, max_iter=10_000)


class KMeans:
    def __init__(self, n_clusters, max_iter, tol):
        self.kw = dict(n_clusters=n_clusters, max_iter=max_iter, tol=tol, n_init=1, algorithm="lloyd")

    def fit(self, X, y=None, init=None):
        self.model = cluster.KMeans(init=init, **self.kw).fit(X)
        self.inertia_ = self.model.inertia_
        return self

    def predict(self, X):
        return self.model.predict(X).astype(np.float64)


def decision_tree(cfg):
    c = cfg["decision_tree"]
    return tree.DecisionTreeClassifier(criterion="gini", max_depth=c["max_depth"],
                                       min_samples_split=c["min_samples_split"],
                                       random_state=cfg["seed"])


class MLP:
    """MLPClassifier that starts from given weights (sklearn has no public init option,
    so: a tiny fit to build internals, overwrite weights, then fit for real)."""

    def __init__(self, hidden_layers, learning_rate, epochs, batch_size):
        self.epochs = epochs
        self.model = neural_network.MLPClassifier(
            hidden_layer_sizes=tuple(hidden_layers), activation="relu", solver="sgd",
            alpha=0.0, batch_size=batch_size, learning_rate="constant",
            learning_rate_init=learning_rate, momentum=0.0, nesterovs_momentum=False,
            shuffle=False, max_iter=1, tol=0.0, n_iter_no_change=epochs + 1,
            warm_start=True)

    def fit(self, X, y, init=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings("ignore", message="Got `batch_size`")
            # Build internals cheaply on one row per class (so the timed cost is ~0).
            _, first = np.unique(y, return_index=True)
            self.model.set_params(max_iter=1)
            self.model.fit(X[first], y[first])
            if init is not None:
                Ws, bs = init
                self.model.coefs_ = [W.copy() for W in Ws]
                self.model.intercepts_ = [b.copy() for b in bs]
            self.model.loss_curve_ = []
            self.model.n_iter_ = 0
            self.model.t_ = 0
            self.model._no_improvement_count = 0
            self.model.best_loss_ = np.inf
            self.model.set_params(max_iter=self.epochs)
            self.model.fit(X, y)
        self.loss_curve_ = list(self.model.loss_curve_)
        return self

    def predict(self, X):
        return self.model.predict(X).astype(np.float64)
