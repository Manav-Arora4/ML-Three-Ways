"""Read the shared CSVs written by prepare_data.py.

File layout (all three implementations read exactly these files):
    data/<name>_train.csv, data/<name>_test.csv   header row, last column = "target"
    data/blobs_init_centers.csv                    K-Means starting centres
    data/nn_init/<name>_W<i>.csv, _b<i>.csv         neural-network starting weights
"""
from functools import lru_cache

import numpy as np

from .config import data_dir, load_config


def _read(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return arr[:, :-1], arr[:, -1]


def load_dataset(name: str):
    """Return X_train, y_train, X_test, y_test as float64 arrays."""
    d = data_dir()
    X_tr, y_tr = _read(d / f"{name}_train.csv")
    X_te, y_te = _read(d / f"{name}_test.csv")
    scale = load_config()["datasets"].get(name, {}).get("scale", 1)
    if scale != 1:
        X_tr, X_te = X_tr / scale, X_te / scale
    return X_tr, y_tr, X_te, y_te


def load_kmeans_init(name: str = "blobs"):
    return _kmeans_init_cached(name).copy()


@lru_cache(maxsize=None)
def _kmeans_init_cached(name):
    # Cached so benchmarks don't time a CSV read inside fit().
    return np.loadtxt(data_dir() / f"{name}_init_centers.csv", delimiter=",", ndmin=2)


def load_nn_init(name: str, layer_sizes):
    """Saved starting weights, or None if missing / shapes don't match the config."""
    cached = _nn_init_cached(name, tuple(layer_sizes))
    if cached is None:
        return None
    return [W.copy() for W in cached[0]], [b.copy() for b in cached[1]]


@lru_cache(maxsize=None)
def _nn_init_cached(name, layer_sizes):
    d = data_dir() / "nn_init"
    weights, biases = [], []
    for i, (fan_in, fan_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        w_path, b_path = d / f"{name}_W{i}.csv", d / f"{name}_b{i}.csv"
        if not (w_path.exists() and b_path.exists()):
            return None
        W = np.loadtxt(w_path, delimiter=",", ndmin=2)
        b = np.loadtxt(b_path, delimiter=",", ndmin=1)
        if W.shape != (fan_in, fan_out) or b.shape != (fan_out,):
            return None
        weights.append(W)
        biases.append(b)
    return weights, biases
