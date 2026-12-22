"""Phase 0: create every data file with one command.

    python -m common.prepare_data            # all small datasets
    python -m common.prepare_data --mnist    # also MNIST (~55 MB download, ~140 MB CSV)

Running it twice produces byte-identical files (fixed seed, fixed float format).
"""
import argparse
import hashlib

import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import data_dir, load_config

FLOAT_FMT = "%.10g"


def _write(path, X, y, int_features=False):
    cols = [f"x{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X.astype(np.int64) if int_features else X, columns=cols)
    df["target"] = y
    df.to_csv(path, index=False, float_format=FLOAT_FMT, lineterminator="\n")


def _split_save(name, X, y, cfg, standardize=True, int_features=False, stratify=True):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["seed"],
        stratify=y if stratify else None,
    )
    if standardize:
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
    d = data_dir()
    _write(d / f"{name}_train.csv", X_tr, y_tr, int_features)
    _write(d / f"{name}_test.csv", X_te, y_te, int_features)
    return X_tr, y_tr


def save_nn_init(name, layer_sizes, seed):
    """Glorot-uniform start weights (same scheme sklearn's MLP uses)."""
    rng = np.random.default_rng(seed)
    out = data_dir() / "nn_init"
    out.mkdir(exist_ok=True)
    for i, (fan_in, fan_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        bound = np.sqrt(6.0 / (fan_in + fan_out))
        W = rng.uniform(-bound, bound, size=(fan_in, fan_out))
        b = rng.uniform(-bound, bound, size=fan_out)
        np.savetxt(out / f"{name}_W{i}.csv", W, delimiter=",", fmt=FLOAT_FMT)
        np.savetxt(out / f"{name}_b{i}.csv", b, delimiter=",", fmt=FLOAT_FMT)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", action="store_true", help="also download and save MNIST")
    args = p.parse_args(argv)

    cfg = load_config()
    seed = cfg["seed"]
    data_dir().mkdir(exist_ok=True)

    h = skd.fetch_california_housing()
    _split_save("housing", h.data, h.target, cfg, stratify=False)

    bc = skd.load_breast_cancer()
    _split_save("breast_cancer", bc.data, bc.target, cfg)

    ir = skd.load_iris()
    _split_save("iris", ir.data, ir.target, cfg)

    b = cfg["datasets"]["blobs"]
    Xb, yb = skd.make_blobs(n_samples=b["n_samples"], n_features=b["n_features"],
                            centers=b["centers"], cluster_std=b["cluster_std"],
                            random_state=seed)
    Xb_tr, _ = _split_save("blobs", Xb, yb, cfg, standardize=False)
    k = cfg["kmeans"]["n_clusters"]
    idx = np.random.default_rng(seed).choice(len(Xb_tr), size=k, replace=False)
    np.savetxt(data_dir() / "blobs_init_centers.csv", Xb_tr[idx], delimiter=",", fmt=FLOAT_FMT)

    dg = skd.load_digits()
    _split_save("digits", dg.data, dg.target, cfg, standardize=False, int_features=True)

    nn = cfg["neural_network"]
    save_nn_init("digits", [64, *nn["hidden_layers"], 10], seed)

    if args.mnist or cfg["datasets"]["mnist"].get("enabled"):
        Xm, ym = skd.fetch_openml("mnist_784", version=1, as_frame=False,
                                  return_X_y=True, parser="liac-arff")  # "pandas" parser breaks on pandas 3
        ym = ym.astype(np.int64)
        d = data_dir()
        _write(d / "mnist_train.csv", Xm[:60000], ym[:60000], int_features=True)
        _write(d / "mnist_test.csv", Xm[60000:], ym[60000:], int_features=True)
        save_nn_init("mnist", [784, *nn["hidden_layers"], 10], seed)

    digest = hashlib.sha256()
    for f in sorted(data_dir().rglob("*.csv")):
        digest.update(f.read_bytes())
    print(f"data files written to {data_dir()}  (sha256 of all CSVs: {digest.hexdigest()[:16]})")


if __name__ == "__main__":
    main()
