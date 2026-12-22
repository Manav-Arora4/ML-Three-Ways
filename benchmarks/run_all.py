"""Phase 5: run every model x version and write benchmarks/results.csv.

    python -m benchmarks.run_all                 # everything
    python -m benchmarks.run_all --skip-scaling  # just the real datasets (fast)
    python -m benchmarks.run_all --max-size 100000

Experiments (column `experiment` in results.csv):
  main     real datasets: metric, median train/predict time, memory
  scaling  generated data at 1K..1M rows: median train time
  native   pure-Rust binary (ml_bench), run right after the same model's PyO3 runs
  batch_sweep  MNIST neural network at several batch sizes: NumPy, Rust 1 core, Rust all cores
Rust runs on 1 thread and on all cores (column `threads`).
"""
import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
from sklearn import datasets as skd

from common.config import ROOT, load_config
from common.data import load_dataset
from common.registry import TASKS, VERSIONS, build, rust_available

OUT = ROOT / "benchmarks"
FIELDS = ["experiment", "model", "dataset", "version", "threads", "n_rows", "train_s",
          "predict_ms", "metric", "tracemalloc_mb", "peak_rss_mb"]


def all_cores():
    return os.cpu_count() or 1


def version_runs(name):
    """(version, threads) pairs to run; Rust twice (1 core, all cores)."""
    out = []
    for v in VERSIONS[name]:
        if v == "rust":
            if rust_available():
                out += [("rust", t) for t in load_config()["benchmark"]["rust_threads"]]
        else:
            out.append((v, None))
    return out


def threads_label(t):
    return "" if t is None else (all_cores() if t == 0 else t)


def time_model(name, version, dataset, threads, X_tr, y_tr, X_te, y_te, repeats, warmup, overrides=None):
    for _ in range(warmup):
        build(name, version, dataset, overrides, threads or 0).fit(X_tr, y_tr).predict(X_te)
    train, pred, model = [], [], None
    for _ in range(repeats):
        model = build(name, version, dataset, overrides, threads or 0)
        gc.collect()
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        model.predict(X_te)
        pred.append(time.perf_counter() - t0)
    metric = model.score(X_tr, y_tr) if name == "kmeans" else model.score(X_te, y_te)
    return statistics.median(train), statistics.median(pred) * 1000, metric, model


def peak_rss_bytes():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb if sys.platform == "darwin" else kb * 1024


def memory_probe(name, version, dataset, threads):
    """Runs in a fresh subprocess: peak RSS growth (MB) during one fit + predict.
    Works for Rust too, unlike tracemalloc, which only sees Python/NumPy allocations."""
    X_tr, y_tr, X_te, _ = load_dataset(dataset)
    model = build(name, version, dataset, threads=threads)
    if version == "rust":  # load the extension's code pages before the baseline
        build(name, version, dataset, threads=threads)
    before = peak_rss_bytes()
    model.fit(X_tr, y_tr).predict(X_te)
    return (peak_rss_bytes() - before) / 2**20


def tracemalloc_mb(name, version, dataset, threads, X_tr, y_tr, X_te):
    if version == "rust":
        return ""
    tracemalloc.start()
    build(name, version, dataset, threads=threads or 0).fit(X_tr, y_tr).predict(X_te)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 2**20, 3)


def run_main(cfg, writer):
    bc = cfg["benchmark"]
    loss_curves = {}
    native_done = set()
    for name, dataset in TASKS:
        X_tr, y_tr, X_te, y_te = load_dataset(dataset)
        for version, threads in version_runs(name):
            tr, pr, metric, model = time_model(name, version, dataset, threads, X_tr, y_tr, X_te, y_te,
                                               bc["repeats"], bc["warmup"])
            tm = tracemalloc_mb(name, version, dataset, threads, X_tr, y_tr, X_te)
            probe = subprocess.run(
                [sys.executable, "-m", "benchmarks.run_all", "--probe", name, version, dataset, str(threads or 0)],
                cwd=ROOT, capture_output=True, text=True)
            rss = round(float(probe.stdout.strip().splitlines()[-1]), 3) if probe.returncode == 0 else ""
            writer.writerow(dict(experiment="main", model=name, dataset=dataset, version=version,
                                 threads=threads_label(threads), n_rows=len(X_tr), train_s=f"{tr:.6f}",
                                 predict_ms=f"{pr:.4f}", metric=f"{metric:.6f}", tracemalloc_mb=tm,
                                 peak_rss_mb=rss))
            print(f"  {name:20s} {dataset:14s} {version:12s} t={threads_label(threads)!s:3s} "
                  f"train={tr:.4f}s pred={pr:.3f}ms metric={metric:.4f}", flush=True)
            if name == "neural_network" and threads in (None, 0):
                loss_curves[version] = model.loss_curve
        if name not in native_done:
            # Same model, right after the PyO3 runs: machine speed drifts over minutes
            # (laptop clocks, background load), so only adjacent runs compare fairly.
            run_native(cfg, writer, only=name)
            native_done.add(name)
    (OUT / "loss_curves.json").write_text(json.dumps(loss_curves, indent=1))
    run_mnist(cfg, writer)


def run_mnist(cfg, writer):
    """The plan's 'load_digits, then MNIST' step. Runs only if prepare_data --mnist was used."""
    if not (ROOT / cfg["data_dir"] / "mnist_train.csv").exists():
        print("  (MNIST skipped: run `python -m common.prepare_data --mnist` first)")
        return
    m = cfg["datasets"]["mnist"]
    X_tr, y_tr, X_te, y_te = load_dataset("mnist")
    overrides = {"neural_network": {"epochs": m["epochs"]}}
    curves = {}
    for version, threads in version_runs("neural_network"):
        tr, pr, metric, model = time_model("neural_network", version, "mnist", threads, X_tr, y_tr,
                                           X_te, y_te, m["repeats"], 0, overrides)
        writer.writerow(dict(experiment="main", model="neural_network", dataset="mnist", version=version,
                             threads=threads_label(threads), n_rows=len(X_tr), train_s=f"{tr:.6f}",
                             predict_ms=f"{pr:.4f}", metric=f"{metric:.6f}", tracemalloc_mb="",
                             peak_rss_mb=""))
        print(f"  {'neural_network':20s} {'mnist':14s} {version:12s} t={threads_label(threads)!s:3s} "
              f"train={tr:.4f}s pred={pr:.3f}ms metric={metric:.4f}", flush=True)
        if threads in (None, 0):
            curves[version] = model.loss_curve
    (OUT / "loss_curves_mnist.json").write_text(json.dumps(curves, indent=1))


def sweep_learning_rate(cfg, batch_size):
    """Linear scaling rule: lr grows with the batch, up to a cap."""
    base = cfg["neural_network"]["learning_rate"]
    ref = cfg["neural_network"]["batch_size"]
    return min(base * batch_size / ref, cfg["datasets"]["mnist"]["max_learning_rate"])


def run_batch_sweep(cfg, writer):
    """Bigger batches give each thread more work per step, at the cost of fewer updates
    per epoch, so accuracy after a fixed number of epochs drops. Each batch size runs with
    the base learning rate ("fixed") and a learning rate scaled with the batch ("scaled").
    The learning rate doesn't change the work, so only the scaled runs are timed on every
    version; the fixed runs use NumPy alone, for their accuracy."""
    if not (ROOT / cfg["data_dir"] / "mnist_train.csv").exists():
        return
    m = cfg["datasets"]["mnist"]
    X_tr, y_tr, X_te, y_te = load_dataset("mnist")
    nn_runs = [r for r in version_runs("neural_network") if r[0] != "sklearn"]
    for bs in m["batch_sizes"]:
        for lr_mode, lr in [("fixed", cfg["neural_network"]["learning_rate"]),
                            ("scaled", sweep_learning_rate(cfg, bs))]:
            overrides = {"neural_network": {"epochs": m["epochs"], "batch_size": bs, "learning_rate": lr}}
            runs = nn_runs if lr_mode == "scaled" else [("numpy", None)]
            for version, threads in runs:
                tr, pr, metric, _ = time_model("neural_network", version, "mnist", threads, X_tr, y_tr,
                                               X_te, y_te, m["repeats"], 0, overrides)
                writer.writerow(dict(experiment=f"batch_sweep_{lr_mode}_lr", model="neural_network",
                                     dataset=f"mnist_bs{bs}_lr{lr:g}", version=version,
                                     threads=threads_label(threads), n_rows=bs, train_s=f"{tr:.6f}",
                                     predict_ms=f"{pr:.4f}", metric=f"{metric:.6f}",
                                     tracemalloc_mb="", peak_rss_mb=""))
                print(f"  batch={bs:<4d} lr={lr:<5g} {version:12s} t={threads_label(threads)!s:3s} "
                      f"train={tr:.4f}s acc={metric:.4f}", flush=True)


def scaling_data(kind, n, cfg):
    s, seed = cfg["scaling"], cfg["seed"]
    d = s["n_features"]
    if kind == "regression":
        X, y = skd.make_regression(n, d, n_informative=d // 2, noise=10.0, random_state=seed)
        y = y / y.std()
    elif kind == "blobs":
        X, y = skd.make_blobs(n, d, centers=cfg["kmeans"]["n_clusters"], random_state=seed)
    else:
        classes = 2 if kind == "binary" else 4
        X, y = skd.make_classification(n, d, n_informative=d // 2, n_classes=classes, random_state=seed)
    n_test = max(n // 5, 1)
    return X[n_test:], y[n_test:].astype(np.float64), X[:n_test], y[:n_test].astype(np.float64)


SCALING_KIND = {"linear_regression": "regression", "logistic_regression": "binary", "kmeans": "blobs",
                "decision_tree": "multi", "neural_network": "multi"}


def run_scaling(cfg, writer, max_size):
    s = cfg["scaling"]
    overrides = {
        "linear_regression": {"linear_regression": {"epochs": s["linear_epochs"]}},
        "logistic_regression": {"logistic_regression": {"epochs": s["logistic_epochs"]}},
        "neural_network": {"neural_network": {"epochs": s["nn_epochs"], "batch_size": s["nn_batch_size"],
                                              "hidden_layers": s["nn_hidden_layers"]}},
    }
    sizes = [n for n in s["sizes"] if n <= max_size]
    for name in VERSIONS:
        too_slow = set()
        for n in sizes:
            total = int(n / (1 - cfg["test_size"]))  # n = training rows
            X_tr, y_tr, X_te, y_te = scaling_data(SCALING_KIND[name], total, cfg)
            for version, threads in version_runs(name):
                if (version, threads) in too_slow:
                    continue
                tr, pr, metric, _ = time_model(name, version, None, threads, X_tr, y_tr, X_te, y_te,
                                               s["repeats"], 1 if n <= 100_000 else 0, overrides.get(name))
                writer.writerow(dict(experiment="scaling", model=name, dataset=f"generated_{SCALING_KIND[name]}",
                                     version=version, threads=threads_label(threads), n_rows=len(X_tr),
                                     train_s=f"{tr:.6f}", predict_ms=f"{pr:.4f}", metric=f"{metric:.6f}",
                                     tracemalloc_mb="", peak_rss_mb=""))
                print(f"  {name:20s} n={len(X_tr):>8d} {version:12s} t={threads_label(threads)!s:3s} "
                      f"train={tr:.4f}s", flush=True)
                if tr > s["max_seconds"]:
                    too_slow.add((version, threads))
            del X_tr, X_te
            gc.collect()


def run_native(cfg, writer, only=None):
    exe = ROOT / "rust_impl" / "target" / "release" / ("ml_bench.exe" if sys.platform == "win32" else "ml_bench")
    if not exe.exists() or not rust_available():
        return
    for threads in cfg["benchmark"]["rust_threads"]:
        cmd = [str(exe), "--root", str(ROOT), "--threads", str(threads)] + (["--only", only] if only else [])
        out = subprocess.run(cmd,
                             capture_output=True, text=True, check=True).stdout
        for row in csv.DictReader(out.splitlines()):
            writer.writerow(dict(experiment="native", model=row["model"], dataset=row["dataset"],
                                 version="rust_native", threads=threads_label(threads),
                                 n_rows="", train_s=row["train_s"],
                                 predict_ms=f"{float(row['predict_s']) * 1000:.4f}",
                                 metric=row["metric"], tracemalloc_mb="", peak_rss_mb=""))
            print(f"  {row['model']:20s} {row['dataset']:14s} rust_native  t={threads_label(threads)!s:3s} "
                  f"train={float(row['train_s']):.4f}s", flush=True)


def power_state():
    """Laptop power matters: clocks drop on battery or when hot."""
    bat = psutil.sensors_battery()
    info = {"on_battery": None if bat is None else not bat.power_plugged}
    if sys.platform == "win32":
        r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        info["power_plan"] = r.stdout.strip().split("(")[-1].rstrip(")") if r.returncode == 0 else None
    return info


def machine_info():
    import sklearn
    info = dict(platform=platform.platform(), processor=platform.processor(),
                logical_cpus=os.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
                python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                rust_bindings=rust_available(), power=power_state())
    (OUT / "machine.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--probe", nargs=4, metavar=("MODEL", "VERSION", "DATASET", "THREADS"), help=argparse.SUPPRESS)
    p.add_argument("--skip-scaling", action="store_true")
    p.add_argument("--max-size", type=int, default=10**9, help="largest scaling size to run")
    args = p.parse_args(argv)

    if args.probe:
        name, version, dataset, threads = args.probe
        print(memory_probe(name, version, dataset, int(threads)))
        return

    cfg = load_config()
    print("machine:", machine_info())
    if not rust_available():
        print("NOTE: ml_rust not built -> Rust versions skipped (see README).")
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        print("main experiment (real datasets):")
        run_main(cfg, writer)
        print("MNIST batch-size sweep:")
        run_batch_sweep(cfg, writer)
        if not args.skip_scaling:
            print("scaling experiment (generated data):")
            run_scaling(cfg, writer, args.max_size)
    print(f"wrote {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()
