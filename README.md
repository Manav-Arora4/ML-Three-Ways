# ML Three Ways

[![tests](https://github.com/Manav-Arora4/ML-Three-Ways/actions/workflows/ci.yml/badge.svg)](https://github.com/Manav-Arora4/ML-Three-Ways/actions/workflows/ci.yml)

Five machine-learning models, each built **three ways** — NumPy from scratch,
scikit-learn, and Rust — trained on the same data with the same settings, then
compared on accuracy, speed and memory. The Rust code is callable from Python
(PyO3), so one script trains and benchmarks all three.

| Model | Type | Dataset |
|---|---|---|
| Linear regression | predict a number | California Housing |
| Logistic regression | yes/no classification | Breast Cancer |
| K-Means | clustering | `make_blobs` (generated) |
| Decision tree | classification | Breast Cancer, Iris |
| Neural network (MLP) | classification | `load_digits`, then MNIST |

## How to run

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

python -m common.prepare_data     # Phase 0: all data files (add --mnist for MNIST)
pytest                            # NumPy vs sklearn (+ Rust once built)

# Rust (needs https://rustup.rs)
cd rust_impl && cargo test --release && cd ..
maturin develop --release -m rust_impl/Cargo.toml    # builds `import ml_rust`
cargo build --release --manifest-path rust_impl/Cargo.toml   # pure-Rust ml_bench binary

python -m benchmarks.run_all      # writes benchmarks/results.csv (add --skip-scaling for a quick run)
python -m plots.make_plots        # writes plots/*.png
python -m benchmarks.profile decision_tree --rows 100000   # cProfile; view with snakeviz

# Rust micro-benchmarks and profiling
cd rust_impl && cargo bench && cd ..                         # criterion
cargo flamegraph --example profile -- decision_tree 1000000  # Linux/macOS, or an Administrator shell on Windows
```

MNIST is a ~55 MB download and a 110 MB CSV, so it's not in the repo. `run_all` benchmarks
it when it's there. The flame graphs come from the manual
[Profile workflow](.github/workflows/profile.yml) on GitHub Actions, because `cargo
flamegraph` needs `perf` (or Administrator rights on Windows).

## How the three versions are kept identical

* **One config** — [config.yaml](config.yaml) holds the seed, learning rates, epochs and
  layer sizes; Python and Rust both read it.
* **One set of data files** — `prepare_data` writes the train/test split as CSVs, plus
  the K-Means starting centres and the neural network's starting weights. Running it
  twice gives byte-identical files (checked by `tests/test_data.py`).
* **sklearn's extras switched off** — no L2 penalty, plain SGD instead of Adam, no
  momentum, no shuffling, no early stopping, single K-Means run from the shared centres
  ([sklearn_impl/models.py](sklearn_impl/models.py)). The MLP is given the same start
  weights, so its loss curve matches the NumPy one to 6 significant digits.
* **One interface** — [common/registry.py](common/registry.py) builds any
  `(model, version)` pair with `fit(X, y)` / `predict(X)`; tests and benchmarks use only that.

## Project layout

```
config.yaml              seed, learning rates, epochs, layer sizes
common/                  config + data loading, prepare_data, model registry
data/                    shared CSVs + saved start weights (generated)
numpy_impl/              the 5 models from scratch + gradient checking
sklearn_impl/models.py   sklearn versions, matched settings
rust_impl/               Rust crate (ndarray, rayon, csv) + PyO3 bindings (src/lib.rs)
  src/bin/ml_bench.rs    pure-Rust benchmark binary
  benches/models.rs      criterion benchmarks (cargo bench)
  examples/profile.rs    generated-data workload for cargo flamegraph
tests/                   pytest: gradients, NumPy vs sklearn, Rust vs NumPy, data determinism
benchmarks/              run_all.py -> results.csv, profile.py
plots/                   make_plots.py -> PNG charts
.github/workflows/       ci.yml: pytest + cargo test on every push; profile.yml: flame graphs
docs/                    blog post and LinkedIn post drafts
```

## Results

Machine: AMD Ryzen laptop (Family 25 Model 116), 8 cores / 16 threads, 15.3 GB RAM,
Windows 11, plugged in, "Balanced" power plan. Python 3.14, NumPy 2.5, scikit-learn 1.9,
Rust 1.100. Times are medians of 5 runs after a warm-up (3 runs for MNIST). Full data:
[benchmarks/results.csv](benchmarks/results.csv), machine details in
[benchmarks/machine.json](benchmarks/machine.json). Laptop timings drift between runs by up
to ~30%, so compare the ratios, not the exact seconds.

### Real datasets: all three versions agree

| Model | Dataset | Version | Metric | Train (s) | Predict (ms) | Peak RSS (MB) |
|---|---|---|---|---|---|---|
| linear_regression | housing | numpy | RMSE 0.7456 | 0.0807 | 0.055 | 0.35 |
| | | sklearn | RMSE 0.7456 | 0.0023 | 0.146 | 3.77 |
| | | sklearn_sgd | RMSE 0.7457 | 0.0079 | 0.175 | 1.57 |
| | | rust (1 core) | RMSE 0.7456 | 0.0757 | 0.082 | 0.36 |
| logistic_regression | breast_cancer | numpy | acc 0.9737 | 0.0459 | 0.029 | 0.16 |
| | | sklearn (lbfgs) | acc 0.9211 | 0.0083 | 0.186 | 0.65 |
| | | sklearn_sgd | acc 0.9649 | 0.0017 | 0.151 | 0.35 |
| | | rust (1 core) | acc 0.9737 | 0.0194 | 0.019 | 0.19 |
| kmeans | blobs | numpy | inertia 4727.21 | 0.0009 | 0.038 | 0.46 |
| | | sklearn | inertia 4727.21 | 0.0023 | 0.750 | 1.28 |
| | | rust (1 core) | inertia 4727.21 | 0.0007 | 0.266 | 0.24 |
| decision_tree | breast_cancer | numpy | acc 0.9211 | 0.0112 | 0.061 | 0.13 |
| | | sklearn | acc 0.9211 | 0.0037 | 0.153 | 0.52 |
| | | rust (1 core) | acc 0.9211 | 0.0015 | 0.011 | 0.16 |
| decision_tree | iris | numpy | acc 0.9333 | 0.0008 | 0.052 | 0.09 |
| | | sklearn | acc 0.9333 | 0.0012 | 0.179 | 0.38 |
| | | rust (1 core) | acc 0.9333 | 0.0001 | 0.008 | 0.06 |
| neural_network | digits | numpy | acc 0.9694 | 0.0839 | 0.278 | 1.07 |
| | | sklearn | acc 0.9694 | 0.1886 | 0.843 | 1.26 |
| | | rust (1 core) | acc 0.9694 | 0.0320 | 0.504 | 0.82 |
| | | rust (16 threads) | acc 0.9694 | 0.0376 | 0.756 | 2.40 |
| neural_network | **MNIST** (60k, 5 epochs) | numpy | acc 0.9709 | 2.131 | 13.6 | — |
| | | sklearn | acc 0.9709 | 4.380 | 18.8 | — |
| | | rust (1 core) | acc 0.9709 | 1.509 | 38.3 | — |
| | | rust (16 threads) | acc 0.9709 | 1.439 | 10.3 | — |

Peak RSS is the growth in process memory during one fit + predict, measured in a fresh
subprocess, so it covers Rust's allocations too. `tracemalloc` numbers for the Python
versions are in results.csv.

### 1M training rows (generated data), training time in seconds

| Model | numpy | sklearn | rust 1 core | rust 16 threads |
|---|---|---|---|---|
| linear regression (100 epochs) | 1.42 | **0.30** (closed form) | 1.19 | 1.19 |
| logistic regression (100 epochs) | 9.88 | **0.84** (lbfgs) | 4.17 | 4.31 |
| K-Means | 1.36 | 0.26 | 0.33 | **0.10** |
| decision tree (depth 5) | 27.78 | 21.37 | **8.95** | 9.20 |
| neural network (2 epochs) | 1.25 | 2.25 | 1.21 | **0.41** |

Only K-Means and the neural network have multi-core code. The other models give the
same time on 1 and 16 threads.

### Python → Rust overhead (PyO3 call vs the same code in a pure-Rust binary, 1 core)

| Model | Through PyO3 (ms) | Pure Rust (ms) | Difference |
|---|---|---|---|
| linear_regression (housing) | 75.66 | 70.19 | +5.47 ms |
| logistic_regression (breast_cancer) | 19.35 | 19.05 | +0.30 ms |
| kmeans (blobs) | 0.67 | 0.24 | +0.43 ms |
| decision_tree (breast_cancer) | 1.48 | 1.48 | −0.00 ms |
| neural_network (digits) | 32.04 | 29.96 | +2.08 ms |

The overhead is a few milliseconds at most, within run-to-run noise (an earlier run measured
+1.0 and −1.1 ms for the same two models). Each pure-Rust run happens right after the same
model's PyO3 runs (see *What I learned*).

### Rust micro-benchmarks (criterion, 10K rows × 20 features)

| Benchmark | Time |
|---|---|
| linear regression, 100 epochs | 14.1 ms |
| logistic regression, 100 epochs | 45.3 ms |
| decision tree, depth 5 | 31.6 ms |
| K-Means, 1 thread / all threads | 36.4 ms / 14.8 ms |
| neural network 1 epoch, 1 thread / all threads | 6.0 ms / 3.1 ms |

Run with `cd rust_impl && cargo bench`. The HTML reports go to `rust_impl/target/criterion/`.

### Profiling

* **NumPy decision tree** (cProfile, 100K rows): 40% of the time is `argsort`, because every
  node re-sorts every feature. Sorting once at the root and partitioning would remove most of it.
* **Rust** (`cargo flamegraph` on Linux, 1M rows, from the
  [Profile workflow](.github/workflows/profile.yml); SVGs in
  [benchmarks/flamegraphs/](benchmarks/flamegraphs/), open them in a browser):
  * *Logistic regression*: 73% of `fit` is the per-row loss/gradient closure, mostly `ln`
    (37%) and `exp` (16%). With 0/1 labels one of the two log terms is always multiplied by
    zero, so it's now skipped: **~7% faster** (3.98 → 3.69 s).
  * *Decision tree*: the sort is only 15% of `fit`. The rest is gathering one feature's values
    for the node's rows, plus the Gini sweep. Copying X to feature-major order once per fit,
    so each feature's values are contiguous, made it **~8% faster** (median of 5 interleaved
    runs: 7.25 → 6.65 s).
  * *Neural network*: matrix multiplies are 40%, the forward pass 24%, and the ReLU mask in
    backprop 19%. Removing a copy of each input batch made no measurable difference.
  * The first profile run had most samples as `[unknown]`. perf needs frame pointers to walk
    the stack, so the workflow now builds with `-C force-frame-pointers=yes`.

  These three changes came after the benchmark run above, so the tables don't include them.

![Training time](plots/train_time.png)
![Accuracy](plots/accuracy.png)
![Scaling](plots/scaling.png)
![Rust cores](plots/rust_cores.png)
![NN loss](plots/nn_loss.png)

## What I learned

* **Matching results is about defaults.** Every model gives the same metric in all three
  versions, on MNIST too. The NN loss curves match to 6 significant digits. That only
  happened after switching off sklearn's Adam, L2 penalty, momentum, shuffling and k-means++
  restarts, and sharing the start points.
* **"No penalty" isn't always better.** Unpenalised `LogisticRegression` run to convergence
  scores 92.1%. 1000 plain gradient-descent steps score 97.4%: stopping early acts as a
  regulariser.
* **Rust isn't automatically fast; memory access patterns are what matter.** My first Rust
  linear regression was **7× slower than NumPy** at 1M rows. `x.t().dot(&err)` makes ndarray
  walk the matrix column by column. Rewriting it as one fused pass over contiguous rows
  (prediction + gradient together) made it faster than NumPy. The tree got 1.5× faster by
  sorting `(value, row)` pairs instead of row indices.
* **Where everyone runs the same algorithm, Rust wins.** At 1M rows the Rust tree is 2.4×
  faster than sklearn's and 3.1× faster than NumPy's. The neural network on 16 threads is
  5.5× faster than sklearn.
* **sklearn wins where it uses a smarter algorithm:** a closed-form solution for linear
  regression, lbfgs instead of 100 fixed gradient steps for logistic regression.
* **Multi-core only pays off for big work.** At 1M rows rayon makes K-Means 3.3× and the NN
  3.0× faster. With batches of 32, 16 threads are no faster than 1 on MNIST (60K images),
  and *slower* on digits (1.4K images): splitting each tiny batch costs more than it saves.
* **Calling Rust from Python is cheap:** a few milliseconds at most per fit.
* **Benchmarks drift on a laptop.** An earlier run made PyO3 look 1.5–2× slower than pure
  Rust. Re-running showed *every* version had been slow in that part of the run (NumPy
  and sklearn too): the laptop had clocked down, and the pure-Rust timings were taken
  minutes later. Only measurements taken right next to each other can be compared.
  `run_all.py` now runs each pure-Rust benchmark straight after the matching PyO3 runs and
  records the power state. A second bug turned up along the way: the harness was reading
  the K-Means and NN start points from CSV *inside* the timed `fit`.

## Next steps

* Sort once at the root in both decision trees, instead of re-sorting at every node.
* Parallelise the tree's split search over features with rayon.
* Larger NN batches, so multi-core pays off on MNIST.
