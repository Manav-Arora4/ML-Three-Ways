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
| linear_regression | housing | numpy | RMSE 0.7456 | 0.0992 | 0.048 | 0.15 |
| | | sklearn | RMSE 0.7456 | 0.0043 | 0.295 | 3.81 |
| | | sklearn_sgd | RMSE 0.7457 | 0.0149 | 0.372 | 1.46 |
| | | rust (1 core) | RMSE 0.7456 | 0.0870* | 0.097 | 0.31 |
| logistic_regression | breast_cancer | numpy | acc 0.9737 | 0.0571 | 0.028 | 0.08 |
| | | sklearn (lbfgs) | acc 0.9211 | 0.0109 | 0.188 | 0.65 |
| | | sklearn_sgd | acc 0.9649 | 0.0019 | 0.177 | 0.37 |
| | | rust (1 core) | acc 0.9737 | 0.0217 | 0.021 | 0.19 |
| kmeans | blobs | numpy | inertia 4727.21 | 0.0011 | 0.049 | 0.45 |
| | | sklearn | inertia 4727.21 | 0.0027 | 0.871 | 1.29 |
| | | rust (1 core) | inertia 4727.21 | 0.0006 | 0.237 | 0.32 |
| decision_tree | breast_cancer | numpy | acc 0.9211 | 0.0098 | 0.075 | 0.52 |
| | | sklearn | acc 0.9211 | 0.0046 | 0.144 | 0.45 |
| | | rust (1 core) | acc 0.9211 | 0.0015 | 0.019 | 0.29 |
| decision_tree | iris | numpy | acc 0.9333 | 0.0009 | 0.064 | 0.10 |
| | | sklearn | acc 0.9333 | 0.0010 | 0.123 | 0.41 |
| | | rust (1 core) | acc 0.9333 | 0.0005 | 0.013 | 0.20 |
| neural_network | digits | numpy | acc 0.9694 | 0.0807 | 0.265 | 0.93 |
| | | sklearn | acc 0.9694 | 0.1495 | 0.588 | 1.39 |
| | | rust (1 core) | acc 0.9694 | 0.0343 | 0.467 | 0.44 |
| | | rust (16 threads) | acc 0.9694 | 0.0533 | 1.028 | 1.98 |
| neural_network | **MNIST** (60k, 5 epochs) | numpy | acc 0.9709 | 3.252 | 13.1 | — |
| | | sklearn | acc 0.9709 | 5.745 | 20.9 | — |
| | | rust (1 core) | acc 0.9709 | 1.812 | 27.8 | — |
| | | rust (16 threads) | acc 0.9709 | 2.093 | 7.3 | — |

\* Re-measured. This run recorded 0.1257 s, a one-off spike: four alternating re-runs of
PyO3 vs pure Rust gave 86–88 ms vs 82–88 ms. results.csv keeps the raw value.

Peak RSS is the growth in process memory during one fit + predict, measured in a fresh
subprocess, so it covers Rust's allocations too. `tracemalloc` numbers for the Python
versions are in results.csv.

### 1M training rows (generated data), training time in seconds

| Model | numpy | sklearn | rust 1 core | rust 16 threads |
|---|---|---|---|---|
| linear regression (100 epochs) | 1.42 | **0.34** (closed form) | 1.64 | 1.56 |
| logistic regression (100 epochs) | 10.39 | **0.88** (lbfgs) | 4.78 | 4.88 |
| K-Means | 1.40 | 0.27 | 0.44 | **0.11** |
| decision tree (depth 5) | 13.06 | 17.13 | 5.99 | **1.20** |
| neural network (2 epochs) | 1.07 | 1.95 | 1.15 | **0.32** |

K-Means, the tree and the neural network have multi-core code. Linear and logistic
regression give the same time on 1 and 16 threads.

### MNIST: batch size vs cores (neural network, 5 epochs)

| Batch | numpy | rust 1 core | rust 16 threads | 16 vs 1 core | Accuracy |
|---|---|---|---|---|---|
| 32 | 2.81 s | **1.84 s** | 2.09 s | 0.9× | 0.9709 |
| 128 | **1.15 s** | 1.53 s | 1.18 s | 1.3× | 0.9509 |
| 512 | 0.60 s | 1.50 s | **0.52 s** | 2.9× | 0.9228 |

All versions get the same accuracy at each batch size, so only one column is shown. With
bigger batches the 16 threads finally have enough work per step, but over the same 5 epochs
there are fewer weight updates, so accuracy drops. At big batches NumPy catches up with Rust,
because the work becomes large matrix multiplies that NumPy hands to a multithreaded BLAS.

![Batch sweep](plots/nn_batch_sweep.png)

### Python → Rust overhead (PyO3 call vs the same code in a pure-Rust binary, 1 core)

| Model | Through PyO3 (ms) | Pure Rust (ms) | Difference |
|---|---|---|---|
| linear_regression (housing)* | 86–88 | 82–88 | ~+4 ms |
| logistic_regression (breast_cancer) | 21.74 | 21.64 | +0.10 ms |
| kmeans (blobs) | 0.64 | 0.27 | +0.38 ms |
| decision_tree (breast_cancer) | 1.54 | 1.19 | +0.35 ms |
| neural_network (digits) | 34.27 | 33.42 | +0.85 ms |

\* From four alternating re-runs (see above).

The overhead is a few milliseconds at most, within run-to-run noise. Each pure-Rust run
happens right after the same model's PyO3 runs (see *What I learned*).

### Rust micro-benchmarks (criterion, 10K rows × 20 features)

| Benchmark | Time |
|---|---|
| linear regression, 100 epochs | 14.1 ms |
| logistic regression, 100 epochs | 45.3 ms |
| decision tree, depth 5, 1 thread / all threads | 18.9 ms / 9.7 ms |
| K-Means, 1 thread / all threads | 36.4 ms / 14.8 ms |
| neural network 1 epoch, 1 thread / all threads | 6.0 ms / 3.1 ms |

Run with `cd rust_impl && cargo bench`. The HTML reports go to `rust_impl/target/criterion/`.

### Profiling

* **NumPy decision tree** (cProfile): `argsort` used to be 40% of fit, because every node
  re-sorted every feature. Now each feature is sorted once at the root, and every node keeps
  per-feature sorted row lists that a split partitions in order. Together with a cheaper Gini
  formula, the tree is **2× faster at 1M rows (26.6 → 13.1 s), and now faster than sklearn's.**
  It still builds the same trees; tests compare it with sklearn and Rust.
* **Rust** (`cargo flamegraph` on Linux, 1M rows, from the
  [Profile workflow](.github/workflows/profile.yml); SVGs in
  [benchmarks/flamegraphs/](benchmarks/flamegraphs/), open them in a browser):
  * *Logistic regression*: 73% of `fit` is the per-row loss/gradient closure, mostly `ln`
    (37%) and `exp` (16%). With 0/1 labels one of the two log terms is always multiplied by
    zero, so it's now skipped: **~7% faster**.
  * *Decision tree*: the per-node sort was only 15% of `fit`. The rest was gathering one
    feature's values for a node's rows plus the Gini sweep. A feature-major copy of X gave
    ~8%. Sorting once at the root (as in NumPy) gave **1.36×** on 1 thread. Scoring the
    features in parallel with rayon gives another **5×** on 16 threads (5.99 → 1.20 s). The
    tree is identical on any thread count: features are scored in parallel, but compared in
    feature order.
  * *Neural network*: matrix multiplies are 40%, the forward pass 24%, and the ReLU mask in
    backprop 19%. Removing a copy of each input batch made no measurable difference.
  * The first profile run had most samples as `[unknown]`. perf needs frame pointers to walk
    the stack, so the workflow now builds with `-C force-frame-pointers=yes`.

![Training time](plots/train_time.png)
![Accuracy](plots/accuracy.png)
![Scaling](plots/scaling.png)
![Rust cores](plots/rust_cores.png)
![NN loss](plots/nn_loss.png)

## What I learned

* **Matching results is about defaults.** Every model gives the same metric in all three
  versions, on MNIST too. The NN loss curves match to 6 significant digits, and the NumPy
  and Rust trees are identical node for node. That only happened after switching off
  sklearn's Adam, L2 penalty, momentum, shuffling and k-means++ restarts, and sharing the
  start points.
* **"No penalty" isn't always better.** Unpenalised `LogisticRegression` run to convergence
  scores 92.1%. 1000 plain gradient-descent steps score 97.4%: stopping early acts as a
  regulariser.
* **Rust isn't automatically fast; memory access patterns are what matter.** My first Rust
  linear regression was **7× slower than NumPy** at 1M rows. `x.t().dot(&err)` makes ndarray
  walk the matrix column by column. Rewriting it as one fused pass over contiguous rows
  (prediction + gradient together) brought it level with NumPy.
* **The algorithm beats the language.** Sorting once instead of at every node made even the
  *NumPy* tree faster than sklearn's at 1M rows (13.1 vs 17.1 s). sklearn wins wherever it
  uses a smarter method: a closed-form solution for linear regression, lbfgs instead of 100
  fixed gradient steps for logistic regression.
* **Where everyone runs the same algorithm, Rust + cores win.** At 1M rows the Rust tree on
  16 threads is 14× faster than sklearn's, and the neural network 6× faster.
* **Multi-core only pays off for big work.** At 1M rows rayon makes K-Means 4×, the NN 3.6×
  and the tree 5× faster. With batches of 32, 16 threads are *slower* than 1 on both digits
  and MNIST, because splitting each tiny batch costs more than it saves. They only start to
  pay off on MNIST at batch 128, and by then the bigger batches cost accuracy.
* **Calling Rust from Python is cheap:** a few milliseconds at most per fit.
* **Benchmarks drift on a laptop.** An earlier run made PyO3 look 1.5–2× slower than pure
  Rust. Re-running showed *every* version had been slow in that part of the run (NumPy
  and sklearn too): the laptop had clocked down, and the pure-Rust timings were taken
  minutes later. Only measurements taken right next to each other can be compared.
  `run_all.py` now runs each pure-Rust benchmark straight after the matching PyO3 runs and
  records the power state. Even then a single spike can slip through (the linear regression
  footnote above), so surprising numbers get re-measured before they're believed. A second
  bug turned up along the way: the harness was reading the K-Means and NN start points from
  CSV *inside* the timed `fit`.

## Next steps

* Skip the loss calculation when the loss curve isn't needed (it's most of logistic regression's time).
* Run Rust linear/logistic regression's single pass over the data on several threads.
* Raise the learning rate together with the batch size, so big MNIST batches don't lose accuracy.
