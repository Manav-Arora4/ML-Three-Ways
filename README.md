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
| linear_regression | housing | numpy | RMSE 0.7456 | 0.0898 | 0.061 | 0.16 |
| | | sklearn | RMSE 0.7456 | 0.0031 | 0.196 | 3.86 |
| | | sklearn_sgd | RMSE 0.7457 | 0.0100 | 0.195 | 1.52 |
| | | rust (1 core) | RMSE 0.7456 | 0.0871 | 0.193 | 0.46 |
| | | rust (16 threads) | RMSE 0.7456 | 0.0657 | 0.097 | 0.81 |
| logistic_regression | breast_cancer | numpy | acc 0.9737 | 0.0257 | 0.027 | 0.11 |
| | | sklearn (lbfgs) | acc 0.9211 | 0.0108 | 0.182 | 0.62 |
| | | sklearn_sgd | acc 0.9649 | 0.0020 | 0.182 | 0.39 |
| | | rust (1 core) | acc 0.9737 | 0.0166 | 0.041 | 0.22 |
| kmeans | blobs | numpy | inertia 4727.21 | 0.0011 | 0.051 | 0.42 |
| | | sklearn | inertia 4727.21 | 0.0025 | 0.876 | 1.14 |
| | | rust (1 core) | inertia 4727.21 | 0.0007 | 0.245 | 0.31 |
| decision_tree | breast_cancer | numpy | acc 0.9211 | 0.0097 | 0.071 | 0.56 |
| | | sklearn | acc 0.9211 | 0.0052 | 0.173 | 0.53 |
| | | rust (1 core) | acc 0.9211 | 0.0015 | 0.019 | 0.29 |
| decision_tree | iris | numpy | acc 0.9333 | 0.0009 | 0.063 | 0.11 |
| | | sklearn | acc 0.9333 | 0.0010 | 0.133 | 0.38 |
| | | rust (1 core) | acc 0.9333 | 0.0006 | 0.016 | 0.15 |
| neural_network | digits | numpy | acc 0.9694 | 0.0802 | 0.291 | 0.92 |
| | | sklearn | acc 0.9694 | 0.1403 | 0.585 | 1.22 |
| | | rust (1 core) | acc 0.9694 | 0.0343 | 0.473 | 0.42 |
| | | rust (16 threads) | acc 0.9694 | 0.0527 | 0.986 | 2.17 |
| neural_network | **MNIST** (60k, 5 epochs) | numpy | acc 0.9709 | 2.743 | 12.4 | — |
| | | sklearn | acc 0.9709 | 5.367 | 18.9 | — |
| | | rust (1 core) | acc 0.9709 | 1.849 | 31.9 | — |
| | | rust (16 threads) | acc 0.9709 | 2.123 | 7.6 | — |

Every model runs on 16 threads too; results.csv has all of them. The table shows the 16-thread
rows only where they say something. On these small datasets 16 threads are never faster than
1, except linear regression (16,512 rows, enough for a few 4,096-row chunks).

The benchmarks train linear and logistic regression with `track_loss: false`
(config.yaml): they don't record a loss curve, and neither does sklearn. Logistic regression
gets 2.2× faster in NumPy (57 → 26 ms) because the loss was a whole second pass over X.

Peak RSS is the growth in process memory during one fit + predict, measured in a fresh
subprocess, so it covers Rust's allocations too. `tracemalloc` numbers for the Python
versions are in results.csv.

### 1M training rows (generated data), training time in seconds

| Model | numpy | sklearn | rust 1 core | rust 16 threads |
|---|---|---|---|---|
| linear regression (100 epochs) | 1.43 | 0.32 (closed form) | 1.27 | **0.32** |
| logistic regression (100 epochs) | 4.04 | 0.76 (lbfgs) | 3.34 | **0.33** |
| K-Means | 1.42 | 0.28 | 0.45 | **0.10** |
| decision tree (depth 5) | 13.23 | 16.87 | 4.67 | **1.15** |
| neural network (2 epochs) | 1.13 | 2.01 | 1.12 | **0.35** |

Every Rust model now has a 1-core / all-cores switch. On 16 threads Rust is the fastest
version for all five models, even against sklearn's smarter methods for linear and logistic
regression (100 plain gradient steps vs a closed-form solve and lbfgs).

### MNIST: batch size vs cores (neural network, 5 epochs)

| Batch | Learning rate | numpy | rust 1 core | rust 16 threads | 16 vs 1 core | Accuracy (lr fixed at 0.1 → scaled) |
|---|---|---|---|---|---|---|
| 32 | 0.1 | 2.74 s | **1.93 s** | 2.07 s | 0.9× | 0.9709 |
| 128 | 0.4 | 1.23 s | 1.56 s | **0.82 s** | 1.9× | 0.9509 → **0.9693** |
| 512 | 0.6 | 0.58 s | 1.51 s | **0.42 s** | 3.6× | 0.9228 → **0.9529** |

Bigger batches give the 16 threads enough work per step, but over the same 5 epochs there
are fewer weight updates (9,375 at batch 32, 586 at batch 512), so with a fixed learning
rate accuracy drops. Scaling the learning rate with the batch (0.1 × batch / 32, the
"linear scaling rule") wins most of it back: batch 128 is back to 96.9%. At batch 512 the
rule asks for 1.6, which diverges (22% accuracy), so it's capped at 0.6 (I tried 0.6–1.2;
none beat ~95.4%). All versions get the same accuracy at each setting. At big batches NumPy
catches up with Rust on 1 core, because the work becomes large matrix multiplies that NumPy
hands to a multithreaded BLAS.

![Batch sweep](plots/nn_batch_sweep.png)

### Python → Rust overhead (PyO3 call vs the same code in a pure-Rust binary, 1 core)

| Model | Through PyO3 (ms) | Pure Rust (ms) | Difference |
|---|---|---|---|
| linear_regression (housing) | 87.05 | 87.23 | −0.17 ms |
| logistic_regression (breast_cancer) | 16.58 | 16.38 | +0.20 ms |
| kmeans (blobs) | 0.65 | 0.33 | +0.32 ms |
| decision_tree (breast_cancer) | 1.54 | 1.25 | +0.29 ms |
| neural_network (digits) | 34.30 | 33.36 | +0.95 ms |

The overhead is a few milliseconds at most, within run-to-run noise. Each pure-Rust run
happens right after the same model's PyO3 runs (see *What I learned*).

### Rust micro-benchmarks (criterion, 10K rows × 20 features)

| Benchmark | Time |
|---|---|
| linear regression, 100 epochs | 12.7 ms |
| logistic regression, 100 epochs, with / without loss | 44.6 ms / 31.7 ms |
| decision tree, depth 5, 1 thread / all threads | 19.9 ms / 10.0 ms |
| K-Means, 1 thread / all threads | 44.4 ms / 16.2 ms |
| neural network 1 epoch, 1 thread / all threads | 6.3 ms / 2.6 ms |

Run with `cd rust_impl && cargo bench`. The HTML reports go to `rust_impl/target/criterion/`.

### Profiling

* **NumPy decision tree** (cProfile): `argsort` used to be 40% of fit, because every node
  re-sorted every feature. Now each feature is sorted once at the root, and every node keeps
  per-feature sorted row lists that a split partitions in order. Together with a cheaper Gini
  formula, the tree is **2× faster at 1M rows (26.6 → 13.2 s), and now faster than sklearn's.**
  It still builds the same trees; tests compare it with sklearn and Rust.
* **Rust** (`cargo flamegraph` on Linux, 1M rows, from the
  [Profile workflow](.github/workflows/profile.yml); SVGs in
  [benchmarks/flamegraphs/](benchmarks/flamegraphs/), open them in a browser):
  * *Logistic regression*: 73% of `fit` is the per-row loss/gradient closure, mostly `ln`
    (37%) and `exp` (16%). With 0/1 labels one of the two log terms is always multiplied by
    zero, so it's now skipped: **~7% faster**. Skipping the loss altogether when no loss
    curve is wanted (`track_loss`) saves another 30%. The weights are bit-identical either way.
  * *Linear and logistic regression on several threads*: the fused pass now runs over
    fixed 4,096-row chunks in parallel, and the chunk sums are added in chunk order. That gives
    4× (linear) and 10× (logistic) at 1M rows on 16 threads, with bit-identical weights on any
    thread count. Logistic gains more because its per-row work (`exp`) is heavier, so it
    isn't held back by memory bandwidth.
  * *Decision tree*: the per-node sort was only 15% of `fit`. The rest was gathering one
    feature's values for a node's rows plus the Gini sweep. A feature-major copy of X gave
    ~8%. Sorting once at the root (as in NumPy) gave **1.36×** on 1 thread. Scoring the
    features in parallel with rayon gives another **4×** on 16 threads (4.67 → 1.15 s). The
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
* **The algorithm beats the language, until you add cores.** Sorting once instead of at
  every node made even the *NumPy* tree faster than sklearn's at 1M rows (13.2 vs 16.9 s).
  On one core sklearn still wins wherever it uses a smarter method (a closed-form solve for
  linear regression, lbfgs instead of 100 fixed gradient steps). On 16 threads plain
  gradient descent in Rust ties the closed form (0.32 s) and beats lbfgs (0.33 vs 0.76 s).
* **Don't compute what nobody reads.** Recording the training loss doubled the cost of
  NumPy logistic regression. It's now optional, and off for timing.
* **Multi-core only pays off for big work.** At 1M rows rayon makes K-Means 4.5×, the NN
  3.2×, the tree 4× and logistic regression 10× faster. With batches of 32, 16 threads are
  *slower* than 1 on both digits and MNIST, because splitting each tiny batch costs more than
  it saves. Bigger batches fix that (3.6× at batch 512), but over a fixed number of epochs they
  cost accuracy. Scaling the learning rate with the batch wins most of it back, up to the
  point where training diverges.
* **Calling Rust from Python is cheap:** a few milliseconds at most per fit.
* **Benchmarks drift on a laptop.** An earlier run made PyO3 look 1.5–2× slower than pure
  Rust. Re-running showed *every* version had been slow in that part of the run (NumPy
  and sklearn too): the laptop had clocked down, and the pure-Rust timings were taken
  minutes later. Only measurements taken right next to each other can be compared.
  `run_all.py` now runs each pure-Rust benchmark straight after the matching PyO3 runs and
  records the power state. Even then a one-off spike can slip through, so surprising numbers
  get re-measured before they're believed. A second
  bug turned up along the way: the harness was reading the K-Means and NN start points from
  CSV *inside* the timed `fit`.

## Next steps

* Learning-rate warm-up for big batches, so batch 512 can use a higher learning rate without diverging.
* Rust K-Means and the NN: pick 1 or all cores automatically from the data size, so small jobs never get slower.
