# I built 5 ML models three ways — NumPy, scikit-learn and Rust. Here's what surprised me.

*Draft for Medium / personal site. Code: https://github.com/Manav-Arora4/ML-Three-Ways*

I wanted to understand what libraries actually do for me, so I wrote five classic models —
linear regression, logistic regression, K-Means, a decision tree and a small neural network —
three times: from scratch in NumPy, with scikit-learn, and in Rust (callable from Python
through PyO3). Same data files, same seed, same settings, same starting weights. Then I
measured accuracy, speed and memory, from a few hundred rows up to a million.

The point of using identical settings was that the accuracy column should be boring. It is:
every model gets the same score in all three versions, and the neural network's loss curves
match to six significant digits. That made the speed numbers worth trusting. Four things
surprised me.

## 1. Getting identical results was mostly about switching things *off*

My from-scratch code didn't match scikit-learn at first, and the bugs weren't in my code.
sklearn quietly adds extras: L2 regularisation on logistic regression, Adam instead of plain
SGD, momentum, shuffling, early stopping, and ten k-means++ restarts. Once I turned those off
and gave every version the same starting weights, K-Means, the trees and the MLP matched
exactly.

One twist: with the penalty off, sklearn's logistic regression scored **92.1%** on the breast
cancer data, while my 1,000 steps of plain gradient descent scored **97.4%**. Running the
optimiser to convergence overfits nearly separable data. Stopping early is a regulariser in
disguise.

## 2. Rust isn't automatically fast — my first version was 7× slower than NumPy

At a million rows, my first Rust linear regression took 11.7 seconds. NumPy took 1.6.

The culprit was one line: `x.t().dot(&err)`. Multiplying by the transpose makes the matrix
library walk the data column by column, jumping through memory, and it skips its fast
kernel. NumPy hands the same operation to an optimised, multithreaded BLAS library.

The fix was to stop thinking in matrix operations and do one pass over the rows: for each
row, compute the prediction and add its contribution to the gradient straight away. That reads
the data once per epoch instead of twice, in order, and the compiler vectorises the inner
loop. Time dropped to 1.2 s — now faster than NumPy (1.4 s). The decision tree got the same
treatment: sorting `(value, row)` pairs instead of row indices that point back into the
matrix made it 1.5× faster.

The lesson: in "fast" languages, *how you touch memory* matters more than the language.

## 3. More cores made things slower — until the work was big enough

The Rust K-Means and neural network can run on one core or all sixteen. At a million rows,
sixteen threads made K-Means **3.3×** and the network **3.0×** faster. But on the small digits dataset (1,400 images,
batches of 32), sixteen threads were *slower* than one: splitting a 32-row batch across
threads costs more than the arithmetic it saves. On MNIST (60,000 images), with the same
batch size, one core and sixteen took about the same time (1.5 s vs 1.4 s).

Parallelism has a fixed cost per task. It only pays when each task is big.

## 4. My "Python is slow to call Rust" result was my laptop throttling

One benchmark run said calling Rust through PyO3 made it 1.5–2× slower than running the same
Rust code natively. That seemed far too big for a single function call, so I dug in.

Timed directly, the difference disappeared. Re-running the full benchmark, it disappeared
too. Looking back at the bad run, *every* version — NumPy and scikit-learn included — had
been slow during that stretch, and the native Rust timings were taken minutes later. My
laptop (plugged in, "Balanced" power plan) had clocked down and back up.

The real overhead of calling Rust from Python: **a few milliseconds at most per call**, within noise. The real
lesson: only compare measurements taken right next to each other. My benchmark now runs each
native Rust measurement immediately after the matching Python one, and records the power
state.

## The scoreboard (1M rows, training time)

| Model | NumPy | scikit-learn | Rust, 1 core | Rust, 16 threads |
|---|---|---|---|---|
| Linear regression | 1.42 s | **0.30 s** | 1.19 s | 1.19 s |
| Logistic regression | 9.88 s | **0.84 s** | 4.17 s | 4.31 s |
| K-Means | 1.36 s | 0.26 s | 0.33 s | **0.10 s** |
| Decision tree | 27.8 s | 21.4 s | **9.0 s** | 9.2 s |
| Neural network | 1.25 s | 2.25 s | 1.21 s | **0.41 s** |

Where scikit-learn wins, it's using a smarter *algorithm* — a closed-form solution for linear
regression, a quasi-Newton optimiser for logistic regression. Where everyone runs the same
algorithm (trees, neural networks), Rust wins. Language speed matters less than picking the
right method, and after that, less than memory access patterns.

All the code, data preparation, tests and benchmark scripts are on GitHub:
https://github.com/Manav-Arora4/ML-Three-Ways
