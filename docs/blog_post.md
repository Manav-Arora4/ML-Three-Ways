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
loop. That brought it level with NumPy. The decision tree got the same treatment: sorting
`(value, row)` pairs instead of row indices that point back into the matrix made it 1.5×
faster.

The lesson: in "fast" languages, *how you touch memory* matters more than the language.
And the algorithm matters more than either. My trees re-sorted every feature at every node.
Sorting once at the root and keeping each node's rows in sorted order made the *NumPy* tree
2× faster, enough to beat scikit-learn's at a million rows (13.2 s vs 16.9 s). And
recording the training loss every epoch, which only a loss-curve plot needs, was doubling the
cost of my NumPy logistic regression. Now it's optional.

## 3. More cores made things slower — until the work was big enough

Every Rust model can run on one core or all sixteen. At a million rows, sixteen threads
made K-Means **4.5×**, the tree **4×**, the network **3.2×** and logistic regression **10×**
faster. But on the small digits dataset (1,400 images, batches of 32), sixteen
threads were *slower* than one: splitting a 32-row batch across threads costs more than the
arithmetic it saves. MNIST (60,000 images) was the same at batch 32. Raising the batch size
fixed the speed (at batch 512, sixteen threads were 3.6× faster than one) but cost accuracy:
over the same five epochs there are fewer weight updates, so accuracy fell from 97.1% to 92.3%.
Scaling the learning rate with the batch size won most of it back (95.3% at batch 512, 96.9%
at batch 128), until the learning rate got so big that training diverged.

Parallelism has a fixed cost per task. It only pays when each task is big, and making the
tasks bigger can change the result.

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
| Linear regression | 1.43 s | 0.32 s | 1.27 s | **0.32 s** |
| Logistic regression | 4.04 s | 0.76 s | 3.34 s | **0.33 s** |
| K-Means | 1.42 s | 0.28 s | 0.45 s | **0.10 s** |
| Decision tree | 13.23 s | 16.87 s | 4.67 s | **1.15 s** |
| Neural network | 1.13 s | 2.01 s | 1.12 s | **0.35 s** |

On one core, scikit-learn wins wherever it uses a smarter *algorithm*: a closed-form
solution for linear regression, a quasi-Newton optimiser for logistic regression. Give plain
gradient descent sixteen cores and it catches up: it ties the closed form and beats the
optimiser 2.3×. Where everyone runs the same algorithm (trees, neural networks), Rust wins. Language speed matters less than picking the
right method, and after that, less than memory access patterns.

All the code, data preparation, tests and benchmark scripts are on GitHub:
https://github.com/Manav-Arora4/ML-Three-Ways
