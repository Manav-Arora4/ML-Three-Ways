I built 5 machine-learning models three ways — from scratch in NumPy, with scikit-learn, and in Rust — and benchmarked them on the same data, from 1K to 1M rows.

Same seed, same settings, same starting weights, so all three versions get identical accuracy. That made the speed comparison honest. What surprised me:

🔹 My first Rust version was 7× slower than NumPy. One line walked the matrix column-by-column. Rewriting it as a single pass over rows made it faster than NumPy. Memory access patterns beat language choice.

🔹 16 cores made small jobs slower. At 1M rows, every Rust model got 3–10× faster on all cores. But with batches of 32 images, splitting each batch across threads cost more than it saved. Bigger batches fixed the speed but cost accuracy, and scaling the learning rate with the batch won most of it back.

🔹 On one core, scikit-learn wins where it uses a smarter algorithm (closed-form linear regression, lbfgs). On 16 cores, plain gradient descent in Rust ties the closed form and beats lbfgs 2.3×. Rust's decision tree was 14× faster than sklearn's, and sorting once instead of at every node made even my NumPy tree beat sklearn's.

🔹 A "Python→Rust calls are slow" result turned out to be my laptop throttling mid-benchmark. Real PyO3 overhead: a few milliseconds at most.

Code, tests (pytest + cargo test in CI) and all benchmark scripts: https://github.com/Manav-Arora4/ML-Three-Ways

#MachineLearning #Rust #Python #NumPy #ScikitLearn #Benchmarking
