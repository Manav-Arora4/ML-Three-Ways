//! criterion micro-benchmarks on generated data: `cargo bench`
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ml_rust::{decision_tree, kmeans, linear_regression, logistic_regression, neural_network};
use ndarray::{Array1, Array2};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn data(n: usize, d: usize, classes: usize) -> (Array2<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(42);
    let x = Array2::from_shape_fn((n, d), |_| rng.gen_range(-1.0..1.0));
    let y = x.rows().into_iter().map(|r| ((r.sum() + d as f64) / (2.0 * d as f64) * classes as f64).floor().min(classes as f64 - 1.0)).collect();
    (x, y)
}

fn bench(c: &mut Criterion) {
    let (x, y) = data(10_000, 20, 2);
    let (xm, ym) = data(10_000, 20, 10);
    c.bench_function("linear_regression/10k", |b| {
        b.iter(|| linear_regression::LinearRegression::new(0.1, 100).fit(x.view(), y.view()))
    });
    c.bench_function("logistic_regression/10k", |b| {
        b.iter(|| logistic_regression::LogisticRegression::new(0.1, 100).fit(x.view(), y.view()))
    });
    c.bench_function("logistic_regression/10k/no_loss", |b| {
        b.iter(|| logistic_regression::LogisticRegression::new(0.1, 100).track_loss(false).fit(x.view(), y.view()))
    });
    let mut g = c.benchmark_group("threads");
    for threads in [1usize, 0] {
        g.bench_with_input(BenchmarkId::new("kmeans/10k", threads), &threads, |b, &t| {
            b.iter(|| kmeans::KMeans::new(8, 50, 1e-4, t).fit(x.view(), None))
        });
        g.bench_with_input(BenchmarkId::new("decision_tree/10k", threads), &threads, |b, &t| {
            b.iter(|| decision_tree::DecisionTree::new(5, 2).with_threads(t).fit(x.view(), y.view()))
        });
        g.bench_with_input(BenchmarkId::new("neural_network/10k", threads), &threads, |b, &t| {
            b.iter(|| neural_network::NeuralNetwork::new(vec![64], 0.1, 1, 256, t).fit(xm.view(), ym.view(), None))
        });
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
