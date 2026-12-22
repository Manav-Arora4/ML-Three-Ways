//! Workload for profiling one Rust model on generated data (the Phase 5 scaling setup).
//!
//!   cargo flamegraph --example profile -- decision_tree 1000000
//!   cargo run --release --example profile -- kmeans 1000000 [threads, default 1, 0 = all]
use std::time::Instant;

use ml_rust::{decision_tree, kmeans, linear_regression, logistic_regression, neural_network};
use ndarray::{Array1, Array2};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().unwrap_or_else(|| "decision_tree".into());
    let n: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
    let threads: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(1);
    let d = 20;
    let mut rng = StdRng::seed_from_u64(42);
    let x = Array2::from_shape_fn((n, d), |_| rng.gen_range(-1.0..1.0));
    // 4 classes from a noisy linear score, like make_classification
    let y: Array1<f64> = x
        .rows()
        .into_iter()
        .map(|r| {
            let s: f64 = r.iter().take(10).sum::<f64>() + rng.gen_range(-0.5..0.5);
            (((s + 5.0) / 2.5).floor()).clamp(0.0, 3.0)
        })
        .collect();

    let t = Instant::now();
    match model.as_str() {
        "decision_tree" => decision_tree::DecisionTree::new(5, 2).with_threads(threads).fit(x.view(), y.view()),
        "kmeans" => kmeans::KMeans::new(4, 300, 1e-4, threads).fit(x.view(), None),
        "linear_regression" => linear_regression::LinearRegression::new(0.1, 100).with_threads(threads).fit(x.view(), y.view()),
        "logistic_regression" => {
            let yb = y.mapv(|v| if v >= 2.0 { 1.0 } else { 0.0 });
            logistic_regression::LogisticRegression::new(0.1, 100).with_threads(threads).fit(x.view(), yb.view())
        }
        "neural_network" => neural_network::NeuralNetwork::new(vec![64], 0.1, 2, 256, threads).fit(x.view(), y.view(), None),
        other => panic!("unknown model {other}"),
    }
    eprintln!("{model} n={n} threads={threads}: fit took {:.3}s", t.elapsed().as_secs_f64());
}
