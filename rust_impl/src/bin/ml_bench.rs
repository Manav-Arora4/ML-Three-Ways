//! Pure-Rust benchmark run (no Python involved). Used to measure the PyO3 call
//! overhead and, on Linux, peak memory via `/usr/bin/time -v`.
//!
//!   cargo run --release --bin ml_bench -- [--root PATH] [--threads N] [--repeats R] [--only MODEL]
//!
//! Prints CSV: model,dataset,version,threads,train_s,predict_s,metric
use std::path::PathBuf;
use std::time::Instant;

use ml_rust::config::Config;
use ml_rust::data::{load_dataset, load_kmeans_init, load_nn_init, Dataset};
use ml_rust::{decision_tree, kmeans, linear_regression, logistic_regression, neural_network};
use ndarray::{Array1, ArrayView1};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn accuracy(pred: &Array1<f64>, y: ArrayView1<f64>) -> f64 {
    pred.iter().zip(y.iter()).filter(|(a, b)| a == b).count() as f64 / y.len() as f64
}

fn rmse(pred: &Array1<f64>, y: ArrayView1<f64>) -> f64 {
    (pred.iter().zip(y.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / y.len() as f64).sqrt()
}

/// Runs `train` + `predict` warm-up once, then `repeats` times; returns (train_s, predict_s, metric).
fn time_it<M>(repeats: usize, mut make: impl FnMut() -> M, train: impl Fn(&mut M), predict: impl Fn(&M) -> f64) -> (f64, f64, f64) {
    let mut m = make();
    train(&mut m);
    predict(&m);
    let (mut tt, mut pt, mut metric) = (vec![], vec![], 0.0);
    for _ in 0..repeats {
        let mut m = make();
        let t0 = Instant::now();
        train(&mut m);
        tt.push(t0.elapsed().as_secs_f64());
        let t1 = Instant::now();
        metric = predict(&m);
        pt.push(t1.elapsed().as_secs_f64());
    }
    (median(tt), median(pt), metric)
}

fn main() -> Result<(), String> {
    let mut root: Option<PathBuf> = None;
    let mut threads = 0usize;
    let mut repeats: Option<usize> = None;
    let mut only: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" => root = args.next().map(PathBuf::from),
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).ok_or("--threads N")?,
            "--repeats" => repeats = args.next().and_then(|v| v.parse().ok()),
            "--only" => only = args.next(),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let cfg = match root {
        Some(r) => Config::load(&r)?,
        None => Config::find(&std::env::current_dir().map_err(|e| e.to_string())?)?,
    };
    let repeats = repeats.unwrap_or_else(|| cfg.usize(&["benchmark", "repeats"]));
    let want = |m: &str| only.as_deref().map_or(true, |o| o == m);
    println!("model,dataset,version,threads,train_s,predict_s,metric");
    let row = |model: &str, ds: &str, r: (f64, f64, f64)| {
        println!("{model},{ds},rust_native,{threads},{:.9},{:.9},{:.10}", r.0, r.1, r.2);
    };

    if want("linear_regression") {
        let ds_name = cfg.string(&["linear_regression", "dataset"]);
        let d: Dataset = load_dataset(&cfg, &ds_name)?;
        let (lr, ep) = (cfg.f64(&["linear_regression", "learning_rate"]), cfg.usize(&["linear_regression", "epochs"]));
        let track = cfg.bool_or(&["linear_regression", "track_loss"], true);
        let r = time_it(
            repeats,
            || linear_regression::LinearRegression::new(lr, ep).with_threads(threads).track_loss(track),
            |m| m.fit(d.x_train.view(), d.y_train.view()),
            |m| rmse(&m.predict(d.x_test.view()), d.y_test.view()),
        );
        row("linear_regression", &ds_name, r);
    }
    if want("logistic_regression") {
        let ds_name = cfg.string(&["logistic_regression", "dataset"]);
        let d = load_dataset(&cfg, &ds_name)?;
        let (lr, ep) = (cfg.f64(&["logistic_regression", "learning_rate"]), cfg.usize(&["logistic_regression", "epochs"]));
        let track = cfg.bool_or(&["logistic_regression", "track_loss"], true);
        let r = time_it(
            repeats,
            || logistic_regression::LogisticRegression::new(lr, ep).with_threads(threads).track_loss(track),
            |m| m.fit(d.x_train.view(), d.y_train.view()),
            |m| accuracy(&m.predict(d.x_test.view()), d.y_test.view()),
        );
        row("logistic_regression", &ds_name, r);
    }
    if want("kmeans") {
        let ds_name = cfg.string(&["kmeans", "dataset"]);
        let d = load_dataset(&cfg, &ds_name)?;
        let init = load_kmeans_init(&cfg, &ds_name)?;
        let (k, it, tol) = (cfg.usize(&["kmeans", "n_clusters"]), cfg.usize(&["kmeans", "max_iter"]), cfg.f64(&["kmeans", "tol"]));
        let r = time_it(
            repeats,
            || kmeans::KMeans::new(k, it, tol, threads),
            |m| m.fit(d.x_train.view(), Some(init.view())),
            |m| {
                m.predict(d.x_test.view());
                m.inertia
            },
        );
        row("kmeans", &ds_name, r);
    }
    if want("decision_tree") {
        let (depth, mss) = (cfg.usize(&["decision_tree", "max_depth"]), cfg.usize(&["decision_tree", "min_samples_split"]));
        for ds_name in cfg.str_list(&["decision_tree", "datasets"]) {
            let d = load_dataset(&cfg, &ds_name)?;
            let r = time_it(
                repeats,
                || decision_tree::DecisionTree::new(depth, mss).with_threads(threads),
                |m| m.fit(d.x_train.view(), d.y_train.view()),
                |m| accuracy(&m.predict(d.x_test.view()), d.y_test.view()),
            );
            row("decision_tree", &ds_name, r);
        }
    }
    if want("neural_network") {
        let ds_name = cfg.string(&["neural_network", "dataset"]);
        let d = load_dataset(&cfg, &ds_name)?;
        let hidden = cfg.usize_list(&["neural_network", "hidden_layers"]);
        let n_classes = d.y_train.iter().fold(0.0f64, |a, &b| a.max(b)) as usize + 1;
        let mut sizes = vec![d.x_train.ncols()];
        sizes.extend(&hidden);
        sizes.push(n_classes);
        let init = load_nn_init(&cfg, &ds_name, &sizes);
        let (lr, ep, bs) = (
            cfg.f64(&["neural_network", "learning_rate"]),
            cfg.usize(&["neural_network", "epochs"]),
            cfg.usize(&["neural_network", "batch_size"]),
        );
        let r = time_it(
            repeats,
            || neural_network::NeuralNetwork::new(hidden.clone(), lr, ep, bs, threads),
            |m| m.fit(d.x_train.view(), d.y_train.view(), init.clone()),
            |m| accuracy(&m.predict(d.x_test.view()), d.y_test.view()),
        );
        row("neural_network", &ds_name, r);
    }
    Ok(())
}
