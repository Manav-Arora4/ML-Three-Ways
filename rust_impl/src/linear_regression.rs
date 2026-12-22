//! Linear regression: full-batch gradient descent on mean squared error.
use ndarray::{s, Array1, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use crate::parallel::with_threads;

/// X·w routed through ndarray's blocked matmul kernel (much faster than its mat-vec path).
pub(crate) fn mat_vec(x: ArrayView2<f64>, w: &Array1<f64>) -> Array1<f64> {
    x.dot(&w.view().insert_axis(Axis(1))).remove_axis(Axis(1))
}

/// Rows per chunk of the fused pass. Fixed, so the sums are added in the same order on
/// any thread count: 1 core and 16 cores give bit-identical weights.
const CHUNK_ROWS: usize = 4096;

/// One pass over a block of rows: for each row compute the prediction, get (error, loss)
/// from `err_loss(pred, y_i)`, and accumulate the gradient sum err_i * x_i.
/// Reading X once per epoch (instead of X·w then X^T·err) halves memory traffic,
/// and rows are contiguous, so the inner loops vectorise.
fn chunk_pass(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    w: &[f64],
    b: f64,
    err_loss: &(impl Fn(f64, f64) -> (f64, f64) + Sync),
) -> (Vec<f64>, f64, f64) {
    let mut g = vec![0.0; x.ncols()];
    let (mut gb, mut loss) = (0.0, 0.0);
    for (row, &yi) in x.outer_iter().zip(y.iter()) {
        let pred = match row.as_slice() {
            Some(r) => r.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() + b,
            None => row.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() + b,
        };
        let (e, l) = err_loss(pred, yi);
        loss += l;
        gb += e;
        match row.as_slice() {
            Some(r) => g.iter_mut().zip(r).for_each(|(gi, xi)| *gi += e * xi),
            None => g.iter_mut().zip(row.iter()).for_each(|(gi, xi)| *gi += e * xi),
        }
    }
    (g, gb, loss)
}

/// The fused pass over all of X, in fixed chunks of rows that run in parallel when the
/// current rayon pool has more than one thread. Returns
/// (sum of err_i * x_i, sum of err_i, sum of loss_i).
pub(crate) fn fused_pass(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    w: &Array1<f64>,
    b: f64,
    err_loss: impl Fn(f64, f64) -> (f64, f64) + Sync,
) -> (Array1<f64>, f64, f64) {
    let ws = w.as_slice().expect("contiguous weights");
    let n = x.nrows();
    let n_chunks = n.div_ceil(CHUNK_ROWS).max(1);
    let run = |c: usize| {
        let r = c * CHUNK_ROWS..((c + 1) * CHUNK_ROWS).min(n);
        chunk_pass(x.slice(s![r.clone(), ..]), y.slice(s![r]), ws, b, &err_loss)
    };
    let parts: Vec<(Vec<f64>, f64, f64)> = if n_chunks > 1 && rayon::current_num_threads() > 1 {
        (0..n_chunks).into_par_iter().map(run).collect()
    } else {
        (0..n_chunks).map(run).collect()
    };
    // Add the chunk results in chunk order, so the result doesn't depend on thread count.
    let mut grad = Array1::<f64>::zeros(x.ncols());
    let (mut gb, mut loss) = (0.0, 0.0);
    for (g, b_, l) in parts {
        grad.iter_mut().zip(&g).for_each(|(a, v)| *a += v);
        gb += b_;
        loss += l;
    }
    (grad, gb, loss)
}

pub struct LinearRegression {
    pub learning_rate: f64,
    pub epochs: usize,
    /// Record the training loss every epoch (needed only for loss curves).
    pub track_loss: bool,
    /// 1 = single-threaded (default), 0 = all cores.
    pub n_threads: usize,
    pub weights: Array1<f64>,
    pub bias: f64,
    pub loss_curve: Vec<f64>,
}

impl LinearRegression {
    pub fn new(learning_rate: f64, epochs: usize) -> Self {
        Self {
            learning_rate,
            epochs,
            track_loss: true,
            n_threads: 1,
            weights: Array1::zeros(0),
            bias: 0.0,
            loss_curve: Vec::new(),
        }
    }

    pub fn with_threads(mut self, n_threads: usize) -> Self {
        self.n_threads = n_threads;
        self
    }

    pub fn track_loss(mut self, track: bool) -> Self {
        self.track_loss = track;
        self
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) {
        let n = x.nrows() as f64;
        self.weights = Array1::zeros(x.ncols());
        self.bias = 0.0;
        self.loss_curve.clear();
        let track = self.track_loss;
        with_threads(self.n_threads, || {
            for _ in 0..self.epochs {
                let (g, gb, sse) = fused_pass(x, y, &self.weights, self.bias, |p, t| {
                    let e = p - t;
                    (e, if track { e * e } else { 0.0 })
                });
                if track {
                    self.loss_curve.push(sse / n);
                }
                let grad_w = g * (2.0 / n);
                let grad_b = 2.0 * gb / n;
                self.weights.scaled_add(-self.learning_rate, &grad_w);
                self.bias -= self.learning_rate * grad_b;
            }
        });
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        mat_vec(x, &self.weights) + self.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn learns_a_line() {
        // y = 2*x0 - 3*x1 + 1
        let x = array![[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, -1.0], [-1.0, 0.5], [0.5, 0.5]];
        let y = x.column(0).mapv(|v| 2.0 * v) - x.column(1).mapv(|v| 3.0 * v) + 1.0;
        let mut m = LinearRegression::new(0.1, 2000);
        m.fit(x.view(), y.view());
        assert!((m.weights[0] - 2.0).abs() < 1e-6);
        assert!((m.weights[1] + 3.0).abs() < 1e-6);
        assert!((m.bias - 1.0).abs() < 1e-6);
        assert!(m.loss_curve.last().unwrap() < &1e-10);
    }

    #[test]
    fn same_weights_on_one_and_all_threads_with_or_without_loss() {
        let x = Array2::from_shape_fn((20_000, 5), |(i, j)| ((i * 7 + j * 3) % 23) as f64 / 11.0 - 1.0);
        let y: Array1<f64> = x.rows().into_iter().map(|r| r[0] - 2.0 * r[3] + 0.5).collect();
        let mut a = LinearRegression::new(0.05, 50).with_threads(1);
        let mut b = LinearRegression::new(0.05, 50).with_threads(0).track_loss(false);
        a.fit(x.view(), y.view());
        b.fit(x.view(), y.view());
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.loss_curve.len(), 50);
        assert!(b.loss_curve.is_empty());
    }
}
