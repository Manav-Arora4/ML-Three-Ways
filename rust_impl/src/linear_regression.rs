//! Linear regression: full-batch gradient descent on mean squared error.
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

/// X·w routed through ndarray's blocked matmul kernel (much faster than its mat-vec path).
pub(crate) fn mat_vec(x: ArrayView2<f64>, w: &Array1<f64>) -> Array1<f64> {
    x.dot(&w.view().insert_axis(Axis(1))).remove_axis(Axis(1))
}

/// One pass over X: for each row compute the prediction, get (error, loss) from
/// `err_loss(pred, y_i)`, and accumulate the gradient sum err_i * x_i. Returns
/// (sum of err_i * x_i, sum of err_i, sum of loss_i).
/// Reading X once per epoch (instead of X·w then X^T·err) halves memory traffic,
/// and rows are contiguous, so the inner loops vectorise.
pub(crate) fn fused_pass(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    w: &Array1<f64>,
    b: f64,
    err_loss: impl Fn(f64, f64) -> (f64, f64),
) -> (Array1<f64>, f64, f64) {
    let mut grad = Array1::<f64>::zeros(x.ncols());
    let g = grad.as_slice_mut().unwrap();
    let ws = w.as_slice().unwrap();
    let (mut gb, mut loss) = (0.0, 0.0);
    for (row, &yi) in x.outer_iter().zip(y.iter()) {
        let pred = match row.as_slice() {
            Some(r) => r.iter().zip(ws).map(|(a, b)| a * b).sum::<f64>() + b,
            None => row.dot(w) + b,
        };
        let (e, l) = err_loss(pred, yi);
        loss += l;
        gb += e;
        match row.as_slice() {
            Some(r) => g.iter_mut().zip(r).for_each(|(gi, xi)| *gi += e * xi),
            None => g.iter_mut().zip(row.iter()).for_each(|(gi, xi)| *gi += e * xi),
        }
    }
    (grad, gb, loss)
}

pub struct LinearRegression {
    pub learning_rate: f64,
    pub epochs: usize,
    pub weights: Array1<f64>,
    pub bias: f64,
    pub loss_curve: Vec<f64>,
}

impl LinearRegression {
    pub fn new(learning_rate: f64, epochs: usize) -> Self {
        Self { learning_rate, epochs, weights: Array1::zeros(0), bias: 0.0, loss_curve: Vec::new() }
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) {
        let n = x.nrows() as f64;
        self.weights = Array1::zeros(x.ncols());
        self.bias = 0.0;
        self.loss_curve.clear();
        for _ in 0..self.epochs {
            let (g, gb, sse) =
                fused_pass(x, y, &self.weights, self.bias, |p, t| (p - t, (p - t) * (p - t)));
            self.loss_curve.push(sse / n);
            let grad_w = g * (2.0 / n);
            let grad_b = 2.0 * gb / n;
            self.weights.scaled_add(-self.learning_rate, &grad_w);
            self.bias -= self.learning_rate * grad_b;
        }
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        mat_vec(x, &self.weights) + self.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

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
}
