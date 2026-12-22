//! Binary logistic regression: sigmoid + log loss, full-batch gradient descent.
use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::linear_regression::{fused_pass, mat_vec};
use crate::parallel::with_threads;

const EPS: f64 = 1e-15;

pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

pub struct LogisticRegression {
    pub learning_rate: f64,
    pub epochs: usize,
    /// Record the training loss every epoch. The log loss is most of fit's time (the flame
    /// graph put `ln` at 37%), and only loss curves need it.
    pub track_loss: bool,
    /// 1 = single-threaded (default), 0 = all cores.
    pub n_threads: usize,
    pub weights: Array1<f64>,
    pub bias: f64,
    pub loss_curve: Vec<f64>,
}

impl LogisticRegression {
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
                let (g, gb, loss_sum) = fused_pass(x, y, &self.weights, self.bias, |z, t| {
                    let s = sigmoid(z); // one exp per row, shared by error and loss
                    if !track {
                        return (s - t, 0.0);
                    }
                    let p = s.clamp(EPS, 1.0 - EPS);
                    // With 0/1 labels one of the two log terms is multiplied by zero: skip it.
                    let loss = if t == 1.0 {
                        -p.ln()
                    } else if t == 0.0 {
                        -(1.0 - p).ln()
                    } else {
                        -(t * p.ln() + (1.0 - t) * (1.0 - p).ln())
                    };
                    (s - t, loss)
                });
                if track {
                    self.loss_curve.push(loss_sum / n);
                }
                let grad_w = g / n;
                let grad_b = gb / n;
                self.weights.scaled_add(-self.learning_rate, &grad_w);
                self.bias -= self.learning_rate * grad_b;
            }
        });
    }

    pub fn predict_proba(&self, x: ArrayView2<f64>) -> Array1<f64> {
        (mat_vec(x, &self.weights) + self.bias).mapv(sigmoid)
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        self.predict_proba(x).mapv(|p| if p >= 0.5 { 1.0 } else { 0.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn sigmoid_is_stable() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(sigmoid(1000.0) <= 1.0 && sigmoid(-1000.0) >= 0.0);
    }

    #[test]
    fn separates_two_groups() {
        let x = array![[-2.0, -1.0], [-1.5, -2.0], [-1.0, -1.0], [1.0, 1.5], [2.0, 1.0], [1.5, 2.0]];
        let y = array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut m = LogisticRegression::new(0.5, 500);
        m.fit(x.view(), y.view());
        assert_eq!(m.predict(x.view()), y);
        assert!(m.loss_curve.first().unwrap() > m.loss_curve.last().unwrap());
    }
}
