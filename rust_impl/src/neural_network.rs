//! MLP: ReLU hidden layers, softmax output, cross-entropy, mini-batch SGD.
//! Batches are taken in order (no shuffling) to match the NumPy and sklearn versions.
//! With more than one thread, each batch is split into row chunks whose gradients are
//! computed in parallel and summed.
use ndarray::{concatenate, s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;

use crate::parallel::with_threads;

const MIN_ROWS_PER_TASK: usize = 16;

pub struct NeuralNetwork {
    pub hidden_layers: Vec<usize>,
    pub learning_rate: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub n_threads: usize,
    pub seed: u64,
    pub weights: Vec<Array2<f64>>,
    pub biases: Vec<Array1<f64>>,
    pub loss_curve: Vec<f64>,
}

struct Grads {
    loss_sum: f64,
    dw: Vec<Array2<f64>>,
    db: Vec<Array1<f64>>,
}

impl Grads {
    fn add(mut self, other: Grads) -> Grads {
        self.loss_sum += other.loss_sum;
        for (a, b) in self.dw.iter_mut().zip(&other.dw) {
            *a += b;
        }
        for (a, b) in self.db.iter_mut().zip(&other.db) {
            *a += b;
        }
        self
    }
}

fn softmax_rows(z: &mut Array2<f64>) {
    for mut row in z.outer_iter_mut() {
        let m = row.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        row.mapv_inplace(|v| (v - m).exp());
        let s = row.sum();
        row /= s;
    }
}

/// Output of every layer (not including the input, which is never copied).
fn forward(x: ArrayView2<f64>, ws: &[Array2<f64>], bs: &[Array1<f64>]) -> Vec<Array2<f64>> {
    let mut acts: Vec<Array2<f64>> = Vec::with_capacity(ws.len());
    for (l, (w, b)) in ws.iter().zip(bs).enumerate() {
        let input = if l == 0 { x } else { acts[l - 1].view() };
        let mut z = input.dot(w) + b;
        if l == ws.len() - 1 {
            softmax_rows(&mut z);
        } else {
            z.mapv_inplace(|v| v.max(0.0));
        }
        acts.push(z);
    }
    acts
}

/// Gradients for rows `x` (a chunk of a batch); `denom` is the full batch size.
fn chunk_grads(x: ArrayView2<f64>, y: &[usize], ws: &[Array2<f64>], bs: &[Array1<f64>], denom: f64) -> Grads {
    let mut acts = forward(x, ws, bs);
    let eps = f64::EPSILON;
    // Take the softmax output instead of cloning it: it becomes the first delta.
    let mut delta = acts.pop().unwrap();
    let loss_sum: f64 = y.iter().enumerate().map(|(i, &c)| -delta[[i, c]].clamp(eps, 1.0 - eps).ln()).sum();
    for (i, &c) in y.iter().enumerate() {
        delta[[i, c]] -= 1.0;
    }
    delta /= denom;
    let n_layers = ws.len();
    let mut dw = vec![Array2::zeros((0, 0)); n_layers];
    let mut db = vec![Array1::zeros(0); n_layers];
    for l in (0..n_layers).rev() {
        // input to layer l: the batch itself for l == 0, else the previous layer's output
        let input = if l == 0 { x } else { acts[l - 1].view() };
        dw[l] = input.t().dot(&delta);
        db[l] = delta.sum_axis(Axis(0));
        if l > 0 {
            let mut next = delta.dot(&ws[l].t());
            next.zip_mut_with(&acts[l - 1], |d, &a| {
                if a <= 0.0 {
                    *d = 0.0
                }
            });
            delta = next;
        }
    }
    Grads { loss_sum, dw, db }
}

fn row_chunks(n: usize) -> Vec<(usize, usize)> {
    let parts = rayon::current_num_threads().min(n / MIN_ROWS_PER_TASK).max(1);
    let size = n.div_ceil(parts);
    (0..n).step_by(size).map(|a| (a, (a + size).min(n))).collect()
}

impl NeuralNetwork {
    pub fn new(hidden_layers: Vec<usize>, learning_rate: f64, epochs: usize, batch_size: usize, n_threads: usize) -> Self {
        Self {
            hidden_layers,
            learning_rate,
            epochs,
            batch_size,
            n_threads,
            seed: 42,
            weights: vec![],
            biases: vec![],
            loss_curve: vec![],
        }
    }

    /// Glorot-uniform start weights (used only when no saved start is given).
    pub fn random_init(&self, sizes: &[usize]) -> (Vec<Array2<f64>>, Vec<Array1<f64>>) {
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut ws = vec![];
        let mut bs = vec![];
        for pair in sizes.windows(2) {
            let (fi, fo) = (pair[0], pair[1]);
            let bound = (6.0 / (fi + fo) as f64).sqrt();
            ws.push(Array2::from_shape_fn((fi, fo), |_| rng.gen_range(-bound..bound)));
            bs.push(Array1::from_shape_fn(fo, |_| rng.gen_range(-bound..bound)));
        }
        (ws, bs)
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>, init: Option<(Vec<Array2<f64>>, Vec<Array1<f64>>)>) {
        let labels: Vec<usize> = y.iter().map(|&v| v as usize).collect();
        let n_classes = labels.iter().max().map_or(1, |m| m + 1);
        let mut sizes = vec![x.ncols()];
        sizes.extend(&self.hidden_layers);
        sizes.push(n_classes);
        let (mut ws, mut bs) = init.unwrap_or_else(|| self.random_init(&sizes));
        let n = x.nrows();
        let (lr, bsz, epochs) = (self.learning_rate, self.batch_size, self.epochs);

        let curve = with_threads(self.n_threads, || {
            let mut curve = Vec::with_capacity(epochs);
            for _ in 0..epochs {
                let mut total = 0.0;
                for start in (0..n).step_by(bsz) {
                    let end = (start + bsz).min(n);
                    let xb = x.slice(s![start..end, ..]);
                    let yb = &labels[start..end];
                    let denom = (end - start) as f64;
                    let g = if rayon::current_num_threads() == 1 {
                        chunk_grads(xb, yb, &ws, &bs, denom)
                    } else {
                        row_chunks(end - start)
                            .into_par_iter()
                            .map(|(a, b)| chunk_grads(xb.slice(s![a..b, ..]), &yb[a..b], &ws, &bs, denom))
                            .reduce_with(Grads::add)
                            .unwrap()
                    };
                    total += g.loss_sum;
                    for (w, dw) in ws.iter_mut().zip(&g.dw) {
                        w.scaled_add(-lr, dw);
                    }
                    for (b, db) in bs.iter_mut().zip(&g.db) {
                        b.scaled_add(-lr, db);
                    }
                }
                curve.push(total / n as f64);
            }
            curve
        });
        self.weights = ws;
        self.biases = bs;
        self.loss_curve = curve;
    }

    pub fn predict_proba(&self, x: ArrayView2<f64>) -> Array2<f64> {
        with_threads(self.n_threads, || {
            let parts: Vec<Array2<f64>> = row_chunks(x.nrows())
                .into_par_iter()
                .map(|(a, b)| forward(x.slice(s![a..b, ..]), &self.weights, &self.biases).pop().unwrap())
                .collect();
            let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
            concatenate(Axis(0), &views).expect("same column count")
        })
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        self.predict_proba(x)
            .outer_iter()
            .map(|r| (0..r.len()).fold(0, |best, k| if r[k] > r[best] { k } else { best }) as f64)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn gradient_check_tiny_network() {
        let x = array![[0.5, -1.0], [1.5, 0.3], [-0.7, 0.8], [0.1, 0.1]];
        let y = [0usize, 2, 1, 2];
        let net = NeuralNetwork::new(vec![3], 0.1, 1, 4, 1);
        let (ws, bs) = net.random_init(&[2, 3, 3]);
        let g = chunk_grads(x.view(), &y, &ws, &bs, 4.0);
        let loss = |ws: &[Array2<f64>]| chunk_grads(x.view(), &y, ws, &bs, 4.0).loss_sum / 4.0;
        let h = 1e-6;
        for l in 0..ws.len() {
            for i in 0..ws[l].nrows() {
                for j in 0..ws[l].ncols() {
                    let mut p = ws.clone();
                    p[l][[i, j]] += h;
                    let mut m = ws.clone();
                    m[l][[i, j]] -= h;
                    let num = (loss(&p) - loss(&m)) / (2.0 * h);
                    assert!((num - g.dw[l][[i, j]]).abs() < 1e-6, "layer {l} ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn learns_simple_classes_and_threads_agree() {
        let x = Array2::from_shape_fn((64, 2), |(i, j)| (if (i % 2 == 0) == (j == 0) { 1.0 } else { -1.0 }) + (i as f64) * 0.001);
        let y: Array1<f64> = (0..64).map(|i| (i % 2) as f64).collect();
        let mut a = NeuralNetwork::new(vec![8], 0.5, 50, 16, 1);
        let mut b = NeuralNetwork::new(vec![8], 0.5, 50, 16, 0);
        a.fit(x.view(), y.view(), None);
        b.fit(x.view(), y.view(), None);
        assert_eq!(a.predict(x.view()), y);
        assert_eq!(a.predict(x.view()), b.predict(x.view()));
        assert!(a.loss_curve[0] > *a.loss_curve.last().unwrap());
    }
}
