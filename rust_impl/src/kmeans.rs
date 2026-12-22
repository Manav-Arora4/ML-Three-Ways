//! K-Means (Lloyd's algorithm). The assignment and centre-update steps run on rayon.
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;

use crate::parallel::with_threads;

const MIN_ROWS_PER_TASK: usize = 1024;

pub struct KMeans {
    pub n_clusters: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub n_threads: usize,
    pub seed: u64,
    pub centers: Array2<f64>,
    pub inertia: f64,
    pub n_iter: usize,
}

/// (closest centre, squared distance) for every row.
fn assign(x: ArrayView2<f64>, centers: &Array2<f64>) -> Vec<(usize, f64)> {
    (0..x.nrows())
        .into_par_iter()
        .with_min_len(MIN_ROWS_PER_TASK)
        .map(|i| {
            let row = x.row(i);
            let mut best = (0usize, f64::INFINITY);
            for (k, c) in centers.outer_iter().enumerate() {
                let d: f64 = row.iter().zip(c.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                if d < best.1 {
                    best = (k, d);
                }
            }
            best
        })
        .collect()
}

impl KMeans {
    pub fn new(n_clusters: usize, max_iter: usize, tol: f64, n_threads: usize) -> Self {
        Self {
            n_clusters,
            max_iter,
            tol,
            n_threads,
            seed: 42,
            centers: Array2::zeros((0, 0)),
            inertia: f64::NAN,
            n_iter: 0,
        }
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, init: Option<ArrayView2<f64>>) {
        let k = self.n_clusters;
        let d = x.ncols();
        let mut centers = match init {
            Some(c) => c.to_owned(),
            None => {
                let mut rng = StdRng::seed_from_u64(self.seed);
                let idx = rand::seq::index::sample(&mut rng, x.nrows(), k).into_vec();
                x.select(Axis(0), &idx)
            }
        };
        // Same tolerance scaling sklearn uses: tol * mean feature variance.
        let tol = self.tol * x.var_axis(Axis(0), 0.0).mean().unwrap_or(0.0);
        let (max_iter, n_threads) = (self.max_iter, self.n_threads);

        let (centers, n_iter, inertia) = with_threads(n_threads, move || {
            let mut n_iter = 0;
            for it in 0..max_iter {
                let labels = assign(x, &centers);
                let (sums, counts) = (0..x.nrows())
                    .into_par_iter()
                    .with_min_len(MIN_ROWS_PER_TASK)
                    .fold(
                        || (Array2::<f64>::zeros((k, d)), vec![0usize; k]),
                        |(mut s, mut c), i| {
                            let l = labels[i].0;
                            let mut r = s.row_mut(l);
                            r += &x.row(i);
                            c[l] += 1;
                            (s, c)
                        },
                    )
                    .reduce(
                        || (Array2::<f64>::zeros((k, d)), vec![0usize; k]),
                        |(mut s1, mut c1), (s2, c2)| {
                            s1 += &s2;
                            c1.iter_mut().zip(c2).for_each(|(a, b)| *a += b);
                            (s1, c1)
                        },
                    );
                let mut new = centers.clone();
                for j in 0..k {
                    if counts[j] > 0 {
                        new.row_mut(j).assign(&(&sums.row(j) / counts[j] as f64));
                    }
                }
                let shift = (&new - &centers).mapv(|v| v * v).sum();
                centers = new;
                n_iter = it + 1;
                if shift <= tol {
                    break;
                }
            }
            let inertia: f64 = assign(x, &centers).iter().map(|a| a.1).sum();
            (centers, n_iter, inertia)
        });
        self.centers = centers;
        self.n_iter = n_iter;
        self.inertia = inertia;
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        let labels = with_threads(self.n_threads, || assign(x, &self.centers));
        labels.iter().map(|a| a.0 as f64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn two_blobs() -> Array2<f64> {
        array![[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [10.0, 10.0], [10.1, 9.9], [9.9, 10.1]]
    }

    #[test]
    fn finds_two_clusters() {
        let x = two_blobs();
        let init = array![[0.0, 0.0], [10.0, 10.0]];
        let mut m = KMeans::new(2, 100, 1e-4, 1);
        m.fit(x.view(), Some(init.view()));
        assert_eq!(m.predict(x.view()), array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert!((m.centers[[1, 0]] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn one_and_many_threads_agree() {
        let x = two_blobs();
        let mut a = KMeans::new(2, 100, 1e-4, 1);
        let mut b = KMeans::new(2, 100, 1e-4, 0);
        a.fit(x.view(), None);
        b.fit(x.view(), None);
        assert!((a.inertia - b.inertia).abs() < 1e-12);
    }
}
