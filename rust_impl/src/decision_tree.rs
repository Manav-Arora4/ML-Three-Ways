//! CART classification tree with Gini impurity. Mirrors numpy_impl/decision_tree.py:
//! every feature is sorted once at the root, each node keeps per-feature sorted row lists
//! that a split partitions stably (so nothing is re-sorted), thresholds sit at midpoints,
//! and ties go to the first feature. The split search runs features in parallel.
use ndarray::{Array1, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::parallel::with_threads;

const LEAF: usize = usize::MAX;
/// Below this many (rows x features) a node is searched on one thread: splitting tiny
/// nodes across threads costs more than it saves.
const MIN_PARALLEL_WORK: usize = 50_000;

pub struct DecisionTree {
    pub max_depth: usize,
    pub min_samples_split: usize,
    /// 1 = single-threaded (default), 0 = all cores.
    pub n_threads: usize,
    pub n_classes: usize,
    pub feature: Vec<usize>,
    pub threshold: Vec<f64>,
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub value: Vec<Vec<usize>>,
}

/// Row ids of one node, one list per feature, each sorted by that feature's value.
type Orders = Vec<Vec<u32>>;

impl DecisionTree {
    pub fn new(max_depth: usize, min_samples_split: usize) -> Self {
        Self {
            max_depth,
            min_samples_split,
            n_threads: 1,
            n_classes: 0,
            feature: vec![],
            threshold: vec![],
            left: vec![],
            right: vec![],
            value: vec![],
        }
    }

    pub fn with_threads(mut self, n_threads: usize) -> Self {
        self.n_threads = n_threads;
        self
    }

    pub fn n_nodes(&self) -> usize {
        self.feature.len()
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) {
        assert!(x.nrows() <= u32::MAX as usize, "too many rows for u32 row ids");
        let labels: Vec<usize> = y.iter().map(|&v| v as usize).collect();
        self.n_classes = labels.iter().max().map_or(1, |m| m + 1);
        self.feature.clear();
        self.threshold.clear();
        self.left.clear();
        self.right.clear();
        self.value.clear();
        // Feature-major copy: each feature's values are contiguous, so reading one feature
        // for a node's rows doesn't jump a whole row per value.
        let xt = x.t().as_standard_layout().into_owned();
        let n = x.nrows();
        with_threads(self.n_threads, || {
            // Sort every feature once. Sorting (value, row) pairs stably keeps equal values
            // in row order, exactly like numpy's argsort(kind="stable").
            let orders: Orders = (0..xt.nrows())
                .into_par_iter()
                .map(|f| {
                    let col = xt.row(f);
                    let mut pairs: Vec<(f64, u32)> = (0..n).map(|i| (col[i], i as u32)).collect();
                    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in features"));
                    pairs.into_iter().map(|p| p.1).collect()
                })
                .collect();
            let mut goes_left = vec![false; n];
            self.build(xt.view(), &labels, orders, &mut goes_left, 0);
        });
    }

    /// `xt` is feature-major: xt[[feature, row]].
    fn build(&mut self, xt: ArrayView2<f64>, y: &[usize], orders: Orders, goes_left: &mut [bool], depth: usize) -> usize {
        let node = self.feature.len();
        let rows = &orders[0]; // every feature's list holds the same rows
        let mut counts = vec![0usize; self.n_classes];
        for &i in rows {
            counts[y[i as usize]] += 1;
        }
        let pure = counts.iter().filter(|&&c| c > 0).count() == 1;
        self.feature.push(LEAF);
        self.threshold.push(0.0);
        self.left.push(LEAF);
        self.right.push(LEAF);
        self.value.push(counts.clone());

        if depth >= self.max_depth || rows.len() < self.min_samples_split || pure {
            return node;
        }
        let Some((f, t)) = best_split(xt, y, &orders, &counts) else {
            return node;
        };
        // Mark which rows go left, then split every feature's sorted list by that mark.
        // `partition` keeps order, so both children stay sorted.
        let col = xt.row(f);
        for &i in &orders[0] {
            goes_left[i as usize] = col[i as usize] <= t;
        }
        let marks: &[bool] = goes_left;
        let work = orders[0].len() * orders.len();
        let split = |o: Vec<u32>| -> (Vec<u32>, Vec<u32>) { o.into_iter().partition(|&i| marks[i as usize]) };
        let (l_orders, r_orders): (Orders, Orders) = if work >= MIN_PARALLEL_WORK && rayon::current_num_threads() > 1 {
            orders.into_par_iter().map(split).unzip()
        } else {
            orders.into_iter().map(split).unzip()
        };
        self.feature[node] = f;
        self.threshold[node] = t;
        let l = self.build(xt, y, l_orders, goes_left, depth + 1);
        let r = self.build(xt, y, r_orders, goes_left, depth + 1);
        self.left[node] = l;
        self.right[node] = r;
        node
    }

    fn predict_row(&self, row: ArrayView1<f64>) -> usize {
        let mut node = 0;
        while self.feature[node] != LEAF {
            node = if row[self.feature[node]] <= self.threshold[node] { self.left[node] } else { self.right[node] };
        }
        let v = &self.value[node];
        // argmax, first index wins on ties (same as numpy)
        (0..v.len()).fold(0, |best, k| if v[k] > v[best] { k } else { best })
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        x.outer_iter().map(|r| self.predict_row(r) as f64).collect()
    }
}

/// Best (score, threshold) for one feature, or score = INF if all its values are equal.
fn feature_best(col: ArrayView1<f64>, order: &[u32], y: &[usize], total: &[usize]) -> (f64, f64) {
    let n = order.len();
    let nf = n as f64;
    let c = total.len();
    let mut left = vec![0f64; c];
    let mut best = (f64::INFINITY, 0usize);
    for i in 0..n - 1 {
        let (a, b) = (order[i] as usize, order[i + 1] as usize);
        left[y[a]] += 1.0;
        if col[a] == col[b] {
            continue;
        }
        let nl = (i + 1) as f64;
        let nr = nf - nl;
        let mut sq_l = 0.0;
        let mut sq_r = 0.0;
        for k in 0..c {
            let r = total[k] as f64 - left[k];
            sq_l += left[k] * left[k];
            sq_r += r * r;
        }
        // Weighted Gini, n_l*gini_l + n_r*gini_r = n - sum(left^2)/n_l - sum(right^2)/n_r.
        // Same formula and order as the NumPy version, so both pick the same split.
        let score = (nf - sq_l / nl - sq_r / nr) / nf;
        if score < best.0 {
            best = (score, i);
        }
    }
    if best.0.is_finite() {
        let i = best.1;
        (best.0, (col[order[i] as usize] + col[order[i + 1] as usize]) / 2.0)
    } else {
        (f64::INFINITY, 0.0)
    }
}

/// Best (feature, threshold) for a node. Features are scored in parallel, then the
/// results are compared in feature order, so the choice is the same on any thread count.
fn best_split(xt: ArrayView2<f64>, y: &[usize], orders: &Orders, total: &[usize]) -> Option<(usize, f64)> {
    let eval = |f: usize| feature_best(xt.row(f), &orders[f], y, total);
    let work = orders[0].len() * orders.len();
    let per_feature: Vec<(f64, f64)> = if work >= MIN_PARALLEL_WORK && rayon::current_num_threads() > 1 {
        (0..orders.len()).into_par_iter().map(eval).collect()
    } else {
        (0..orders.len()).map(eval).collect()
    };
    let mut best: (f64, Option<(usize, f64)>) = (f64::INFINITY, None);
    for (f, &(score, t)) in per_feature.iter().enumerate() {
        if score < best.0 - 1e-12 {
            best = (score, Some((f, t)));
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn learns_xor_with_depth_two() {
        let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        let y = array![0.0, 1.0, 1.0, 0.0];
        let mut t = DecisionTree::new(2, 2);
        t.fit(x.view(), y.view());
        assert_eq!(t.predict(x.view()), y);
    }

    #[test]
    fn same_tree_on_one_and_all_threads() {
        let x = Array2::from_shape_fn((5000, 8), |(i, j)| ((i * 31 + j * 17) % 97) as f64 / 7.0);
        let y: Array1<f64> = (0..5000).map(|i| ((i * 13) % 3) as f64).collect();
        let mut a = DecisionTree::new(6, 2).with_threads(1);
        let mut b = DecisionTree::new(6, 2).with_threads(0);
        a.fit(x.view(), y.view());
        b.fit(x.view(), y.view());
        assert_eq!(a.feature, b.feature);
        assert_eq!(a.threshold, b.threshold);
        assert_eq!(a.value, b.value);
    }

    #[test]
    fn depth_zero_is_majority_class() {
        let x = array![[0.0], [1.0], [2.0]];
        let y = array![1.0, 1.0, 0.0];
        let mut t = DecisionTree::new(0, 2);
        t.fit(x.view(), y.view());
        assert_eq!(t.n_nodes(), 1);
        assert_eq!(t.predict(x.view()), array![1.0, 1.0, 1.0]);
    }
}
