//! CART classification tree with Gini impurity. Mirrors numpy_impl/decision_tree.py:
//! stable sort per feature, thresholds at midpoints, ties go to the first feature.
use ndarray::{Array1, ArrayView1, ArrayView2};

const LEAF: usize = usize::MAX;

pub struct DecisionTree {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub n_classes: usize,
    pub feature: Vec<usize>,
    pub threshold: Vec<f64>,
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub value: Vec<Vec<usize>>,
}

impl DecisionTree {
    pub fn new(max_depth: usize, min_samples_split: usize) -> Self {
        Self {
            max_depth,
            min_samples_split,
            n_classes: 0,
            feature: vec![],
            threshold: vec![],
            left: vec![],
            right: vec![],
            value: vec![],
        }
    }

    pub fn n_nodes(&self) -> usize {
        self.feature.len()
    }

    pub fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) {
        let labels: Vec<usize> = y.iter().map(|&v| v as usize).collect();
        self.n_classes = labels.iter().max().map_or(1, |m| m + 1);
        self.feature.clear();
        self.threshold.clear();
        self.left.clear();
        self.right.clear();
        self.value.clear();
        // Feature-major copy (one contiguous row per feature): the split search reads one
        // feature for many rows, which in the row-major input jumps a whole row per value.
        // The flame graph showed that gather, not the sort, dominating fit.
        let xt = x.t().as_standard_layout().into_owned();
        self.build(xt.view(), &labels, (0..x.nrows()).collect(), 0);
    }

    /// `xt` is feature-major: xt[[feature, row]].
    fn build(&mut self, xt: ArrayView2<f64>, y: &[usize], idx: Vec<usize>, depth: usize) -> usize {
        let node = self.feature.len();
        let mut counts = vec![0usize; self.n_classes];
        for &i in &idx {
            counts[y[i]] += 1;
        }
        let pure = counts.iter().filter(|&&c| c > 0).count() == 1;
        self.feature.push(LEAF);
        self.threshold.push(0.0);
        self.left.push(LEAF);
        self.right.push(LEAF);
        self.value.push(counts.clone());

        if depth >= self.max_depth || idx.len() < self.min_samples_split || pure {
            return node;
        }
        let Some((f, t)) = self.best_split(xt, y, &idx, &counts) else {
            return node;
        };
        let (l_idx, r_idx): (Vec<usize>, Vec<usize>) = idx.into_iter().partition(|&i| xt[[f, i]] <= t);
        self.feature[node] = f;
        self.threshold[node] = t;
        let l = self.build(xt, y, l_idx, depth + 1);
        let r = self.build(xt, y, r_idx, depth + 1);
        self.left[node] = l;
        self.right[node] = r;
        node
    }

    fn best_split(&self, xt: ArrayView2<f64>, y: &[usize], idx: &[usize], total: &[usize]) -> Option<(usize, f64)> {
        let n = idx.len();
        let nf = n as f64;
        let c = self.n_classes;
        let mut best: (f64, Option<(usize, f64)>) = (f64::INFINITY, None);
        // (value, row) pairs: sorting contiguous pairs is far more cache-friendly than
        // sorting row indices by looking up x[[row, f]] on every comparison.
        let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);
        let mut left = vec![0f64; c];
        for f in 0..xt.nrows() {
            order.clear();
            let col = xt.row(f);
            order.extend(idx.iter().map(|&i| (col[i], i)));
            order.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("NaN in features")); // stable, like numpy
            left.iter_mut().for_each(|v| *v = 0.0);
            let mut feat_best = (f64::INFINITY, 0usize);
            for i in 0..n - 1 {
                left[y[order[i].1]] += 1.0;
                if order[i].0 == order[i + 1].0 {
                    continue;
                }
                let nl = (i + 1) as f64;
                let nr = nf - nl;
                let mut sl = 0.0;
                let mut sr = 0.0;
                for k in 0..c {
                    let pl = left[k] / nl;
                    let pr = (total[k] as f64 - left[k]) / nr;
                    sl += pl * pl;
                    sr += pr * pr;
                }
                let score = (nl * (1.0 - sl) + nr * (1.0 - sr)) / nf;
                if score < feat_best.0 {
                    feat_best = (score, i);
                }
            }
            if feat_best.0 < best.0 - 1e-12 {
                let i = feat_best.1;
                let t = (order[i].0 + order[i + 1].0) / 2.0;
                best = (feat_best.0, Some((f, t)));
            }
        }
        best.1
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn learns_xor_with_depth_two() {
        let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        let y = array![0.0, 1.0, 1.0, 0.0];
        let mut t = DecisionTree::new(2, 2);
        t.fit(x.view(), y.view());
        assert_eq!(t.predict(x.view()), y);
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
