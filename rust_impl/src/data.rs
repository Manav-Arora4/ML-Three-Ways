//! Reads the shared CSVs written by `python -m common.prepare_data`.
use std::path::Path;

use ndarray::{Array1, Array2};

use crate::config::Config;

pub struct Dataset {
    pub x_train: Array2<f64>,
    pub y_train: Array1<f64>,
    pub x_test: Array2<f64>,
    pub y_test: Array1<f64>,
}

/// Plain numeric CSV -> matrix.
pub fn read_matrix(path: &Path, has_header: bool) -> Result<Array2<f64>, String> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(has_header)
        .from_path(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut values = Vec::new();
    let mut n_cols = 0;
    let mut n_rows = 0;
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("{}: {e}", path.display()))?;
        if n_rows == 0 {
            n_cols = rec.len();
        }
        for field in rec.iter() {
            values.push(field.trim().parse::<f64>().map_err(|e| format!("{}: {e}", path.display()))?);
        }
        n_rows += 1;
    }
    Array2::from_shape_vec((n_rows, n_cols), values).map_err(|e| format!("{}: {e}", path.display()))
}

/// CSV with header, last column = target.
pub fn read_xy(path: &Path, scale: f64) -> Result<(Array2<f64>, Array1<f64>), String> {
    let m = read_matrix(path, true)?;
    let d = m.ncols() - 1;
    let x = m.slice(ndarray::s![.., ..d]).mapv(|v| v / scale);
    let y = m.column(d).to_owned();
    Ok((x, y))
}

pub fn load_dataset(cfg: &Config, name: &str) -> Result<Dataset, String> {
    let dir = cfg.data_dir();
    let scale = cfg.scale(name);
    let (x_train, y_train) = read_xy(&dir.join(format!("{name}_train.csv")), scale)?;
    let (x_test, y_test) = read_xy(&dir.join(format!("{name}_test.csv")), scale)?;
    Ok(Dataset { x_train, y_train, x_test, y_test })
}

pub fn load_kmeans_init(cfg: &Config, name: &str) -> Result<Array2<f64>, String> {
    read_matrix(&cfg.data_dir().join(format!("{name}_init_centers.csv")), false)
}

/// Saved start weights for the neural network: W_i is (fan_in, fan_out), b_i is (fan_out).
pub fn load_nn_init(cfg: &Config, name: &str, sizes: &[usize]) -> Option<(Vec<Array2<f64>>, Vec<Array1<f64>>)> {
    let dir = cfg.data_dir().join("nn_init");
    let mut ws = vec![];
    let mut bs = vec![];
    for (i, pair) in sizes.windows(2).enumerate() {
        let w = read_matrix(&dir.join(format!("{name}_W{i}.csv")), false).ok()?;
        let b = read_matrix(&dir.join(format!("{name}_b{i}.csv")), false).ok()?;
        let b = Array1::from_iter(b.iter().copied());
        if w.dim() != (pair[0], pair[1]) || b.len() != pair[1] {
            return None;
        }
        ws.push(w);
        bs.push(b);
    }
    Some((ws, bs))
}
