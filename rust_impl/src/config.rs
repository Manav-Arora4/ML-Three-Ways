//! Reads the shared config.yaml (same file the Python code uses).
use std::path::{Path, PathBuf};

use serde_yaml::Value;

pub struct Config {
    pub root: PathBuf,
    yaml: Value,
}

impl Config {
    /// `root` is the repo folder that contains config.yaml.
    pub fn load(root: &Path) -> Result<Self, String> {
        let path = root.join("config.yaml");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let yaml = serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self { root: root.to_path_buf(), yaml })
    }

    /// Look for config.yaml in `start` and its parents.
    pub fn find(start: &Path) -> Result<Self, String> {
        let mut dir = Some(start);
        while let Some(d) = dir {
            if d.join("config.yaml").exists() {
                return Self::load(d);
            }
            dir = d.parent();
        }
        Err(format!("config.yaml not found above {}", start.display()))
    }

    pub fn get(&self, path: &[&str]) -> Option<&Value> {
        path.iter().try_fold(&self.yaml, |v, k| v.get(*k))
    }

    pub fn f64(&self, path: &[&str]) -> f64 {
        self.get(path).and_then(Value::as_f64).unwrap_or_else(|| panic!("config: missing number {path:?}"))
    }

    /// A true/false setting, or `default` if it's missing.
    pub fn bool_or(&self, path: &[&str], default: bool) -> bool {
        self.get(path).and_then(Value::as_bool).unwrap_or(default)
    }

    pub fn usize(&self, path: &[&str]) -> usize {
        self.get(path).and_then(Value::as_u64).unwrap_or_else(|| panic!("config: missing integer {path:?}")) as usize
    }

    pub fn usize_list(&self, path: &[&str]) -> Vec<usize> {
        self.get(path)
            .and_then(Value::as_sequence)
            .unwrap_or_else(|| panic!("config: missing list {path:?}"))
            .iter()
            .map(|v| v.as_u64().expect("integer list") as usize)
            .collect()
    }

    pub fn str_list(&self, path: &[&str]) -> Vec<String> {
        self.get(path)
            .and_then(Value::as_sequence)
            .unwrap_or_else(|| panic!("config: missing list {path:?}"))
            .iter()
            .map(|v| v.as_str().expect("string list").to_string())
            .collect()
    }

    pub fn string(&self, path: &[&str]) -> String {
        self.get(path).and_then(Value::as_str).unwrap_or_else(|| panic!("config: missing string {path:?}")).to_string()
    }

    pub fn data_dir(&self) -> PathBuf {
        self.root.join(self.string(&["data_dir"]))
    }

    /// Feature divisor for a dataset (digits are stored as ints 0..16, etc.).
    pub fn scale(&self, dataset: &str) -> f64 {
        self.get(&["datasets", dataset, "scale"]).and_then(Value::as_f64).unwrap_or(1.0)
    }
}
