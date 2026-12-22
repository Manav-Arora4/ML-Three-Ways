//! ml_rust: five ML models in Rust, plus PyO3 bindings (feature "python").
pub mod config;
pub mod data;
pub mod decision_tree;
pub mod kmeans;
pub mod linear_regression;
pub mod logistic_regression;
pub mod neural_network;
pub mod parallel;

#[cfg(feature = "python")]
mod python {
    //! Python bindings: `import ml_rust`. NumPy arrays in, NumPy arrays out.
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::prelude::*;

    use crate::{decision_tree, kmeans, linear_regression, logistic_regression, neural_network};

    /// The week-1 "hello world": proves the build + import works.
    #[pyfunction]
    fn hello() -> &'static str {
        "hello from Rust"
    }

    /// Number of threads rayon uses when n_threads=0.
    #[pyfunction]
    fn available_threads() -> usize {
        rayon::current_num_threads()
    }

    #[pyclass(name = "LinearRegression")]
    struct PyLinearRegression {
        inner: linear_regression::LinearRegression,
    }

    #[pymethods]
    impl PyLinearRegression {
        #[new]
        #[pyo3(signature = (learning_rate=0.1, epochs=1000, n_threads=0, track_loss=true))]
        fn new(learning_rate: f64, epochs: usize, n_threads: usize, track_loss: bool) -> Self {
            Self {
                inner: linear_regression::LinearRegression::new(learning_rate, epochs)
                    .with_threads(n_threads)
                    .track_loss(track_loss),
            }
        }
        fn fit(&mut self, x: PyReadonlyArray2<'_, f64>, y: PyReadonlyArray1<'_, f64>) {
            self.inner.fit(x.as_array(), y.as_array());
        }
        fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict(x.as_array()).into_pyarray(py)
        }
        #[getter]
        fn loss_curve(&self) -> Vec<f64> {
            self.inner.loss_curve.clone()
        }
        #[getter]
        fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            self.inner.weights.clone().into_pyarray(py)
        }
        #[getter]
        fn bias(&self) -> f64 {
            self.inner.bias
        }
    }

    #[pyclass(name = "LogisticRegression")]
    struct PyLogisticRegression {
        inner: logistic_regression::LogisticRegression,
    }

    #[pymethods]
    impl PyLogisticRegression {
        #[new]
        #[pyo3(signature = (learning_rate=0.1, epochs=1000, n_threads=0, track_loss=true))]
        fn new(learning_rate: f64, epochs: usize, n_threads: usize, track_loss: bool) -> Self {
            Self {
                inner: logistic_regression::LogisticRegression::new(learning_rate, epochs)
                    .with_threads(n_threads)
                    .track_loss(track_loss),
            }
        }
        fn fit(&mut self, x: PyReadonlyArray2<'_, f64>, y: PyReadonlyArray1<'_, f64>) {
            self.inner.fit(x.as_array(), y.as_array());
        }
        fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict(x.as_array()).into_pyarray(py)
        }
        fn predict_proba<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict_proba(x.as_array()).into_pyarray(py)
        }
        #[getter]
        fn loss_curve(&self) -> Vec<f64> {
            self.inner.loss_curve.clone()
        }
        #[getter]
        fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            self.inner.weights.clone().into_pyarray(py)
        }
    }

    #[pyclass(name = "KMeans")]
    struct PyKMeans {
        inner: kmeans::KMeans,
    }

    #[pymethods]
    impl PyKMeans {
        #[new]
        #[pyo3(signature = (n_clusters=4, max_iter=300, tol=1e-4, n_threads=0, seed=42))]
        fn new(n_clusters: usize, max_iter: usize, tol: f64, n_threads: usize, seed: u64) -> Self {
            let mut inner = kmeans::KMeans::new(n_clusters, max_iter, tol, n_threads);
            inner.seed = seed;
            Self { inner }
        }
        #[pyo3(signature = (x, y=None, init=None))]
        fn fit(
            &mut self,
            x: PyReadonlyArray2<'_, f64>,
            y: Option<PyReadonlyArray1<'_, f64>>,
            init: Option<PyReadonlyArray2<'_, f64>>,
        ) {
            let _ = y; // unsupervised; accepted so fit(X, y) works like the other models
            self.inner.fit(x.as_array(), init.as_ref().map(|a| a.as_array()));
        }
        fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict(x.as_array()).into_pyarray(py)
        }
        #[getter]
        fn inertia(&self) -> f64 {
            self.inner.inertia
        }
        #[getter]
        fn n_iter(&self) -> usize {
            self.inner.n_iter
        }
        #[getter]
        fn cluster_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
            self.inner.centers.clone().into_pyarray(py)
        }
    }

    #[pyclass(name = "DecisionTree")]
    struct PyDecisionTree {
        inner: decision_tree::DecisionTree,
    }

    #[pymethods]
    impl PyDecisionTree {
        #[new]
        #[pyo3(signature = (max_depth=5, min_samples_split=2, n_threads=0))]
        fn new(max_depth: usize, min_samples_split: usize, n_threads: usize) -> Self {
            Self { inner: decision_tree::DecisionTree::new(max_depth, min_samples_split).with_threads(n_threads) }
        }
        fn fit(&mut self, x: PyReadonlyArray2<'_, f64>, y: PyReadonlyArray1<'_, f64>) {
            self.inner.fit(x.as_array(), y.as_array());
        }
        fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict(x.as_array()).into_pyarray(py)
        }
        #[getter]
        fn n_nodes(&self) -> usize {
            self.inner.n_nodes()
        }
    }

    #[pyclass(name = "NeuralNetwork")]
    struct PyNeuralNetwork {
        inner: neural_network::NeuralNetwork,
    }

    #[pymethods]
    impl PyNeuralNetwork {
        #[new]
        #[pyo3(signature = (hidden_layers=vec![64], learning_rate=0.1, epochs=30, batch_size=32, n_threads=0, seed=42))]
        fn new(hidden_layers: Vec<usize>, learning_rate: f64, epochs: usize, batch_size: usize, n_threads: usize, seed: u64) -> Self {
            let mut inner = neural_network::NeuralNetwork::new(hidden_layers, learning_rate, epochs, batch_size, n_threads);
            inner.seed = seed;
            Self { inner }
        }
        /// init: optional (list of weight matrices, list of bias vectors)
        #[pyo3(signature = (x, y, init=None))]
        fn fit(
            &mut self,
            x: PyReadonlyArray2<'_, f64>,
            y: PyReadonlyArray1<'_, f64>,
            init: Option<(Vec<PyReadonlyArray2<'_, f64>>, Vec<PyReadonlyArray1<'_, f64>>)>,
        ) {
            let init = init.map(|(ws, bs)| {
                (
                    ws.iter().map(|w| w.as_array().to_owned()).collect(),
                    bs.iter().map(|b| b.as_array().to_owned()).collect(),
                )
            });
            self.inner.fit(x.as_array(), y.as_array(), init);
        }
        fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray1<f64>> {
            self.inner.predict(x.as_array()).into_pyarray(py)
        }
        fn predict_proba<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray2<f64>> {
            self.inner.predict_proba(x.as_array()).into_pyarray(py)
        }
        #[getter]
        fn loss_curve(&self) -> Vec<f64> {
            self.inner.loss_curve.clone()
        }
    }

    #[pymodule]
    fn ml_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(hello, m)?)?;
        m.add_function(wrap_pyfunction!(available_threads, m)?)?;
        m.add_class::<PyLinearRegression>()?;
        m.add_class::<PyLogisticRegression>()?;
        m.add_class::<PyKMeans>()?;
        m.add_class::<PyDecisionTree>()?;
        m.add_class::<PyNeuralNetwork>()?;
        Ok(())
    }
}
