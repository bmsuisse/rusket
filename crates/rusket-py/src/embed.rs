//! PyO3 bindings for `rusket::embed`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::embed::{
    AnnIndex as CoreAnnIndex, DistanceMetric, IncrementalPca as CoreIncrementalPca, PacmapConfig, Pca, PcaSolver,
    nn_descent_build as core_nn_descent, pacmap_fit as core_pacmap_fit,
};

use crate::errors::{IntoPyResult, slice2};

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (data, n_components, svd_solver="auto", n_iter=4, seed=42))]
pub fn pca_fit<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    n_components: usize,
    svd_solver: &str,
    n_iter: usize,
    seed: u64,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let shape = data.shape();
    let (n_samples, n_features) = (shape[0], shape[1]);
    let s = slice2(&data, "data")?;
    let sol = match svd_solver {
        "auto" => PcaSolver::Auto,
        "exact" | "full" => PcaSolver::Exact,
        "randomized" => PcaSolver::Randomized,
        "covariance" => PcaSolver::Covariance,
        other => return Err(PyValueError::new_err(format!("unknown PCA solver '{other}'"))),
    };
    let res = py
        .detach(|| {
            Pca::new(n_components)
                .solver(sol)
                .n_iter(n_iter)
                .seed(seed)
                .fit(s, n_samples, n_features)
        })
        .into_py_result()?;
    let k = res.singular_values.len();
    Ok((
        mat2(py, res.components, k, n_features)?,
        res.explained_variance.into_pyarray(py),
        res.explained_variance_ratio.into_pyarray(py),
        res.singular_values.into_pyarray(py),
        res.mean.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn pca_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    mean: numpy::PyReadonlyArray1<'py, f32>,
    components: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n_samples, n_features) = (data.shape()[0], data.shape()[1]);
    let k = components.shape()[0];
    if components.shape()[1] != n_features {
        return Err(PyValueError::new_err(format!(
            "components shape {:?} incompatible with n_features={n_features}",
            components.shape()
        )));
    }
    if mean.shape()[0] != n_features {
        return Err(PyValueError::new_err(format!(
            "mean length {} != n_features={n_features}",
            mean.shape()[0]
        )));
    }
    let ds = slice2(&data, "data")?;
    let cs = slice2(&components, "components")?;
    let ms = crate::errors::slice1(&mean, "mean")?;
    let res = rusket::embed::PcaResult {
        components: cs.to_vec(),
        explained_variance: vec![0.0; k],
        explained_variance_ratio: vec![0.0; k],
        singular_values: vec![0.0; k],
        mean: ms.to_vec(),
        n_samples,
        n_components: k,
        n_features,
        total_variance: 0.0,
    };
    let out = py
        .detach(|| Pca::transform(ds, n_samples, n_features, &res))
        .into_py_result()?;
    mat2(py, out, n_samples, k)
}

#[pyfunction]
#[pyo3(signature = (data, k, max_iters=12, delta=0.001, seed=42, n_candidates=50))]
pub fn nn_descent_build<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    k: usize,
    max_iters: usize,
    delta: f32,
    seed: u64,
    n_candidates: usize,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
    let (n, d) = (data.shape()[0], data.shape()[1]);
    let s = slice2(&data, "data")?;
    let res = py
        .detach(|| core_nn_descent(s, n, d, k, max_iters, delta, n_candidates, seed))
        .into_py_result()?;
    let idx = res
        .indices
        .into_pyarray(py)
        .reshape([n, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist = mat2(py, res.distances, n, k)?;
    Ok((idx, dist))
}

#[pyfunction]
#[pyo3(signature = (data, n_components=2, n_neighbors=10, mn_ratio=0.5, fp_ratio=2.0, num_iters=450, lr=1.0, seed=42))]
#[allow(clippy::too_many_arguments)]
pub fn pacmap_fit<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    n_components: usize,
    n_neighbors: usize,
    mn_ratio: f32,
    fp_ratio: f32,
    num_iters: usize,
    lr: f32,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (data.shape()[0], data.shape()[1]);
    let s = slice2(&data, "data")?;
    let cfg = PacmapConfig {
        n_components,
        n_neighbors,
        mn_ratio,
        fp_ratio,
        num_iters,
        lr,
        seed,
    };
    let out = py.detach(|| core_pacmap_fit(s, n, d, &cfg, None)).into_py_result()?;
    let out_d = out.len() / n.max(1);
    mat2(py, out, n, out_d)
}

#[pyclass]
pub struct AnnIndex {
    inner: CoreAnnIndex,
}

#[pymethods]
impl AnnIndex {
    #[new]
    #[pyo3(signature = (data, n_trees=10, leaf_size=16, seed=42, metric="euclidean"))]
    pub fn new(
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        n_trees: usize,
        leaf_size: usize,
        seed: u64,
        metric: &str,
    ) -> PyResult<Self> {
        let (n, d) = (data.shape()[0], data.shape()[1]);
        let s = slice2(&data, "data")?;
        let m = match metric {
            "euclidean" | "l2" => DistanceMetric::Euclidean,
            "cosine" => DistanceMetric::Cosine,
            "ip" | "inner_product" | "dot" => DistanceMetric::InnerProduct,
            other => {
                return Err(PyValueError::new_err(format!("unknown distance metric '{other}'")));
            }
        };
        let inner = py
            .detach(|| CoreAnnIndex::build(s, n, d, n_trees, leaf_size, m, seed))
            .into_py_result()?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (queries, n_neighbors, search_k=None))]
    pub fn kneighbors<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        n_neighbors: usize,
        search_k: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
        let (n_q, _d) = (queries.shape()[0], queries.shape()[1]);
        let q = slice2(&queries, "queries")?;
        let (ids, dists) = py
            .detach(|| self.inner.kneighbors(q, n_q, n_neighbors, search_k))
            .into_py_result()?;
        let ids_arr = ids
            .into_pyarray(py)
            .reshape([n_q, n_neighbors])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dists_arr = mat2(py, dists, n_q, n_neighbors)?;
        Ok((ids_arr, dists_arr))
    }
}

#[pyclass]
pub struct RustIncrementalPCA {
    inner: CoreIncrementalPca,
}

#[pymethods]
impl RustIncrementalPCA {
    #[new]
    pub fn new(n_components: usize, n_features: usize) -> PyResult<Self> {
        let inner = CoreIncrementalPca::new(n_components, n_features).into_py_result()?;
        Ok(Self { inner })
    }

    pub fn partial_fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let (n_samples, n_features) = (data.shape()[0], data.shape()[1]);
        let s = slice2(&data, "data")?;
        py.detach(|| self.inner.partial_fit(s, n_samples, n_features))
            .into_py_result()
    }

    pub fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n_samples, n_features) = (data.shape()[0], data.shape()[1]);
        let s = slice2(&data, "data")?;
        let out = py
            .detach(|| self.inner.transform(s, n_samples, n_features))
            .into_py_result()?;
        mat2(py, out, n_samples, self.inner.n_components())
    }

    #[getter]
    pub fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        mat2(
            py,
            self.inner.components().to_vec(),
            self.inner.n_components(),
            self.inner.n_features(),
        )
    }

    #[getter]
    pub fn singular_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.singular_values().to_vec().into_pyarray(py)
    }

    #[getter]
    pub fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.mean().to_vec().into_pyarray(py)
    }

    #[getter]
    pub fn explained_variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.explained_variance().to_vec().into_pyarray(py)
    }

    #[getter]
    pub fn explained_variance_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.explained_variance_ratio().to_vec().into_pyarray(py)
    }

    #[getter]
    pub fn n_samples_seen(&self) -> usize {
        self.inner.n_samples_seen()
    }
}
