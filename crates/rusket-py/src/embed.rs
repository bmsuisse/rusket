use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::embed::{
    AnnIndex as CoreAnnIndex, DistanceMetric, EmbeddingAligner, EmbeddingAlignerModel,
    IncrementalPca as CoreIncrementalPca, PacmapConfig, Pca, PcaResult, PcaSolver,
    blend_embeddings as core_blend_embeddings, nn_descent_build as core_nn_descent, pacmap_fit as core_pacmap_fit,
};
use rusket::math::fusion::rrf_fuse as core_rrf_fuse;
use rusket::math::mips::{
    l2_normalize_rows as core_l2_normalize_rows, mips_to_cosine_items as core_mips_to_cosine_items,
    mips_to_cosine_queries as core_mips_to_cosine_queries,
};

use crate::errors::{IntoPyResult, reshape2, slice1, slice2};

#[pyfunction]
#[pyo3(signature = (data, n_components, svd_solver="auto", n_iter=4, seed=42))]
#[allow(clippy::type_complexity)]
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
    let [n_samples, n_features] = [data.shape()[0], data.shape()[1]];
    let raw = slice2(&data, "data")?;
    let solver = match svd_solver {
        "auto" => PcaSolver::Auto,
        "exact" | "full" => PcaSolver::Exact,
        "randomized" => PcaSolver::Randomized,
        "covariance" => PcaSolver::Covariance,
        other => return Err(PyValueError::new_err(format!("unknown PCA solver '{other}'"))),
    };
    let fitted = py
        .detach(|| {
            Pca::new(n_components)
                .solver(solver)
                .n_iter(n_iter)
                .seed(seed)
                .fit(raw, n_samples, n_features)
        })
        .into_py_result()?;
    let k = fitted.singular_values.len();
    Ok((
        reshape2(py, fitted.components, k, n_features)?,
        fitted.explained_variance.into_pyarray(py),
        fitted.explained_variance_ratio.into_pyarray(py),
        fitted.singular_values.into_pyarray(py),
        fitted.mean.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn pca_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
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
    let x = slice2(&data, "data")?;
    let c = slice2(&components, "components")?;
    let m = slice1(&mean, "mean")?;
    let state = PcaResult {
        components: c.to_vec(),
        explained_variance: vec![0.0; k],
        explained_variance_ratio: vec![0.0; k],
        singular_values: vec![0.0; k],
        mean: m.to_vec(),
        n_samples,
        n_components: k,
        n_features,
        total_variance: 0.0,
    };
    let projected = py
        .detach(|| Pca::transform(x, n_samples, n_features, &state))
        .into_py_result()?;
    reshape2(py, projected, n_samples, k)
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
    let raw = slice2(&data, "data")?;
    let graph = py
        .detach(|| core_nn_descent(raw, n, d, k, max_iters, delta, n_candidates, seed))
        .into_py_result()?;
    Ok((reshape2(py, graph.indices, n, k)?, reshape2(py, graph.distances, n, k)?))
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
    let raw = slice2(&data, "data")?;
    let cfg = PacmapConfig {
        n_components,
        n_neighbors,
        mn_ratio,
        fp_ratio,
        num_iters,
        lr,
        seed,
    };
    let coords = py.detach(|| core_pacmap_fit(raw, n, d, &cfg, None)).into_py_result()?;
    let out_d = coords.len() / n.max(1);
    reshape2(py, coords, n, out_d)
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
        let raw = slice2(&data, "data")?;
        let dist_metric = match metric {
            "euclidean" | "l2" => DistanceMetric::Euclidean,
            "cosine" => DistanceMetric::Cosine,
            "ip" | "inner_product" | "dot" => DistanceMetric::InnerProduct,
            other => return Err(PyValueError::new_err(format!("unknown distance metric '{other}'"))),
        };
        let inner = py
            .detach(|| CoreAnnIndex::build(raw, n, d, n_trees, leaf_size, dist_metric, seed))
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
        let n_q = queries.shape()[0];
        let q = slice2(&queries, "queries")?;
        let (ids, dists) = py
            .detach(|| self.inner.kneighbors(q, n_q, n_neighbors, search_k))
            .into_py_result()?;
        Ok((
            reshape2(py, ids, n_q, n_neighbors)?,
            reshape2(py, dists, n_q, n_neighbors)?,
        ))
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
        Ok(Self {
            inner: CoreIncrementalPca::new(n_components, n_features).into_py_result()?,
        })
    }

    pub fn partial_fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let (n, d) = (data.shape()[0], data.shape()[1]);
        let raw = slice2(&data, "data")?;
        py.detach(|| self.inner.partial_fit(raw, n, d)).into_py_result()
    }

    pub fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n, d) = (data.shape()[0], data.shape()[1]);
        let raw = slice2(&data, "data")?;
        let out = py.detach(|| self.inner.transform(raw, n, d)).into_py_result()?;
        reshape2(py, out, n, self.inner.n_components())
    }

    #[getter]
    pub fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        reshape2(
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

#[pyclass(name = "EmbeddingAlignerModel", module = "rusket._rusket")]
pub struct PyEmbeddingAlignerModel {
    inner: EmbeddingAlignerModel,
}

#[pymethods]
impl PyEmbeddingAlignerModel {
    pub fn transform<'py>(
        &self,
        py: Python<'py>,
        semantic_embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n_samples, d_in) = (semantic_embeddings.shape()[0], semantic_embeddings.shape()[1]);
        if d_in != self.inner.d_in() {
            return Err(PyValueError::new_err(format!(
                "semantic_embeddings dim ({d_in}) != model semantic_dim ({})",
                self.inner.d_in()
            )));
        }
        let sem = slice2(&semantic_embeddings, "semantic_embeddings")?;
        let projected = py.detach(|| self.inner.transform(sem, n_samples)).into_py_result()?;
        reshape2(py, projected, n_samples, self.inner.d_out())
    }

    #[pyo3(signature = (observed_factors, semantic_embeddings, interaction_counts, prior_strength=10.0))]
    pub fn blend<'py>(
        &self,
        py: Python<'py>,
        observed_factors: PyReadonlyArray2<'py, f32>,
        semantic_embeddings: PyReadonlyArray2<'py, f32>,
        interaction_counts: PyReadonlyArray1<'py, f32>,
        prior_strength: f32,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n_items, cf_dim) = (observed_factors.shape()[0], observed_factors.shape()[1]);
        let (n_sem, sem_dim) = (semantic_embeddings.shape()[0], semantic_embeddings.shape()[1]);
        if n_items != n_sem {
            return Err(PyValueError::new_err(format!(
                "observed_factors rows ({n_items}) != semantic_embeddings rows ({n_sem})"
            )));
        }
        if interaction_counts.shape()[0] != n_items {
            return Err(PyValueError::new_err(format!(
                "interaction_counts length ({}) != observed_factors rows ({n_items})",
                interaction_counts.shape()[0]
            )));
        }
        if sem_dim != self.inner.d_in() {
            return Err(PyValueError::new_err(format!(
                "semantic_embeddings dim ({sem_dim}) != model semantic_dim ({})",
                self.inner.d_in()
            )));
        }
        if cf_dim != self.inner.d_out() {
            return Err(PyValueError::new_err(format!(
                "observed_factors dim ({cf_dim}) != model cf_dim ({})",
                self.inner.d_out()
            )));
        }
        let obs = slice2(&observed_factors, "observed_factors")?;
        let sem = slice2(&semantic_embeddings, "semantic_embeddings")?;
        let counts = slice1(&interaction_counts, "interaction_counts")?;
        let blended = py
            .detach(|| {
                let proj = self.inner.transform(sem, n_items)?;
                core_blend_embeddings(&proj, obs, n_items, cf_dim, counts, prior_strength)
            })
            .into_py_result()?;
        reshape2(py, blended, n_items, cf_dim)
    }

    #[getter]
    pub fn semantic_dim(&self) -> usize {
        self.inner.d_in()
    }

    #[getter]
    pub fn cf_dim(&self) -> usize {
        self.inner.d_out()
    }

    #[getter]
    pub fn regularization(&self) -> f64 {
        self.inner.regularization()
    }

    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept()
    }

    #[getter]
    pub fn n_effective(&self) -> usize {
        self.inner.n_effective()
    }

    #[getter]
    pub fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        reshape2(py, self.inner.weights().to_vec(), self.inner.d_in(), self.inner.d_out())
    }

    #[getter]
    pub fn bias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.bias().to_vec().into_pyarray(py)
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to encode EmbeddingAlignerModel: {e}")))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to decode EmbeddingAlignerModel: {e}")))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to encode EmbeddingAlignerModel: {e}")))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to decode EmbeddingAlignerModel: {e}")))?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to decode EmbeddingAlignerModel: {e}")))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let loader = py.get_type::<Self>().getattr("_from_bytes")?.unbind();
        Ok((loader, (self.__getstate__(py)?,)))
    }
}

#[pyfunction]
#[pyo3(signature = (
    semantic_embeddings,
    cf_factors,
    weights=None,
    regularization=1.0,
    fit_intercept=true,
    normalize_weights=true,
))]
pub fn align_embeddings_fit(
    py: Python<'_>,
    semantic_embeddings: PyReadonlyArray2<'_, f32>,
    cf_factors: PyReadonlyArray2<'_, f32>,
    weights: Option<PyReadonlyArray1<'_, f32>>,
    regularization: f64,
    fit_intercept: bool,
    normalize_weights: bool,
) -> PyResult<PyEmbeddingAlignerModel> {
    let (n_samples, d_in) = (semantic_embeddings.shape()[0], semantic_embeddings.shape()[1]);
    let (n_cf, d_out) = (cf_factors.shape()[0], cf_factors.shape()[1]);
    if n_samples != n_cf {
        return Err(PyValueError::new_err(format!(
            "semantic_embeddings rows ({n_samples}) != cf_factors rows ({n_cf})"
        )));
    }
    let sem = slice2(&semantic_embeddings, "semantic_embeddings")?;
    let cf = slice2(&cf_factors, "cf_factors")?;
    let w = weights.as_ref().map(|a| slice1(a, "weights")).transpose()?;
    let inner = py
        .detach(|| {
            EmbeddingAligner::new()
                .regularization(regularization)
                .fit_intercept(fit_intercept)
                .normalize_weights(normalize_weights)
                .fit(sem, cf, n_samples, d_in, d_out, w)
        })
        .into_py_result()?;
    Ok(PyEmbeddingAlignerModel { inner })
}

#[pyfunction]
#[pyo3(signature = (observed_factors, aligned_factors, interaction_counts, prior_strength=10.0))]
pub fn blend_embeddings<'py>(
    py: Python<'py>,
    observed_factors: PyReadonlyArray2<'py, f32>,
    aligned_factors: PyReadonlyArray2<'py, f32>,
    interaction_counts: PyReadonlyArray1<'py, f32>,
    prior_strength: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n_items, dim) = (observed_factors.shape()[0], observed_factors.shape()[1]);
    if aligned_factors.shape() != [n_items, dim] {
        return Err(PyValueError::new_err(format!(
            "aligned_factors shape {:?} != observed_factors shape [{n_items}, {dim}]",
            aligned_factors.shape()
        )));
    }
    if interaction_counts.shape()[0] != n_items {
        return Err(PyValueError::new_err(format!(
            "interaction_counts length ({}) != observed_factors rows ({n_items})",
            interaction_counts.shape()[0]
        )));
    }
    let obs = slice2(&observed_factors, "observed_factors")?;
    let aligned = slice2(&aligned_factors, "aligned_factors")?;
    let counts = slice1(&interaction_counts, "interaction_counts")?;
    let blended = py
        .detach(|| core_blend_embeddings(aligned, obs, n_items, dim, counts, prior_strength))
        .into_py_result()?;
    reshape2(py, blended, n_items, dim)
}

#[pyfunction]
#[pyo3(signature = (item_factors, item_biases=None, max_norm=None, headroom=1.05))]
pub fn mips_to_cosine_items<'py>(
    py: Python<'py>,
    item_factors: PyReadonlyArray2<'py, f32>,
    item_biases: Option<PyReadonlyArray1<'py, f32>>,
    max_norm: Option<f32>,
    headroom: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, f32)> {
    let (n_items, dim) = (item_factors.shape()[0], item_factors.shape()[1]);
    let fac = slice2(&item_factors, "item_factors")?;
    let biases = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let (out, max_n, out_dim) = py
        .detach(|| core_mips_to_cosine_items(fac, n_items, dim, biases, max_norm, headroom))
        .into_py_result()?;
    Ok((reshape2(py, out, n_items, out_dim)?, max_n))
}

#[pyfunction]
#[pyo3(signature = (user_factors, has_bias=false))]
pub fn mips_to_cosine_queries<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray2<'py, f32>,
    has_bias: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n_users, dim) = (user_factors.shape()[0], user_factors.shape()[1]);
    let users = slice2(&user_factors, "user_factors")?;
    let (out, out_dim) = py
        .detach(|| core_mips_to_cosine_queries(users, n_users, dim, has_bias))
        .into_py_result()?;
    reshape2(py, out, n_users, out_dim)
}

#[pyfunction]
pub fn l2_normalize_rows<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n_rows, dim) = (matrix.shape()[0], matrix.shape()[1]);
    let raw = slice2(&matrix, "matrix")?;
    let out = py
        .detach(|| core_l2_normalize_rows(raw, n_rows, dim))
        .into_py_result()?;
    reshape2(py, out, n_rows, dim)
}

#[pyfunction]
#[pyo3(signature = (rankings, weights=None, rrf_k=60.0, top_n=10))]
pub fn rrf_fuse<'py>(
    py: Python<'py>,
    rankings: Vec<Vec<i32>>,
    weights: Option<Vec<f32>>,
    rrf_k: f32,
    top_n: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (ids, scores) = py
        .detach(|| {
            let slices: Vec<&[i32]> = rankings.iter().map(Vec::as_slice).collect();
            core_rrf_fuse(&slices, weights.as_deref(), rrf_k, top_n)
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
