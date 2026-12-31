//! PyO3 bindings for `rusket::embed`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::embed::{
    AnnIndex as CoreAnnIndex, DistanceMetric, EmbeddingAligner, EmbeddingAlignerModel,
    IncrementalPca as CoreIncrementalPca, PacmapConfig, Pca, PcaSolver, blend_embeddings as core_blend_embeddings,
    nn_descent_build as core_nn_descent, pacmap_fit as core_pacmap_fit,
};
use rusket::math::fusion::rrf_fuse as core_rrf_fuse;
use rusket::math::mips::{
    l2_normalize_rows as core_l2_normalize_rows, mips_to_cosine_items as core_mips_to_cosine_items,
    mips_to_cosine_queries as core_mips_to_cosine_queries,
};

use crate::errors::{IntoPyResult, slice1, slice2};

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

/// Fitted closed-form weighted ridge embedding alignment model kept resident in Rust.
#[pyclass(name = "EmbeddingAlignerModel", module = "rusket._rusket")]
pub struct PyEmbeddingAlignerModel {
    inner: EmbeddingAlignerModel,
}

#[pymethods]
impl PyEmbeddingAlignerModel {
    /// Project `semantic_embeddings` `(n_samples, semantic_dim)` into CF space `(n_samples, cf_dim)`.
    pub fn transform<'py>(
        &self,
        py: Python<'py>,
        semantic_embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n_samples, d_in) = (semantic_embeddings.shape()[0], semantic_embeddings.shape()[1]);
        if d_in != self.inner.d_in() {
            return Err(PyValueError::new_err(format!(
                "semantic_embeddings dim ({d_in}) must match model semantic_dim ({})",
                self.inner.d_in()
            )));
        }
        let data = slice2(&semantic_embeddings, "semantic_embeddings")?;
        let out = py.detach(|| self.inner.transform(data, n_samples)).into_py_result()?;
        mat2(py, out, n_samples, self.inner.d_out())
    }

    /// Project `semantic_embeddings` and blend with `observed_factors` using empirical-Bayes shrinkage.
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
        let n_counts = interaction_counts.shape()[0];
        if n_items != n_sem {
            return Err(PyValueError::new_err(format!(
                "observed_factors rows ({n_items}) must match semantic_embeddings rows ({n_sem})"
            )));
        }
        if n_counts != n_items {
            return Err(PyValueError::new_err(format!(
                "interaction_counts length ({n_counts}) must match observed_factors rows ({n_items})"
            )));
        }
        if sem_dim != self.inner.d_in() {
            return Err(PyValueError::new_err(format!(
                "semantic_embeddings dim ({sem_dim}) must match model semantic_dim ({})",
                self.inner.d_in()
            )));
        }
        if cf_dim != self.inner.d_out() {
            return Err(PyValueError::new_err(format!(
                "observed_factors dim ({cf_dim}) must match model cf_dim ({})",
                self.inner.d_out()
            )));
        }
        let obs = slice2(&observed_factors, "observed_factors")?;
        let sem = slice2(&semantic_embeddings, "semantic_embeddings")?;
        let counts = slice1(&interaction_counts, "interaction_counts")?;
        let out = py
            .detach(|| {
                let projected = self.inner.transform(sem, n_items)?;
                core_blend_embeddings(&projected, obs, n_items, cf_dim, counts, prior_strength)
            })
            .into_py_result()?;
        mat2(py, out, n_items, cf_dim)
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
        mat2(py, self.inner.weights().to_vec(), self.inner.d_in(), self.inner.d_out())
    }

    #[getter]
    pub fn bias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.bias().to_vec().into_pyarray(py)
    }

    /// Serialize model state to a UTF-8 JSON string.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize EmbeddingAlignerModel: {e}")))
    }

    /// Deserialize model state from a JSON string.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: EmbeddingAlignerModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize EmbeddingAlignerModel: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize EmbeddingAlignerModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize EmbeddingAlignerModel: {e}")))?;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: EmbeddingAlignerModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize EmbeddingAlignerModel: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle reduction hook.
    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let loader = cls.getattr("_from_bytes")?.unbind();
        let state = self.__getstate__(py)?;
        Ok((loader, (state,)))
    }
}

/// Fit a closed-form weighted ridge projection from `semantic_embeddings` to `cf_factors`.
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
            "semantic_embeddings rows ({n_samples}) must match cf_factors rows ({n_cf})"
        )));
    }
    let sem = slice2(&semantic_embeddings, "semantic_embeddings")?;
    let cf = slice2(&cf_factors, "cf_factors")?;
    let w_slice = weights.as_ref().map(|w| slice1(w, "weights")).transpose()?;
    let inner = py
        .detach(|| {
            EmbeddingAligner::new()
                .regularization(regularization)
                .fit_intercept(fit_intercept)
                .normalize_weights(normalize_weights)
                .fit(sem, cf, n_samples, d_in, d_out, w_slice)
        })
        .into_py_result()?;
    Ok(PyEmbeddingAlignerModel { inner })
}

/// Blend `observed_factors` with pre-aligned `aligned_factors` via empirical-Bayes shrinkage.
///
/// Zero-count rows copy `aligned_factors` directly without reading `observed_factors`
/// (safe when missing observed rows contain `NaN`/`Inf`).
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
            "aligned_factors shape {:?} must match observed_factors shape [{n_items}, {dim}]",
            aligned_factors.shape()
        )));
    }
    if interaction_counts.shape()[0] != n_items {
        return Err(PyValueError::new_err(format!(
            "interaction_counts length ({}) must match observed_factors rows ({n_items})",
            interaction_counts.shape()[0]
        )));
    }
    let obs = slice2(&observed_factors, "observed_factors")?;
    let aligned = slice2(&aligned_factors, "aligned_factors")?;
    let counts = slice1(&interaction_counts, "interaction_counts")?;
    let out = py
        .detach(|| core_blend_embeddings(aligned, obs, n_items, dim, counts, prior_strength))
        .into_py_result()?;
    mat2(py, out, n_items, dim)
}

/// Transform item factor vectors `(n_items, dim)` into MIPS-to-Cosine space.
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
    let factors = slice2(&item_factors, "item_factors")?;
    let biases = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let (out, m_norm, out_dim) = py
        .detach(|| core_mips_to_cosine_items(factors, n_items, dim, biases, max_norm, headroom))
        .into_py_result()?;
    Ok((mat2(py, out, n_items, out_dim)?, m_norm))
}

/// Transform user factor vectors `(n_users, dim)` into MIPS-to-Cosine query space.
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
    mat2(py, out, n_users, out_dim)
}

/// L2-normalize each row of a 2-D float32 matrix (zero rows remain zero).
#[pyfunction]
pub fn l2_normalize_rows<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n_rows, dim) = (matrix.shape()[0], matrix.shape()[1]);
    let data = slice2(&matrix, "matrix")?;
    let out = py
        .detach(|| core_l2_normalize_rows(data, n_rows, dim))
        .into_py_result()?;
    mat2(py, out, n_rows, dim)
}

/// Combine multiple ranked item lists via weighted Reciprocal Rank Fusion (RRF).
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
            let refs: Vec<&[i32]> = rankings.iter().map(Vec::as_slice).collect();
            core_rrf_fuse(&refs, weights.as_deref(), rrf_k, top_n)
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
