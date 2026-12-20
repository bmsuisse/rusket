//! PyO3 bindings for `CoVisitation`, `LightFM`, and `RQ-KMeans` / `PRQ-KMeans`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::data::CsrView;
use rusket::embed::{RqKMeans, RqKMeansModel};
use rusket::recommend::{CoVisitation, CoVisitationModel, LightFm, LightFmLoss, TimeDecay};

use crate::errors::{IntoPyResult, slice1, slice2};

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn mat2_i32<'py>(py: Python<'py>, data: Vec<i32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<i32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn pack_pairs<'py>(
    py: Python<'py>,
    batch: Vec<(Vec<i32>, Vec<f32>)>,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let n = batch.len();
    let mut ids = vec![-1i32; n * k];
    let mut scores = vec![f32::NEG_INFINITY; n * k];
    for (r, (row_ids, row_sc)) in batch.into_iter().enumerate() {
        for (c, (id, s)) in row_ids.into_iter().zip(row_sc).take(k).enumerate() {
            ids[r * k + c] = id;
            scores[r * k + c] = s;
        }
    }
    let id_arr = mat2_i32(py, ids, n, k)?;
    let sc_arr = mat2(py, scores, n, k)?;
    Ok((id_arr, sc_arr))
}

// ── CoVisitation ─────────────────────────────────────────────────────────────

/// Fitted pure-Rust sparse top-K Co-Visitation recommender kept resident in Rust.
#[pyclass(name = "CoVisitationModel", module = "rusket._rusket")]
pub struct PyCoVisitationModel {
    inner: CoVisitationModel,
}

#[pymethods]
impl PyCoVisitationModel {
    /// Recommend top-`k` item IDs and scores for a single history (with optional times/events).
    #[pyo3(signature = (history_items, k, history_times = None, history_events = None, exclude_seen = true))]
    pub fn recommend_items<'py>(
        &self,
        py: Python<'py>,
        history_items: Vec<usize>,
        k: usize,
        history_times: Option<Vec<f64>>,
        history_events: Option<Vec<u8>>,
        exclude_seen: bool,
    ) -> (Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>) {
        let (ids, scores) = py.detach(|| {
            self.inner.recommend_items(
                &history_items,
                history_times.as_deref(),
                history_events.as_deref(),
                k,
                exclude_seen,
            )
        });
        (ids.into_pyarray(py), scores.into_pyarray(py))
    }

    /// Recommend top-`k` item IDs and scores for a batch of item histories in parallel Rust.
    #[pyo3(signature = (histories, k, exclude_seen = true))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        histories: Vec<Vec<usize>>,
        k: usize,
        exclude_seen: bool,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let batch = py.detach(|| self.inner.recommend_batch(&histories, k, exclude_seen));
        pack_pairs(py, batch, k)
    }

    /// Return top-`k` co-visited neighbors for `item_id`.
    pub fn similar_items<'py>(
        &self,
        py: Python<'py>,
        item_id: usize,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        let (ids, scores) = py.detach(|| self.inner.similar_items(item_id, k)).into_py_result()?;
        Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
    }

    /// Export underlying sparse top-K CSR arrays `(indptr, indices, data, n_items)`.
    pub fn csr<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f32>>,
        usize,
    ) {
        let (ip, ix, dt) = self.inner.csr();
        (
            ip.to_vec().into_pyarray(py),
            ix.to_vec().into_pyarray(py),
            dt.to_vec().into_pyarray(py),
            self.inner.n_items(),
        )
    }

    /// Number of items in the catalog.
    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    /// Number of stored non-zero co-visitation edges.
    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Serialize model state to a UTF-8 JSON string.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize CoVisitationModel: {e}")))
    }

    /// Deserialize model state from a JSON string.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: CoVisitationModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid CoVisitationModel state: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize CoVisitationModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let inner: CoVisitationModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid CoVisitationModel state: {e}")))?;
        self.inner = inner;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: CoVisitationModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid CoVisitationModel state: {e}")))?;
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

/// Fit a pure-Rust multi-event time-decayed Co-Visitation model.
#[pyfunction]
#[pyo3(signature = (
    session_items,
    n_items,
    session_times = None,
    session_events = None,
    max_time_gap = 86400.0,
    time_decay = "inverse",
    time_decay_tau = 3600.0,
    recency_half_life = 0.0,
    alpha = 0.5,
    beta = 0.5,
    top_k_neighbors = 50,
    max_session_len = 50,
    symmetric = false,
    event_weights = None,
))]
pub fn covisit_fit_model(
    py: Python<'_>,
    session_items: Vec<Vec<usize>>,
    n_items: usize,
    session_times: Option<Vec<Vec<f64>>>,
    session_events: Option<Vec<Vec<u8>>>,
    max_time_gap: f64,
    time_decay: &str,
    time_decay_tau: f64,
    recency_half_life: f64,
    alpha: f32,
    beta: f32,
    top_k_neighbors: usize,
    max_session_len: usize,
    symmetric: bool,
    event_weights: Option<Vec<(u8, u8, f32)>>,
) -> PyResult<PyCoVisitationModel> {
    let decay = match time_decay {
        "inverse" => TimeDecay::Inverse,
        "exponential" | "exp" => TimeDecay::Exponential,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown time_decay '{other}', expected 'inverse' or 'exponential'"
            )));
        }
    };
    let mut cfg = CoVisitation::new()
        .max_time_gap(max_time_gap)
        .time_decay(decay)
        .time_decay_tau(time_decay_tau)
        .recency_half_life(recency_half_life)
        .alpha(alpha)
        .beta(beta)
        .top_k_neighbors(top_k_neighbors)
        .max_session_len(max_session_len)
        .symmetric(symmetric);
    if let Some(ew) = event_weights {
        cfg = cfg.event_weights(ew);
    }
    let inner = py
        .detach(|| {
            cfg.fit(
                &session_items,
                session_times.as_deref(),
                session_events.as_deref(),
                n_items,
            )
        })
        .into_py_result()?;
    Ok(PyCoVisitationModel { inner })
}

// ── LightFM ──────────────────────────────────────────────────────────────────

/// Fit a pure-Rust LightFM model (WARP / BPR / Logistic) with optional sparse side features.
///
/// Returns `(user_factors, item_factors, user_biases, item_biases,
///           user_feat_emb, item_feat_emb, user_feat_biases, item_feat_biases)`.
#[pyfunction]
#[pyo3(signature = (
    indptr,
    indices,
    data,
    n_users,
    n_items,
    factors = 32,
    loss = "warp",
    learning_rate = 0.05,
    user_alpha = 0.0,
    item_alpha = 0.0,
    max_sampled = 10,
    epochs = 20,
    seed = 42,
    uf_indptr = None,
    uf_indices = None,
    uf_data = None,
    n_user_features = 0,
    if_indptr = None,
    if_indices = None,
    if_data = None,
    n_item_features = 0,
))]
pub fn lightfm_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    loss: &str,
    learning_rate: f32,
    user_alpha: f32,
    item_alpha: f32,
    max_sampled: usize,
    epochs: usize,
    seed: u64,
    uf_indptr: Option<PyReadonlyArray1<'py, i64>>,
    uf_indices: Option<PyReadonlyArray1<'py, i32>>,
    uf_data: Option<PyReadonlyArray1<'py, f32>>,
    n_user_features: usize,
    if_indptr: Option<PyReadonlyArray1<'py, i64>>,
    if_indices: Option<PyReadonlyArray1<'py, i32>>,
    if_data: Option<PyReadonlyArray1<'py, f32>>,
    n_item_features: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let loss_kind = match loss {
        "warp" => LightFmLoss::Warp,
        "bpr" => LightFmLoss::Bpr,
        "logistic" => LightFmLoss::Logistic,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown LightFM loss '{other}', expected 'warp', 'bpr', or 'logistic'"
            )));
        }
    };
    let inter = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;

    let uf_view = match (&uf_indptr, &uf_indices, &uf_data) {
        (Some(ip), Some(ix), Some(dt)) => Some(
            CsrView::new(
                slice1(ip, "uf_indptr")?,
                slice1(ix, "uf_indices")?,
                slice1(dt, "uf_data")?,
                n_users,
                n_user_features,
            )
            .into_py_result()?,
        ),
        (None, None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "uf_indptr, uf_indices, uf_data must all be set or all None",
            ));
        }
    };
    let if_view = match (&if_indptr, &if_indices, &if_data) {
        (Some(ip), Some(ix), Some(dt)) => Some(
            CsrView::new(
                slice1(ip, "if_indptr")?,
                slice1(ix, "if_indices")?,
                slice1(dt, "if_data")?,
                n_items,
                n_item_features,
            )
            .into_py_result()?,
        ),
        (None, None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "if_indptr, if_indices, if_data must all be set or all None",
            ));
        }
    };

    let model = py
        .detach(|| {
            LightFm::new()
                .factors(factors)
                .loss(loss_kind)
                .learning_rate(learning_rate)
                .user_alpha(user_alpha)
                .item_alpha(item_alpha)
                .max_sampled(max_sampled)
                .epochs(epochs)
                .seed(seed)
                .fit(&inter, uf_view.as_ref(), if_view.as_ref())
        })
        .into_py_result()?;

    Ok((
        mat2(py, model.user_factors, model.n_users, model.factors)?,
        mat2(py, model.item_factors, model.n_items, model.factors)?,
        model.user_biases.into_pyarray(py),
        model.item_biases.into_pyarray(py),
        mat2(py, model.user_feature_embeddings, model.n_user_features, model.factors)?,
        mat2(py, model.item_feature_embeddings, model.n_item_features, model.factors)?,
        model.user_feature_biases.into_pyarray(py),
        model.item_feature_biases.into_pyarray(py),
    ))
}

// ── RQ-KMeans / PRQ-KMeans Semantic ID Tokenizer ─────────────────────────────

/// Fitted pure-Rust RQ-KMeans / PRQ-KMeans Semantic ID tokenizer kept resident in Rust.
#[pyclass(name = "RqKMeansModel", module = "rusket._rusket")]
pub struct PyRqKMeansModel {
    inner: RqKMeansModel,
}

#[pymethods]
impl PyRqKMeansModel {
    /// Encode embeddings `(n_samples, dim)` into Semantic ID tuples `(n_samples, n_levels)`.
    pub fn encode<'py>(
        &self,
        py: Python<'py>,
        embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode(data, n)).into_py_result()?;
        mat2_i32(py, codes, n, self.inner.n_levels())
    }

    /// Encode embeddings into strictly collision-free Semantic ID tuples `(n_samples, n_levels + 1)`.
    pub fn encode_unique<'py>(
        &self,
        py: Python<'py>,
        embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode_unique(data, n)).into_py_result()?;
        mat2_i32(py, codes, n, self.inner.n_levels() + 1)
    }

    /// Decode Semantic ID tuples `(n_samples, n_levels)` back to approximate vectors `(n_samples, dim)`.
    pub fn decode<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, i32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = codes.shape()[0];
        let data = slice2(&codes, "codes")?;
        let recon = py.detach(|| self.inner.decode(data, n)).into_py_result()?;
        mat2(py, recon, n, self.inner.dim())
    }

    /// Compute mean squared reconstruction error on `embeddings`.
    pub fn reconstruction_error(&self, py: Python<'_>, embeddings: PyReadonlyArray2<'_, f32>) -> PyResult<f32> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        py.detach(|| self.inner.reconstruction_error(data, n)).into_py_result()
    }

    /// Return codebook arrays as a list of `(codebook_size, dim)` float32 arrays.
    pub fn codebooks<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
        let cb_size = self.inner.codebook_size();
        let dim = self.inner.dim();
        self.inner
            .codebooks()
            .iter()
            .map(|cb| mat2(py, cb.clone(), cb_size, dim))
            .collect()
    }

    /// Serialize model state to a UTF-8 JSON string.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize RqKMeansModel: {e}")))
    }

    /// Deserialize model state from a JSON string.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: RqKMeansModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize RqKMeansModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: RqKMeansModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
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

/// Fit a pure-Rust RQ-KMeans / PRQ-KMeans Semantic ID tokenizer.
#[pyfunction]
#[pyo3(signature = (
    embeddings,
    n_levels = 3,
    codebook_size = 256,
    max_iter = 25,
    projected = true,
    deduplicate = false,
    seed = 42,
))]
pub fn rq_kmeans_fit(
    py: Python<'_>,
    embeddings: PyReadonlyArray2<'_, f32>,
    n_levels: usize,
    codebook_size: usize,
    max_iter: usize,
    projected: bool,
    deduplicate: bool,
    seed: u64,
) -> PyResult<PyRqKMeansModel> {
    let n = embeddings.shape()[0];
    let dim = embeddings.shape()[1];
    let data = slice2(&embeddings, "embeddings")?;
    let inner = py
        .detach(|| {
            RqKMeans::new()
                .n_levels(n_levels)
                .codebook_size(codebook_size)
                .max_iter(max_iter)
                .projected(projected)
                .deduplicate(deduplicate)
                .seed(seed)
                .fit(data, n, dim)
        })
        .into_py_result()?;
    Ok(PyRqKMeansModel { inner })
}
