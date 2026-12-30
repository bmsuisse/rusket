//! PyO3 bindings for `rusket::sequential::{gru4rec, transition}`.

use ahash::AHashSet;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::sequential::{Gru4Rec, Gru4RecModel, NextItemTransition, NextItemTransitionModel};

use crate::errors::IntoPyResult;

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn pack_batch<'py>(
    py: Python<'py>,
    batch: Vec<Vec<(usize, f32)>>,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
    let n = batch.len();
    let mut ids = vec![-1i64; n * k];
    let mut scores = vec![f32::NEG_INFINITY; n * k];
    for (row_idx, row) in batch.into_iter().enumerate() {
        for (rank, (id, s)) in row.into_iter().take(k).enumerate() {
            ids[row_idx * k + rank] = id as i64;
            scores[row_idx * k + rank] = s;
        }
    }
    let id_arr = ids
        .into_pyarray(py)
        .reshape([n, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let sc_arr = scores
        .into_pyarray(py)
        .reshape([n, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((id_arr, sc_arr))
}

/// Fitted pure-Rust weight-tied GRU4Rec model kept resident in Rust.
#[pyclass(name = "Gru4RecModel", module = "rusket._rusket")]
pub struct PyGru4RecModel {
    inner: Gru4RecModel,
}

#[pymethods]
impl PyGru4RecModel {
    /// Recommend top-`k` 0-based item IDs and scores for each prefix sequence.
    #[pyo3(signature = (prefixes, k, users = None, contexts = None, exclude_seen = false, active_items = None))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        k: usize,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        exclude_seen: bool,
        active_items: Option<Vec<usize>>,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
        let active_set: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
        let batch = py.detach(|| {
            self.inner.recommend_batch(
                &prefixes,
                users.as_deref(),
                contexts.as_deref(),
                k,
                exclude_seen,
                active_set.as_ref(),
            )
        });
        pack_batch(py, batch, k)
    }

    /// Return raw logits matrix of shape `(len(prefixes), n_items)`.
    #[pyo3(signature = (prefixes, users = None, contexts = None))]
    pub fn score_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = prefixes.len();
        let n_items = self.inner.n_items();
        let flat = py.detach(|| {
            let mut out = Vec::with_capacity(n * n_items);
            for (idx, p) in prefixes.iter().enumerate() {
                let u = users.as_deref().and_then(|us| us.get(idx).copied()).unwrap_or(0);
                let c = contexts.as_deref().and_then(|cs| cs.get(idx).copied()).unwrap_or(0);
                out.extend_from_slice(&self.inner.score_prefix(p, u, c));
            }
            out
        });
        mat2(py, flat, n, n_items)
    }

    /// Return item embedding matrix of shape `(n_items + 3, factors)`.
    pub fn item_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let d = self.inner.factors();
        let rows = self.inner.n_items() + 3;
        mat2(py, self.inner.item_embeddings().to_vec(), rows, d)
    }

    /// Return user embedding matrix of shape `(n_users + 1, factors)`.
    pub fn user_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let d = self.inner.factors();
        let rows = self.inner.n_users() + 1;
        mat2(py, self.inner.user_embeddings().to_vec(), rows, d)
    }

    /// Return context embedding matrix of shape `(n_contexts + 1, factors)`.
    pub fn context_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let d = self.inner.factors();
        let rows = self.inner.n_contexts() + 1;
        mat2(py, self.inner.context_embeddings().to_vec(), rows, d)
    }

    /// Export this GRU4Rec model directly to an ONNX opset-17 file.
    pub fn export_onnx(&self, path: &str) -> PyResult<()> {
        let (model_bytes, ext_bytes) = rusket::onnx::export_gru4rec_onnx(&self.inner).into_py_result()?;
        let p = std::path::Path::new(path);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }
        std::fs::write(p, &model_bytes).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        if !ext_bytes.is_empty() {
            std::fs::write(format!("{path}.data"), &ext_bytes)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        }
        Ok(())
    }

    /// Serialize model state to a UTF-8 JSON string for portable `.rusket` persistence.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize Gru4RecModel: {e}")))
    }

    /// Restore a model from a JSON string produced by `to_json_str()`.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: Gru4RecModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize Gru4RecModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid Gru4RecModel state: {e}")))?;
        Ok(Self { inner })
    }

    /// Serialize model state to JSON bytes for Python pickle compatibility.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize Gru4RecModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore model state from JSON bytes produced by `__getstate__`.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let inner: Gru4RecModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize Gru4RecModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid Gru4RecModel state: {e}")))?;
        self.inner = inner;
        Ok(())
    }

    /// Pickle helper to reconstruct without calling `__init__`.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: Gru4RecModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize Gru4RecModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid Gru4RecModel state: {e}")))?;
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

/// Fit a pure-Rust GRU4Rec model and keep it resident in Rust.
#[pyfunction]
#[pyo3(signature = (
    sequences,
    n_items,
    factors = 64,
    max_seq = 32,
    epochs = 10,
    batch_size = 64,
    learning_rate = 0.003,
    weight_decay = 1e-4,
    n_negatives = 256,
    sampled_softmax_threshold = 1024,
    unknown_dropout = 0.05,
    context_dropout = 0.15,
    max_grad_norm = 5.0,
    seed = 42,
    users = None,
    n_users = 0,
    contexts = None,
    n_contexts = 0,
    warm_start_model = None,
    item_matches = None,
    user_matches = None,
    context_matches = None,
))]
pub fn gru4rec_fit_model(
    py: Python<'_>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    factors: usize,
    max_seq: usize,
    epochs: usize,
    batch_size: usize,
    learning_rate: f32,
    weight_decay: f32,
    n_negatives: usize,
    sampled_softmax_threshold: usize,
    unknown_dropout: f32,
    context_dropout: f32,
    max_grad_norm: f32,
    seed: u64,
    users: Option<Vec<usize>>,
    n_users: usize,
    contexts: Option<Vec<usize>>,
    n_contexts: usize,
    warm_start_model: Option<&PyGru4RecModel>,
    item_matches: Option<Vec<(usize, usize)>>,
    user_matches: Option<Vec<(usize, usize)>>,
    context_matches: Option<Vec<(usize, usize)>>,
) -> PyResult<PyGru4RecModel> {
    let prev = warm_start_model.map(|m| m.inner.clone());
    let i_match = item_matches.unwrap_or_default();
    let u_match = user_matches.unwrap_or_default();
    let c_match = context_matches.unwrap_or_default();

    let inner = py
        .detach(|| {
            let ws = prev
                .as_ref()
                .map(|p| (p, i_match.as_slice(), u_match.as_slice(), c_match.as_slice()));
            Gru4Rec::new(factors)
                .with_max_seq(max_seq)
                .with_epochs(epochs)
                .with_batch_size(batch_size)
                .with_learning_rate(learning_rate)
                .with_weight_decay(weight_decay)
                .with_n_negatives(n_negatives)
                .with_sampled_softmax_threshold(sampled_softmax_threshold)
                .with_unknown_dropout(unknown_dropout)
                .with_context_dropout(context_dropout)
                .with_max_grad_norm(max_grad_norm)
                .with_seed(seed)
                .fit(
                    &sequences,
                    n_items,
                    users.as_deref(),
                    n_users,
                    contexts.as_deref(),
                    n_contexts,
                    ws,
                )
        })
        .into_py_result()?;
    Ok(PyGru4RecModel { inner })
}

/// Fitted pure-Rust multi-order transition next-item recommender kept resident in Rust.
#[pyclass(name = "NextItemTransitionModel", module = "rusket._rusket")]
pub struct PyTransitionModel {
    inner: NextItemTransitionModel,
}

#[pymethods]
impl PyTransitionModel {
    /// Recommend top-`k` 0-based item IDs and scores for each prefix sequence.
    #[pyo3(signature = (
        prefixes,
        k,
        users = None,
        contexts = None,
        profile_keys = None,
        boost_keys = None,
        exclude_seen = false,
        active_items = None,
    ))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        k: usize,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        profile_keys: Option<Vec<Vec<Option<String>>>>,
        boost_keys: Option<Vec<Vec<Option<String>>>>,
        exclude_seen: bool,
        active_items: Option<Vec<usize>>,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
        let active_set: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
        let batch = py.detach(|| {
            self.inner.recommend_batch(
                &prefixes,
                users.as_deref(),
                contexts.as_deref(),
                profile_keys.as_deref(),
                boost_keys.as_deref(),
                k,
                exclude_seen,
                active_set.as_ref(),
            )
        });
        pack_batch(py, batch, k)
    }

    /// Estimate sequence termination probabilities in `[0.0, 1.0]` for a batch of prefixes.
    #[pyo3(signature = (prefixes, contexts = None))]
    pub fn predict_end_probabilities<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        contexts: Option<Vec<usize>>,
    ) -> Bound<'py, PyArray1<f32>> {
        let probs: Vec<f32> = py.detach(|| {
            prefixes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let c = contexts.as_deref().and_then(|cs| cs.get(i).copied()).unwrap_or(0);
                    self.inner.predict_end_probability(p, c)
                })
                .collect()
        });
        probs.into_pyarray(py)
    }

    /// Replace or clear the default active-catalog filter.
    #[pyo3(signature = (active_items = None))]
    pub fn set_active_items(&mut self, active_items: Option<Vec<usize>>) {
        self.inner
            .set_active_items(active_items.map(|v| v.into_iter().collect()));
    }

    /// Return sorted eligible item IDs retained after `min_item_groups` filtering.
    pub fn eligible_items(&self) -> Vec<usize> {
        self.inner.eligible_items().to_vec()
    }

    /// Serialize model state to a UTF-8 JSON string for portable `.rusket` persistence.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize NextItemTransitionModel: {e}")))
    }

    /// Restore a model from a JSON string produced by `to_json_str()`.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: NextItemTransitionModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize NextItemTransitionModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid NextItemTransitionModel state: {e}")))?;
        Ok(Self { inner })
    }

    /// Serialize model state to JSON bytes for Python pickle compatibility.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize NextItemTransitionModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore model state from JSON bytes produced by `__getstate__`.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let inner: NextItemTransitionModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize NextItemTransitionModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid NextItemTransitionModel state: {e}")))?;
        self.inner = inner;
        Ok(())
    }

    /// Pickle helper to reconstruct without calling `__init__`.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: NextItemTransitionModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize NextItemTransitionModel: {e}")))?;
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid NextItemTransitionModel state: {e}")))?;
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

/// Fit a pure-Rust multi-order transition next-item model and keep it resident in Rust.
#[pyfunction]
#[pyo3(signature = (
    sequences,
    n_items,
    window = 4,
    distance_decay = 1.0,
    first_item_weight = 0.0,
    anchor_positions = 3,
    user_weight = 0.50,
    context_weight = 0.20,
    start_weight = 0.05,
    popularity_weight = 0.01,
    min_item_groups = 1,
    min_user_groups = 1,
    recency_half_life = 90.0,
    profile_top_k = 20,
    users = None,
    contexts = None,
    groups = None,
    timestamps = None,
    profile_tiers = None,
    boost_profiles = None,
    active_items = None,
))]
pub fn transition_fit_model(
    py: Python<'_>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    window: usize,
    distance_decay: f32,
    first_item_weight: f32,
    anchor_positions: usize,
    user_weight: f32,
    context_weight: f32,
    start_weight: f32,
    popularity_weight: f32,
    min_item_groups: usize,
    min_user_groups: usize,
    recency_half_life: f64,
    profile_top_k: usize,
    users: Option<Vec<usize>>,
    contexts: Option<Vec<usize>>,
    groups: Option<Vec<usize>>,
    timestamps: Option<Vec<f64>>,
    profile_tiers: Option<Vec<(usize, Vec<Option<String>>)>>,
    boost_profiles: Option<Vec<(f32, usize, Vec<Option<String>>)>>,
    active_items: Option<Vec<usize>>,
) -> PyResult<PyTransitionModel> {
    let active_set: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
    let inner = py
        .detach(|| {
            NextItemTransition::new()
                .with_window(window)
                .with_distance_decay(distance_decay)
                .with_first_item_weight(first_item_weight)
                .with_anchor_positions(anchor_positions)
                .with_user_weight(user_weight)
                .with_context_weight(context_weight)
                .with_start_weight(start_weight)
                .with_popularity_weight(popularity_weight)
                .with_min_item_groups(min_item_groups)
                .with_min_user_groups(min_user_groups)
                .with_recency_half_life(recency_half_life)
                .with_profile_top_k(profile_top_k)
                .fit(
                    &sequences,
                    n_items,
                    users.as_deref(),
                    contexts.as_deref(),
                    groups.as_deref(),
                    timestamps.as_deref(),
                    profile_tiers.as_deref(),
                    boost_profiles.as_deref(),
                    active_set.as_ref(),
                )
        })
        .into_py_result()?;
    Ok(PyTransitionModel { inner })
}
