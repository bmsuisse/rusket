//! PyO3 bindings for `CoVisitation`.

use ahash::AHashMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::recommend::explain::explain_csr_score as rust_explain_csr_score;
use rusket::recommend::{CoVisitation, CoVisitationModel, TimeDecay};

use crate::errors::{IntoPyResult, slice1};
use crate::graph_prior::{ExplainScoreTuple, PySparsePrior, format_score_explanation, parse_row_norm, row_norm_str};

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
    let total = n
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err("batch output size overflow"))?;
    let mut ids = vec![-1i32; total];
    let mut scores = vec![f32::NEG_INFINITY; total];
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

fn validate_active_mask<'a>(
    active_mask: Option<&'a PyReadonlyArray1<'a, bool>>,
    n_items: usize,
) -> PyResult<Option<&'a [bool]>> {
    match active_mask {
        Some(arr) => {
            let s = slice1(arr, "active_mask")?;
            if s.len() != n_items {
                return Err(PyValueError::new_err(format!(
                    "active_mask length ({}) must match n_items ({n_items})",
                    s.len()
                )));
            }
            Ok(Some(s))
        }
        None => Ok(None),
    }
}

fn validate_history_alignment(
    history_len: usize,
    history_times: Option<&[f64]>,
    history_events: Option<&[u8]>,
) -> PyResult<()> {
    if let Some(ts) = history_times
        && ts.len() != history_len
    {
        return Err(PyValueError::new_err(format!(
            "history_times length ({}) must match history length ({history_len})",
            ts.len()
        )));
    }
    if let Some(es) = history_events
        && es.len() != history_len
    {
        return Err(PyValueError::new_err(format!(
            "history_events length ({}) must match history length ({history_len})",
            es.len()
        )));
    }
    Ok(())
}

fn extract_covisit_meta(val: &serde_json::Value) -> (f64, Vec<(u8, u8, f32)>) {
    let recency_half_life = val
        .get("recency_half_life")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let event_weights = val
        .get("event_weights")
        .and_then(|v| serde_json::from_value::<Vec<(u8, u8, f32)>>(v.clone()).ok())
        .unwrap_or_default();
    (recency_half_life, event_weights)
}

fn decode_model_value(val: serde_json::Value) -> PyResult<PyCoVisitationModel> {
    let (recency_half_life, event_weights) = extract_covisit_meta(&val);
    let inner: CoVisitationModel = serde_json::from_value(val)
        .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
    inner
        .validate()
        .map_err(|e| PyValueError::new_err(format!("invalid CoVisitationModel state: {e}")))?;
    Ok(PyCoVisitationModel {
        inner,
        recency_half_life,
        event_weights,
    })
}

/// Fitted pure-Rust sparse top-K Co-Visitation recommender kept resident in Rust.
#[pyclass(name = "CoVisitationModel", module = "rusket._rusket")]
pub struct PyCoVisitationModel {
    pub(crate) inner: CoVisitationModel,
    // Cached copy of private `CoVisitationModel` metadata so `explain_score` matches
    // `score_candidates` / `recommend_items` without serializing the full CSR graph.
    recency_half_life: f64,
    event_weights: Vec<(u8, u8, f32)>,
}

impl PyCoVisitationModel {
    /// Mirror `CoVisitationModel::history_weights` for exact `explain_score` attribution.
    fn compute_history_weights(
        &self,
        history_items: &[usize],
        history_times: Option<&[f64]>,
        history_events: Option<&[u8]>,
    ) -> (Vec<i32>, Vec<f32>) {
        let n_items = self.inner.n_items();
        let times_opt = history_times.filter(|t| t.len() == history_items.len());
        let events_opt = history_events.filter(|e| e.len() == history_items.len());
        let t_ref = times_opt.map(|ts| {
            ts.iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });

        let mut event_scale: AHashMap<u8, f64> = AHashMap::new();
        if events_opt.is_some() && !self.event_weights.is_empty() {
            for &(src, _dst, w) in &self.event_weights {
                let entry = event_scale.entry(src).or_insert(0.0);
                *entry = (*entry).max(w as f64);
            }
        }

        let mut ids = Vec::with_capacity(history_items.len());
        let mut weights = Vec::with_capacity(history_items.len());
        for (idx, &item) in history_items.iter().enumerate() {
            if item >= n_items {
                continue;
            }
            let recency_w = match (times_opt, t_ref) {
                (Some(ts), Some(tref)) if self.recency_half_life > 0.0 && tref.is_finite() && ts[idx].is_finite() => {
                    2.0_f64.powf(-(tref - ts[idx]).max(0.0) / self.recency_half_life)
                }
                _ => 1.0,
            };
            let ev_w = events_opt
                .filter(|_| !event_scale.is_empty())
                .and_then(|es| event_scale.get(&es[idx]).copied())
                .unwrap_or(1.0);
            let h_w = recency_w * ev_w;
            if h_w > 0.0 && h_w.is_finite() {
                ids.push(item as i32);
                weights.push(h_w as f32);
            }
        }
        (ids, weights)
    }
}

#[pymethods]
impl PyCoVisitationModel {
    /// Blend this model's sparse co-visitation matrix in place with a directed `SparsePrior`.
    ///
    /// Uses the normalization baked into `prior`. When `row_norm` is supplied, it is validated
    /// against `prior.row_norm` so callers are never silently ignored.
    #[pyo3(signature = (prior, weight = 0.2, top_k = None, preserve_empty_prior_rows = true, row_norm = None))]
    pub fn blend_prior(
        &mut self,
        py: Python<'_>,
        prior: &PySparsePrior,
        weight: f32,
        top_k: Option<usize>,
        preserve_empty_prior_rows: bool,
        row_norm: Option<&str>,
    ) -> PyResult<()> {
        if let Some(rn) = row_norm {
            let parsed = parse_row_norm(rn)?;
            if parsed != prior.inner.row_norm() {
                return Err(PyValueError::new_err(format!(
                    "prior was built with row_norm='{}', cannot blend with row_norm='{}'; rebuild SparsePrior with the desired row_norm",
                    row_norm_str(prior.inner.row_norm()),
                    row_norm_str(parsed)
                )));
            }
        }
        let prior_ref = &prior.inner;
        let blended = py
            .detach(|| {
                self.inner
                    .blend_prior(prior_ref, weight, top_k, preserve_empty_prior_rows)
            })
            .into_py_result()?;
        self.inner = blended;
        Ok(())
    }

    /// Recommend top-`k` item IDs and scores for a single history (with optional times/events/mask).
    #[pyo3(signature = (
        history_items,
        k,
        history_times = None,
        history_events = None,
        exclude_seen = true,
        active_mask = None,
    ))]
    pub fn recommend_items<'py>(
        &self,
        py: Python<'py>,
        history_items: Vec<usize>,
        k: usize,
        history_times: Option<Vec<f64>>,
        history_events: Option<Vec<u8>>,
        exclude_seen: bool,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        let mask = validate_active_mask(active_mask.as_ref(), self.inner.n_items())?;
        let (ids, scores) = py.detach(|| {
            self.inner.recommend_items_masked(
                &history_items,
                history_times.as_deref(),
                history_events.as_deref(),
                k,
                exclude_seen,
                mask,
            )
        });
        Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
    }

    /// Recommend top-`k` item IDs and scores for a batch of item histories in Rust.
    #[pyo3(signature = (histories, k, exclude_seen = true, active_mask = None))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        histories: Vec<Vec<usize>>,
        k: usize,
        exclude_seen: bool,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let mask = validate_active_mask(active_mask.as_ref(), self.inner.n_items())?;
        let batch = py.detach(|| match mask {
            Some(m) => histories
                .iter()
                .map(|h| {
                    self.inner
                        .recommend_items_masked(h, None, None, k, exclude_seen, Some(m))
                })
                .collect(),
            None => self.inner.recommend_batch(&histories, k, exclude_seen),
        });
        pack_pairs(py, batch, k)
    }

    /// Return top-`k` co-visited neighbors for `item_id`, optionally filtered by `active_mask`.
    #[pyo3(signature = (item_id, k, active_mask = None))]
    pub fn similar_items<'py>(
        &self,
        py: Python<'py>,
        item_id: usize,
        k: usize,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        let mask = validate_active_mask(active_mask.as_ref(), self.inner.n_items())?;
        let (ids, scores) = py
            .detach(|| self.inner.similar_items_masked(item_id, k, mask))
            .into_py_result()?;
        Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
    }

    /// Return top-`n` co-visited neighbors for a batch of items, optionally filtered by `active_mask`.
    #[pyo3(signature = (item_ids, n, active_mask = None))]
    pub fn similar_items_batch<'py>(
        &self,
        py: Python<'py>,
        item_ids: Vec<usize>,
        n: usize,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let mask = validate_active_mask(active_mask.as_ref(), self.inner.n_items())?;
        let batch = py
            .detach(|| self.inner.similar_items_batch(&item_ids, n, mask))
            .into_py_result()?;
        pack_pairs(py, batch, n)
    }

    /// Score an explicit list of candidate item IDs using the exact `recommend_items` weighting.
    #[pyo3(signature = (history, candidate_ids, history_times = None, history_events = None))]
    pub fn score_candidates<'py>(
        &self,
        py: Python<'py>,
        history: Vec<usize>,
        candidate_ids: Vec<i32>,
        history_times: Option<Vec<f64>>,
        history_events: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        validate_history_alignment(history.len(), history_times.as_deref(), history_events.as_deref())?;
        let scores = py
            .detach(|| {
                self.inner.score_candidates(
                    &history,
                    history_times.as_deref(),
                    history_events.as_deref(),
                    &candidate_ids,
                )
            })
            .into_py_result()?;
        Ok(scores.into_pyarray(py))
    }

    /// Explain the predicted score for `item_id` given `history` and optional prior provenance.
    #[pyo3(signature = (
        history,
        item_id,
        top_k = 5,
        history_times = None,
        history_events = None,
        prior = None,
        sort_by_abs = true,
    ))]
    pub fn explain_score<'py>(
        &self,
        py: Python<'py>,
        history: Vec<usize>,
        item_id: i64,
        top_k: usize,
        history_times: Option<Vec<f64>>,
        history_events: Option<Vec<u8>>,
        prior: Option<&PySparsePrior>,
        sort_by_abs: bool,
    ) -> PyResult<ExplainScoreTuple> {
        let n_items = self.inner.n_items();
        if item_id < 0 || (item_id as usize) >= n_items {
            return Err(PyValueError::new_err(format!(
                "item_id ({item_id}) out of bounds for n_items={n_items}"
            )));
        }
        validate_history_alignment(history.len(), history_times.as_deref(), history_events.as_deref())?;
        if let Some(p) = prior
            && p.inner.n_items() != n_items
        {
            return Err(PyValueError::new_err(format!(
                "prior.n_items ({}) must match model n_items ({n_items})",
                p.inner.n_items()
            )));
        }
        let (h_ids, h_vals) =
            self.compute_history_weights(&history, history_times.as_deref(), history_events.as_deref());
        let (indptr, indices, data) = self.inner.csr();
        let prior_ref = prior.map(|p| &p.inner);
        let exp = py
            .detach(|| {
                rust_explain_csr_score(
                    indptr,
                    indices,
                    data,
                    n_items,
                    &h_ids,
                    &h_vals,
                    item_id as usize,
                    top_k,
                    sort_by_abs,
                    prior_ref,
                )
            })
            .into_py_result()?;
        format_score_explanation(exp, prior, 0.0)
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
        let val: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        decode_model_value(val)
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize CoVisitationModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        let decoded = decode_model_value(val)?;
        self.inner = decoded.inner;
        self.recency_half_life = decoded.recency_half_life;
        self.event_weights = decoded.event_weights;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize CoVisitationModel: {e}")))?;
        decode_model_value(val)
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
    Ok(PyCoVisitationModel {
        inner,
        recency_half_life,
        event_weights: cfg.event_weights,
    })
}
