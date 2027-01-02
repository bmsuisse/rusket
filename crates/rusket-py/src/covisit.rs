use ahash::AHashMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::recommend::explain::explain_csr_score as rust_explain_csr_score;
use rusket::recommend::{CoVisitation, CoVisitationModel, TimeDecay};

use crate::errors::{IntoPyResult, reshape2, slice1};
use crate::graph_prior::{ExplainScoreTuple, PySparsePrior, format_score_explanation, parse_row_norm, row_norm_str};

fn pack_batch_top_k<'py>(
    py: Python<'py>,
    rows: Vec<(Vec<i32>, Vec<f32>)>,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let n = rows.len();
    let total = n
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err("batch output dimensions overflow"))?;
    let mut ids = vec![-1i32; total];
    let mut scores = vec![f32::NEG_INFINITY; total];
    for (r, (r_ids, r_scores)) in rows.into_iter().enumerate() {
        let base = r * k;
        for (c, (id, sc)) in r_ids.into_iter().zip(r_scores).take(k).enumerate() {
            ids[base + c] = id;
            scores[base + c] = sc;
        }
    }
    Ok((reshape2(py, ids, n, k)?, reshape2(py, scores, n, k)?))
}

fn check_mask<'a>(mask: Option<&'a PyReadonlyArray1<'a, bool>>, n_items: usize) -> PyResult<Option<&'a [bool]>> {
    let Some(arr) = mask else {
        return Ok(None);
    };
    let s = slice1(arr, "active_mask")?;
    if s.len() != n_items {
        return Err(PyValueError::new_err(format!(
            "active_mask length ({}) != n_items ({n_items})",
            s.len()
        )));
    }
    Ok(Some(s))
}

fn check_history_meta(n: usize, times: Option<&[f64]>, events: Option<&[u8]>) -> PyResult<()> {
    if let Some(t) = times
        && t.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "history_times length ({}) != history length ({n})",
            t.len()
        )));
    }
    if let Some(e) = events
        && e.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "history_events length ({}) != history length ({n})",
            e.len()
        )));
    }
    Ok(())
}

fn load_model_json(val: serde_json::Value) -> PyResult<PyCoVisitationModel> {
    let recency_half_life = val.get("recency_half_life").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let event_weights = val
        .get("event_weights")
        .and_then(|v| serde_json::from_value::<Vec<(u8, u8, f32)>>(v.clone()).ok())
        .unwrap_or_default();
    let inner: CoVisitationModel = serde_json::from_value(val)
        .map_err(|e| PyValueError::new_err(format!("failed to decode CoVisitationModel: {e}")))?;
    inner
        .validate()
        .map_err(|e| PyValueError::new_err(format!("invalid CoVisitationModel state: {e}")))?;
    Ok(PyCoVisitationModel {
        inner,
        recency_half_life,
        event_weights,
    })
}

#[pyclass(name = "CoVisitationModel", module = "rusket._rusket")]
pub struct PyCoVisitationModel {
    pub(crate) inner: CoVisitationModel,
    // Mirrored from config so explain_score matches recommend/score weights without re-serializing CSR.
    recency_half_life: f64,
    event_weights: Vec<(u8, u8, f32)>,
}

impl PyCoVisitationModel {
    fn weighted_history(&self, items: &[usize], times: Option<&[f64]>, events: Option<&[u8]>) -> (Vec<i32>, Vec<f32>) {
        let n_items = self.inner.n_items();
        let ts = times.filter(|t| t.len() == items.len());
        let evs = events.filter(|e| e.len() == items.len());
        let max_t = ts.map(|v| {
            v.iter()
                .copied()
                .filter(|x| x.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });

        let mut ev_max: AHashMap<u8, f64> = AHashMap::new();
        if evs.is_some() {
            for &(src, _dst, w) in &self.event_weights {
                ev_max
                    .entry(src)
                    .and_modify(|cur| *cur = cur.max(w as f64))
                    .or_insert(w as f64);
            }
        }

        let mut h_ids = Vec::with_capacity(items.len());
        let mut h_vals = Vec::with_capacity(items.len());
        for (i, &item) in items.iter().enumerate() {
            if item >= n_items {
                continue;
            }
            let recency = match (ts, max_t) {
                (Some(t), Some(tref)) if self.recency_half_life > 0.0 && tref.is_finite() && t[i].is_finite() => {
                    2.0_f64.powf(-(tref - t[i]).max(0.0) / self.recency_half_life)
                }
                _ => 1.0,
            };
            let ev_scale = match evs {
                Some(e) if !ev_max.is_empty() => ev_max.get(&e[i]).copied().unwrap_or(1.0),
                _ => 1.0,
            };
            let w = recency * ev_scale;
            if w > 0.0 && w.is_finite() {
                h_ids.push(item as i32);
                h_vals.push(w as f32);
            }
        }
        (h_ids, h_vals)
    }
}

#[pymethods]
impl PyCoVisitationModel {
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
            let requested = parse_row_norm(rn)?;
            if requested != prior.inner.row_norm() {
                return Err(PyValueError::new_err(format!(
                    "prior row_norm='{}' does not match requested row_norm='{}'; rebuild SparsePrior",
                    row_norm_str(prior.inner.row_norm()),
                    row_norm_str(requested)
                )));
            }
        }
        let prior_ref = &prior.inner;
        let updated = py
            .detach(|| {
                self.inner
                    .blend_prior(prior_ref, weight, top_k, preserve_empty_prior_rows)
            })
            .into_py_result()?;
        self.inner = updated;
        Ok(())
    }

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
        let mask = check_mask(active_mask.as_ref(), self.inner.n_items())?;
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

    #[pyo3(signature = (histories, k, exclude_seen = true, active_mask = None))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        histories: Vec<Vec<usize>>,
        k: usize,
        exclude_seen: bool,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let mask = check_mask(active_mask.as_ref(), self.inner.n_items())?;
        let rows = py.detach(|| match mask {
            Some(m) => histories
                .iter()
                .map(|h| {
                    self.inner
                        .recommend_items_masked(h, None, None, k, exclude_seen, Some(m))
                })
                .collect(),
            None => self.inner.recommend_batch(&histories, k, exclude_seen),
        });
        pack_batch_top_k(py, rows, k)
    }

    #[pyo3(signature = (item_id, k, active_mask = None))]
    pub fn similar_items<'py>(
        &self,
        py: Python<'py>,
        item_id: usize,
        k: usize,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        let mask = check_mask(active_mask.as_ref(), self.inner.n_items())?;
        let (ids, scores) = py
            .detach(|| self.inner.similar_items_masked(item_id, k, mask))
            .into_py_result()?;
        Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
    }

    #[pyo3(signature = (item_ids, n, active_mask = None))]
    pub fn similar_items_batch<'py>(
        &self,
        py: Python<'py>,
        item_ids: Vec<usize>,
        n: usize,
        active_mask: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let mask = check_mask(active_mask.as_ref(), self.inner.n_items())?;
        let rows = py
            .detach(|| self.inner.similar_items_batch(&item_ids, n, mask))
            .into_py_result()?;
        pack_batch_top_k(py, rows, n)
    }

    #[pyo3(signature = (history, candidate_ids, history_times = None, history_events = None))]
    pub fn score_candidates<'py>(
        &self,
        py: Python<'py>,
        history: Vec<usize>,
        candidate_ids: Vec<i32>,
        history_times: Option<Vec<f64>>,
        history_events: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        check_history_meta(history.len(), history_times.as_deref(), history_events.as_deref())?;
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
        check_history_meta(history.len(), history_times.as_deref(), history_events.as_deref())?;
        if let Some(p) = prior
            && p.inner.n_items() != n_items
        {
            return Err(PyValueError::new_err(format!(
                "prior.n_items ({}) != model n_items ({n_items})",
                p.inner.n_items()
            )));
        }
        let (h_ids, h_vals) = self.weighted_history(&history, history_times.as_deref(), history_events.as_deref());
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

    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    pub fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to encode CoVisitationModel: {e}")))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to decode CoVisitationModel: {e}")))?;
        load_model_json(val)
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to encode CoVisitationModel: {e}")))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let decoded = Self::_from_bytes(state)?;
        *self = decoded;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to decode CoVisitationModel: {e}")))?;
        load_model_json(val)
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let loader = py.get_type::<Self>().getattr("_from_bytes")?.unbind();
        Ok((loader, (self.__getstate__(py)?,)))
    }
}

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
#[allow(clippy::too_many_arguments)]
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
    let mut builder = CoVisitation::new()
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
        builder = builder.event_weights(ew);
    }
    let inner = py
        .detach(|| {
            builder.fit(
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
        event_weights: builder.event_weights,
    })
}
