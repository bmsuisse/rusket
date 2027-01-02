use ahash::{AHashMap, AHashSet};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::recommend::explain::{
    ScoreExplanation, explain_csr_score as core_explain_csr, explain_dense_ease_score as core_explain_ease,
    explain_factor_score as core_explain_factor, recommend_from_items_csr as core_recommend_from_items,
};
use rusket::recommend::graph_prior::{RowNorm, SparsePrior, blend_csr_graphs as core_blend_csr};

use crate::common::{
    CsrTuple, R1Bool, R1F32, R1I32, R1I64, RecTuple, decode_err, encode_err, opt_slice1, pickle_reduce,
};
use crate::errors::{IntoPyResult, slice1};

pub type ExplainItemTuple = (i32, f32, f32, f32, Vec<String>);
pub type ExplainScoreTuple = (f32, f32, f32, Vec<ExplainItemTuple>);
pub type ExplainFactorItemTuple = (usize, f32, f32, f32);
pub type ExplainFactorTuple = (f32, f32, f32, Vec<ExplainFactorItemTuple>);

pub(crate) fn parse_row_norm(raw: &str) -> PyResult<RowNorm> {
    match raw.to_ascii_lowercase().as_str() {
        "none" => Ok(RowNorm::None),
        "l1" => Ok(RowNorm::L1),
        "l2" => Ok(RowNorm::L2),
        other => Err(PyValueError::new_err(format!(
            "unknown row_norm '{other}', expected 'none', 'l1', or 'l2'"
        ))),
    }
}

pub(crate) fn row_norm_str(norm: RowNorm) -> &'static str {
    match norm {
        RowNorm::None => "none",
        RowNorm::L1 => "l1",
        RowNorm::L2 => "l2",
    }
}

fn check_prior_invariants(prior: &SparsePrior) -> PyResult<()> {
    let n = prior.n_items();
    if i32::try_from(n).is_err() {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: n_items ({n}) exceeds i32::MAX"
        )));
    }
    let ip = prior.indptr();
    let ix = prior.indices();
    let dt = prior.data();
    if ip.len() != n.saturating_add(1) || ip.first().copied() != Some(0) {
        return Err(PyValueError::new_err(
            "invalid SparsePrior state: malformed indptr length or initial offset",
        ));
    }
    if ip.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err(
            "invalid SparsePrior state: indptr is not non-decreasing",
        ));
    }
    let nnz = usize::try_from(*ip.last().unwrap_or(&0))
        .map_err(|_| PyValueError::new_err("invalid SparsePrior state: indptr end overflows usize"))?;
    if ix.len() != nnz || dt.len() != nnz {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: indices ({}) / data ({}) length != nnz ({nnz})",
            ix.len(),
            dt.len()
        )));
    }
    if let Some(&bad_col) = ix.iter().find(|&&c| c < 0 || (c as usize) >= n) {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: col {bad_col} out of bounds for n_items={n}"
        )));
    }
    if dt.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(PyValueError::new_err(
            "invalid SparsePrior state: edge weights must be finite and non-negative",
        ));
    }
    Ok(())
}

fn check_item_bounds(id: i64, n_items: usize, name: &str) -> PyResult<usize> {
    if id < 0 || (id as usize) >= n_items {
        return Err(PyValueError::new_err(format!(
            "{name} ({id}) out of bounds for n_items={n_items}"
        )));
    }
    Ok(id as usize)
}

fn check_history_bounds(ids: &[i32], n_items: usize) -> PyResult<()> {
    for (pos, &id) in ids.iter().enumerate() {
        if id < 0 || (id as usize) >= n_items {
            return Err(PyValueError::new_err(format!(
                "hist_indices[{pos}] ({id}) out of bounds for n_items={n_items}"
            )));
        }
    }
    Ok(())
}

fn rescale_rows_inplace(indptr: &[i64], data: &mut [f32], norm: RowNorm) -> PyResult<()> {
    if norm == RowNorm::None || indptr.len() <= 1 {
        return Ok(());
    }
    for (r, win) in indptr.windows(2).enumerate() {
        let (lo, hi) = (win[0] as usize, win[1] as usize);
        if lo >= hi {
            continue;
        }
        let row = &mut data[lo..hi];
        let denom = match norm {
            RowNorm::None => 1.0_f64,
            RowNorm::L1 => row.iter().map(|&v| (v as f64).abs()).sum::<f64>(),
            RowNorm::L2 => row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt(),
        };
        let inv = if denom > 0.0 { 1.0 / denom } else { 1.0 };
        if !inv.is_finite() {
            return Err(PyValueError::new_err(format!(
                "row normalization produced non-finite scale at row {r}"
            )));
        }
        for v in row.iter_mut() {
            let scaled = ((*v as f64) * inv) as f32;
            if !scaled.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "row normalization produced non-finite entry at row {r}"
                )));
            }
            *v = scaled;
        }
    }
    Ok(())
}

pub(crate) fn format_score_explanation(
    exp: ScoreExplanation,
    prior: Option<&PySparsePrior>,
    bias: f32,
) -> PyResult<ExplainScoreTuple> {
    let total = (exp.total_score as f64) + (bias as f64);
    if !total.is_finite() {
        return Err(PyValueError::new_err("total score with bias is non-finite"));
    }
    let items = exp
        .contributions
        .into_iter()
        .map(|c| {
            let rels = prior.map(|p| p.resolve_relations(&c.relations)).unwrap_or_default();
            (c.item_id, c.history_weight, c.edge_weight, c.contribution, rels)
        })
        .collect();
    Ok((total as f32, bias, exp.residual, items))
}

fn prior_to_json(prior: &PySparsePrior) -> PyResult<serde_json::Value> {
    let mut obj = serde_json::Map::new();
    obj.insert(
        "prior".to_owned(),
        serde_json::to_value(&prior.inner).map_err(|e| encode_err("SparsePrior", e))?,
    );
    obj.insert(
        "relation_names".to_owned(),
        serde_json::Value::Array(
            prior
                .relation_names
                .iter()
                .cloned()
                .map(serde_json::Value::String)
                .collect(),
        ),
    );
    Ok(serde_json::Value::Object(obj))
}

fn prior_from_json(val: serde_json::Value) -> PyResult<PySparsePrior> {
    let map = val
        .as_object()
        .ok_or_else(|| PyValueError::new_err("invalid SparsePrior state: expected JSON object"))?;
    let raw_prior = map
        .get("prior")
        .ok_or_else(|| PyValueError::new_err("invalid SparsePrior state: missing 'prior' field"))?;
    let inner: SparsePrior = serde_json::from_value(raw_prior.clone()).map_err(|e| decode_err("SparsePrior", e))?;
    check_prior_invariants(&inner)?;
    let relation_names = match map.get("relation_names") {
        None => Vec::new(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .map(|entry| {
                entry.as_str().map(str::to_owned).ok_or_else(|| {
                    PyValueError::new_err("invalid SparsePrior state: relation_names entries must be strings")
                })
            })
            .collect::<PyResult<Vec<String>>>()?,
        Some(_) => {
            return Err(PyValueError::new_err(
                "invalid SparsePrior state: relation_names must be an array of strings",
            ));
        }
    };
    Ok(PySparsePrior { inner, relation_names })
}

#[pyclass(name = "SparsePrior", module = "rusket._rusket")]
pub struct PySparsePrior {
    pub(crate) inner: SparsePrior,
    relation_names: Vec<String>,
}

impl PySparsePrior {
    pub(crate) fn resolve_relations(&self, rels: &[(u32, f32)]) -> Vec<String> {
        if self.relation_names.is_empty() || rels.is_empty() {
            return Vec::new();
        }
        rels.iter()
            .filter_map(|&(rid, _)| self.relation_names.get(rid as usize).cloned())
            .collect()
    }
}

#[pymethods]
impl PySparsePrior {
    #[staticmethod]
    #[pyo3(signature = (
        src,
        dst,
        weights,
        n_items,
        relations = None,
        row_norm = "l1",
        relation_weights = None,
        drop_self_edges = true,
    ))]
    pub fn from_edges<'py>(
        py: Python<'py>,
        src: R1I32<'py>,
        dst: R1I32<'py>,
        weights: R1F32<'py>,
        n_items: usize,
        relations: Option<Vec<String>>,
        row_norm: &str,
        relation_weights: Option<Vec<f32>>,
        drop_self_edges: bool,
    ) -> PyResult<Self> {
        let s = slice1(&src, "src")?;
        let d = slice1(&dst, "dst")?;
        let w = slice1(&weights, "weights")?;
        if d.len() != s.len() || w.len() != s.len() {
            return Err(PyValueError::new_err(format!(
                "edge array lengths differ: src={}, dst={}, weights={}",
                s.len(),
                d.len(),
                w.len()
            )));
        }
        let norm = parse_row_norm(row_norm)?;

        let (relation_names, rel_ids) = match relations {
            None => (Vec::new(), None),
            Some(raw_rels) => {
                if raw_rels.len() != s.len() {
                    return Err(PyValueError::new_err(format!(
                        "relations length ({}) != src length ({})",
                        raw_rels.len(),
                        s.len()
                    )));
                }
                let mut names: Vec<String> = raw_rels
                    .iter()
                    .map(String::as_str)
                    .collect::<AHashSet<&str>>()
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                names.sort_unstable();
                if u32::try_from(names.len()).is_err() {
                    return Err(PyValueError::new_err("too many unique relations (exceeds u32::MAX)"));
                }
                let lookup: AHashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| (name.as_str(), i as u32))
                    .collect();
                let ids: Vec<u32> = raw_rels.iter().map(|r| lookup[r.as_str()]).collect();
                (names, Some(ids))
            }
        };

        let inner = py
            .detach(|| {
                SparsePrior::from_edges(
                    n_items,
                    s,
                    d,
                    w,
                    rel_ids.as_deref(),
                    relation_weights.as_deref(),
                    drop_self_edges,
                    norm,
                )
            })
            .into_py_result()?;
        Ok(Self { inner, relation_names })
    }

    pub fn relations_for_edge(&self, src: i64, dst: i64) -> PyResult<Vec<String>> {
        if src < 0 || dst < 0 {
            return Err(PyValueError::new_err(format!(
                "src ({src}) and dst ({dst}) must be non-negative"
            )));
        }
        Ok(self.resolve_relations(self.inner.relations_for_edge(src as usize, dst as usize)))
    }

    #[getter]
    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    #[getter]
    pub fn nnz(&self) -> usize {
        self.inner.indices().len()
    }

    #[getter]
    pub fn row_norm(&self) -> &'static str {
        row_norm_str(self.inner.row_norm())
    }

    #[getter]
    pub fn relation_names(&self) -> Vec<String> {
        self.relation_names.clone()
    }

    pub fn csr<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        (
            self.inner.indptr().to_vec().into_pyarray(py),
            self.inner.indices().to_vec().into_pyarray(py),
            self.inner.data().to_vec().into_pyarray(py),
        )
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        let val = prior_to_json(self)?;
        serde_json::to_string(&val).map_err(|e| encode_err("SparsePrior", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_str(s).map_err(|e| decode_err("SparsePrior", e))?;
        prior_from_json(val)
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let val = prior_to_json(self)?;
        let raw = serde_json::to_vec(&val).map_err(|e| encode_err("SparsePrior", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::_from_bytes(state)?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_slice(state).map_err(|e| decode_err("SparsePrior", e))?;
        prior_from_json(val)
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

#[pyfunction]
#[pyo3(signature = (
    indptr,
    indices,
    data,
    n_items,
    prior,
    weight = 0.2,
    row_norm = None,
    top_k = None,
    preserve_empty_prior_rows = true,
    sort_by_score_desc = false,
))]
#[allow(clippy::too_many_arguments)]
pub fn blend_csr_graphs<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_items: usize,
    prior: &PySparsePrior,
    weight: f32,
    row_norm: Option<&str>,
    top_k: Option<usize>,
    preserve_empty_prior_rows: bool,
    sort_by_score_desc: bool,
) -> CsrTuple<'py> {
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let dt = slice1(&data, "data")?;
    if n_items != prior.inner.n_items() {
        return Err(PyValueError::new_err(format!(
            "n_items ({n_items}) != prior.n_items ({})",
            prior.inner.n_items()
        )));
    }
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("n_items + 1 overflows usize"))?;
    if ip.len() != expected {
        return Err(PyValueError::new_err(format!(
            "indptr length ({}) != n_items + 1 ({expected})",
            ip.len()
        )));
    }
    let post_norm = row_norm.map(parse_row_norm).transpose()?;
    let prior_ref = &prior.inner;
    let (out_ip, out_ix, mut out_dt) = py
        .detach(|| {
            core_blend_csr(
                ip,
                ix,
                dt,
                prior_ref,
                weight,
                top_k,
                preserve_empty_prior_rows,
                sort_by_score_desc,
            )
        })
        .into_py_result()?;
    if let Some(rn) = post_norm {
        rescale_rows_inplace(&out_ip, &mut out_dt, rn)?;
    }
    Ok((
        out_ip.into_pyarray(py),
        out_ix.into_pyarray(py),
        out_dt.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    w_indptr,
    w_indices,
    w_data,
    hist_indices,
    hist_weights,
    item_id,
    top_k = 5,
    prior = None,
    bias = 0.0,
    sort_by_abs = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn explain_csr_score<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    hist_indices: R1I32<'py>,
    hist_weights: R1F32<'py>,
    item_id: i64,
    top_k: usize,
    prior: Option<&PySparsePrior>,
    bias: f32,
    sort_by_abs: bool,
) -> PyResult<ExplainScoreTuple> {
    let ip = slice1(&w_indptr, "w_indptr")?;
    let ix = slice1(&w_indices, "w_indices")?;
    let dt = slice1(&w_data, "w_data")?;
    let h_ids = slice1(&hist_indices, "hist_indices")?;
    let h_ws = slice1(&hist_weights, "hist_weights")?;
    let n_items = ip
        .len()
        .checked_sub(1)
        .ok_or_else(|| PyValueError::new_err("w_indptr must have length >= 1"))?;
    let target = check_item_bounds(item_id, n_items, "item_id")?;
    if h_ids.len() != h_ws.len() {
        return Err(PyValueError::new_err(format!(
            "hist_indices length ({}) != hist_weights length ({})",
            h_ids.len(),
            h_ws.len()
        )));
    }
    check_history_bounds(h_ids, n_items)?;
    if !bias.is_finite() {
        return Err(PyValueError::new_err(format!("bias must be finite, got {bias}")));
    }
    if let Some(p) = prior
        && p.inner.n_items() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "prior.n_items ({}) != matrix n_items ({n_items})",
            p.inner.n_items()
        )));
    }
    let prior_ref = prior.map(|p| &p.inner);
    let exp = py
        .detach(|| core_explain_csr(ip, ix, dt, n_items, h_ids, h_ws, target, top_k, sort_by_abs, prior_ref))
        .into_py_result()?;
    format_score_explanation(exp, prior, bias)
}

#[pyfunction]
#[pyo3(signature = (
    weights,
    n_items,
    hist_indices,
    hist_weights,
    item_id,
    top_k = 5,
    bias = 0.0,
    sort_by_abs = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn explain_dense_ease_score<'py>(
    py: Python<'py>,
    weights: R1F32<'py>,
    n_items: usize,
    hist_indices: R1I32<'py>,
    hist_weights: R1F32<'py>,
    item_id: i64,
    top_k: usize,
    bias: f32,
    sort_by_abs: bool,
) -> PyResult<ExplainScoreTuple> {
    let w = slice1(&weights, "weights")?;
    let h_ids = slice1(&hist_indices, "hist_indices")?;
    let h_ws = slice1(&hist_weights, "hist_weights")?;
    let target = check_item_bounds(item_id, n_items, "item_id")?;
    if h_ids.len() != h_ws.len() {
        return Err(PyValueError::new_err(format!(
            "hist_indices length ({}) != hist_weights length ({})",
            h_ids.len(),
            h_ws.len()
        )));
    }
    check_history_bounds(h_ids, n_items)?;
    if !bias.is_finite() {
        return Err(PyValueError::new_err(format!("bias must be finite, got {bias}")));
    }
    let exp = py
        .detach(|| core_explain_ease(w, n_items, h_ids, h_ws, target, top_k, sort_by_abs))
        .into_py_result()?;
    format_score_explanation(exp, None, bias)
}

#[pyfunction]
#[pyo3(signature = (user_vec, item_vec, top_k = 5, bias = 0.0, item_id = 0, sort_by_abs = true))]
pub fn explain_factor_score<'py>(
    py: Python<'py>,
    user_vec: R1F32<'py>,
    item_vec: R1F32<'py>,
    top_k: usize,
    bias: f32,
    item_id: i64,
    sort_by_abs: bool,
) -> PyResult<ExplainFactorTuple> {
    let u = slice1(&user_vec, "user_vec")?;
    let v = slice1(&item_vec, "item_vec")?;
    if u.len() != v.len() {
        return Err(PyValueError::new_err(format!(
            "user_vec length ({}) != item_vec length ({})",
            u.len(),
            v.len()
        )));
    }
    if item_id < 0 {
        return Err(PyValueError::new_err(format!(
            "item_id ({item_id}) must be non-negative"
        )));
    }
    if !bias.is_finite() {
        return Err(PyValueError::new_err(format!("bias must be finite, got {bias}")));
    }
    let exp = py
        .detach(|| core_explain_factor(u, v, item_id as usize, bias, 0.0, 0.0, top_k, sort_by_abs))
        .into_py_result()?;
    let rows = exp
        .contributions
        .into_iter()
        .map(|c| (c.factor_idx, c.user_val, c.item_val, c.contribution))
        .collect();
    Ok((exp.total_score, exp.bias, exp.residual, rows))
}

#[pyfunction]
#[pyo3(signature = (
    w_indptr,
    w_indices,
    w_data,
    n_items,
    hist_indices,
    hist_weights,
    n,
    exclude_seen = true,
    active_mask = None,
    positive_only = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn recommend_from_items_csr<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    n_items: usize,
    hist_indices: R1I32<'py>,
    hist_weights: Option<R1F32<'py>>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<R1Bool<'py>>,
    positive_only: bool,
) -> RecTuple<'py> {
    let ip = slice1(&w_indptr, "w_indptr")?;
    let ix = slice1(&w_indices, "w_indices")?;
    let dt = slice1(&w_data, "w_data")?;
    let h_ids = slice1(&hist_indices, "hist_indices")?;
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("n_items + 1 overflows usize"))?;
    if ip.len() != expected {
        return Err(PyValueError::new_err(format!(
            "w_indptr length ({}) != n_items + 1 ({expected})",
            ip.len()
        )));
    }
    check_history_bounds(h_ids, n_items)?;
    let h_ws = opt_slice1(hist_weights.as_ref(), "hist_weights")?;
    if let Some(ws) = h_ws
        && ws.len() != h_ids.len()
    {
        return Err(PyValueError::new_err(format!(
            "hist_weights length ({}) != hist_indices length ({})",
            ws.len(),
            h_ids.len()
        )));
    }
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    if let Some(m) = mask
        && m.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "active_mask length ({}) != n_items ({n_items})",
            m.len()
        )));
    }
    let (ids, scores) = py
        .detach(|| core_recommend_from_items(ip, ix, dt, n_items, h_ids, h_ws, n, exclude_seen, mask, positive_only))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
