//! PyO3 bindings for `graph_prior`, `explain`, and sparse CSR set completion.

use ahash::{AHashMap, AHashSet};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::recommend::explain::{
    ScoreExplanation, explain_csr_score as rust_explain_csr_score,
    explain_dense_ease_score as rust_explain_dense_ease_score, explain_factor_score as rust_explain_factor_score,
    recommend_from_items_csr as rust_recommend_from_items_csr,
};
use rusket::recommend::graph_prior::{RowNorm, SparsePrior, blend_csr_graphs as rust_blend_csr_graphs};

use crate::errors::{IntoPyResult, slice1};

/// Per-history-item explanation tuple:
/// `(history_item_id, history_weight, edge_weight, contribution, relations)`.
pub type ExplainItemTuple = (i32, f32, f32, f32, Vec<String>);

/// Score explanation tuple: `(total_score, bias, residual, contributions)`.
pub type ExplainScoreTuple = (f32, f32, f32, Vec<ExplainItemTuple>);

/// Per-factor explanation tuple: `(factor_index, user_value, item_value, contribution)`.
pub type ExplainFactorItemTuple = (usize, f32, f32, f32);

/// Factor explanation tuple: `(total_score, bias, residual, contributions)`.
pub type ExplainFactorTuple = (f32, f32, f32, Vec<ExplainFactorItemTuple>);

/// Parse a Python `row_norm` string (`"none"`, `"l1"`, `"l2"`) into [`RowNorm`].
pub(crate) fn parse_row_norm(row_norm: &str) -> PyResult<RowNorm> {
    match row_norm.to_ascii_lowercase().as_str() {
        "none" => Ok(RowNorm::None),
        "l1" => Ok(RowNorm::L1),
        "l2" => Ok(RowNorm::L2),
        other => Err(PyValueError::new_err(format!(
            "unknown row_norm '{other}', expected 'none', 'l1', or 'l2'"
        ))),
    }
}

/// Convert a [`RowNorm`] variant into its canonical Python string representation.
pub(crate) fn row_norm_str(norm: RowNorm) -> &'static str {
    match norm {
        RowNorm::None => "none",
        RowNorm::L1 => "l1",
        RowNorm::L2 => "l2",
    }
}

fn validate_sparse_prior(inner: &SparsePrior) -> PyResult<()> {
    let n_items = inner.n_items();
    if i32::try_from(n_items).is_err() {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: n_items ({n_items}) exceeds i32::MAX"
        )));
    }
    let indptr = inner.indptr();
    let indices = inner.indices();
    let data = inner.data();
    if indptr.len() != n_items.saturating_add(1) {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: indptr len ({}) != n_items + 1 ({})",
            indptr.len(),
            n_items.saturating_add(1)
        )));
    }
    if indptr.first().copied() != Some(0) {
        return Err(PyValueError::new_err("invalid SparsePrior state: indptr[0] must be 0"));
    }
    if indptr.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err(
            "invalid SparsePrior state: indptr must be monotonically non-decreasing",
        ));
    }
    let expected_nnz = usize::try_from(*indptr.last().unwrap_or(&0))
        .map_err(|_| PyValueError::new_err("invalid SparsePrior state: indptr last entry exceeds usize"))?;
    if indices.len() != expected_nnz || data.len() != expected_nnz {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: indices len ({}) and data len ({}) must equal indptr last ({expected_nnz})",
            indices.len(),
            data.len()
        )));
    }
    if let Some(&col) = indices.iter().find(|&&c| c < 0 || (c as usize) >= n_items) {
        return Err(PyValueError::new_err(format!(
            "invalid SparsePrior state: column index {col} out of bounds for n_items ({n_items})"
        )));
    }
    if data.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(PyValueError::new_err(
            "invalid SparsePrior state: edge weights must be finite and >= 0",
        ));
    }
    Ok(())
}

fn validate_item_id(item_id: i64, n_items: usize, name: &str) -> PyResult<usize> {
    if item_id < 0 || (item_id as usize) >= n_items {
        return Err(PyValueError::new_err(format!(
            "{name} ({item_id}) out of bounds for n_items={n_items}"
        )));
    }
    Ok(item_id as usize)
}

fn validate_history_ids(hist_ids: &[i32], n_items: usize, name: &str) -> PyResult<()> {
    for (idx, &id) in hist_ids.iter().enumerate() {
        if id < 0 || (id as usize) >= n_items {
            return Err(PyValueError::new_err(format!(
                "{name}[{idx}] ({id}) out of bounds for n_items={n_items}"
            )));
        }
    }
    Ok(())
}

fn normalize_csr_rows(indptr: &[i64], data: &mut [f32], norm: RowNorm) -> PyResult<()> {
    if norm == RowNorm::None || indptr.len() <= 1 {
        return Ok(());
    }
    for row in 0..(indptr.len() - 1) {
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        if start >= end {
            continue;
        }
        let scale = match norm {
            RowNorm::None => 1.0_f64,
            RowNorm::L1 => {
                let sum: f64 = data[start..end].iter().map(|&v| (v as f64).abs()).sum();
                if sum > 0.0 { 1.0 / sum } else { 1.0 }
            }
            RowNorm::L2 => {
                let sum_sq: f64 = data[start..end].iter().map(|&v| (v as f64) * (v as f64)).sum();
                let l2 = sum_sq.sqrt();
                if l2 > 0.0 { 1.0 / l2 } else { 1.0 }
            }
        };
        if !scale.is_finite() {
            return Err(PyValueError::new_err(format!(
                "row normalization produced non-finite scale for row {row}"
            )));
        }
        for val in &mut data[start..end] {
            let scaled = ((*val as f64) * scale) as f32;
            if !scaled.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "row normalization produced non-finite value in row {row}"
                )));
            }
            *val = scaled;
        }
    }
    Ok(())
}

/// Convert a Rust [`ScoreExplanation`] into the zero-overhead Python tuple format.
pub(crate) fn format_score_explanation(
    exp: ScoreExplanation,
    prior: Option<&PySparsePrior>,
    bias: f32,
) -> PyResult<ExplainScoreTuple> {
    let total_f64 = exp.total_score as f64 + bias as f64;
    if !total_f64.is_finite() {
        return Err(PyValueError::new_err("total score with bias is non-finite"));
    }
    let contributions = exp
        .contributions
        .into_iter()
        .map(|c| {
            let rels = prior
                .map(|p| p.resolve_relation_names(&c.relations))
                .unwrap_or_default();
            (c.item_id, c.history_weight, c.edge_weight, c.contribution, rels)
        })
        .collect();
    Ok((total_f64 as f32, bias, exp.residual, contributions))
}

fn serialize_prior_value(prior: &PySparsePrior) -> PyResult<serde_json::Value> {
    let mut map = serde_json::Map::new();
    let inner_val = serde_json::to_value(&prior.inner)
        .map_err(|e| PyValueError::new_err(format!("failed to serialize SparsePrior: {e}")))?;
    map.insert("prior".to_owned(), inner_val);
    map.insert(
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
    Ok(serde_json::Value::Object(map))
}

fn deserialize_prior_value(val: serde_json::Value) -> PyResult<PySparsePrior> {
    let obj = val
        .as_object()
        .ok_or_else(|| PyValueError::new_err("invalid SparsePrior state: expected JSON object"))?;
    let prior_val = obj
        .get("prior")
        .ok_or_else(|| PyValueError::new_err("invalid SparsePrior state: missing 'prior' field"))?;
    let inner: SparsePrior = serde_json::from_value(prior_val.clone())
        .map_err(|e| PyValueError::new_err(format!("failed to deserialize SparsePrior: {e}")))?;
    validate_sparse_prior(&inner)?;
    let relation_names = match obj.get("relation_names") {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str().map(str::to_owned).ok_or_else(|| {
                    PyValueError::new_err("invalid SparsePrior state: relation_names entries must be strings")
                })
            })
            .collect::<PyResult<Vec<String>>>()?,
        Some(_) => {
            return Err(PyValueError::new_err(
                "invalid SparsePrior state: relation_names must be a list of strings",
            ));
        }
        None => Vec::new(),
    };
    Ok(PySparsePrior { inner, relation_names })
}

/// Directed sparse typed item-item prior graph kept resident in Rust.
#[pyclass(name = "SparsePrior", module = "rusket._rusket")]
pub struct PySparsePrior {
    pub(crate) inner: SparsePrior,
    relation_names: Vec<String>,
}

impl PySparsePrior {
    pub(crate) fn resolve_relation_names(&self, rels: &[(u32, f32)]) -> Vec<String> {
        if self.relation_names.is_empty() || rels.is_empty() {
            return Vec::new();
        }
        rels.iter()
            .filter_map(|&(rel_id, _)| self.relation_names.get(rel_id as usize).cloned())
            .collect()
    }
}

#[pymethods]
impl PySparsePrior {
    /// Construct a canonical directed `SparsePrior` from COO edge arrays.
    ///
    /// When `relations` is supplied, unique relation names are sorted lexicographically
    /// and mapped to contiguous `u32` IDs; `relation_weights`, if given alongside
    /// `relations`, must align with that sorted `relation_names` order.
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
        src: PyReadonlyArray1<'py, i32>,
        dst: PyReadonlyArray1<'py, i32>,
        weights: PyReadonlyArray1<'py, f32>,
        n_items: usize,
        relations: Option<Vec<String>>,
        row_norm: &str,
        relation_weights: Option<Vec<f32>>,
        drop_self_edges: bool,
    ) -> PyResult<Self> {
        let src_s = slice1(&src, "src")?;
        let dst_s = slice1(&dst, "dst")?;
        let w_s = slice1(&weights, "weights")?;
        if dst_s.len() != src_s.len() || w_s.len() != src_s.len() {
            return Err(PyValueError::new_err(format!(
                "edge array lengths must match: src={}, dst={}, weights={}",
                src_s.len(),
                dst_s.len(),
                w_s.len()
            )));
        }
        let norm = parse_row_norm(row_norm)?;

        let (relation_names, rel_ids): (Vec<String>, Option<Vec<u32>>) = match relations {
            Some(rel_list) => {
                if rel_list.len() != src_s.len() {
                    return Err(PyValueError::new_err(format!(
                        "relations length ({}) must match src length ({})",
                        rel_list.len(),
                        src_s.len()
                    )));
                }
                let unique: AHashSet<&str> = rel_list.iter().map(String::as_str).collect();
                let mut names: Vec<String> = unique.into_iter().map(str::to_owned).collect();
                names.sort_unstable();
                if u32::try_from(names.len()).is_err() {
                    return Err(PyValueError::new_err("too many unique relations (exceeds u32::MAX)"));
                }
                let name_to_id: AHashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx as u32))
                    .collect();
                let ids: Vec<u32> = rel_list.iter().map(|s| name_to_id[s.as_str()]).collect();
                (names, Some(ids))
            }
            None => (Vec::new(), None),
        };

        let inner = py
            .detach(|| {
                SparsePrior::from_edges(
                    n_items,
                    src_s,
                    dst_s,
                    w_s,
                    rel_ids.as_deref(),
                    relation_weights.as_deref(),
                    drop_self_edges,
                    norm,
                )
            })
            .into_py_result()?;
        Ok(Self { inner, relation_names })
    }

    /// Return relation names attached to directed edge `src -> dst` (empty if absent or out of bounds).
    pub fn relations_for_edge(&self, src: i64, dst: i64) -> PyResult<Vec<String>> {
        if src < 0 || dst < 0 {
            return Err(PyValueError::new_err(format!(
                "src ({src}) and dst ({dst}) must be non-negative"
            )));
        }
        let rels = self.inner.relations_for_edge(src as usize, dst as usize);
        Ok(self.resolve_relation_names(rels))
    }

    /// Number of items (rows and columns) in this prior graph.
    #[getter]
    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    /// Number of stored non-zero directed edges.
    #[getter]
    pub fn nnz(&self) -> usize {
        self.inner.indices().len()
    }

    /// Per-row normalization mode (`"none"`, `"l1"`, or `"l2"`).
    #[getter]
    pub fn row_norm(&self) -> &'static str {
        row_norm_str(self.inner.row_norm())
    }

    /// Sorted list of unique relation names recorded in this prior graph.
    #[getter]
    pub fn relation_names(&self) -> Vec<String> {
        self.relation_names.clone()
    }

    /// Export underlying CSR arrays `(indptr, indices, data)`.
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

    /// Serialize prior graph and relation names to a UTF-8 JSON string.
    pub fn to_json_str(&self) -> PyResult<String> {
        let val = serialize_prior_value(self)?;
        serde_json::to_string(&val).map_err(|e| PyValueError::new_err(format!("failed to serialize SparsePrior: {e}")))
    }

    /// Deserialize a `SparsePrior` from a JSON string produced by `to_json_str()`.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize SparsePrior: {e}")))?;
        deserialize_prior_value(val)
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let val = serialize_prior_value(self)?;
        let bytes = serde_json::to_vec(&val)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize SparsePrior: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize SparsePrior: {e}")))?;
        let decoded = deserialize_prior_value(val)?;
        self.inner = decoded.inner;
        self.relation_names = decoded.relation_names;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let val: serde_json::Value = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize SparsePrior: {e}")))?;
        deserialize_prior_value(val)
    }

    /// Pickle reduction hook.
    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let loader = cls.getattr("_from_bytes")?.unbind();
        let state = self.__getstate__(py)?;
        Ok((loader, (state,)))
    }
}

/// Blend a collaborative-filtering CSR item-item graph with a directed `SparsePrior`.
///
/// Optionally applies per-row normalization (`"none"`, `"l1"`, or `"l2"`) to the
/// blended output rows when `row_norm` is specified (`None` keeps the exact convex
/// combination returned by the Rust core).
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
pub fn blend_csr_graphs<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_items: usize,
    prior: &PySparsePrior,
    weight: f32,
    row_norm: Option<&str>,
    top_k: Option<usize>,
    preserve_empty_prior_rows: bool,
    sort_by_score_desc: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let dt = slice1(&data, "data")?;
    if n_items != prior.inner.n_items() {
        return Err(PyValueError::new_err(format!(
            "n_items ({n_items}) must match prior.n_items ({})",
            prior.inner.n_items()
        )));
    }
    let expected_indptr = n_items
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("n_items + 1 overflows usize"))?;
    if ip.len() != expected_indptr {
        return Err(PyValueError::new_err(format!(
            "indptr length ({}) must equal n_items + 1 ({expected_indptr})",
            ip.len()
        )));
    }
    let norm = match row_norm {
        Some(s) => Some(parse_row_norm(s)?),
        None => None,
    };
    let prior_ref = &prior.inner;
    let (out_ip, out_ix, mut out_dt) = py
        .detach(|| {
            rust_blend_csr_graphs(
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
    if let Some(rn) = norm {
        normalize_csr_rows(&out_ip, &mut out_dt, rn)?;
    }
    Ok((
        out_ip.into_pyarray(py),
        out_ix.into_pyarray(py),
        out_dt.into_pyarray(py),
    ))
}

/// Explain the predicted score `(x * W)[item_id] + bias` for a sparse CSR item-item matrix.
///
/// Returns `(total_score, bias, residual, contributions)` where each contribution tuple is
/// `(history_item_id, history_weight, edge_weight, contribution, relations)`.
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
pub fn explain_csr_score<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    hist_indices: PyReadonlyArray1<'py, i32>,
    hist_weights: PyReadonlyArray1<'py, f32>,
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
    if ip.is_empty() {
        return Err(PyValueError::new_err("w_indptr must have length >= 1"));
    }
    let n_items = ip.len() - 1;
    let target = validate_item_id(item_id, n_items, "item_id")?;
    if h_ids.len() != h_ws.len() {
        return Err(PyValueError::new_err(format!(
            "hist_indices length ({}) != hist_weights length ({})",
            h_ids.len(),
            h_ws.len()
        )));
    }
    validate_history_ids(h_ids, n_items, "hist_indices")?;
    if !bias.is_finite() {
        return Err(PyValueError::new_err(format!("bias must be finite, got {bias}")));
    }
    if let Some(p) = prior
        && p.inner.n_items() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "prior.n_items ({}) must match matrix n_items ({n_items})",
            p.inner.n_items()
        )));
    }
    let prior_ref = prior.map(|p| &p.inner);
    let exp = py
        .detach(|| rust_explain_csr_score(ip, ix, dt, n_items, h_ids, h_ws, target, top_k, sort_by_abs, prior_ref))
        .into_py_result()?;
    format_score_explanation(exp, prior, bias)
}

/// Explain the predicted score `(x * W)[item_id] + bias` for a dense row-major EASE weight matrix.
///
/// Returns `(total_score, bias, residual, contributions)` where each contribution tuple is
/// `(history_item_id, history_weight, edge_weight, contribution, [])`.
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
pub fn explain_dense_ease_score<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'py, f32>,
    n_items: usize,
    hist_indices: PyReadonlyArray1<'py, i32>,
    hist_weights: PyReadonlyArray1<'py, f32>,
    item_id: i64,
    top_k: usize,
    bias: f32,
    sort_by_abs: bool,
) -> PyResult<ExplainScoreTuple> {
    let w = slice1(&weights, "weights")?;
    let h_ids = slice1(&hist_indices, "hist_indices")?;
    let h_ws = slice1(&hist_weights, "hist_weights")?;
    let target = validate_item_id(item_id, n_items, "item_id")?;
    if h_ids.len() != h_ws.len() {
        return Err(PyValueError::new_err(format!(
            "hist_indices length ({}) != hist_weights length ({})",
            h_ids.len(),
            h_ws.len()
        )));
    }
    validate_history_ids(h_ids, n_items, "hist_indices")?;
    if !bias.is_finite() {
        return Err(PyValueError::new_err(format!("bias must be finite, got {bias}")));
    }
    let exp = py
        .detach(|| rust_explain_dense_ease_score(w, n_items, h_ids, h_ws, target, top_k, sort_by_abs))
        .into_py_result()?;
    format_score_explanation(exp, None, bias)
}

/// Explain a latent factor model score `bias + dot(user_vec, item_vec)`.
///
/// Returns `(total_score, bias, residual, contributions)` where each contribution tuple is
/// `(factor_index, user_value, item_value, contribution)`.
#[pyfunction]
#[pyo3(signature = (
    user_vec,
    item_vec,
    top_k = 5,
    bias = 0.0,
    item_id = 0,
    sort_by_abs = true,
))]
pub fn explain_factor_score<'py>(
    py: Python<'py>,
    user_vec: PyReadonlyArray1<'py, f32>,
    item_vec: PyReadonlyArray1<'py, f32>,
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
        .detach(|| rust_explain_factor_score(u, v, item_id as usize, bias, 0.0, 0.0, top_k, sort_by_abs))
        .into_py_result()?;
    let contributions = exp
        .contributions
        .into_iter()
        .map(|c| (c.factor_idx, c.user_val, c.item_val, c.contribution))
        .collect();
    Ok((exp.total_score, exp.bias, exp.residual, contributions))
}

/// Recommend top-`n` items from an unordered basket or weighted history over a CSR item-item graph.
///
/// Returns `(item_ids_i32, scores_f32)`.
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
pub fn recommend_from_items_csr<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    n_items: usize,
    hist_indices: PyReadonlyArray1<'py, i32>,
    hist_weights: Option<PyReadonlyArray1<'py, f32>>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
    positive_only: bool,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let ip = slice1(&w_indptr, "w_indptr")?;
    let ix = slice1(&w_indices, "w_indices")?;
    let dt = slice1(&w_data, "w_data")?;
    let h_ids = slice1(&hist_indices, "hist_indices")?;
    let expected_indptr = n_items
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("n_items + 1 overflows usize"))?;
    if ip.len() != expected_indptr {
        return Err(PyValueError::new_err(format!(
            "w_indptr length ({}) must equal n_items + 1 ({expected_indptr})",
            ip.len()
        )));
    }
    validate_history_ids(h_ids, n_items, "hist_indices")?;
    let h_ws = match hist_weights.as_ref() {
        Some(arr) => {
            let s = slice1(arr, "hist_weights")?;
            if s.len() != h_ids.len() {
                return Err(PyValueError::new_err(format!(
                    "hist_weights length ({}) != hist_indices length ({})",
                    s.len(),
                    h_ids.len()
                )));
            }
            Some(s)
        }
        None => None,
    };
    let mask = match active_mask.as_ref() {
        Some(arr) => {
            let s = slice1(arr, "active_mask")?;
            if s.len() != n_items {
                return Err(PyValueError::new_err(format!(
                    "active_mask length ({}) != n_items ({n_items})",
                    s.len()
                )));
            }
            Some(s)
        }
        None => None,
    };
    let (ids, scores) = py
        .detach(|| {
            rust_recommend_from_items_csr(ip, ix, dt, n_items, h_ids, h_ws, n, exclude_seen, mask, positive_only)
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
