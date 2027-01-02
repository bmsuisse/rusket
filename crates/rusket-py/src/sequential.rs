use ahash::AHashSet;
use numpy::{IntoPyArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::data::Sequences;
use rusket::math::scoring::top_k_from_scores;
use rusket::math::simd;
use rusket::sequential::{
    Bert4Rec, Bert4RecModel, ContextSlotMatch, Fpmc, Gru4Rec, Gru4RecModel, Gru4RecWarmStart, SasRec, SasRecModel,
};

use crate::common::{
    Arr1F32, Arr2F32, Arr2I64, R1I32, R1I64, R2F32, decode_err, encode_err, invalid_state_err, pack_batch_i64_shifted,
    pack_batch_pairs_i64, pickle_reduce, write_onnx_files,
};
use crate::errors::{IntoPyResult, reshape2, slice1, slice2};

fn nested_to_sequences(
    seqs: &[Vec<usize>],
    timestamps: Option<&[Vec<i64>]>,
    n_items: usize,
    one_based: bool,
) -> PyResult<Sequences> {
    let n_users = seqs.len();
    let mut indptr = Vec::with_capacity(n_users + 1);
    let mut items = Vec::new();
    let mut ts_flat = timestamps.map(|_| Vec::new());
    indptr.push(0i64);

    for (u, seq) in seqs.iter().enumerate() {
        let ts_row = match timestamps {
            Some(all_ts) => {
                let row = all_ts
                    .get(u)
                    .ok_or_else(|| PyValueError::new_err("timestamps length must match sequences length"))?;
                if one_based && row.len() != seq.len() {
                    return Err(PyValueError::new_err(format!(
                        "timestamps[{u}] length ({}) != sequences[{u}] length ({})",
                        row.len(),
                        seq.len()
                    )));
                }
                Some(row)
            }
            None => None,
        };

        if one_based {
            for (pos, &raw) in seq.iter().enumerate() {
                if raw == 0 || raw > n_items {
                    continue;
                }
                items.push((raw - 1) as i32);
                if let (Some(row), Some(dst)) = (ts_row, ts_flat.as_mut()) {
                    dst.push(row[pos]);
                }
            }
        } else {
            items.extend(seq.iter().map(|&it| it as i32));
            if let (Some(row), Some(dst)) = (ts_row, ts_flat.as_mut()) {
                dst.extend_from_slice(row);
            }
        }
        indptr.push(items.len() as i64);
    }

    Sequences::new(indptr, items, ts_flat, n_users, n_items).into_py_result()
}

fn prepend_pad_row(raw: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * dim);
    out.extend(std::iter::repeat_n(0.0f32, dim));
    out.extend_from_slice(raw);
    out
}

#[allow(clippy::too_many_arguments)]
fn mean_pool_topk(
    emb: &[f32],
    n_emb_rows: usize,
    dim: usize,
    sequences: &[Vec<usize>],
    n_items: usize,
    max_seq: usize,
    k: usize,
    exclude_seen: bool,
    extra_tok: Option<usize>,
) -> (Vec<i64>, Vec<f32>) {
    let n_users = sequences.len();
    let mut out_ids = vec![-1i64; n_users * k];
    let mut out_scores = vec![f32::NEG_INFINITY; n_users * k];
    let max_item = n_items.min(n_emb_rows.saturating_sub(1));

    let mut query = vec![0.0f32; dim];
    let mut scores = vec![f32::NEG_INFINITY; max_item + 1];
    let mut seen = AHashSet::new();

    for (u, seq) in sequences.iter().enumerate() {
        query.fill(0.0);
        let mut count = 0usize;
        if exclude_seen {
            seen.clear();
            for &it in seq {
                if it > 0 && it <= max_item {
                    seen.insert(it as i32);
                }
            }
        }
        let start = seq.len().saturating_sub(max_seq);
        for &it in &seq[start..] {
            if it > 0 && it <= max_item {
                simd::axpy(1.0, &emb[it * dim..(it + 1) * dim], &mut query);
                count += 1;
            }
        }
        if let Some(tok) = extra_tok
            && tok < n_emb_rows
        {
            simd::axpy(1.0, &emb[tok * dim..(tok + 1) * dim], &mut query);
            count += 1;
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            for v in &mut query {
                *v *= inv;
            }
        }
        scores[0] = f32::NEG_INFINITY;
        for i in 1..=max_item {
            scores[i] = if exclude_seen && seen.contains(&(i as i32)) {
                f32::NEG_INFINITY
            } else {
                simd::dot(&query, &emb[i * dim..(i + 1) * dim])
            };
        }
        let (ids, vals) = top_k_from_scores(&scores, k, None);
        for (rank, (id, s)) in ids.into_iter().zip(vals).enumerate() {
            out_ids[u * k + rank] = id as i64;
            out_scores[u * k + rank] = s;
        }
    }
    (out_ids, out_scores)
}

// --- FPMC ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, timestamps, n_users, n_items, factors, max_time_steps, learning_rate, regularization, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fpmc_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    timestamps: Option<R1I64<'py>>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    max_time_steps: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr2F32<'py>,
    Option<Arr2F32<'py>>,
)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?.to_vec();
    let ix = slice1(&indices, "indices")?.to_vec();
    let ts = timestamps
        .as_ref()
        .map(|t| slice1(t, "timestamps").map(<[i64]>::to_vec))
        .transpose()?;
    let seqs = Sequences::new(ip, ix, ts, n_users, n_items).into_py_result()?;
    let m = py
        .detach(|| {
            Fpmc::new(factors)
                .with_learning_rate(learning_rate)
                .with_regularization(regularization)
                .with_iterations(iterations)
                .with_seed(seed)
                .with_max_time_steps(max_time_steps)
                .fit(&seqs)
        })
        .into_py_result()?;
    let vt = match m.time_factors() {
        Some(t) if max_time_steps > 0 => Some(reshape2(py, t.to_vec(), max_time_steps, factors)?),
        _ => None,
    };
    Ok((
        reshape2(py, m.user_factors().to_vec(), n_users, factors)?,
        reshape2(py, m.item_user_factors().to_vec(), n_items, factors)?,
        reshape2(py, m.item_next_factors().to_vec(), n_items, factors)?,
        reshape2(py, m.item_prev_factors().to_vec(), n_items, factors)?,
        vt,
    ))
}

// --- Legacy flat SASRec & BERT4Rec ---

#[pyfunction]
#[pyo3(signature = (sequences, timestamps, n_items, factors, n_layers, max_seq, max_time_steps, learning_rate, lambda_, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn sasrec_fit<'py>(
    py: Python<'py>,
    sequences: Vec<Vec<usize>>,
    timestamps: Option<Vec<Vec<i64>>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    max_seq: usize,
    max_time_steps: usize,
    learning_rate: f32,
    lambda_: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(Arr2F32<'py>, Option<Arr2F32<'py>>)> {
    let _ = verbose;
    let seqs = nested_to_sequences(&sequences, timestamps.as_deref(), n_items + 1, false)?;
    let m = py
        .detach(|| {
            SasRec::new(factors)
                .with_n_layers(n_layers)
                .with_max_seq(max_seq)
                .with_learning_rate(learning_rate)
                .with_lambda(lambda_)
                .with_iterations(iterations)
                .with_seed(seed)
                .with_max_time_steps(max_time_steps)
                .fit(&seqs)
        })
        .into_py_result()?;
    let n_rows = m.item_embeddings().len() / factors.max(1);
    let item_emb = reshape2(py, m.item_embeddings().to_vec(), n_rows, factors)?;
    let time_emb = match m.time_embeddings() {
        Some(t) if max_time_steps > 0 => Some(reshape2(py, t.to_vec(), max_time_steps, factors)?),
        _ => None,
    };
    Ok((item_emb, time_emb))
}

#[pyfunction]
#[pyo3(signature = (item_emb_matrix, time_emb_matrix, sequences, timestamps, max_seq, max_time_steps, exclude_seen, n_items, k))]
#[allow(clippy::too_many_arguments)]
pub fn sasrec_predict<'py>(
    py: Python<'py>,
    item_emb_matrix: R2F32<'py>,
    time_emb_matrix: Option<R2F32<'py>>,
    sequences: Vec<Vec<usize>>,
    timestamps: Option<Vec<Vec<i64>>>,
    max_seq: usize,
    max_time_steps: usize,
    exclude_seen: bool,
    n_items: usize,
    k: usize,
) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
    let _ = (time_emb_matrix, timestamps, max_time_steps);
    let (n_rows, dim) = (item_emb_matrix.shape()[0], item_emb_matrix.shape()[1]);
    let emb = slice2(&item_emb_matrix, "item_emb_matrix")?;
    let n_users = sequences.len();
    let (ids, scores) =
        py.detach(|| mean_pool_topk(emb, n_rows, dim, &sequences, n_items, max_seq, k, exclude_seen, None));
    Ok((reshape2(py, ids, n_users, k)?, reshape2(py, scores, n_users, k)?))
}

#[pyfunction]
#[pyo3(signature = (sequences, n_items, factors, n_layers, max_seq, mask_prob, learning_rate, lambda_, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn bert4rec_fit<'py>(
    py: Python<'py>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    max_seq: usize,
    mask_prob: f32,
    learning_rate: f32,
    lambda_: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<Arr2F32<'py>> {
    let _ = verbose;
    let seqs = nested_to_sequences(&sequences, None, n_items + 1, false)?;
    let m = py
        .detach(|| {
            Bert4Rec::new(factors)
                .with_n_layers(n_layers)
                .with_max_seq(max_seq)
                .with_mask_prob(mask_prob)
                .with_learning_rate(learning_rate)
                .with_lambda(lambda_)
                .with_iterations(iterations)
                .with_seed(seed)
                .fit(&seqs)
        })
        .into_py_result()?;
    let n_rows = m.item_embeddings().len() / factors.max(1);
    let target_rows = n_rows.max(n_items + 2);
    let mut emb = m.item_embeddings().to_vec();
    if emb.len() < target_rows * factors {
        emb.resize(target_rows * factors, 0.0f32);
    }
    reshape2(py, emb, target_rows, factors)
}

#[pyfunction]
#[pyo3(signature = (item_emb_matrix, sequences, max_seq, exclude_seen, n_items, k))]
pub fn bert4rec_predict<'py>(
    py: Python<'py>,
    item_emb_matrix: R2F32<'py>,
    sequences: Vec<Vec<usize>>,
    max_seq: usize,
    exclude_seen: bool,
    n_items: usize,
    k: usize,
) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
    let (n_rows, dim) = (item_emb_matrix.shape()[0], item_emb_matrix.shape()[1]);
    let emb = slice2(&item_emb_matrix, "item_emb_matrix")?;
    let n_users = sequences.len();
    let mask_tok = (n_items + 1 < n_rows).then_some(n_items + 1);
    let (ids, scores) = py.detach(|| {
        mean_pool_topk(
            emb,
            n_rows,
            dim,
            &sequences,
            n_items,
            max_seq,
            k,
            exclude_seen,
            mask_tok,
        )
    });
    Ok((reshape2(py, ids, n_users, k)?, reshape2(py, scores, n_users, k)?))
}

// --- Resident SASRec ---

#[pyclass(name = "SasRecModel", module = "rusket._rusket")]
pub struct PySasRecModel {
    inner: SasRecModel,
}

#[pymethods]
impl PySasRecModel {
    #[pyo3(signature = (sequences, k, exclude_seen = true, timestamps = None))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        sequences: Vec<Vec<usize>>,
        k: usize,
        exclude_seen: bool,
        timestamps: Option<Vec<Vec<i64>>>,
    ) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
        let seqs = nested_to_sequences(&sequences, timestamps.as_deref(), self.inner.n_items(), true)?;
        let rows = py
            .detach(|| self.inner.recommend_batch(&seqs, k, exclude_seen))
            .into_py_result()?;
        // Shift 0-based Rust IDs back to 1-based Python IDs.
        pack_batch_i64_shifted(py, rows, k, 1)
    }

    pub fn item_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        let d = self.inner.factors();
        let rows = self.inner.n_items() + 1;
        reshape2(py, prepend_pad_row(self.inner.item_embeddings(), rows, d), rows, d)
    }

    pub fn position_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        reshape2(
            py,
            self.inner.position_embeddings().to_vec(),
            self.inner.max_seq(),
            self.inner.factors(),
        )
    }

    pub fn time_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Option<Arr2F32<'py>>> {
        match self.inner.time_embeddings() {
            Some(s) => Ok(Some(reshape2(
                py,
                s.to_vec(),
                self.inner.max_time_steps(),
                self.inner.factors(),
            )?)),
            None => Ok(None),
        }
    }

    pub fn export_onnx(&self, path: &str) -> PyResult<()> {
        let (model_bytes, ext_bytes) = rusket::onnx::export_sasrec_onnx(&self.inner).into_py_result()?;
        write_onnx_files(path, &model_bytes, &ext_bytes)
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| encode_err("SasRecModel", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: SasRecModel = serde_json::from_str(s).map_err(|e| decode_err("SasRecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("SasRecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner).map_err(|e| encode_err("SasRecModel", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::_from_bytes(state)?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: SasRecModel = serde_json::from_slice(state).map_err(|e| decode_err("SasRecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("SasRecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

#[pyfunction]
#[pyo3(signature = (sequences, timestamps, n_items, factors, n_layers, n_heads, max_seq, dropout, max_time_steps, learning_rate, weight_decay, n_negatives, gbce_t, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn sasrec_fit_model(
    py: Python<'_>,
    sequences: Vec<Vec<usize>>,
    timestamps: Option<Vec<Vec<i64>>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    n_heads: usize,
    max_seq: usize,
    dropout: f32,
    max_time_steps: usize,
    learning_rate: f32,
    weight_decay: f32,
    n_negatives: usize,
    gbce_t: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<PySasRecModel> {
    let _ = verbose;
    let seqs = nested_to_sequences(&sequences, timestamps.as_deref(), n_items, true)?;
    let inner = py
        .detach(|| {
            SasRec::new(factors)
                .with_n_layers(n_layers)
                .with_n_heads(n_heads)
                .with_max_seq(max_seq)
                .with_dropout(dropout)
                .with_max_time_steps(max_time_steps)
                .with_learning_rate(learning_rate)
                .with_weight_decay(weight_decay)
                .with_n_negatives(n_negatives)
                .with_gbce_t(gbce_t)
                .with_iterations(iterations)
                .with_seed(seed)
                .fit(&seqs)
        })
        .into_py_result()?;
    Ok(PySasRecModel { inner })
}

// --- Resident BERT4Rec ---

#[pyclass(name = "Bert4RecModel", module = "rusket._rusket")]
pub struct PyBert4RecModel {
    inner: Bert4RecModel,
}

#[pymethods]
impl PyBert4RecModel {
    #[pyo3(signature = (sequences, k, exclude_seen = true))]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        sequences: Vec<Vec<usize>>,
        k: usize,
        exclude_seen: bool,
    ) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
        let seqs = nested_to_sequences(&sequences, None, self.inner.n_items(), true)?;
        let rows = py
            .detach(|| self.inner.recommend_batch(&seqs, k, exclude_seen))
            .into_py_result()?;
        pack_batch_i64_shifted(py, rows, k, 1)
    }

    pub fn item_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        let d = self.inner.factors();
        let rows = self.inner.n_items() + 2;
        reshape2(py, prepend_pad_row(self.inner.item_embeddings(), rows, d), rows, d)
    }

    pub fn position_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        reshape2(
            py,
            self.inner.position_embeddings().to_vec(),
            self.inner.max_seq(),
            self.inner.factors(),
        )
    }

    pub fn export_onnx(&self, path: &str) -> PyResult<()> {
        let (model_bytes, ext_bytes) = rusket::onnx::export_bert4rec_onnx(&self.inner).into_py_result()?;
        write_onnx_files(path, &model_bytes, &ext_bytes)
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| encode_err("Bert4RecModel", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: Bert4RecModel = serde_json::from_str(s).map_err(|e| decode_err("Bert4RecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("Bert4RecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner).map_err(|e| encode_err("Bert4RecModel", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::_from_bytes(state)?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: Bert4RecModel = serde_json::from_slice(state).map_err(|e| decode_err("Bert4RecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("Bert4RecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

#[pyfunction]
#[pyo3(signature = (sequences, n_items, factors, n_layers, n_heads, max_seq, dropout, mask_prob, learning_rate, weight_decay, n_negatives, gbce_t, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn bert4rec_fit_model(
    py: Python<'_>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    n_heads: usize,
    max_seq: usize,
    dropout: f32,
    mask_prob: f32,
    learning_rate: f32,
    weight_decay: f32,
    n_negatives: usize,
    gbce_t: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<PyBert4RecModel> {
    let _ = verbose;
    let seqs = nested_to_sequences(&sequences, None, n_items, true)?;
    let inner = py
        .detach(|| {
            Bert4Rec::new(factors)
                .with_n_layers(n_layers)
                .with_n_heads(n_heads)
                .with_max_seq(max_seq)
                .with_dropout(dropout)
                .with_mask_prob(mask_prob)
                .with_learning_rate(learning_rate)
                .with_weight_decay(weight_decay)
                .with_n_negatives(n_negatives)
                .with_gbce_t(gbce_t)
                .with_iterations(iterations)
                .with_seed(seed)
                .fit(&seqs)
        })
        .into_py_result()?;
    Ok(PyBert4RecModel { inner })
}

// --- Resident GRU4Rec ---

#[pyclass(name = "Gru4RecModel", module = "rusket._rusket")]
pub struct PyGru4RecModel {
    inner: Gru4RecModel,
}

#[pymethods]
impl PyGru4RecModel {
    #[pyo3(signature = (prefixes, k, users = None, contexts = None, exclude_seen = false, active_items = None, multi_contexts = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        k: usize,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        exclude_seen: bool,
        active_items: Option<Vec<usize>>,
        multi_contexts: Option<Vec<Vec<usize>>>,
    ) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
        let active: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
        let rows = py.detach(|| match &multi_contexts {
            Some(mc) => self.inner.recommend_batch_multi(
                &prefixes,
                users.as_deref(),
                Some(mc.as_slice()),
                k,
                exclude_seen,
                active.as_ref(),
            ),
            None => self.inner.recommend_batch(
                &prefixes,
                users.as_deref(),
                contexts.as_deref(),
                k,
                exclude_seen,
                active.as_ref(),
            ),
        });
        pack_batch_pairs_i64(py, rows, k)
    }

    #[pyo3(signature = (prefixes, users = None, contexts = None, multi_contexts = None))]
    pub fn score_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        multi_contexts: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Arr2F32<'py>> {
        let n = prefixes.len();
        let n_items = self.inner.n_items();
        let logits = py.detach(|| {
            let mut buf = vec![0.0f32; n * n_items];
            for (i, pref) in prefixes.iter().enumerate() {
                let u = users.as_deref().and_then(|us| us.get(i).copied()).unwrap_or(0);
                let dst = &mut buf[i * n_items..(i + 1) * n_items];
                match &multi_contexts {
                    Some(mc) => {
                        let slot_vals = mc.get(i).map(Vec::as_slice).unwrap_or(&[]);
                        self.inner.score_prefix_multi_into(pref, u, slot_vals, dst);
                    }
                    None => {
                        let c = contexts.as_deref().and_then(|cs| cs.get(i).copied()).unwrap_or(0);
                        self.inner.score_prefix_multi_into(pref, u, &[c], dst);
                    }
                }
            }
            buf
        });
        reshape2(py, logits, n, n_items)
    }

    #[pyo3(signature = (prefixes, users = None, contexts = None, multi_contexts = None))]
    pub fn predict_end_probabilities<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        multi_contexts: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Arr1F32<'py>> {
        if !self.inner.has_eos_head() {
            return Err(PyRuntimeError::new_err(
                "GRU4Rec model was trained without an EOS head (predict_end=False).",
            ));
        }
        let probs = py.detach(|| match &multi_contexts {
            Some(mc) => self
                .inner
                .predict_end_probabilities_batch(&prefixes, users.as_deref(), Some(mc.as_slice())),
            None => {
                let wrapped: Option<Vec<Vec<usize>>> = contexts.map(|cs| cs.into_iter().map(|c| vec![c]).collect());
                self.inner
                    .predict_end_probabilities_batch(&prefixes, users.as_deref(), wrapped.as_deref())
            }
        });
        Ok(probs.into_pyarray(py))
    }

    pub fn has_eos_head(&self) -> bool {
        self.inner.has_eos_head()
    }

    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    pub fn n_aux_tokens(&self) -> usize {
        self.inner.n_aux_tokens()
    }

    pub fn n_context_slots(&self) -> usize {
        self.inner.n_context_slots()
    }

    pub fn is_quantized_int8(&self) -> bool {
        self.inner.is_quantized_int8()
    }

    pub fn quantize_int8(&self) -> Self {
        Self {
            inner: self.inner.with_quantized_int8(),
        }
    }

    pub fn quantize_int8_inplace(&mut self) {
        self.inner.quantize_int8();
    }

    pub fn item_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        let rows = self.inner.n_items() + self.inner.n_aux_tokens() + 3;
        reshape2(py, self.inner.item_embeddings().to_vec(), rows, self.inner.factors())
    }

    pub fn user_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        reshape2(
            py,
            self.inner.user_embeddings().to_vec(),
            self.inner.n_users() + 1,
            self.inner.factors(),
        )
    }

    pub fn context_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Arr2F32<'py>> {
        reshape2(
            py,
            self.inner.context_embeddings().to_vec(),
            self.inner.n_contexts() + 1,
            self.inner.factors(),
        )
    }

    pub fn context_slot_embeddings<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Arr2F32<'py>> {
        let tbl = self
            .inner
            .context_slot_embeddings(slot)
            .ok_or_else(|| PyValueError::new_err(format!("context slot {slot} out of range")))?;
        let d = self.inner.factors();
        reshape2(py, tbl.to_vec(), tbl.len() / d, d)
    }

    #[pyo3(signature = (path, quantize = None))]
    pub fn export_onnx(&self, path: &str, quantize: Option<&str>) -> PyResult<()> {
        let use_int8 = match quantize {
            None => self.inner.is_quantized_int8(),
            Some("int8") => true,
            Some("fp32") => false,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "Unsupported quantize mode {other:?}; expected None, 'fp32', or 'int8'."
                )));
            }
        };
        let (model_bytes, ext_bytes) = if use_int8 {
            rusket::onnx::export_gru4rec_onnx_int8(&self.inner).into_py_result()?
        } else {
            rusket::onnx::export_gru4rec_onnx(&self.inner).into_py_result()?
        };
        write_onnx_files(path, &model_bytes, &ext_bytes)
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| encode_err("Gru4RecModel", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: Gru4RecModel = serde_json::from_str(s).map_err(|e| decode_err("Gru4RecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("Gru4RecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner).map_err(|e| encode_err("Gru4RecModel", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::_from_bytes(state)?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: Gru4RecModel = serde_json::from_slice(state).map_err(|e| decode_err("Gru4RecModel", e))?;
        inner.validate().map_err(|e| invalid_state_err("Gru4RecModel", e))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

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
    n_aux_tokens = 0,
    predict_end = true,
    multi_contexts = None,
    context_slot_sizes = None,
    aux_matches = None,
    context_slot_matches = None,
))]
#[allow(clippy::too_many_arguments)]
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
    n_aux_tokens: usize,
    predict_end: bool,
    multi_contexts: Option<Vec<Vec<usize>>>,
    context_slot_sizes: Option<Vec<usize>>,
    aux_matches: Option<Vec<(usize, usize)>>,
    context_slot_matches: Option<Vec<ContextSlotMatch>>,
) -> PyResult<PyGru4RecModel> {
    let prev = warm_start_model.map(|m| m.inner.clone());
    let i_match = item_matches.unwrap_or_default();
    let a_match = aux_matches.unwrap_or_default();
    let u_match = user_matches.unwrap_or_default();
    let c_slot_match = context_slot_matches.unwrap_or_else(|| {
        context_matches
            .filter(|v| !v.is_empty())
            .map(|v| vec![(0usize, 0usize, v)])
            .unwrap_or_default()
    });
    let slot_sizes = context_slot_sizes.unwrap_or_else(|| vec![n_contexts]);
    let multi_ctx = multi_contexts.or_else(|| contexts.map(|cs| cs.into_iter().map(|c| vec![c]).collect()));

    let inner = py
        .detach(|| {
            let ws = prev.as_ref().map(|p| Gru4RecWarmStart {
                prev: p,
                item_matches: &i_match,
                aux_matches: &a_match,
                user_matches: &u_match,
                context_slot_matches: &c_slot_match,
            });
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
                .with_predict_end(predict_end)
                .with_seed(seed)
                .fit_extended(
                    &sequences,
                    n_items,
                    n_aux_tokens,
                    users.as_deref(),
                    n_users,
                    multi_ctx.as_deref(),
                    &slot_sizes,
                    ws.as_ref(),
                    &rusket::progress::NoopProgress,
                )
        })
        .into_py_result()?;
    Ok(PyGru4RecModel { inner })
}
