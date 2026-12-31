//! PyO3 bindings for sparse KNN recommenders (`ItemKNN` and `UserKNN`).

use ahash::{AHashMap, AHashSet};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::{checked_csr_row, cmp_score_desc};
use rusket::recommend::{
    KnnMode, fused_gram_top_k, itemknn_recommend_from_csr, itemknn_score_candidates_from_csr,
    itemknn_similar_items_batch_from_csr, itemknn_similar_items_from_csr,
};

use crate::errors::{IntoPyResult, slice1};

fn mat2_i32<'py>(py: Python<'py>, data: Vec<i32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<i32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn mat2_f32<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn pack_batch<'py>(
    py: Python<'py>,
    batch: Vec<(Vec<i32>, Vec<f32>)>,
    n: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let n_queries = batch.len();
    let mut ids_flat = vec![-1i32; n_queries * n];
    let mut scores_flat = vec![f32::NEG_INFINITY; n_queries * n];
    for (q, (ids, scores)) in batch.into_iter().enumerate() {
        let len = ids.len().min(n);
        for k in 0..len {
            ids_flat[q * n + k] = ids[k];
            scores_flat[q * n + k] = scores[k];
        }
    }
    Ok((
        mat2_i32(py, ids_flat, n_queries, n)?,
        mat2_f32(py, scores_flat, n_queries, n)?,
    ))
}

pub(crate) fn exclude_row_slice<'a>(
    exclude_indptr: Option<&'a [i64]>,
    exclude_indices: Option<&'a [i32]>,
    user_id: usize,
) -> PyResult<Option<&'a [i32]>> {
    match (exclude_indptr, exclude_indices) {
        (None, None) => Ok(None),
        (Some(ip_s), Some(ix_s)) => {
            if user_id.checked_add(1).is_none_or(|next| next >= ip_s.len()) {
                return Ok(None);
            }
            let s = usize::try_from(ip_s[user_id])
                .map_err(|_| PyValueError::new_err(format!("negative exclude_indptr[{user_id}]")))?;
            let e = usize::try_from(ip_s[user_id + 1])
                .map_err(|_| PyValueError::new_err(format!("negative exclude_indptr[{}]", user_id + 1)))?;
            if s > e || e > ix_s.len() {
                return Err(PyValueError::new_err(format!(
                    "invalid exclude_indptr slice [{s}..{e}] for indices len {}",
                    ix_s.len()
                )));
            }
            if s == e { Ok(None) } else { Ok(Some(&ix_s[s..e])) }
        }
        _ => Err(PyValueError::new_err(
            "exclude_indptr and exclude_indices must either both be provided or both be None",
        )),
    }
}

fn item_ids_to_usize(item_ids: &[i64], n_items: usize) -> PyResult<Vec<usize>> {
    item_ids
        .iter()
        .map(|&raw| {
            let id = usize::try_from(raw)
                .map_err(|_| PyValueError::new_err(format!("item_id {raw} must be non-negative")))?;
            if id >= n_items {
                return Err(PyValueError::new_err(format!(
                    "item_id {id} out of bounds for n_items={n_items}"
                )));
            }
            Ok(id)
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, k))]
pub fn itemknn_top_k<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let ip = slice1(&indptr, "indptr")?;
    let n_items = ip.len().saturating_sub(1);
    let view = CsrView::new(
        ip,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_items,
        n_items,
    )
    .into_py_result()?;
    let (w_ip, w_ix, w_d) = py
        .detach(|| {
            let n = view.n_rows();
            let mut out_ip = Vec::with_capacity(n + 1);
            let mut out_ix = Vec::new();
            let mut out_d = Vec::new();
            out_ip.push(0i64);
            let mut row_buf: Vec<(i32, f32)> = Vec::new();
            for r in 0..n {
                let s = view.indptr()[r] as usize;
                let e = view.indptr()[r + 1] as usize;
                row_buf.clear();
                for idx in s..e {
                    let c = view.indices()[idx];
                    if c != r as i32 && view.data()[idx].is_finite() {
                        row_buf.push((c, view.data()[idx]));
                    }
                }
                if k == 0 {
                    row_buf.clear();
                } else if row_buf.len() > k {
                    row_buf.select_nth_unstable_by(k - 1, cmp_score_desc);
                    row_buf.truncate(k);
                }
                row_buf.sort_unstable_by(cmp_score_desc);
                for &(c, v) in &row_buf {
                    out_ix.push(c);
                    out_d.push(v);
                }
                out_ip.push(out_ix.len() as i64);
            }
            Ok::<_, rusket::Error>((out_ip, out_ix, out_d))
        })
        .into_py_result()?;
    Ok((w_ip.into_pyarray(py), w_ix.into_pyarray(py), w_d.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, n_users, n_items, k))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_gram_top_k<'py>(
    py: Python<'py>,
    a_indptr: PyReadonlyArray1<'py, i64>,
    a_indices: PyReadonlyArray1<'py, i32>,
    a_data: PyReadonlyArray1<'py, f32>,
    b_indptr: PyReadonlyArray1<'py, i64>,
    b_indices: PyReadonlyArray1<'py, i32>,
    b_data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let a = CsrView::new(
        slice1(&a_indptr, "a_indptr")?,
        slice1(&a_indices, "a_indices")?,
        slice1(&a_data, "a_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let b = CsrView::new(
        slice1(&b_indptr, "b_indptr")?,
        slice1(&b_indices, "b_indices")?,
        slice1(&b_data, "b_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let csr = py
        .detach(|| fused_gram_top_k(&a, &b, KnnMode::Item, k, 0.0))
        .into_py_result()?;
    let (ip, ix, d) = csr.into_parts();
    Ok((ip.into_pyarray(py), ix.into_pyarray(py), d.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    user_indptr: PyReadonlyArray1<'py, i64>,
    user_indices: PyReadonlyArray1<'py, i32>,
    user_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    n_items: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_d = slice1(&w_data, "w_data")?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_ix = slice1(&user_indices, "user_indices")?;
    let u_d = slice1(&user_data, "user_data")?;
    let (row_ix, row_d) = checked_csr_row(u_ip, u_ix, u_d, user_id, n_items).into_py_result()?;
    let exc_ip = exclude_indptr
        .as_ref()
        .map(|a| slice1(a, "exclude_indptr"))
        .transpose()?;
    let exc_ix = exclude_indices
        .as_ref()
        .map(|a| slice1(a, "exclude_indices"))
        .transpose()?;
    let excl = exclude_row_slice(exc_ip, exc_ix, user_id)?;
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
    let (ids, scores) = py
        .detach(|| itemknn_recommend_from_csr(w_ip, w_ix, w_d, n_items, row_ix, row_d, n, excl, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_id, n, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_similar_items<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    item_id: usize,
    n: usize,
    n_items: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_d = slice1(&w_data, "w_data")?;
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
    let (ids, scores) = py
        .detach(|| itemknn_similar_items_from_csr(w_ip, w_ix, w_d, n_items, item_id, n, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_ids, n, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_similar_items_batch<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    item_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    n_items: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_d = slice1(&w_data, "w_data")?;
    let q_ids = item_ids_to_usize(slice1(&item_ids, "item_ids")?, n_items)?;
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
    let batch = py
        .detach(|| itemknn_similar_items_batch_from_csr(w_ip, w_ix, w_d, n_items, &q_ids, n, mask))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, candidate_ids, n_items))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_score_candidates<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    user_indptr: PyReadonlyArray1<'py, i64>,
    user_indices: PyReadonlyArray1<'py, i32>,
    user_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    candidate_ids: PyReadonlyArray1<'py, i32>,
    n_items: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_d = slice1(&w_data, "w_data")?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_ix = slice1(&user_indices, "user_indices")?;
    let u_d = slice1(&user_data, "user_data")?;
    let (row_ix, row_d) = checked_csr_row(u_ip, u_ix, u_d, user_id, n_items).into_py_result()?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let scores = py
        .detach(|| itemknn_score_candidates_from_csr(w_ip, w_ix, w_d, n_items, row_ix, row_d, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, k))]
pub fn userknn_top_k<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    itemknn_top_k(py, indptr, indices, data, k)
}

#[pyfunction]
#[pyo3(signature = (a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, n_users, n_items, k))]
#[allow(clippy::too_many_arguments)]
pub fn userknn_gram_top_k<'py>(
    py: Python<'py>,
    a_indptr: PyReadonlyArray1<'py, i64>,
    a_indices: PyReadonlyArray1<'py, i32>,
    a_data: PyReadonlyArray1<'py, f32>,
    b_indptr: PyReadonlyArray1<'py, i64>,
    b_indices: PyReadonlyArray1<'py, i32>,
    b_data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let a = CsrView::new(
        slice1(&a_indptr, "a_indptr")?,
        slice1(&a_indices, "a_indices")?,
        slice1(&a_data, "a_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let b = CsrView::new(
        slice1(&b_indptr, "b_indptr")?,
        slice1(&b_indices, "b_indices")?,
        slice1(&b_data, "b_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let csr = py
        .detach(|| fused_gram_top_k(&a, &b, KnnMode::User, k, 0.0))
        .into_py_result()?;
    let (ip, ix, d) = csr.into_parts();
    Ok((ip.into_pyarray(py), ix.into_pyarray(py), d.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn userknn_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    user_indptr: PyReadonlyArray1<'py, i64>,
    user_indices: PyReadonlyArray1<'py, i32>,
    user_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    n_items: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_d = slice1(&w_data, "w_data")?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_ix = slice1(&user_indices, "user_indices")?;
    let u_d = slice1(&user_data, "user_data")?;
    let n_users_w = w_ip.len().saturating_sub(1);
    let n_users_u = u_ip.len().saturating_sub(1);
    if user_id >= n_users_w || user_id >= n_users_u {
        return Err(PyValueError::new_err(format!(
            "user_id {user_id} out of bounds for n_users_w={n_users_w}, n_users_u={n_users_u}"
        )));
    }
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
    if let Some(m) = mask
        && m.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "active_mask length ({}) != n_items ({n_items})",
            m.len()
        )));
    }
    let exc_ip = exclude_indptr
        .as_ref()
        .map(|a| slice1(a, "exclude_indptr"))
        .transpose()?;
    let exc_ix = exclude_indices
        .as_ref()
        .map(|a| slice1(a, "exclude_indices"))
        .transpose()?;
    let excl = exclude_row_slice(exc_ip, exc_ix, user_id)?;

    let (ids, scores) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<f32>)> {
            let (nbrs, sims) = checked_csr_row(w_ip, w_ix, w_d, user_id, n_users_w)?;
            if n == 0 || n_items == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut acc: AHashMap<i32, f64> = AHashMap::new();
            for (&v_raw, &sim) in nbrs.iter().zip(sims.iter()) {
                let v = v_raw as usize;
                if v >= n_users_u {
                    continue;
                }
                let (v_items, v_vals) = checked_csr_row(u_ip, u_ix, u_d, v, n_items)?;
                if sim == 0.0 {
                    continue;
                }
                for (&item_raw, &v_val) in v_items.iter().zip(v_vals.iter()) {
                    *acc.entry(item_raw).or_insert(0.0) += (sim as f64) * (v_val as f64);
                }
            }
            if acc.is_empty() {
                return Ok((Vec::new(), Vec::new()));
            }
            let excl_set: Option<AHashSet<i32>> = excl.and_then(|ex| {
                if ex.windows(2).all(|w| w[0] <= w[1]) {
                    None
                } else {
                    Some(ex.iter().copied().collect())
                }
            });
            let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(acc.len());
            for (id, s) in acc {
                let sf = s as f32;
                if sf <= 0.0 || !sf.is_finite() {
                    continue;
                }
                if mask.is_some_and(|m| !m[id as usize]) {
                    continue;
                }
                if let Some(ref set) = excl_set {
                    if set.contains(&id) {
                        continue;
                    }
                } else if let Some(ex) = excl
                    && ex.binary_search(&id).is_ok()
                {
                    continue;
                }
                candidates.push((id, sf));
            }
            if candidates.len() > n {
                candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
                candidates.truncate(n);
            }
            candidates.sort_unstable_by(cmp_score_desc);
            Ok(candidates.into_iter().unzip())
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
