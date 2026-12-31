//! PyO3 bindings for graph-based recommenders: `RP3Beta` and `GFCF`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::checked_csr_row;
use rusket::recommend::{
    Gfcf, Rp3Beta, gfcf_recommend_batch_from_slices, gfcf_recommend_from_slices, gfcf_score_candidates_from_slices,
    gfcf_similar_items_batch_from_slices, gfcf_similar_items_from_slices, rp3beta_recommend_batch_from_csr,
    rp3beta_recommend_from_csr, rp3beta_score_candidates_from_csr, rp3beta_similar_items_batch_from_csr,
    rp3beta_similar_items_from_csr,
};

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

fn pack_batch<'py>(
    py: Python<'py>,
    batch: Vec<(Vec<i32>, Vec<f32>)>,
    n: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let n_rows = batch.len();
    let total = n_rows
        .checked_mul(n)
        .ok_or_else(|| PyValueError::new_err("batch output size overflow"))?;
    let mut ids_flat = vec![-1i32; total];
    let mut scores_flat = vec![f32::NEG_INFINITY; total];
    for (r, (ids, scores)) in batch.into_iter().enumerate() {
        let len = ids.len().min(n);
        for k in 0..len {
            ids_flat[r * n + k] = ids[k];
            scores_flat[r * n + k] = scores[k];
        }
    }
    Ok((mat2_i32(py, ids_flat, n_rows, n)?, mat2(py, scores_flat, n_rows, n)?))
}

fn ids_to_usize(ids: &[i64], name: &str) -> PyResult<Vec<usize>> {
    ids.iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err(format!("{name} must be non-negative"))))
        .collect()
}

fn exclude_row_opt<'a>(
    exc_indptr: Option<&'a [i64]>,
    exc_indices: Option<&'a [i32]>,
    user_id: usize,
) -> PyResult<Option<&'a [i32]>> {
    match (exc_indptr, exc_indices) {
        (None, None) => Ok(None),
        (Some(indptr), Some(indices)) => {
            if user_id.checked_add(1).is_none_or(|next| next >= indptr.len()) {
                return Ok(None);
            }
            let start =
                usize::try_from(indptr[user_id]).map_err(|_| PyValueError::new_err("negative exc_indptr entry"))?;
            let end =
                usize::try_from(indptr[user_id + 1]).map_err(|_| PyValueError::new_err("negative exc_indptr entry"))?;
            if start >= end {
                return Ok(None);
            }
            if end > indices.len() {
                return Err(PyValueError::new_err("exc_indptr range exceeds exc_indices length"));
            }
            Ok(Some(&indices[start..end]))
        }
        _ => Err(PyValueError::new_err(
            "exc_indptr and exc_indices must either both be provided or both be None",
        )),
    }
}

fn mask_slice<'py>(mask: &'py Option<PyReadonlyArray1<'py, bool>>) -> PyResult<Option<&'py [bool]>> {
    mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()
}

// ---------------------------------------------------------------------------
// RP3Beta
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, alpha, beta, top_k, normalize_similarity))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    alpha: f32,
    beta: f32,
    top_k: usize,
    normalize_similarity: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let view = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let model = py
        .detach(|| {
            Rp3Beta::new()
                .alpha(alpha)
                .beta(beta)
                .top_k(top_k)
                .normalize_similarity(normalize_similarity)
                .fit(&view)
        })
        .into_py_result()?;
    let w_indptr: Vec<i64> = model.indptr.into_iter().map(|v| v as i64).collect();
    let w_indices: Vec<i32> = model.indices.into_iter().map(|v| v as i32).collect();
    Ok((
        w_indptr.into_pyarray(py),
        w_indices.into_pyarray(py),
        model.data.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, n_items = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exc_indices: Option<PyReadonlyArray1<'py, i32>>,
    n_items: Option<usize>,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let n_items = n_items.unwrap_or_else(|| w_ip.len().saturating_sub(1));
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let (u_idx, u_val) = checked_csr_row(fit_ip, fit_ix, fit_dt, user_id, n_items).into_py_result()?;
    let exc_ip = exc_indptr.as_ref().map(|a| slice1(a, "exc_indptr")).transpose()?;
    let exc_ix = exc_indices.as_ref().map(|a| slice1(a, "exc_indices")).transpose()?;
    let exc = exclude_row_opt(exc_ip, exc_ix, user_id)?;
    let mask = mask_slice(&active_mask)?;
    let (ids, scores) = py
        .detach(|| rp3beta_recommend_from_csr(w_ip, w_ix, w_dt, n_items, u_idx, u_val, n, exc, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, n_items, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_batch<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    exclude_seen: bool,
    n_items: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let uids = ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id")?;
    let mask = mask_slice(&active_mask)?;
    let batch = py
        .detach(|| {
            rp3beta_recommend_batch_from_csr(
                w_ip,
                w_ix,
                w_dt,
                n_items,
                fit_ip,
                fit_ix,
                fit_dt,
                &uids,
                n,
                exclude_seen,
                mask,
            )
        })
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_id, n, n_items, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_similar_items<'py>(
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
    let w_dt = slice1(&w_data, "w_data")?;
    let mask = mask_slice(&active_mask)?;
    let (ids, scores) = py
        .detach(|| rp3beta_similar_items_from_csr(w_ip, w_ix, w_dt, n_items, item_id, n, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_ids, n, n_items, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_similar_items_batch<'py>(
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
    let w_dt = slice1(&w_data, "w_data")?;
    let iids = ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id")?;
    let mask = mask_slice(&active_mask)?;
    let batch = py
        .detach(|| rp3beta_similar_items_batch_from_csr(w_ip, w_ix, w_dt, n_items, &iids, n, mask))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_id, candidate_ids, n_items = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_score_candidates<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    candidate_ids: PyReadonlyArray1<'py, i32>,
    n_items: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let n_items = n_items.unwrap_or_else(|| w_ip.len().saturating_sub(1));
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let (u_idx, u_val) = checked_csr_row(fit_ip, fit_ix, fit_dt, user_id, n_items).into_py_result()?;
    let scores = py
        .detach(|| rp3beta_score_candidates_from_csr(w_ip, w_ix, w_dt, n_items, u_idx, u_val, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

// ---------------------------------------------------------------------------
// GFCF
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, alpha, n_iter, seed))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gfcf_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    alpha: f32,
    n_iter: usize,
    seed: u64,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let view = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let model = py
        .detach(|| {
            Gfcf::new()
                .factors(factors)
                .alpha(alpha)
                .n_iter(n_iter)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    let v_k = mat2(py, model.v_k, model.n_items, model.n_factors)?;
    Ok((
        model.user_norm.into_pyarray(py),
        model.item_norm.into_pyarray(py),
        v_k,
        PyArray1::from_slice(py, model.a_norm.indptr()),
        PyArray1::from_slice(py, model.a_norm.indices()),
        PyArray1::from_slice(py, model.a_norm.data()),
        PyArray1::from_slice(py, model.a_norm_t.indptr()),
        PyArray1::from_slice(py, model.a_norm_t.indices()),
        PyArray1::from_slice(py, model.a_norm_t.data()),
    ))
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_items<'py>(
    py: Python<'py>,
    user_norm: PyReadonlyArray1<'py, f32>,
    item_norm: PyReadonlyArray1<'py, f32>,
    v_k: PyReadonlyArray2<'py, f32>,
    a_norm_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_indices: PyReadonlyArray1<'py, i32>,
    a_norm_data: PyReadonlyArray1<'py, f32>,
    a_norm_t_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_t_indices: PyReadonlyArray1<'py, i32>,
    a_norm_t_data: PyReadonlyArray1<'py, f32>,
    alpha: f32,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exc_indices: Option<PyReadonlyArray1<'py, i32>>,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let u_norm = slice1(&user_norm, "user_norm")?;
    let i_norm = slice1(&item_norm, "item_norm")?;
    let n_users = u_norm.len();
    let n_items = i_norm.len();
    let n_factors = v_k.shape()[1];
    let v_k_s = slice2(&v_k, "v_k")?;
    let a_ip = slice1(&a_norm_indptr, "a_norm_indptr")?;
    let a_ix = slice1(&a_norm_indices, "a_norm_indices")?;
    let a_dt = slice1(&a_norm_data, "a_norm_data")?;
    let at_ip = slice1(&a_norm_t_indptr, "a_norm_t_indptr")?;
    let at_ix = slice1(&a_norm_t_indices, "a_norm_t_indices")?;
    let at_dt = slice1(&a_norm_t_data, "a_norm_t_data")?;
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let (u_idx, u_val) = checked_csr_row(fit_ip, fit_ix, fit_dt, user_id, n_items).into_py_result()?;
    let exc_ip = exc_indptr.as_ref().map(|a| slice1(a, "exc_indptr")).transpose()?;
    let exc_ix = exc_indices.as_ref().map(|a| slice1(a, "exc_indices")).transpose()?;
    let exc = exclude_row_opt(exc_ip, exc_ix, user_id)?;
    let mask = mask_slice(&active_mask)?;
    let (ids, scores) = py
        .detach(|| {
            gfcf_recommend_from_slices(
                u_norm, i_norm, v_k_s, a_ip, a_ix, a_dt, at_ip, at_ix, at_dt, alpha, n_users, n_items, n_factors,
                u_idx, u_val, n, exc, mask,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_batch<'py>(
    py: Python<'py>,
    user_norm: PyReadonlyArray1<'py, f32>,
    item_norm: PyReadonlyArray1<'py, f32>,
    v_k: PyReadonlyArray2<'py, f32>,
    a_norm_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_indices: PyReadonlyArray1<'py, i32>,
    a_norm_data: PyReadonlyArray1<'py, f32>,
    a_norm_t_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_t_indices: PyReadonlyArray1<'py, i32>,
    a_norm_t_data: PyReadonlyArray1<'py, f32>,
    alpha: f32,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let u_norm = slice1(&user_norm, "user_norm")?;
    let i_norm = slice1(&item_norm, "item_norm")?;
    let n_users = u_norm.len();
    let n_items = i_norm.len();
    let n_factors = v_k.shape()[1];
    let v_k_s = slice2(&v_k, "v_k")?;
    let a_ip = slice1(&a_norm_indptr, "a_norm_indptr")?;
    let a_ix = slice1(&a_norm_indices, "a_norm_indices")?;
    let a_dt = slice1(&a_norm_data, "a_norm_data")?;
    let at_ip = slice1(&a_norm_t_indptr, "a_norm_t_indptr")?;
    let at_ix = slice1(&a_norm_t_indices, "a_norm_t_indices")?;
    let at_dt = slice1(&a_norm_t_data, "a_norm_t_data")?;
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let uids = ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id")?;
    let mask = mask_slice(&active_mask)?;
    let batch = py
        .detach(|| {
            gfcf_recommend_batch_from_slices(
                u_norm,
                i_norm,
                v_k_s,
                a_ip,
                a_ix,
                a_dt,
                at_ip,
                at_ix,
                at_dt,
                alpha,
                n_users,
                n_items,
                n_factors,
                fit_ip,
                fit_ix,
                fit_dt,
                &uids,
                n,
                exclude_seen,
                mask,
            )
        })
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, item_id, n, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items<'py>(
    py: Python<'py>,
    user_norm: PyReadonlyArray1<'py, f32>,
    item_norm: PyReadonlyArray1<'py, f32>,
    v_k: PyReadonlyArray2<'py, f32>,
    a_norm_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_indices: PyReadonlyArray1<'py, i32>,
    a_norm_data: PyReadonlyArray1<'py, f32>,
    a_norm_t_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_t_indices: PyReadonlyArray1<'py, i32>,
    a_norm_t_data: PyReadonlyArray1<'py, f32>,
    alpha: f32,
    item_id: usize,
    n: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let u_norm = slice1(&user_norm, "user_norm")?;
    let i_norm = slice1(&item_norm, "item_norm")?;
    let n_users = u_norm.len();
    let n_items = i_norm.len();
    let n_factors = v_k.shape()[1];
    let v_k_s = slice2(&v_k, "v_k")?;
    let a_ip = slice1(&a_norm_indptr, "a_norm_indptr")?;
    let a_ix = slice1(&a_norm_indices, "a_norm_indices")?;
    let a_dt = slice1(&a_norm_data, "a_norm_data")?;
    let at_ip = slice1(&a_norm_t_indptr, "a_norm_t_indptr")?;
    let at_ix = slice1(&a_norm_t_indices, "a_norm_t_indices")?;
    let at_dt = slice1(&a_norm_t_data, "a_norm_t_data")?;
    let mask = mask_slice(&active_mask)?;
    let (ids, scores) = py
        .detach(|| {
            gfcf_similar_items_from_slices(
                u_norm, i_norm, v_k_s, a_ip, a_ix, a_dt, at_ip, at_ix, at_dt, alpha, n_users, n_items, n_factors,
                item_id, n, mask,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, item_ids, n, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items_batch<'py>(
    py: Python<'py>,
    user_norm: PyReadonlyArray1<'py, f32>,
    item_norm: PyReadonlyArray1<'py, f32>,
    v_k: PyReadonlyArray2<'py, f32>,
    a_norm_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_indices: PyReadonlyArray1<'py, i32>,
    a_norm_data: PyReadonlyArray1<'py, f32>,
    a_norm_t_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_t_indices: PyReadonlyArray1<'py, i32>,
    a_norm_t_data: PyReadonlyArray1<'py, f32>,
    alpha: f32,
    item_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let u_norm = slice1(&user_norm, "user_norm")?;
    let i_norm = slice1(&item_norm, "item_norm")?;
    let n_users = u_norm.len();
    let n_items = i_norm.len();
    let n_factors = v_k.shape()[1];
    let v_k_s = slice2(&v_k, "v_k")?;
    let a_ip = slice1(&a_norm_indptr, "a_norm_indptr")?;
    let a_ix = slice1(&a_norm_indices, "a_norm_indices")?;
    let a_dt = slice1(&a_norm_data, "a_norm_data")?;
    let at_ip = slice1(&a_norm_t_indptr, "a_norm_t_indptr")?;
    let at_ix = slice1(&a_norm_t_indices, "a_norm_t_indices")?;
    let at_dt = slice1(&a_norm_t_data, "a_norm_t_data")?;
    let iids = ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id")?;
    let mask = mask_slice(&active_mask)?;
    let batch = py
        .detach(|| {
            gfcf_similar_items_batch_from_slices(
                u_norm, i_norm, v_k_s, a_ip, a_ix, a_dt, at_ip, at_ix, at_dt, alpha, n_users, n_items, n_factors,
                &iids, n, mask,
            )
        })
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_id, candidate_ids))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_score_candidates<'py>(
    py: Python<'py>,
    user_norm: PyReadonlyArray1<'py, f32>,
    item_norm: PyReadonlyArray1<'py, f32>,
    v_k: PyReadonlyArray2<'py, f32>,
    a_norm_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_indices: PyReadonlyArray1<'py, i32>,
    a_norm_data: PyReadonlyArray1<'py, f32>,
    a_norm_t_indptr: PyReadonlyArray1<'py, i64>,
    a_norm_t_indices: PyReadonlyArray1<'py, i32>,
    a_norm_t_data: PyReadonlyArray1<'py, f32>,
    alpha: f32,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    candidate_ids: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let u_norm = slice1(&user_norm, "user_norm")?;
    let i_norm = slice1(&item_norm, "item_norm")?;
    let n_users = u_norm.len();
    let n_items = i_norm.len();
    let n_factors = v_k.shape()[1];
    let v_k_s = slice2(&v_k, "v_k")?;
    let a_ip = slice1(&a_norm_indptr, "a_norm_indptr")?;
    let a_ix = slice1(&a_norm_indices, "a_norm_indices")?;
    let a_dt = slice1(&a_norm_data, "a_norm_data")?;
    let at_ip = slice1(&a_norm_t_indptr, "a_norm_t_indptr")?;
    let at_ix = slice1(&a_norm_t_indices, "a_norm_t_indices")?;
    let at_dt = slice1(&a_norm_t_data, "a_norm_t_data")?;
    let fit_ip = slice1(&fit_indptr, "fit_indptr")?;
    let fit_ix = slice1(&fit_indices, "fit_indices")?;
    let fit_dt = slice1(&fit_data, "fit_data")?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let (u_idx, u_val) = checked_csr_row(fit_ip, fit_ix, fit_dt, user_id, n_items).into_py_result()?;
    let scores = py
        .detach(|| {
            gfcf_score_candidates_from_slices(
                u_norm, i_norm, v_k_s, a_ip, a_ix, a_dt, at_ip, at_ix, at_dt, alpha, n_users, n_items, n_factors,
                u_idx, u_val, cands,
            )
        })
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}
