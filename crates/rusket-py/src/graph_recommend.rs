use numpy::{IntoPyArray, PyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rusket::math::scoring::checked_csr_row;
use rusket::recommend::{
    Gfcf, Rp3Beta, gfcf_recommend_batch_from_slices, gfcf_recommend_from_slices, gfcf_score_candidates_from_slices,
    gfcf_similar_items_batch_from_slices, gfcf_similar_items_from_slices, rp3beta_recommend_batch_from_csr,
    rp3beta_recommend_from_csr, rp3beta_score_candidates_from_csr, rp3beta_similar_items_batch_from_csr,
    rp3beta_similar_items_from_csr,
};

use crate::common::{
    Arr1F32, Arr2F32, Arr2I32, CsrTuple, R1Bool, R1F32, R1I32, R1I64, R2F32, RecTuple, exclude_row, make_csr_view,
    nonneg_ids_to_usize, opt_slice1, pack_batch_i32,
};
use crate::errors::{IntoPyResult, reshape2, slice1, slice2};

struct GfcfSlices<'a> {
    u_norm: &'a [f32],
    i_norm: &'a [f32],
    v_k: &'a [f32],
    a_ip: &'a [i64],
    a_ix: &'a [i32],
    a_dt: &'a [f32],
    at_ip: &'a [i64],
    at_ix: &'a [i32],
    at_dt: &'a [f32],
    n_users: usize,
    n_items: usize,
    n_factors: usize,
}

impl<'a> GfcfSlices<'a> {
    #[allow(clippy::too_many_arguments)]
    fn borrow(
        user_norm: &'a R1F32<'a>,
        item_norm: &'a R1F32<'a>,
        v_k: &'a R2F32<'a>,
        a_indptr: &'a R1I64<'a>,
        a_indices: &'a R1I32<'a>,
        a_data: &'a R1F32<'a>,
        at_indptr: &'a R1I64<'a>,
        at_indices: &'a R1I32<'a>,
        at_data: &'a R1F32<'a>,
    ) -> PyResult<Self> {
        let u_norm = slice1(user_norm, "user_norm")?;
        let i_norm = slice1(item_norm, "item_norm")?;
        Ok(Self {
            u_norm,
            i_norm,
            v_k: slice2(v_k, "v_k")?,
            a_ip: slice1(a_indptr, "a_norm_indptr")?,
            a_ix: slice1(a_indices, "a_norm_indices")?,
            a_dt: slice1(a_data, "a_norm_data")?,
            at_ip: slice1(at_indptr, "a_norm_t_indptr")?,
            at_ix: slice1(at_indices, "a_norm_t_indices")?,
            at_dt: slice1(at_data, "a_norm_t_data")?,
            n_users: u_norm.len(),
            n_items: i_norm.len(),
            n_factors: v_k.shape()[1],
        })
    }
}

// --- RP3Beta ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, alpha, beta, top_k, normalize_similarity))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    alpha: f32,
    beta: f32,
    top_k: usize,
    normalize_similarity: bool,
) -> CsrTuple<'py> {
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let m = py
        .detach(|| {
            Rp3Beta::new()
                .alpha(alpha)
                .beta(beta)
                .top_k(top_k)
                .normalize_similarity(normalize_similarity)
                .fit(&view)
        })
        .into_py_result()?;
    let w_ip: Vec<i64> = m.indptr.into_iter().map(|v| v as i64).collect();
    let w_ix: Vec<i32> = m.indices.into_iter().map(|v| v as i32).collect();
    Ok((w_ip.into_pyarray(py), w_ix.into_pyarray(py), m.data.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, n_items = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<R1I64<'py>>,
    exc_indices: Option<R1I32<'py>>,
    n_items: Option<usize>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let n_items = n_items.unwrap_or_else(|| w_ip.len().saturating_sub(1));
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        n_items,
    )
    .into_py_result()?;
    let excl = exclude_row(
        opt_slice1(exc_indptr.as_ref(), "exc_indptr")?,
        opt_slice1(exc_indices.as_ref(), "exc_indices")?,
        user_id,
    )?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| rp3beta_recommend_from_csr(w_ip, w_ix, w_dt, n_items, u_ix, u_dt, n, excl, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, n_items, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_batch<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_ids: R1I64<'py>,
    n: usize,
    exclude_seen: bool,
    n_items: usize,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let f_ip = slice1(&fit_indptr, "fit_indptr")?;
    let f_ix = slice1(&fit_indices, "fit_indices")?;
    let f_dt = slice1(&fit_data, "fit_data")?;
    let uids = nonneg_ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            rp3beta_recommend_batch_from_csr(
                w_ip,
                w_ix,
                w_dt,
                n_items,
                f_ip,
                f_ix,
                f_dt,
                &uids,
                n,
                exclude_seen,
                mask,
            )
        })
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_id, n, n_items, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_similar_items<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    item_id: usize,
    n: usize,
    n_items: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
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
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    item_ids: R1I64<'py>,
    n: usize,
    n_items: usize,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let iids = nonneg_ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| rp3beta_similar_items_batch_from_csr(w_ip, w_ix, w_dt, n_items, &iids, n, mask))
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_id, candidate_ids, n_items = None))]
#[allow(clippy::too_many_arguments)]
pub fn rp3beta_score_candidates<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    candidate_ids: R1I32<'py>,
    n_items: Option<usize>,
) -> PyResult<Arr1F32<'py>> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let n_items = n_items.unwrap_or_else(|| w_ip.len().saturating_sub(1));
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        n_items,
    )
    .into_py_result()?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let scores = py
        .detach(|| rp3beta_score_candidates_from_csr(w_ip, w_ix, w_dt, n_items, u_ix, u_dt, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

// --- GFCF ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, alpha, n_iter, seed))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gfcf_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    alpha: f32,
    n_iter: usize,
    seed: u64,
) -> PyResult<(
    Arr1F32<'py>,
    Arr1F32<'py>,
    Arr2F32<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Arr1F32<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Arr1F32<'py>,
)> {
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let m = py
        .detach(|| {
            Gfcf::new()
                .factors(factors)
                .alpha(alpha)
                .n_iter(n_iter)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    let vk = reshape2(py, m.v_k, m.n_items, m.n_factors)?;
    Ok((
        m.user_norm.into_pyarray(py),
        m.item_norm.into_pyarray(py),
        vk,
        PyArray1::from_slice(py, m.a_norm.indptr()),
        PyArray1::from_slice(py, m.a_norm.indices()),
        PyArray1::from_slice(py, m.a_norm.data()),
        PyArray1::from_slice(py, m.a_norm_t.indptr()),
        PyArray1::from_slice(py, m.a_norm_t.indices()),
        PyArray1::from_slice(py, m.a_norm_t.data()),
    ))
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_items<'py>(
    py: Python<'py>,
    user_norm: R1F32<'py>,
    item_norm: R1F32<'py>,
    v_k: R2F32<'py>,
    a_norm_indptr: R1I64<'py>,
    a_norm_indices: R1I32<'py>,
    a_norm_data: R1F32<'py>,
    a_norm_t_indptr: R1I64<'py>,
    a_norm_t_indices: R1I32<'py>,
    a_norm_t_data: R1F32<'py>,
    alpha: f32,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<R1I64<'py>>,
    exc_indices: Option<R1I32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let g = GfcfSlices::borrow(
        &user_norm,
        &item_norm,
        &v_k,
        &a_norm_indptr,
        &a_norm_indices,
        &a_norm_data,
        &a_norm_t_indptr,
        &a_norm_t_indices,
        &a_norm_t_data,
    )?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        g.n_items,
    )
    .into_py_result()?;
    let excl = exclude_row(
        opt_slice1(exc_indptr.as_ref(), "exc_indptr")?,
        opt_slice1(exc_indices.as_ref(), "exc_indices")?,
        user_id,
    )?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| {
            gfcf_recommend_from_slices(
                g.u_norm,
                g.i_norm,
                g.v_k,
                g.a_ip,
                g.a_ix,
                g.a_dt,
                g.at_ip,
                g.at_ix,
                g.at_dt,
                alpha,
                g.n_users,
                g.n_items,
                g.n_factors,
                u_ix,
                u_dt,
                n,
                excl,
                mask,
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
    user_norm: R1F32<'py>,
    item_norm: R1F32<'py>,
    v_k: R2F32<'py>,
    a_norm_indptr: R1I64<'py>,
    a_norm_indices: R1I32<'py>,
    a_norm_data: R1F32<'py>,
    a_norm_t_indptr: R1I64<'py>,
    a_norm_t_indices: R1I32<'py>,
    a_norm_t_data: R1F32<'py>,
    alpha: f32,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_ids: R1I64<'py>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let g = GfcfSlices::borrow(
        &user_norm,
        &item_norm,
        &v_k,
        &a_norm_indptr,
        &a_norm_indices,
        &a_norm_data,
        &a_norm_t_indptr,
        &a_norm_t_indices,
        &a_norm_t_data,
    )?;
    let f_ip = slice1(&fit_indptr, "fit_indptr")?;
    let f_ix = slice1(&fit_indices, "fit_indices")?;
    let f_dt = slice1(&fit_data, "fit_data")?;
    let uids = nonneg_ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            gfcf_recommend_batch_from_slices(
                g.u_norm,
                g.i_norm,
                g.v_k,
                g.a_ip,
                g.a_ix,
                g.a_dt,
                g.at_ip,
                g.at_ix,
                g.at_dt,
                alpha,
                g.n_users,
                g.n_items,
                g.n_factors,
                f_ip,
                f_ix,
                f_dt,
                &uids,
                n,
                exclude_seen,
                mask,
            )
        })
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, item_id, n, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items<'py>(
    py: Python<'py>,
    user_norm: R1F32<'py>,
    item_norm: R1F32<'py>,
    v_k: R2F32<'py>,
    a_norm_indptr: R1I64<'py>,
    a_norm_indices: R1I32<'py>,
    a_norm_data: R1F32<'py>,
    a_norm_t_indptr: R1I64<'py>,
    a_norm_t_indices: R1I32<'py>,
    a_norm_t_data: R1F32<'py>,
    alpha: f32,
    item_id: usize,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let g = GfcfSlices::borrow(
        &user_norm,
        &item_norm,
        &v_k,
        &a_norm_indptr,
        &a_norm_indices,
        &a_norm_data,
        &a_norm_t_indptr,
        &a_norm_t_indices,
        &a_norm_t_data,
    )?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| {
            gfcf_similar_items_from_slices(
                g.u_norm,
                g.i_norm,
                g.v_k,
                g.a_ip,
                g.a_ix,
                g.a_dt,
                g.at_ip,
                g.at_ix,
                g.at_dt,
                alpha,
                g.n_users,
                g.n_items,
                g.n_factors,
                item_id,
                n,
                mask,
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
    user_norm: R1F32<'py>,
    item_norm: R1F32<'py>,
    v_k: R2F32<'py>,
    a_norm_indptr: R1I64<'py>,
    a_norm_indices: R1I32<'py>,
    a_norm_data: R1F32<'py>,
    a_norm_t_indptr: R1I64<'py>,
    a_norm_t_indices: R1I32<'py>,
    a_norm_t_data: R1F32<'py>,
    alpha: f32,
    item_ids: R1I64<'py>,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let g = GfcfSlices::borrow(
        &user_norm,
        &item_norm,
        &v_k,
        &a_norm_indptr,
        &a_norm_indices,
        &a_norm_data,
        &a_norm_t_indptr,
        &a_norm_t_indices,
        &a_norm_t_data,
    )?;
    let iids = nonneg_ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            gfcf_similar_items_batch_from_slices(
                g.u_norm,
                g.i_norm,
                g.v_k,
                g.a_ip,
                g.a_ix,
                g.a_dt,
                g.at_ip,
                g.at_ix,
                g.at_dt,
                alpha,
                g.n_users,
                g.n_items,
                g.n_factors,
                &iids,
                n,
                mask,
            )
        })
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_id, candidate_ids))]
#[allow(clippy::too_many_arguments)]
pub fn gfcf_score_candidates<'py>(
    py: Python<'py>,
    user_norm: R1F32<'py>,
    item_norm: R1F32<'py>,
    v_k: R2F32<'py>,
    a_norm_indptr: R1I64<'py>,
    a_norm_indices: R1I32<'py>,
    a_norm_data: R1F32<'py>,
    a_norm_t_indptr: R1I64<'py>,
    a_norm_t_indices: R1I32<'py>,
    a_norm_t_data: R1F32<'py>,
    alpha: f32,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    candidate_ids: R1I32<'py>,
) -> PyResult<Arr1F32<'py>> {
    let g = GfcfSlices::borrow(
        &user_norm,
        &item_norm,
        &v_k,
        &a_norm_indptr,
        &a_norm_indices,
        &a_norm_data,
        &a_norm_t_indptr,
        &a_norm_t_indices,
        &a_norm_t_data,
    )?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        g.n_items,
    )
    .into_py_result()?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let scores = py
        .detach(|| {
            gfcf_score_candidates_from_slices(
                g.u_norm,
                g.i_norm,
                g.v_k,
                g.a_ip,
                g.a_ix,
                g.a_dt,
                g.at_ip,
                g.at_ix,
                g.at_dt,
                alpha,
                g.n_users,
                g.n_items,
                g.n_factors,
                u_ix,
                u_dt,
                cands,
            )
        })
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}
