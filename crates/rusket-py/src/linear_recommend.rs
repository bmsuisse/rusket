use numpy::{IntoPyArray, PyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rusket::math::scoring::checked_csr_row;
use rusket::recommend::{
    Elsa, Sansa, elsa_recommend_batch_from_slice, elsa_recommend_from_slice, elsa_score_candidates_from_slice,
    elsa_similar_items_batch_from_slice, elsa_similar_items_from_slice, sansa_recommend_batch_from_slices,
    sansa_recommend_from_slices, sansa_score_candidates_from_slices, sansa_similar_items_batch_from_slices,
    sansa_similar_items_from_slices,
};

use crate::common::{
    Arr1F32, Arr2F32, Arr2I32, R1Bool, R1F32, R1I32, R1I64, R2F32, RecTuple, exclude_row, make_csr_view,
    nonneg_ids_to_usize, opt_slice1, pack_batch_i32,
};
use crate::errors::{IntoPyResult, reshape2, slice1, slice2};

struct SansaSlices<'a> {
    w1_ip: &'a [i64],
    w1_ix: &'a [i32],
    w1_dt: &'a [f32],
    w2_ip: &'a [i64],
    w2_ix: &'a [i32],
    w2_dt: &'a [f32],
    diag_inv: &'a [f32],
    n_items: usize,
}

impl<'a> SansaSlices<'a> {
    #[allow(clippy::too_many_arguments)]
    fn borrow(
        w1_ip: &'a R1I64<'a>,
        w1_ix: &'a R1I32<'a>,
        w1_dt: &'a R1F32<'a>,
        w2_ip: &'a R1I64<'a>,
        w2_ix: &'a R1I32<'a>,
        w2_dt: &'a R1F32<'a>,
        diag_inv: &'a R1F32<'a>,
    ) -> PyResult<Self> {
        let d_inv = slice1(diag_inv, "diag_inv")?;
        Ok(Self {
            w1_ip: slice1(w1_ip, "w1_indptr")?,
            w1_ix: slice1(w1_ix, "w1_indices")?,
            w1_dt: slice1(w1_dt, "w1_data")?,
            w2_ip: slice1(w2_ip, "w2_indptr")?,
            w2_ix: slice1(w2_ix, "w2_indices")?,
            w2_dt: slice1(w2_dt, "w2_data")?,
            diag_inv: d_inv,
            n_items: d_inv.len(),
        })
    }
}

// --- ELSA ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, iterations, learning_rate, batch_size, seed))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    iterations: usize,
    learning_rate: f32,
    batch_size: usize,
    seed: u64,
) -> PyResult<Arr2F32<'py>> {
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let m = py
        .detach(|| {
            Elsa::new()
                .factors(factors)
                .iterations(iterations)
                .learning_rate(learning_rate)
                .batch_size(batch_size)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    reshape2(py, m.factors, m.n_items, m.n_factors)
}

#[pyfunction]
#[pyo3(signature = (item_weights, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_items<'py>(
    py: Python<'py>,
    item_weights: R2F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<R1I64<'py>>,
    exc_indices: Option<R1I32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let factors = slice2(&item_weights, "item_weights")?;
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
        .detach(|| elsa_recommend_from_slice(factors, n_items, n_factors, u_ix, u_dt, n, excl, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (item_weights, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_batch<'py>(
    py: Python<'py>,
    item_weights: R2F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_ids: R1I64<'py>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let factors = slice2(&item_weights, "item_weights")?;
    let f_ip = slice1(&fit_indptr, "fit_indptr")?;
    let f_ix = slice1(&fit_indices, "fit_indices")?;
    let f_dt = slice1(&fit_data, "fit_data")?;
    let uids = nonneg_ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            elsa_recommend_batch_from_slice(
                factors,
                n_items,
                n_factors,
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
#[pyo3(signature = (item_weights, item_id, n, active_mask = None))]
pub fn elsa_similar_items<'py>(
    py: Python<'py>,
    item_weights: R2F32<'py>,
    item_id: usize,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let factors = slice2(&item_weights, "item_weights")?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| elsa_similar_items_from_slice(factors, n_items, n_factors, item_id, n, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (item_weights, item_ids, n, active_mask = None))]
pub fn elsa_similar_items_batch<'py>(
    py: Python<'py>,
    item_weights: R2F32<'py>,
    item_ids: R1I64<'py>,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let factors = slice2(&item_weights, "item_weights")?;
    let iids = nonneg_ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| elsa_similar_items_batch_from_slice(factors, n_items, n_factors, &iids, n, mask))
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (item_weights, fit_indptr, fit_indices, fit_data, user_id, candidate_ids))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_score_candidates<'py>(
    py: Python<'py>,
    item_weights: R2F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    candidate_ids: R1I32<'py>,
) -> PyResult<Arr1F32<'py>> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let factors = slice2(&item_weights, "item_weights")?;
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
        .detach(|| elsa_score_candidates_from_slice(factors, n_items, n_factors, u_ix, u_dt, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

// --- SANSA ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, l2, density, target_nnz_per_row, refinement_steps))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sansa_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    l2: f32,
    density: f32,
    target_nnz_per_row: usize,
    refinement_steps: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Arr1F32<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Arr1F32<'py>,
    Arr1F32<'py>,
)> {
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let m = py
        .detach(|| {
            Sansa::new()
                .l2(l2)
                .density(density)
                .target_nnz_per_row(target_nnz_per_row)
                .refinement_steps(refinement_steps)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        PyArray1::from_slice(py, m.w1.indptr()),
        PyArray1::from_slice(py, m.w1.indices()),
        PyArray1::from_slice(py, m.w1.data()),
        PyArray1::from_slice(py, m.w2.indptr()),
        PyArray1::from_slice(py, m.w2.indices()),
        PyArray1::from_slice(py, m.w2.data()),
        m.diag_inv.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr = None, exc_indices = None, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_items<'py>(
    py: Python<'py>,
    w1_indptr: R1I64<'py>,
    w1_indices: R1I32<'py>,
    w1_data: R1F32<'py>,
    w2_indptr: R1I64<'py>,
    w2_indices: R1I32<'py>,
    w2_data: R1F32<'py>,
    diag_inv: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exc_indptr: Option<R1I64<'py>>,
    exc_indices: Option<R1I32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let s = SansaSlices::borrow(
        &w1_indptr,
        &w1_indices,
        &w1_data,
        &w2_indptr,
        &w2_indices,
        &w2_data,
        &diag_inv,
    )?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        s.n_items,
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
            sansa_recommend_from_slices(
                s.w1_ip, s.w1_ix, s.w1_dt, s.w2_ip, s.w2_ix, s.w2_dt, s.diag_inv, s.n_items, u_ix, u_dt, n, excl, mask,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_batch<'py>(
    py: Python<'py>,
    w1_indptr: R1I64<'py>,
    w1_indices: R1I32<'py>,
    w1_data: R1F32<'py>,
    w2_indptr: R1I64<'py>,
    w2_indices: R1I32<'py>,
    w2_data: R1F32<'py>,
    diag_inv: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_ids: R1I64<'py>,
    n: usize,
    exclude_seen: bool,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let s = SansaSlices::borrow(
        &w1_indptr,
        &w1_indices,
        &w1_data,
        &w2_indptr,
        &w2_indices,
        &w2_data,
        &diag_inv,
    )?;
    let f_ip = slice1(&fit_indptr, "fit_indptr")?;
    let f_ix = slice1(&fit_indices, "fit_indices")?;
    let f_dt = slice1(&fit_data, "fit_data")?;
    let uids = nonneg_ids_to_usize(slice1(&user_ids, "user_ids")?, "user_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            sansa_recommend_batch_from_slices(
                s.w1_ip,
                s.w1_ix,
                s.w1_dt,
                s.w2_ip,
                s.w2_ix,
                s.w2_dt,
                s.diag_inv,
                s.n_items,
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
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, item_id, n, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_similar_items<'py>(
    py: Python<'py>,
    w1_indptr: R1I64<'py>,
    w1_indices: R1I32<'py>,
    w1_data: R1F32<'py>,
    w2_indptr: R1I64<'py>,
    w2_indices: R1I32<'py>,
    w2_data: R1F32<'py>,
    diag_inv: R1F32<'py>,
    item_id: usize,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let s = SansaSlices::borrow(
        &w1_indptr,
        &w1_indices,
        &w1_data,
        &w2_indptr,
        &w2_indices,
        &w2_data,
        &diag_inv,
    )?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| {
            sansa_similar_items_from_slices(
                s.w1_ip, s.w1_ix, s.w1_dt, s.w2_ip, s.w2_ix, s.w2_dt, s.diag_inv, s.n_items, item_id, n, mask,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, item_ids, n, active_mask = None))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_similar_items_batch<'py>(
    py: Python<'py>,
    w1_indptr: R1I64<'py>,
    w1_indices: R1I32<'py>,
    w1_data: R1F32<'py>,
    w2_indptr: R1I64<'py>,
    w2_indices: R1I32<'py>,
    w2_data: R1F32<'py>,
    diag_inv: R1F32<'py>,
    item_ids: R1I64<'py>,
    n: usize,
    active_mask: Option<R1Bool<'py>>,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let s = SansaSlices::borrow(
        &w1_indptr,
        &w1_indices,
        &w1_data,
        &w2_indptr,
        &w2_indices,
        &w2_data,
        &diag_inv,
    )?;
    let iids = nonneg_ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id", None)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| {
            sansa_similar_items_batch_from_slices(
                s.w1_ip, s.w1_ix, s.w1_dt, s.w2_ip, s.w2_ix, s.w2_dt, s.diag_inv, s.n_items, &iids, n, mask,
            )
        })
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, fit_indptr, fit_indices, fit_data, user_id, candidate_ids))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_score_candidates<'py>(
    py: Python<'py>,
    w1_indptr: R1I64<'py>,
    w1_indices: R1I32<'py>,
    w1_data: R1F32<'py>,
    w2_indptr: R1I64<'py>,
    w2_indices: R1I32<'py>,
    w2_data: R1F32<'py>,
    diag_inv: R1F32<'py>,
    fit_indptr: R1I64<'py>,
    fit_indices: R1I32<'py>,
    fit_data: R1F32<'py>,
    user_id: usize,
    candidate_ids: R1I32<'py>,
) -> PyResult<Arr1F32<'py>> {
    let s = SansaSlices::borrow(
        &w1_indptr,
        &w1_indices,
        &w1_data,
        &w2_indptr,
        &w2_indices,
        &w2_data,
        &diag_inv,
    )?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        user_id,
        s.n_items,
    )
    .into_py_result()?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let scores = py
        .detach(|| {
            sansa_score_candidates_from_slices(
                s.w1_ip, s.w1_ix, s.w1_dt, s.w2_ip, s.w2_ix, s.w2_dt, s.diag_inv, s.n_items, u_ix, u_dt, cands,
            )
        })
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}
