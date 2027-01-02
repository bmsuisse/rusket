use ahash::{AHashMap, AHashSet};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::{checked_csr_row, cmp_score_desc};
use rusket::recommend::{
    KnnMode, fused_gram_top_k, itemknn_recommend_from_csr, itemknn_score_candidates_from_csr,
    itemknn_similar_items_batch_from_csr, itemknn_similar_items_from_csr,
};

use crate::common::{
    Arr1F32, Arr2F32, Arr2I32, CsrTuple, R1Bool, R1F32, R1I32, R1I64, RecTuple, exclude_row, nonneg_ids_to_usize,
    opt_slice1, pack_batch_i32,
};
use crate::errors::{IntoPyResult, slice1};

pub(crate) fn gram_top_k_py<'py>(
    py: Python<'py>,
    a_indptr: R1I64<'py>,
    a_indices: R1I32<'py>,
    a_data: R1F32<'py>,
    b_indptr: R1I64<'py>,
    b_indices: R1I32<'py>,
    b_data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    mode: KnnMode,
    k: usize,
) -> CsrTuple<'py> {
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
    let csr = py.detach(|| fused_gram_top_k(&a, &b, mode, k, 0.0)).into_py_result()?;
    let (ip, ix, dt) = csr.into_parts();
    Ok((ip.into_pyarray(py), ix.into_pyarray(py), dt.into_pyarray(py)))
}

// --- ItemKNN & UserKNN ---

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, k))]
pub fn itemknn_top_k<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    k: usize,
) -> CsrTuple<'py> {
    let ip = slice1(&indptr, "indptr")?;
    let n = ip.len().saturating_sub(1);
    let view = CsrView::new(ip, slice1(&indices, "indices")?, slice1(&data, "data")?, n, n).into_py_result()?;
    let (out_ip, out_ix, out_dt) = py.detach(|| {
        let mut res_ip = Vec::with_capacity(n + 1);
        let mut res_ix = Vec::new();
        let mut res_dt = Vec::new();
        res_ip.push(0i64);
        let mut scratch: Vec<(i32, f32)> = Vec::new();
        for r in 0..n {
            let lo = view.indptr()[r] as usize;
            let hi = view.indptr()[r + 1] as usize;
            scratch.clear();
            if k > 0 {
                let self_id = r as i32;
                for (&c, &v) in view.indices()[lo..hi].iter().zip(&view.data()[lo..hi]) {
                    if c != self_id && v.is_finite() {
                        scratch.push((c, v));
                    }
                }
                if scratch.len() > k {
                    scratch.select_nth_unstable_by(k - 1, cmp_score_desc);
                    scratch.truncate(k);
                }
                scratch.sort_unstable_by(cmp_score_desc);
                for &(c, v) in &scratch {
                    res_ix.push(c);
                    res_dt.push(v);
                }
            }
            res_ip.push(res_ix.len() as i64);
        }
        (res_ip, res_ix, res_dt)
    });
    Ok((
        out_ip.into_pyarray(py),
        out_ix.into_pyarray(py),
        out_dt.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, n_users, n_items, k))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_gram_top_k<'py>(
    py: Python<'py>,
    a_indptr: R1I64<'py>,
    a_indices: R1I32<'py>,
    a_data: R1F32<'py>,
    b_indptr: R1I64<'py>,
    b_indices: R1I32<'py>,
    b_data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    k: usize,
) -> CsrTuple<'py> {
    gram_top_k_py(
        py,
        a_indptr,
        a_indices,
        a_data,
        b_indptr,
        b_indices,
        b_data,
        n_users,
        n_items,
        KnnMode::Item,
        k,
    )
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    user_indptr: R1I64<'py>,
    user_indices: R1I32<'py>,
    user_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    n_items: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&user_indptr, "user_indptr")?,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
        user_id,
        n_items,
    )
    .into_py_result()?;
    let excl = exclude_row(
        opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?,
        opt_slice1(exclude_indices.as_ref(), "exclude_indices")?,
        user_id,
    )?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let (ids, scores) = py
        .detach(|| itemknn_recommend_from_csr(w_ip, w_ix, w_dt, n_items, u_ix, u_dt, n, excl, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_id, n, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_similar_items<'py>(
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
        .detach(|| itemknn_similar_items_from_csr(w_ip, w_ix, w_dt, n_items, item_id, n, mask))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_ids, n, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_similar_items_batch<'py>(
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
    let q_ids = nonneg_ids_to_usize(slice1(&item_ids, "item_ids")?, "item_id", Some(n_items))?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let rows = py
        .detach(|| itemknn_similar_items_batch_from_csr(w_ip, w_ix, w_dt, n_items, &q_ids, n, mask))
        .into_py_result()?;
    pack_batch_i32(py, rows, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, candidate_ids, n_items))]
#[allow(clippy::too_many_arguments)]
pub fn itemknn_score_candidates<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    user_indptr: R1I64<'py>,
    user_indices: R1I32<'py>,
    user_data: R1F32<'py>,
    user_id: usize,
    candidate_ids: R1I32<'py>,
    n_items: usize,
) -> PyResult<Arr1F32<'py>> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let (u_ix, u_dt) = checked_csr_row(
        slice1(&user_indptr, "user_indptr")?,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
        user_id,
        n_items,
    )
    .into_py_result()?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let scores = py
        .detach(|| itemknn_score_candidates_from_csr(w_ip, w_ix, w_dt, n_items, u_ix, u_dt, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, k))]
pub fn userknn_top_k<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    k: usize,
) -> CsrTuple<'py> {
    itemknn_top_k(py, indptr, indices, data, k)
}

#[pyfunction]
#[pyo3(signature = (a_indptr, a_indices, a_data, b_indptr, b_indices, b_data, n_users, n_items, k))]
#[allow(clippy::too_many_arguments)]
pub fn userknn_gram_top_k<'py>(
    py: Python<'py>,
    a_indptr: R1I64<'py>,
    a_indices: R1I32<'py>,
    a_data: R1F32<'py>,
    b_indptr: R1I64<'py>,
    b_indices: R1I32<'py>,
    b_data: R1F32<'py>,
    n_users: usize,
    n_items: usize,
    k: usize,
) -> CsrTuple<'py> {
    gram_top_k_py(
        py,
        a_indptr,
        a_indices,
        a_data,
        b_indptr,
        b_indices,
        b_data,
        n_users,
        n_items,
        KnnMode::User,
        k,
    )
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn userknn_recommend_items<'py>(
    py: Python<'py>,
    w_indptr: R1I64<'py>,
    w_indices: R1I32<'py>,
    w_data: R1F32<'py>,
    user_indptr: R1I64<'py>,
    user_indices: R1I32<'py>,
    user_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    n_items: usize,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let w_ix = slice1(&w_indices, "w_indices")?;
    let w_dt = slice1(&w_data, "w_data")?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_ix = slice1(&user_indices, "user_indices")?;
    let u_dt = slice1(&user_data, "user_data")?;
    let n_users_w = w_ip.len().saturating_sub(1);
    let n_users_u = u_ip.len().saturating_sub(1);
    if user_id >= n_users_w || user_id >= n_users_u {
        return Err(PyValueError::new_err(format!(
            "user_id ({user_id}) out of bounds for n_users_w={n_users_w}, n_users_u={n_users_u}"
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
    let excl = exclude_row(
        opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?,
        opt_slice1(exclude_indices.as_ref(), "exclude_indices")?,
        user_id,
    )?;

    let (ids, scores) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<f32>)> {
            let (nbrs, sims) = checked_csr_row(w_ip, w_ix, w_dt, user_id, n_users_w)?;
            if n == 0 || n_items == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut sums: AHashMap<i32, f64> = AHashMap::new();
            for (&v_raw, &sim) in nbrs.iter().zip(sims) {
                let v = v_raw as usize;
                if v >= n_users_u || sim == 0.0 {
                    continue;
                }
                let (v_items, v_vals) = checked_csr_row(u_ip, u_ix, u_dt, v, n_items)?;
                let sim_f = sim as f64;
                for (&it, &val) in v_items.iter().zip(v_vals) {
                    *sums.entry(it).or_insert(0.0) += sim_f * (val as f64);
                }
            }
            if sums.is_empty() {
                return Ok((Vec::new(), Vec::new()));
            }
            let unsorted_excl: Option<AHashSet<i32>> = excl
                .filter(|ex| !ex.windows(2).all(|w| w[0] <= w[1]))
                .map(|ex| ex.iter().copied().collect());
            let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(sums.len());
            for (item_id, total) in sums {
                let sc = total as f32;
                if sc <= 0.0 || !sc.is_finite() {
                    continue;
                }
                if mask.is_some_and(|m| !m[item_id as usize]) {
                    continue;
                }
                let is_excluded = match (&unsorted_excl, excl) {
                    (Some(set), _) => set.contains(&item_id),
                    (None, Some(sorted)) => sorted.binary_search(&item_id).is_ok(),
                    _ => false,
                };
                if !is_excluded {
                    ranked.push((item_id, sc));
                }
            }
            if ranked.len() > n {
                ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
                ranked.truncate(n);
            }
            ranked.sort_unstable_by(cmp_score_desc);
            Ok(ranked.into_iter().unzip())
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
