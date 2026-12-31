//! PyO3 bindings for `SVD` and `SVD++` recommenders.

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use rusket::math::simd;
use rusket::recommend::{FunkSvd, SvdPp};

use crate::errors::{IntoPyResult, slice1};
use crate::knn_recommend::exclude_row_slice;
use crate::recommend::{
    Arr1F32, Arr2F32, RecAllTuple, RecTuple, SCORE_BUDGET_BYTES, build_effective_users, mat2, top_k_for_vector_masked,
};

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, learning_rate, regularization, iterations, seed, verbose))]
pub fn svd_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(Arr2F32<'py>, Arr2F32<'py>, Arr1F32<'py>, Arr1F32<'py>, f32)> {
    let _ = verbose;
    let view = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let m = py
        .detach(|| {
            FunkSvd::new()
                .factors(factors)
                .learning_rate(learning_rate)
                .regularization(regularization)
                .iterations(iterations)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        mat2(py, m.user_factors, n_users, factors)?,
        mat2(py, m.item_factors, n_items, factors)?,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
        m.global_mean,
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices, active_mask=None))]
pub fn svd_recommend_items<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> RecTuple<'py> {
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    if user_id >= n_users {
        return Err(PyValueError::new_err(format!(
            "user_id {user_id} out of bounds for n_users={n_users}"
        )));
    }
    let k = uf.len() / n_users;
    if uf.len() != n_users * k || itf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD factor buffer length mismatch"));
    }
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
    let exc_ip = exclude_indptr
        .as_ref()
        .map(|a| slice1(a, "exclude_indptr"))
        .transpose()?;
    let exc_ix = exclude_indices
        .as_ref()
        .map(|a| slice1(a, "exclude_indices"))
        .transpose()?;
    let excl = exclude_row_slice(exc_ip, exc_ix, user_id)?;
    let query = &uf[user_id * k..(user_id + 1) * k];
    let (ids, scores) = py
        .detach(|| {
            top_k_for_vector_masked(
                query,
                itf,
                n_items,
                k,
                global_mean,
                ub[user_id],
                Some(ib),
                excl,
                mask,
                n,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_biases, item_biases, global_mean, item_id, n))]
pub fn svd_recommend_users<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    item_id: usize,
    n: usize,
) -> RecTuple<'py> {
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    if item_id >= n_items {
        return Err(PyValueError::new_err(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    let k = itf.len() / n_items;
    if uf.len() != n_users * k || itf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD factor buffer length mismatch"));
    }
    let query = &itf[item_id * k..(item_id + 1) * k];
    let (ids, scores) = py
        .detach(|| top_k_for_vector(query, uf, n_users, k, global_mean, ib[item_id], Some(ub), None, n))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_biases, item_biases, global_mean, n, exclude_indptr, exclude_indices))]
pub fn svd_recommend_all<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    n: usize,
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
) -> RecAllTuple<'py> {
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let (excl_ip, excl_ix) = (
        slice1(&exclude_indptr, "exclude_indptr")?,
        slice1(&exclude_indices, "exclude_indices")?,
    );
    let biases = ScoreBiases {
        global: global_mean,
        user: Some(ub),
        item: Some(ib),
    };
    let (u, i, s) = py
        .detach(|| {
            score_users_tiled(
                uf,
                n_users,
                itf,
                n_items,
                k,
                biases,
                Some(excl_ip),
                Some(excl_ix),
                None,
                n,
                SCORE_BUDGET_BYTES,
            )
        })
        .into_py_result()?;
    Ok((u.into_pyarray(py), i.into_pyarray(py), s.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, learning_rate, regularization, iterations, seed, verbose))]
pub fn svdpp_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr1F32<'py>,
    Arr1F32<'py>,
    f32,
)> {
    let _ = verbose;
    let view = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let m = py
        .detach(|| {
            SvdPp::new()
                .factors(factors)
                .learning_rate(learning_rate)
                .regularization(regularization)
                .iterations(iterations)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        mat2(py, m.user_factors, n_users, factors)?,
        mat2(py, m.item_factors, n_items, factors)?,
        mat2(py, m.y_factors, n_items, factors)?,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
        m.global_mean,
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, y_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices, interact_indptr, interact_indices, active_mask=None))]
pub fn svdpp_recommend_items<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    y_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    interact_indptr: PyReadonlyArray1<'py, i64>,
    interact_indices: PyReadonlyArray1<'py, i32>,
    active_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> RecTuple<'py> {
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf, yf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
        slice1(&y_factors, "y_factors")?,
    );
    let (ip, ix) = (
        slice1(&interact_indptr, "interact_indptr")?,
        slice1(&interact_indices, "interact_indices")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    if user_id >= n_users {
        return Err(PyValueError::new_err(format!(
            "user_id {user_id} out of bounds for n_users={n_users}"
        )));
    }
    if user_id + 1 >= ip.len() {
        return Err(PyValueError::new_err("interact_indptr length must be >= n_users + 1"));
    }
    let k = uf.len() / n_users;
    if uf.len() != n_users * k || itf.len() != n_items * k || yf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD++ factor buffer length mismatch"));
    }
    let s = usize::try_from(ip[user_id])
        .map_err(|_| PyValueError::new_err(format!("negative interact_indptr[{user_id}]")))?;
    let e = usize::try_from(ip[user_id + 1])
        .map_err(|_| PyValueError::new_err(format!("negative interact_indptr[{}]", user_id + 1)))?;
    if s > e || e > ix.len() {
        return Err(PyValueError::new_err(format!(
            "invalid interact_indptr slice [{s}..{e}] for indices len {}",
            ix.len()
        )));
    }
    let u_items = &ix[s..e];
    let mask = active_mask.as_ref().map(|m| slice1(m, "active_mask")).transpose()?;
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
            let mut u_vec = uf[user_id * k..(user_id + 1) * k].to_vec();
            if !u_items.is_empty() {
                let norm = 1.0 / (u_items.len() as f32).sqrt();
                for &j_raw in u_items {
                    if j_raw < 0 || (j_raw as usize) >= n_items {
                        return Err(rusket::Error::InvalidIndex(format!(
                            "interaction item index {j_raw} out of bounds for n_items={n_items}"
                        )));
                    }
                    let j = j_raw as usize;
                    simd::axpy(norm, &yf[j * k..(j + 1) * k], &mut u_vec);
                }
            }
            top_k_for_vector_masked(
                &u_vec,
                itf,
                n_items,
                k,
                global_mean,
                ub[user_id],
                Some(ib),
                excl,
                mask,
                n,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, y_factors, user_biases, item_biases, global_mean, item_id, n, interact_indptr, interact_indices))]
pub fn svdpp_recommend_users<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    y_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    item_id: usize,
    n: usize,
    interact_indptr: PyReadonlyArray1<'py, i64>,
    interact_indices: PyReadonlyArray1<'py, i32>,
) -> RecTuple<'py> {
    let (ip, ix) = (
        slice1(&interact_indptr, "interact_indptr")?,
        slice1(&interact_indices, "interact_indices")?,
    );
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf, yf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
        slice1(&y_factors, "y_factors")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    if item_id >= n_items {
        return Err(PyValueError::new_err(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if ip.len() < n_users + 1 {
        return Err(PyValueError::new_err("interact_indptr length must be >= n_users + 1"));
    }
    if n_users == 0 {
        return Ok((Vec::<i32>::new().into_pyarray(py), Vec::<f32>::new().into_pyarray(py)));
    }
    let k = uf.len() / n_users;
    if uf.len() != n_users * k || itf.len() != n_items * k || yf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD++ factor buffer length mismatch"));
    }
    let (ids, scores) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<f32>)> {
            let eff_users = build_effective_users(uf, yf, ip, ix, n_users, n_items, k)?;
            top_k_for_vector(
                &itf[item_id * k..(item_id + 1) * k],
                &eff_users,
                n_users,
                k,
                global_mean,
                ib[item_id],
                Some(ub),
                None,
                n,
            )
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, y_factors, user_biases, item_biases, global_mean, n, exclude_indptr, exclude_indices, interact_indptr, interact_indices))]
pub fn svdpp_recommend_all<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    y_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    n: usize,
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
    interact_indptr: PyReadonlyArray1<'py, i64>,
    interact_indices: PyReadonlyArray1<'py, i32>,
) -> RecAllTuple<'py> {
    let (ub, ib) = (
        slice1(&user_biases, "user_biases")?,
        slice1(&item_biases, "item_biases")?,
    );
    let (uf, itf, yf) = (
        slice1(&user_factors, "user_factors")?,
        slice1(&item_factors, "item_factors")?,
        slice1(&y_factors, "y_factors")?,
    );
    let (ip, ix) = (
        slice1(&interact_indptr, "interact_indptr")?,
        slice1(&interact_indices, "interact_indices")?,
    );
    let (ep, ex) = (
        slice1(&exclude_indptr, "exclude_indptr")?,
        slice1(&exclude_indices, "exclude_indices")?,
    );
    let (n_users, n_items) = (ub.len(), ib.len());
    if ip.len() < n_users + 1 {
        return Err(PyValueError::new_err("interact_indptr length must be >= n_users + 1"));
    }
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    if uf.len() != n_users * k || itf.len() != n_items * k || yf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD++ factor buffer length mismatch"));
    }
    let biases = ScoreBiases {
        global: global_mean,
        user: Some(ub),
        item: Some(ib),
    };
    let (u, i, s) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
            let eff_users = build_effective_users(uf, yf, ip, ix, n_users, n_items, k)?;
            score_users_tiled(
                &eff_users,
                n_users,
                itf,
                n_items,
                k,
                biases,
                Some(ep),
                Some(ex),
                None,
                n,
                SCORE_BUDGET_BYTES,
            )
        })
        .into_py_result()?;
    Ok((u.into_pyarray(py), i.into_pyarray(py), s.into_pyarray(py)))
}
