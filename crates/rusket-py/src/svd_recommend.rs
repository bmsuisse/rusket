use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use rusket::math::simd;
use rusket::recommend::{FunkSvd, SvdPp};

use crate::common::{
    Arr1F32, Arr2F32, R1Bool, R1F32, R1I32, R1I64, RecAllTuple, RecTuple, SCORE_BUDGET_BYTES, exclude_row,
    make_csr_view, opt_slice1,
};
use crate::errors::{IntoPyResult, reshape2, slice1};
use crate::recommend::score_vector_masked;

fn svdpp_user_row_bounds(ip: &[i64], ix_len: usize, u: usize) -> rusket::Result<(usize, usize)> {
    let lo =
        usize::try_from(ip[u]).map_err(|_| rusket::Error::InvalidIndex(format!("negative interact_indptr[{u}]")))?;
    let hi = usize::try_from(ip[u + 1])
        .map_err(|_| rusket::Error::InvalidIndex(format!("negative interact_indptr[{}]", u + 1)))?;
    if lo > hi || hi > ix_len {
        return Err(rusket::Error::InvalidShape(format!(
            "invalid interact_indptr slice [{lo}..{hi}] for indices length {ix_len}"
        )));
    }
    Ok((lo, hi))
}

fn accumulate_implicit_y(dst: &mut [f32], hist: &[i32], yf: &[f32], n_items: usize, k: usize) -> rusket::Result<()> {
    if hist.is_empty() {
        return Ok(());
    }
    let scale = 1.0 / (hist.len() as f32).sqrt();
    for &raw_j in hist {
        if raw_j < 0 || (raw_j as usize) >= n_items {
            return Err(rusket::Error::InvalidIndex(format!(
                "interaction item index {raw_j} out of bounds for n_items={n_items}"
            )));
        }
        let j = raw_j as usize;
        simd::axpy(scale, &yf[j * k..(j + 1) * k], dst);
    }
    Ok(())
}

fn svdpp_effective_users(
    uf: &[f32],
    yf: &[f32],
    ip: &[i64],
    ix: &[i32],
    n_users: usize,
    n_items: usize,
    k: usize,
) -> rusket::Result<Vec<f32>> {
    let mut eff = uf.to_vec();
    for u in 0..n_users {
        let (lo, hi) = svdpp_user_row_bounds(ip, ix.len(), u)?;
        accumulate_implicit_y(&mut eff[u * k..(u + 1) * k], &ix[lo..hi], yf, n_items, k)?;
    }
    Ok(eff)
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, learning_rate, regularization, iterations, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn svd_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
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
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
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
        reshape2(py, m.user_factors, n_users, factors)?,
        reshape2(py, m.item_factors, n_items, factors)?,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
        m.global_mean,
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn svd_recommend_items<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let (n_users, n_items) = (ub.len(), ib.len());
    if user_id >= n_users {
        return Err(PyValueError::new_err(format!(
            "user_id ({user_id}) out of bounds for n_users={n_users}"
        )));
    }
    let k = uf.len() / n_users;
    if uf.len() != n_users * k || itf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD factor buffer length mismatch"));
    }
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let excl = exclude_row(
        opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?,
        opt_slice1(exclude_indices.as_ref(), "exclude_indices")?,
        user_id,
    )?;
    let query = &uf[user_id * k..(user_id + 1) * k];
    let (ids, scores) = py
        .detach(|| {
            score_vector_masked(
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
#[allow(clippy::too_many_arguments)]
pub fn svd_recommend_users<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    item_id: usize,
    n: usize,
) -> RecTuple<'py> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let (n_users, n_items) = (ub.len(), ib.len());
    if item_id >= n_items {
        return Err(PyValueError::new_err(format!(
            "item_id ({item_id}) out of bounds for n_items={n_items}"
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
#[allow(clippy::too_many_arguments)]
pub fn svd_recommend_all<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    n: usize,
    exclude_indptr: R1I64<'py>,
    exclude_indices: R1I32<'py>,
) -> RecAllTuple<'py> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let (n_users, n_items) = (ub.len(), ib.len());
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    if uf.len() != n_users * k || itf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD factor buffer length mismatch"));
    }
    let exc_ip = slice1(&exclude_indptr, "exclude_indptr")?;
    let exc_ix = slice1(&exclude_indices, "exclude_indices")?;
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
                Some(exc_ip),
                Some(exc_ix),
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
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn svdpp_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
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
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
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
        reshape2(py, m.user_factors, n_users, factors)?,
        reshape2(py, m.item_factors, n_items, factors)?,
        reshape2(py, m.y_factors, n_items, factors)?,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
        m.global_mean,
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, y_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices, interact_indptr, interact_indices, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn svdpp_recommend_items<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    y_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    interact_indptr: R1I64<'py>,
    interact_indices: R1I32<'py>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let (n_users, n_items) = (ub.len(), ib.len());
    if user_id >= n_users {
        return Err(PyValueError::new_err(format!(
            "user_id ({user_id}) out of bounds for n_users={n_users}"
        )));
    }
    if user_id + 1 >= ip.len() {
        return Err(PyValueError::new_err("interact_indptr length must be >= n_users + 1"));
    }
    let k = uf.len() / n_users;
    if uf.len() != n_users * k || itf.len() != n_items * k || yf.len() != n_items * k {
        return Err(PyValueError::new_err("SVD++ factor buffer length mismatch"));
    }
    let (lo, hi) = svdpp_user_row_bounds(ip, ix.len(), user_id).into_py_result()?;
    let hist = &ix[lo..hi];
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let excl = exclude_row(
        opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?,
        opt_slice1(exclude_indices.as_ref(), "exclude_indices")?,
        user_id,
    )?;
    let (ids, scores) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<f32>)> {
            let mut query = uf[user_id * k..(user_id + 1) * k].to_vec();
            accumulate_implicit_y(&mut query, hist, yf, n_items, k)?;
            score_vector_masked(
                &query,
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
#[allow(clippy::too_many_arguments)]
pub fn svdpp_recommend_users<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    y_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    item_id: usize,
    n: usize,
    interact_indptr: R1I64<'py>,
    interact_indices: R1I32<'py>,
) -> RecTuple<'py> {
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let (n_users, n_items) = (ub.len(), ib.len());
    if item_id >= n_items {
        return Err(PyValueError::new_err(format!(
            "item_id ({item_id}) out of bounds for n_items={n_items}"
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
            let eff = svdpp_effective_users(uf, yf, ip, ix, n_users, n_items, k)?;
            top_k_for_vector(
                &itf[item_id * k..(item_id + 1) * k],
                &eff,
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
#[allow(clippy::too_many_arguments)]
pub fn svdpp_recommend_all<'py>(
    py: Python<'py>,
    user_factors: R1F32<'py>,
    item_factors: R1F32<'py>,
    y_factors: R1F32<'py>,
    user_biases: R1F32<'py>,
    item_biases: R1F32<'py>,
    global_mean: f32,
    n: usize,
    exclude_indptr: R1I64<'py>,
    exclude_indices: R1I32<'py>,
    interact_indptr: R1I64<'py>,
    interact_indices: R1I32<'py>,
) -> RecAllTuple<'py> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let ep = slice1(&exclude_indptr, "exclude_indptr")?;
    let ex = slice1(&exclude_indices, "exclude_indices")?;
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
            let eff = svdpp_effective_users(uf, yf, ip, ix, n_users, n_items, k)?;
            score_users_tiled(
                &eff,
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
