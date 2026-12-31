//! PyO3 bindings for `rusket::recommend`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::top_k_for_vector;
use rusket::recommend::{
    Als, AlsConfig, AlsModel, AlsSolver, Bpr, Ease, EaseModel, Fm, FmModel, FunkSvd, KnnMode, KnnModel, LightGcn, Nmf,
    SvdModel, SvdPp, SvdPpModel, fused_gram_top_k, tfidf_cosine_dense,
};

use crate::errors::{IntoPyResult, slice1, slice2};

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn als_model_from_slices(
    uf: &[f32],
    itf: &[f32],
    n_users: usize,
    n_items: usize,
    k: usize,
    global_bias: f32,
    user_biases: Option<&[f32]>,
    item_biases: Option<&[f32]>,
) -> PyResult<AlsModel> {
    if let Some(ub) = user_biases
        && ub.len() != n_users
    {
        return Err(PyValueError::new_err(format!(
            "user_biases length {} != n_users ({n_users})",
            ub.len()
        )));
    }
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "item_biases length {} != n_items ({n_items})",
            ib.len()
        )));
    }
    let use_biases = user_biases.is_some() || item_biases.is_some() || global_bias != 0.0;
    Ok(AlsModel {
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        n_users,
        n_items,
        factors: k,
        global_bias,
        user_biases: user_biases.map(|b| b.to_vec()).unwrap_or_else(|| vec![0.0; n_users]),
        item_biases: item_biases.map(|b| b.to_vec()).unwrap_or_else(|| vec![0.0; n_items]),
        use_biases,
    })
}

fn sorted_exclude_row(
    exclude_indptr: Option<&PyReadonlyArray1<'_, i64>>,
    exclude_indices: Option<&PyReadonlyArray1<'_, i32>>,
    user_id: usize,
) -> PyResult<Option<Vec<i32>>> {
    match (exclude_indptr, exclude_indices) {
        (Some(ip), Some(ix)) => {
            let ip_s = slice1(ip, "exclude_indptr")?;
            let ix_s = slice1(ix, "exclude_indices")?;
            if user_id + 1 < ip_s.len() {
                let s = ip_s[user_id].max(0) as usize;
                let e = (ip_s[user_id + 1].max(0) as usize).min(ix_s.len());
                if s <= e {
                    let mut v = ix_s[s..e].to_vec();
                    v.sort_unstable();
                    return Ok(Some(v));
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, n_users, n_items, factors, regularization, alpha, iterations,
    seed, verbose, cg_iters=10, use_cholesky=false, anderson_m=0, use_eals=false,
    eals_iters=1, item_pop_weights=None, use_biases=false
))]
pub fn als_fit_implicit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    regularization: f32,
    alpha: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
    cg_iters: usize,
    use_cholesky: bool,
    anderson_m: usize,
    use_eals: bool,
    eals_iters: usize,
    item_pop_weights: Option<PyReadonlyArray1<'py, f32>>,
    use_biases: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    f32,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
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
    let solver = if use_cholesky {
        AlsSolver::Cholesky
    } else if use_eals {
        AlsSolver::Eals
    } else {
        AlsSolver::Cg
    };
    let mut builder = Als::new()
        .factors(factors)
        .regularization(regularization)
        .alpha(alpha)
        .iterations(iterations)
        .seed(seed)
        .solver(solver)
        .cg_iters(cg_iters)
        .anderson_m(anderson_m)
        .eals_iters(eals_iters)
        .use_biases(use_biases);
    if let Some(ipw) = item_pop_weights {
        builder = builder.item_pop_weights(slice1(&ipw, "item_pop_weights")?.to_vec());
    }
    let model = py.detach(|| builder.fit(&view)).into_py_result()?;
    Ok((
        mat2(py, model.user_factors, n_users, factors)?,
        mat2(py, model.item_factors, n_items, factors)?,
        model.global_bias,
        model.user_biases.into_pyarray(py),
        model.item_biases.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_id, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None))]
pub fn als_recommend_items<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray2<'py, f32>,
    item_factors: PyReadonlyArray2<'py, f32>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    global_bias: f32,
    user_biases: Option<PyReadonlyArray1<'py, f32>>,
    item_biases: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let n_items = item_factors.shape()[0];
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let model = als_model_from_slices(uf, itf, n_users, n_items, k, global_bias, ub, ib)?;
    let excl = sorted_exclude_row(exclude_indptr.as_ref(), exclude_indices.as_ref(), user_id)?;
    let (ids, scores) = py
        .detach(|| model.recommend_items(user_id, n, excl.as_deref()))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, item_id, n, global_bias=0.0, user_biases=None, item_biases=None))]
pub fn als_recommend_users<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray2<'py, f32>,
    item_factors: PyReadonlyArray2<'py, f32>,
    item_id: usize,
    n: usize,
    global_bias: f32,
    user_biases: Option<PyReadonlyArray1<'py, f32>>,
    item_biases: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let n_items = item_factors.shape()[0];
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let model = als_model_from_slices(uf, itf, n_users, n_items, k, global_bias, ub, ib)?;
    let (ids, scores) = py.detach(|| model.recommend_users(item_id, n)).into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (item_factors, indices, data, regularization, alpha, cg_iters=10, use_cholesky=false, use_eals=false, eals_iters=1, item_pop_weights=None))]
pub fn als_recalculate_user<'py>(
    py: Python<'py>,
    item_factors: PyReadonlyArray2<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    regularization: f32,
    alpha: f32,
    cg_iters: usize,
    use_cholesky: bool,
    use_eals: bool,
    eals_iters: usize,
    item_pop_weights: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (n_items, k) = (item_factors.shape()[0], item_factors.shape()[1]);
    let itf = slice2(&item_factors, "item_factors")?;
    let ix = slice1(&indices, "indices")?;
    let vals = slice1(&data, "data")?;
    let solver = if use_cholesky {
        AlsSolver::Cholesky
    } else if use_eals {
        AlsSolver::Eals
    } else {
        AlsSolver::Cg
    };
    let ipw = item_pop_weights
        .as_ref()
        .map(|w| slice1(w, "item_pop_weights").map(|s| s.to_vec()))
        .transpose()?;
    let model = als_model_from_slices(&[], itf, 0, n_items, k, 0.0, None, None)?;
    let cfg = AlsConfig {
        factors: k,
        regularization,
        alpha,
        solver,
        cg_iters,
        eals_iters,
        item_pop_weights: ipw,
        ..AlsConfig::default()
    };
    let out = py.detach(|| model.recalculate_user(ix, vals, &cfg)).into_py_result()?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None))]
pub fn als_recommend_all<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray2<'py, f32>,
    item_factors: PyReadonlyArray2<'py, f32>,
    n: usize,
    exclude_indptr: Option<PyReadonlyArray1<'py, i64>>,
    exclude_indices: Option<PyReadonlyArray1<'py, i32>>,
    global_bias: f32,
    user_biases: Option<PyReadonlyArray1<'py, f32>>,
    item_biases: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let n_items = item_factors.shape()[0];
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let excl_ip = exclude_indptr
        .as_ref()
        .map(|a| slice1(a, "exclude_indptr"))
        .transpose()?;
    let excl_ix = exclude_indices
        .as_ref()
        .map(|a| slice1(a, "exclude_indices"))
        .transpose()?;
    let mut excl_ones = Vec::new();
    let excl_view = match (excl_ip, excl_ix) {
        (Some(ip), Some(ix)) => {
            excl_ones.resize(ix.len(), 1.0f32);
            Some(CsrView::new(ip, ix, &excl_ones, n_users, n_items).into_py_result()?)
        }
        _ => None,
    };
    let model = als_model_from_slices(uf, itf, n_users, n_items, k, global_bias, ub, ib)?;
    let (u, i, s) = py
        .detach(|| model.recommend_all(n, excl_view.as_ref()))
        .into_py_result()?;
    Ok((u.into_pyarray(py), i.into_pyarray(py), s.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, n_users, n_items, factors, learning_rate, regularization, iterations, seed, verbose, data=None))]
#[allow(clippy::too_many_arguments)]
pub fn bpr_fit_implicit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
    data: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ones;
    let vals: &[f32] = match data.as_ref() {
        Some(d) => slice1(d, "data")?,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, vals, n_users, n_items).into_py_result()?;
    let model = py
        .detach(|| {
            Bpr::new()
                .factors(factors)
                .learning_rate(learning_rate)
                .regularization(regularization)
                .iterations(iterations)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        mat2(py, model.user_factors, n_users, factors)?,
        mat2(py, model.item_factors, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_items, regularization, diag_max = None, content_prior = None, delta = 0.0))]
pub fn ease_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_items: usize,
    regularization: f32,
    diag_max: Option<f32>,
    content_prior: Option<PyReadonlyArray2<'py, f32>>,
    delta: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let ip = slice1(&indptr, "indptr")?;
    let n_users = ip.len().saturating_sub(1);
    let view = CsrView::new(
        ip,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let prior_slice = match content_prior.as_ref() {
        Some(p) => {
            if p.shape() != [n_items, n_items] {
                return Err(PyValueError::new_err(format!(
                    "content_prior shape {:?} != ({n_items}, {n_items})",
                    p.shape()
                )));
            }
            Some(slice2(p, "content_prior")?)
        }
        None => None,
    };
    let model = py
        .detach(|| {
            let builder = Ease::new().regularization(regularization).diag_max(diag_max);
            match prior_slice {
                Some(prior) => builder.fit_with_prior(&view, prior, delta),
                None => builder.fit(&view),
            }
        })
        .into_py_result()?;
    mat2(py, model.weights, n_items, n_items)
}

#[pyfunction]
#[pyo3(signature = (weights, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices))]
pub fn ease_recommend_items<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<'py, f32>,
    user_indptr: PyReadonlyArray1<'py, i64>,
    user_indices: PyReadonlyArray1<'py, i32>,
    user_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let n_items = weights.shape()[0];
    let w = slice2(&weights, "weights")?;
    let ip = slice1(&user_indptr, "user_indptr")?;
    let n_users = ip.len().saturating_sub(1);
    let view = CsrView::new(
        ip,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let (u_ix, u_d) = view.row(user_id).into_py_result()?;
    let excl = sorted_exclude_row(Some(&exclude_indptr), Some(&exclude_indices), user_id)?;
    let (ids, scores) = py
        .detach(|| EaseModel::recommend_items_slice(w, n_items, u_ix, u_d, n, excl.as_deref()))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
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
                if k > 0 && row_buf.len() > k {
                    row_buf.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                    row_buf.truncate(k);
                }
                row_buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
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
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items))]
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
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w = CsrView::new(
        slice1(&w_indptr, "w_indptr")?,
        slice1(&w_indices, "w_indices")?,
        slice1(&w_data, "w_data")?,
        n_items,
        n_items,
    )
    .into_py_result()?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_view = CsrView::new(
        u_ip,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
        u_ip.len().saturating_sub(1),
        n_items,
    )
    .into_py_result()?;
    let excl = sorted_exclude_row(exclude_indptr.as_ref(), exclude_indices.as_ref(), user_id)?;
    let model = KnnModel {
        mode: KnnMode::Item,
        similarity: w.to_owned(),
        n_users: u_view.n_rows(),
        n_items,
        k: 0,
        shrinkage: 0.0,
    };
    let (ids, scores) = py
        .detach(|| model.top_n_recommend(&u_view, user_id, n, excl.as_deref()))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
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
#[pyo3(signature = (w_indptr, w_indices, w_data, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, n_items))]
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
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let w_ip = slice1(&w_indptr, "w_indptr")?;
    let n_users = w_ip.len().saturating_sub(1);
    let w = CsrView::new(
        w_ip,
        slice1(&w_indices, "w_indices")?,
        slice1(&w_data, "w_data")?,
        n_users,
        n_users,
    )
    .into_py_result()?;
    let u_ip = slice1(&user_indptr, "user_indptr")?;
    let u_view = CsrView::new(
        u_ip,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
        u_ip.len().saturating_sub(1),
        n_items,
    )
    .into_py_result()?;
    let excl = sorted_exclude_row(exclude_indptr.as_ref(), exclude_indices.as_ref(), user_id)?;
    let model = KnnModel {
        mode: KnnMode::User,
        similarity: w.to_owned(),
        n_users,
        n_items,
        k: 0,
        shrinkage: 0.0,
    };
    let (ids, scores) = py
        .detach(|| model.top_n_recommend(&u_view, user_id, n, excl.as_deref()))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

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
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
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
#[pyo3(signature = (user_factors, item_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices))]
pub fn svd_recommend_items<'py>(
    py: Python<'py>,
    user_factors: PyReadonlyArray1<'py, f32>,
    item_factors: PyReadonlyArray1<'py, f32>,
    user_biases: PyReadonlyArray1<'py, f32>,
    item_biases: PyReadonlyArray1<'py, f32>,
    global_mean: f32,
    user_id: usize,
    n: usize,
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let n_users = ub.len();
    let n_items = ib.len();
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let model = SvdModel {
        global_mean,
        user_biases: ub.to_vec(),
        item_biases: ib.to_vec(),
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        n_users,
        n_items,
        factors: k,
    };
    let excl = sorted_exclude_row(Some(&exclude_indptr), Some(&exclude_indices), user_id)?;
    let (ids, scores) = py
        .detach(|| model.recommend_items(user_id, n, excl.as_deref()))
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
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let n_users = ub.len();
    let n_items = ib.len();
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let model = SvdModel {
        global_mean,
        user_biases: ub.to_vec(),
        item_biases: ib.to_vec(),
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        n_users,
        n_items,
        factors: k,
    };
    let (ids, scores) = py.detach(|| model.recommend_users(item_id, n)).into_py_result()?;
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
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let n_users = ub.len();
    let n_items = ib.len();
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let excl_ip = slice1(&exclude_indptr, "exclude_indptr")?;
    let excl_ix = slice1(&exclude_indices, "exclude_indices")?;
    let excl_ones = vec![1.0f32; excl_ix.len()];
    let excl_view = CsrView::new(excl_ip, excl_ix, &excl_ones, n_users, n_items).into_py_result()?;
    let model = SvdModel {
        global_mean,
        user_biases: ub.to_vec(),
        item_biases: ib.to_vec(),
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        n_users,
        n_items,
        factors: k,
    };
    let (u, i, s) = py
        .detach(|| model.recommend_all(n, Some(&excl_view)))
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
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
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
#[pyo3(signature = (user_factors, item_factors, y_factors, user_biases, item_biases, global_mean, user_id, n, exclude_indptr, exclude_indices, interact_indptr, interact_indices))]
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
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
    interact_indptr: PyReadonlyArray1<'py, i64>,
    interact_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let n_users = ub.len();
    let n_items = ib.len();
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let u_items = &ix[ip[user_id].max(0) as usize..(ip[user_id + 1].max(0) as usize).min(ix.len())];
    let excl = sorted_exclude_row(Some(&exclude_indptr), Some(&exclude_indices), user_id)?;
    let model = SvdPpModel {
        global_mean,
        user_biases: ub.to_vec(),
        item_biases: ib.to_vec(),
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        y_factors: yf.to_vec(),
        n_users,
        n_items,
        factors: k,
    };
    let (ids, scores) = py
        .detach(|| model.recommend_items(user_id, n, u_items, excl.as_deref()))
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
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let n_users = ub.len();
    let n_items = ib.len();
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
            let mut eff_users = uf.to_vec();
            for u in 0..n_users {
                let s = usize::try_from(ip[u])
                    .map_err(|_| rusket::Error::InvalidIndex(format!("negative interact_indptr[{u}]")))?;
                let e = usize::try_from(ip[u + 1])
                    .map_err(|_| rusket::Error::InvalidIndex(format!("negative interact_indptr[{}]", u + 1)))?;
                if s > e || e > ix.len() {
                    return Err(rusket::Error::InvalidShape(format!(
                        "invalid interact_indptr slice [{s}..{e}] for indices len {}",
                        ix.len()
                    )));
                }
                if s < e {
                    let hist = &ix[s..e];
                    let norm = 1.0 / (hist.len() as f32).sqrt();
                    let u_row = &mut eff_users[u * k..(u + 1) * k];
                    for &j_raw in hist {
                        if j_raw < 0 || (j_raw as usize) >= n_items {
                            return Err(rusket::Error::InvalidIndex(format!(
                                "interaction item index {j_raw} out of bounds for n_items={n_items}"
                            )));
                        }
                        let j = j_raw as usize;
                        rusket::math::simd::axpy(norm, &yf[j * k..(j + 1) * k], u_row);
                    }
                }
            }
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
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let ub = slice1(&user_biases, "user_biases")?;
    let ib = slice1(&item_biases, "item_biases")?;
    let uf = slice1(&user_factors, "user_factors")?;
    let itf = slice1(&item_factors, "item_factors")?;
    let yf = slice1(&y_factors, "y_factors")?;
    let ip = slice1(&interact_indptr, "interact_indptr")?;
    let ix = slice1(&interact_indices, "interact_indices")?;
    let ep = slice1(&exclude_indptr, "exclude_indptr")?;
    let ex = slice1(&exclude_indices, "exclude_indices")?;
    let n_users = ub.len();
    let n_items = ib.len();
    let k = if n_users > 0 { uf.len() / n_users } else { 0 };
    let i_ones = vec![1.0f32; ix.len()];
    let e_ones = vec![1.0f32; ex.len()];
    let interact_view = CsrView::new(ip, ix, &i_ones, n_users, n_items).into_py_result()?;
    let excl_view = CsrView::new(ep, ex, &e_ones, n_users, n_items).into_py_result()?;
    let model = SvdPpModel {
        global_mean,
        user_biases: ub.to_vec(),
        item_biases: ib.to_vec(),
        user_factors: uf.to_vec(),
        item_factors: itf.to_vec(),
        y_factors: yf.to_vec(),
        n_users,
        n_items,
        factors: k,
    };
    let (u, i, s) = py
        .detach(|| model.recommend_all(n, &interact_view, Some(&excl_view)))
        .into_py_result()?;
    Ok((u.into_pyarray(py), i.into_pyarray(py), s.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, y, n_samples, n_features, factors, learning_rate, regularization, iterations, seed, verbose, data=None))]
pub fn fm_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    y: PyReadonlyArray1<'py, f32>,
    n_samples: usize,
    n_features: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
    data: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(f32, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray2<f32>>)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ones;
    let d: &[f32] = match data.as_ref() {
        Some(a) => slice1(a, "data")?,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, d, n_samples, n_features).into_py_result()?;
    let y_s = slice1(&y, "y")?;
    let m = py
        .detach(|| {
            Fm::new()
                .factors(factors)
                .learning_rate(learning_rate)
                .reg_w(regularization)
                .reg_v(regularization)
                .iterations(iterations)
                .seed(seed)
                .fit(&view, y_s)
        })
        .into_py_result()?;
    Ok((m.w0, m.w.into_pyarray(py), mat2(py, m.v, n_features, factors)?))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, w0, w, v, factors, n_samples, data=None))]
pub fn fm_predict<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    w0: f32,
    w: PyReadonlyArray1<'py, f32>,
    v: PyReadonlyArray2<'py, f32>,
    factors: usize,
    n_samples: usize,
    data: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ws = slice1(&w, "w")?;
    let vs = slice2(&v, "v")?;
    let n_features = ws.len();
    let ones;
    let d: &[f32] = match data.as_ref() {
        Some(a) => slice1(a, "data")?,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, d, n_samples, n_features).into_py_result()?;
    let model = FmModel {
        w0,
        w: ws.to_vec(),
        v: vs.to_vec(),
        n_features,
        factors,
    };
    let preds = py.detach(|| model.predict_proba(&view)).into_py_result()?;
    Ok(preds.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (u_indptr, u_indices, i_indptr, i_indices, n_users, n_items, factors, k_layers, learning_rate, lambda_, ssl_ratio, ssl_temp, ssl_weight, iterations, seed, verbose))]
pub fn lightgcn_fit<'py>(
    py: Python<'py>,
    u_indptr: PyReadonlyArray1<'py, i64>,
    u_indices: PyReadonlyArray1<'py, i32>,
    i_indptr: PyReadonlyArray1<'py, i64>,
    i_indices: PyReadonlyArray1<'py, i32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    k_layers: usize,
    learning_rate: f32,
    lambda_: f32,
    ssl_ratio: f32,
    ssl_temp: f32,
    ssl_weight: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let _ = (i_indptr, i_indices, verbose);
    let ip = slice1(&u_indptr, "u_indptr")?;
    let ix = slice1(&u_indices, "u_indices")?;
    let ones = vec![1.0f32; ix.len()];
    let view = CsrView::new(ip, ix, &ones, n_users, n_items).into_py_result()?;
    let m = py
        .detach(|| {
            LightGcn::new()
                .factors(factors)
                .n_layers(k_layers)
                .learning_rate(learning_rate)
                .regularization(lambda_)
                .iterations(iterations)
                .seed(seed)
                .ssl_ratio(ssl_ratio)
                .ssl_temp(ssl_temp)
                .ssl_weight(ssl_weight)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        mat2(py, m.user_embeddings, n_users, factors)?,
        mat2(py, m.item_embeddings, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, iterations, regularization, seed, verbose))]
pub fn nmf_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f64>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    iterations: usize,
    regularization: f64,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let _ = verbose;
    let d_f32: Vec<f32> = slice1(&data, "data")?.iter().map(|&v| v as f32).collect();
    let view = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        &d_f32,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let m = py
        .detach(|| {
            Nmf::new()
                .factors(factors)
                .regularization(regularization as f32)
                .iterations(iterations)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        mat2(py, m.user_factors, n_users, factors)?,
        mat2(py, m.item_factors, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (texts, max_features, ngram_min, ngram_max))]
pub fn tfidf_cosine_similarity<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    max_features: usize,
    ngram_min: usize,
    ngram_max: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = texts.len();
    let mut dense = py
        .detach(|| tfidf_cosine_dense(&texts, max_features, ngram_min, ngram_max))
        .into_py_result()?;
    for i in 0..n {
        dense[i * n + i] = 0.0;
    }
    mat2(py, dense, n, n)
}
