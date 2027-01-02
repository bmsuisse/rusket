use numpy::{IntoPyArray, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::math::scoring::{
    ScoreBiases, checked_csr_row, score_candidates_for_vector, score_users_tiled, top_k_for_vector,
    top_k_from_scores_masked,
};
use rusket::math::simd;
use rusket::recommend::{
    Als, AlsConfig, AlsModel, AlsSolver, Bpr, Ease, Fm, FmModel, LightGcn, Nmf, tfidf_cosine_dense,
};

use crate::common::{
    Arr1F32, Arr2F32, R1Bool, R1F32, R1I32, R1I64, R2F32, RecAllTuple, RecTuple, SCORE_BUDGET_BYTES, exclude_row,
    make_csr_view, opt_slice1,
};
use crate::errors::{IntoPyResult, reshape2, slice1, slice2};

fn select_als_solver(use_cholesky: bool, use_eals: bool) -> AlsSolver {
    if use_cholesky {
        AlsSolver::Cholesky
    } else if use_eals {
        AlsSolver::Eals
    } else {
        AlsSolver::Cg
    }
}

fn check_bias_lens(n_users: usize, n_items: usize, ub: Option<&[f32]>, ib: Option<&[f32]>) -> PyResult<()> {
    if let Some(u) = ub
        && u.len() != n_users
    {
        return Err(PyValueError::new_err(format!(
            "user_biases length ({}) != n_users ({n_users})",
            u.len()
        )));
    }
    if let Some(i) = ib
        && i.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "item_biases length ({}) != n_items ({n_items})",
            i.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_vector_masked(
    query: &[f32],
    item_factors: &[f32],
    n_items: usize,
    k: usize,
    global_bias: f32,
    user_bias: f32,
    item_biases: Option<&[f32]>,
    exclude_ids: Option<&[i32]>,
    active_mask: Option<&[bool]>,
    top_n: usize,
) -> rusket::Result<(Vec<i32>, Vec<f32>)> {
    if query.len() != k {
        return Err(rusket::Error::InvalidShape(format!(
            "query length ({}) != factor dim ({k})",
            query.len()
        )));
    }
    let expected = n_items
        .checked_mul(k)
        .ok_or_else(|| rusket::Error::CapacityExceeded("item_factors size overflow".into()))?;
    if item_factors.len() != expected {
        return Err(rusket::Error::InvalidShape(format!(
            "item_factors length ({}) != {n_items} * {k}",
            item_factors.len()
        )));
    }
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(rusket::Error::InvalidShape(format!(
            "item_biases length ({}) != n_items ({n_items})",
            ib.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(rusket::Error::InvalidShape(format!(
            "active_mask length ({}) != n_items ({n_items})",
            mask.len()
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let Some(mask) = active_mask else {
        return top_k_for_vector(
            query,
            item_factors,
            n_items,
            k,
            global_bias,
            user_bias,
            item_biases,
            exclude_ids,
            top_n,
        );
    };
    let base = global_bias + user_bias;
    let mut scores = vec![f32::NEG_INFINITY; n_items];
    for (i, (&active, slot)) in mask.iter().zip(scores.iter_mut()).enumerate() {
        if !active {
            continue;
        }
        let s = base + simd::dot(query, &item_factors[i * k..(i + 1) * k]) + item_biases.map_or(0.0, |ib| ib[i]);
        *slot = s;
    }
    Ok(top_k_from_scores_masked(&scores, top_n, exclude_ids, Some(mask)))
}

#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, n_users, n_items, factors, regularization, alpha, iterations,
    seed, verbose, cg_iters=10, use_cholesky=false, anderson_m=0, use_eals=false,
    eals_iters=1, item_pop_weights=None, use_biases=false
))]
#[allow(clippy::too_many_arguments)]
pub fn als_fit_implicit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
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
    item_pop_weights: Option<R1F32<'py>>,
    use_biases: bool,
) -> PyResult<(Arr2F32<'py>, Arr2F32<'py>, f32, Arr1F32<'py>, Arr1F32<'py>)> {
    let _ = verbose;
    let view = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let mut builder = Als::new()
        .factors(factors)
        .regularization(regularization)
        .alpha(alpha)
        .iterations(iterations)
        .seed(seed)
        .solver(select_als_solver(use_cholesky, use_eals))
        .cg_iters(cg_iters)
        .anderson_m(anderson_m)
        .eals_iters(eals_iters)
        .use_biases(use_biases);
    if let Some(ipw) = item_pop_weights {
        builder = builder.item_pop_weights(slice1(&ipw, "item_pop_weights")?.to_vec());
    }
    let m = py.detach(|| builder.fit(&view)).into_py_result()?;
    Ok((
        reshape2(py, m.user_factors, n_users, factors)?,
        reshape2(py, m.item_factors, n_items, factors)?,
        m.global_bias,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_id, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn als_recommend_items<'py>(
    py: Python<'py>,
    user_factors: R2F32<'py>,
    item_factors: R2F32<'py>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    global_bias: f32,
    user_biases: Option<R1F32<'py>>,
    item_biases: Option<R1F32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let (n_items, ik) = (item_factors.shape()[0], item_factors.shape()[1]);
    if k != ik {
        return Err(PyValueError::new_err(format!(
            "factor dim mismatch: user_factors={k}, item_factors={ik}"
        )));
    }
    if user_id >= n_users {
        return Err(PyValueError::new_err(format!(
            "user_id ({user_id}) out of bounds for n_users={n_users}"
        )));
    }
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = opt_slice1(user_biases.as_ref(), "user_biases")?;
    let ib = opt_slice1(item_biases.as_ref(), "item_biases")?;
    check_bias_lens(n_users, n_items, ub, ib)?;
    let mask = opt_slice1(active_mask.as_ref(), "active_mask")?;
    let excl = exclude_row(
        opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?,
        opt_slice1(exclude_indices.as_ref(), "exclude_indices")?,
        user_id,
    )?;
    let query = &uf[user_id * k..(user_id + 1) * k];
    let u_bias = ub.map_or(0.0, |b| b[user_id]);
    let (ids, scores) = py
        .detach(|| score_vector_masked(query, itf, n_items, k, global_bias, u_bias, ib, excl, mask, n))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, item_id, n, global_bias=0.0, user_biases=None, item_biases=None))]
#[allow(clippy::too_many_arguments)]
pub fn als_recommend_users<'py>(
    py: Python<'py>,
    user_factors: R2F32<'py>,
    item_factors: R2F32<'py>,
    item_id: usize,
    n: usize,
    global_bias: f32,
    user_biases: Option<R1F32<'py>>,
    item_biases: Option<R1F32<'py>>,
) -> RecTuple<'py> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let (n_items, ik) = (item_factors.shape()[0], item_factors.shape()[1]);
    if k != ik {
        return Err(PyValueError::new_err(format!(
            "factor dim mismatch: user_factors={k}, item_factors={ik}"
        )));
    }
    if item_id >= n_items {
        return Err(PyValueError::new_err(format!(
            "item_id ({item_id}) out of bounds for n_items={n_items}"
        )));
    }
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = opt_slice1(user_biases.as_ref(), "user_biases")?;
    let ib = opt_slice1(item_biases.as_ref(), "item_biases")?;
    check_bias_lens(n_users, n_items, ub, ib)?;
    let query = &itf[item_id * k..(item_id + 1) * k];
    let i_bias = ib.map_or(0.0, |b| b[item_id]);
    let (ids, scores) = py
        .detach(|| top_k_for_vector(query, uf, n_users, k, global_bias, i_bias, ub, None, n))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_vec, item_factors, candidate_ids, *, global_bias=0.0, user_bias=0.0, item_biases=None))]
pub fn factor_score_candidates<'py>(
    py: Python<'py>,
    user_vec: R1F32<'py>,
    item_factors: R2F32<'py>,
    candidate_ids: R1I32<'py>,
    global_bias: f32,
    user_bias: f32,
    item_biases: Option<R1F32<'py>>,
) -> PyResult<Arr1F32<'py>> {
    let (n_items, k) = (item_factors.shape()[0], item_factors.shape()[1]);
    let u = slice1(&user_vec, "user_vec")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let cands = slice1(&candidate_ids, "candidate_ids")?;
    let ib = opt_slice1(item_biases.as_ref(), "item_biases")?;
    let scores = py
        .detach(|| score_candidates_for_vector(u, itf, n_items, k, global_bias, user_bias, ib, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (item_factors, indices, data, regularization, alpha, cg_iters=10, use_cholesky=false, use_eals=false, eals_iters=1, item_pop_weights=None))]
#[allow(clippy::too_many_arguments)]
pub fn als_recalculate_user<'py>(
    py: Python<'py>,
    item_factors: R2F32<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    regularization: f32,
    alpha: f32,
    cg_iters: usize,
    use_cholesky: bool,
    use_eals: bool,
    eals_iters: usize,
    item_pop_weights: Option<R1F32<'py>>,
) -> PyResult<Arr1F32<'py>> {
    let (n_items, k) = (item_factors.shape()[0], item_factors.shape()[1]);
    let itf = slice2(&item_factors, "item_factors")?;
    let ix = slice1(&indices, "indices")?;
    let vals = slice1(&data, "data")?;
    let ipw = opt_slice1(item_pop_weights.as_ref(), "item_pop_weights")?.map(<[f32]>::to_vec);
    let model = AlsModel {
        user_factors: Vec::new(),
        item_factors: itf.to_vec(),
        n_users: 0,
        n_items,
        factors: k,
        global_bias: 0.0,
        user_biases: Vec::new(),
        item_biases: Vec::new(),
        use_biases: false,
    };
    let cfg = AlsConfig {
        factors: k,
        regularization,
        alpha,
        solver: select_als_solver(use_cholesky, use_eals),
        cg_iters,
        eals_iters,
        item_pop_weights: ipw,
        ..AlsConfig::default()
    };
    let vec = py.detach(|| model.recalculate_user(ix, vals, &cfg)).into_py_result()?;
    Ok(vec.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None))]
#[allow(clippy::too_many_arguments)]
pub fn als_recommend_all<'py>(
    py: Python<'py>,
    user_factors: R2F32<'py>,
    item_factors: R2F32<'py>,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    global_bias: f32,
    user_biases: Option<R1F32<'py>>,
    item_biases: Option<R1F32<'py>>,
) -> RecAllTuple<'py> {
    let (n_users, k) = (user_factors.shape()[0], user_factors.shape()[1]);
    let (n_items, ik) = (item_factors.shape()[0], item_factors.shape()[1]);
    if k != ik {
        return Err(PyValueError::new_err(format!(
            "factor dim mismatch: user_factors={k}, item_factors={ik}"
        )));
    }
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = opt_slice1(user_biases.as_ref(), "user_biases")?;
    let ib = opt_slice1(item_biases.as_ref(), "item_biases")?;
    check_bias_lens(n_users, n_items, ub, ib)?;
    let exc_ip = opt_slice1(exclude_indptr.as_ref(), "exclude_indptr")?;
    let exc_ix = opt_slice1(exclude_indices.as_ref(), "exclude_indices")?;
    let biases = ScoreBiases {
        global: global_bias,
        user: ub,
        item: ib,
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
                exc_ip,
                exc_ix,
                None,
                n,
                SCORE_BUDGET_BYTES,
            )
        })
        .into_py_result()?;
    Ok((u.into_pyarray(py), i.into_pyarray(py), s.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, n_users, n_items, factors, learning_rate, regularization, iterations, seed, verbose, data=None))]
#[allow(clippy::too_many_arguments)]
pub fn bpr_fit_implicit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
    data: Option<R1F32<'py>>,
) -> PyResult<(Arr2F32<'py>, Arr2F32<'py>)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ones;
    let vals = match opt_slice1(data.as_ref(), "data")? {
        Some(d) => d,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, vals, n_users, n_items).into_py_result()?;
    let m = py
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
        reshape2(py, m.user_factors, n_users, factors)?,
        reshape2(py, m.item_factors, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_items, regularization, diag_max = None, content_prior = None, delta = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn ease_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
    n_items: usize,
    regularization: f32,
    diag_max: Option<f32>,
    content_prior: Option<R2F32<'py>>,
    delta: f32,
) -> PyResult<Arr2F32<'py>> {
    let ip = slice1(&indptr, "indptr")?;
    let view = CsrView::new(
        ip,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        ip.len().saturating_sub(1),
        n_items,
    )
    .into_py_result()?;
    let prior = match content_prior.as_ref() {
        Some(p) => {
            if p.shape() != [n_items, n_items] {
                return Err(PyValueError::new_err(format!(
                    "content_prior shape {:?} != [{n_items}, {n_items}]",
                    p.shape()
                )));
            }
            Some(slice2(p, "content_prior")?)
        }
        None => None,
    };
    let m = py
        .detach(|| {
            let b = Ease::new().regularization(regularization).diag_max(diag_max);
            match prior {
                Some(p) => b.fit_with_prior(&view, p, delta),
                None => b.fit(&view),
            }
        })
        .into_py_result()?;
    reshape2(py, m.weights, n_items, n_items)
}

#[pyfunction]
#[pyo3(signature = (weights, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, active_mask=None))]
#[allow(clippy::too_many_arguments)]
pub fn ease_recommend_items<'py>(
    py: Python<'py>,
    weights: R2F32<'py>,
    user_indptr: R1I64<'py>,
    user_indices: R1I32<'py>,
    user_data: R1F32<'py>,
    user_id: usize,
    n: usize,
    exclude_indptr: Option<R1I64<'py>>,
    exclude_indices: Option<R1I32<'py>>,
    active_mask: Option<R1Bool<'py>>,
) -> RecTuple<'py> {
    let n_items = weights.shape()[0];
    if weights.shape()[1] != n_items {
        return Err(PyValueError::new_err(format!(
            "weights shape {:?} must be square ({n_items}, {n_items})",
            weights.shape()
        )));
    }
    let w = slice2(&weights, "weights")?;
    let (u_ix, u_d) = checked_csr_row(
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
    if let Some(m) = mask
        && m.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "active_mask length ({}) != n_items ({n_items})",
            m.len()
        )));
    }
    let (ids, scores) = py.detach(|| {
        if n == 0 || n_items == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut acc = vec![0.0f32; n_items];
        for (&j_raw, &val) in u_ix.iter().zip(u_d) {
            let j = j_raw as usize;
            simd::axpy(val, &w[j * n_items..(j + 1) * n_items], &mut acc);
        }
        top_k_from_scores_masked(&acc, n, excl, mask)
    });
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, y, n_samples, n_features, factors, learning_rate, regularization, iterations, seed, verbose, data=None))]
#[allow(clippy::too_many_arguments)]
pub fn fm_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    y: R1F32<'py>,
    n_samples: usize,
    n_features: usize,
    factors: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
    data: Option<R1F32<'py>>,
) -> PyResult<(f32, Arr1F32<'py>, Arr2F32<'py>)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ones;
    let vals = match opt_slice1(data.as_ref(), "data")? {
        Some(d) => d,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, vals, n_samples, n_features).into_py_result()?;
    let target = slice1(&y, "y")?;
    let m = py
        .detach(|| {
            Fm::new()
                .factors(factors)
                .learning_rate(learning_rate)
                .reg_w(regularization)
                .reg_v(regularization)
                .iterations(iterations)
                .seed(seed)
                .fit(&view, target)
        })
        .into_py_result()?;
    Ok((m.w0, m.w.into_pyarray(py), reshape2(py, m.v, n_features, factors)?))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, w0, w, v, factors, n_samples, data=None))]
#[allow(clippy::too_many_arguments)]
pub fn fm_predict<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    w0: f32,
    w: R1F32<'py>,
    v: R2F32<'py>,
    factors: usize,
    n_samples: usize,
    data: Option<R1F32<'py>>,
) -> PyResult<Arr1F32<'py>> {
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let ws = slice1(&w, "w")?;
    let vs = slice2(&v, "v")?;
    let n_features = ws.len();
    let ones;
    let vals = match opt_slice1(data.as_ref(), "data")? {
        Some(d) => d,
        None => {
            ones = vec![1.0f32; ix.len()];
            &ones
        }
    };
    let view = CsrView::new(ip, ix, vals, n_samples, n_features).into_py_result()?;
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
#[allow(clippy::too_many_arguments)]
pub fn lightgcn_fit<'py>(
    py: Python<'py>,
    u_indptr: R1I64<'py>,
    u_indices: R1I32<'py>,
    i_indptr: R1I64<'py>,
    i_indices: R1I32<'py>,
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
) -> PyResult<(Arr2F32<'py>, Arr2F32<'py>)> {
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
        reshape2(py, m.user_embeddings, n_users, factors)?,
        reshape2(py, m.item_embeddings, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, iterations, regularization, seed, verbose))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_fit<'py>(
    py: Python<'py>,
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: PyReadonlyArray1<'py, f64>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    iterations: usize,
    regularization: f64,
    seed: u64,
    verbose: bool,
) -> PyResult<(Arr2F32<'py>, Arr2F32<'py>)> {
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
        reshape2(py, m.user_factors, n_users, factors)?,
        reshape2(py, m.item_factors, n_items, factors)?,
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
) -> PyResult<Arr2F32<'py>> {
    let n = texts.len();
    let mut dense = py
        .detach(|| tfidf_cosine_dense(&texts, max_features, ngram_min, ngram_max))
        .into_py_result()?;
    for i in 0..n {
        dense[i * n + i] = 0.0;
    }
    reshape2(py, dense, n, n)
}
