//! PyO3 bindings for `rusket::recommend`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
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

use crate::errors::{IntoPyResult, slice1, slice2};
use crate::knn_recommend::exclude_row_slice;

pub(crate) const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

pub(crate) type Arr1I32<'py> = Bound<'py, PyArray1<i32>>;
pub(crate) type Arr1F32<'py> = Bound<'py, PyArray1<f32>>;
pub(crate) type Arr2F32<'py> = Bound<'py, PyArray2<f32>>;
pub(crate) type RecTuple<'py> = PyResult<(Arr1I32<'py>, Arr1F32<'py>)>;
pub(crate) type RecAllTuple<'py> = PyResult<(Arr1I32<'py>, Arr1I32<'py>, Arr1F32<'py>)>;
pub(crate) type R1I64<'py> = PyReadonlyArray1<'py, i64>;
pub(crate) type R1I32<'py> = PyReadonlyArray1<'py, i32>;
pub(crate) type R1F32<'py> = PyReadonlyArray1<'py, f32>;
pub(crate) type R1Bool<'py> = PyReadonlyArray1<'py, bool>;
pub(crate) type R2F32<'py> = PyReadonlyArray2<'py, f32>;

pub(crate) fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Arr2F32<'py>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn validate_factor_biases(
    n_users: usize,
    n_items: usize,
    ub: Option<&[f32]>,
    ib: Option<&[f32]>,
) -> PyResult<()> {
    if let Some(u) = ub
        && u.len() != n_users
    {
        return Err(PyValueError::new_err(format!(
            "user_biases length {} != n_users ({n_users})",
            u.len()
        )));
    }
    if let Some(i) = ib
        && i.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "item_biases length {} != n_items ({n_items})",
            i.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn top_k_for_vector_masked(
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
            "query len {} != factor dim {k}",
            query.len()
        )));
    }
    let expected = n_items
        .checked_mul(k)
        .ok_or_else(|| rusket::Error::CapacityExceeded("item_factors size overflow".into()))?;
    if item_factors.len() != expected {
        return Err(rusket::Error::InvalidShape(format!(
            "item_factors len {} != {n_items} * {k}",
            item_factors.len()
        )));
    }
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(rusket::Error::InvalidShape(format!(
            "item_biases len {} != n_items ({n_items})",
            ib.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(rusket::Error::InvalidShape(format!(
            "active_mask len {} != n_items ({n_items})",
            mask.len()
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if active_mask.is_none() {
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
    }
    let base_bias = global_bias + user_bias;
    let mut scores = vec![f32::NEG_INFINITY; n_items];
    for (i, slot) in scores.iter_mut().enumerate() {
        if active_mask.is_some_and(|m| !m[i]) {
            continue;
        }
        let mut s = base_bias + simd::dot(query, &item_factors[i * k..(i + 1) * k]);
        if let Some(ib) = item_biases {
            s += ib[i];
        }
        *slot = s;
    }
    Ok(top_k_from_scores_masked(&scores, top_n, exclude_ids, active_mask))
}

pub(crate) fn build_effective_users(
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
            let row = &mut eff[u * k..(u + 1) * k];
            for &j_raw in hist {
                if j_raw < 0 || (j_raw as usize) >= n_items {
                    return Err(rusket::Error::InvalidIndex(format!(
                        "interaction item index {j_raw} out of bounds for n_items={n_items}"
                    )));
                }
                let j = j_raw as usize;
                simd::axpy(norm, &yf[j * k..(j + 1) * k], row);
            }
        }
    }
    Ok(eff)
}

#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, n_users, n_items, factors, regularization, alpha, iterations,
    seed, verbose, cg_iters=10, use_cholesky=false, anderson_m=0, use_eals=false,
    eals_iters=1, item_pop_weights=None, use_biases=false
))]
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
    let m = py.detach(|| builder.fit(&view)).into_py_result()?;
    Ok((
        mat2(py, m.user_factors, n_users, factors)?,
        mat2(py, m.item_factors, n_items, factors)?,
        m.global_bias,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, user_id, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None, active_mask=None))]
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
            "user_id {user_id} out of bounds for n_users={n_users}"
        )));
    }
    let (uf, itf) = (
        slice2(&user_factors, "user_factors")?,
        slice2(&item_factors, "item_factors")?,
    );
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    validate_factor_biases(n_users, n_items, ub, ib)?;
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
    let u_bias = ub.map_or(0.0, |b| b[user_id]);
    let (ids, scores) = py
        .detach(|| top_k_for_vector_masked(query, itf, n_items, k, global_bias, u_bias, ib, excl, mask, n))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, item_id, n, global_bias=0.0, user_biases=None, item_biases=None))]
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
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    let (uf, itf) = (
        slice2(&user_factors, "user_factors")?,
        slice2(&item_factors, "item_factors")?,
    );
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    validate_factor_biases(n_users, n_items, ub, ib)?;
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
    let (u, itf, cands) = (
        slice1(&user_vec, "user_vec")?,
        slice2(&item_factors, "item_factors")?,
        slice1(&candidate_ids, "candidate_ids")?,
    );
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    let scores = py
        .detach(|| score_candidates_for_vector(u, itf, n_items, k, global_bias, user_bias, ib, cands))
        .into_py_result()?;
    Ok(scores.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (item_factors, indices, data, regularization, alpha, cg_iters=10, use_cholesky=false, use_eals=false, eals_iters=1, item_pop_weights=None))]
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
    let (itf, ix, vals) = (
        slice2(&item_factors, "item_factors")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
    );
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
        solver,
        cg_iters,
        eals_iters,
        item_pop_weights: ipw,
        ..AlsConfig::default()
    };
    Ok(py
        .detach(|| model.recalculate_user(ix, vals, &cfg))
        .into_py_result()?
        .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (user_factors, item_factors, n, exclude_indptr, exclude_indices, global_bias=0.0, user_biases=None, item_biases=None))]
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
    let (uf, itf) = (
        slice2(&user_factors, "user_factors")?,
        slice2(&item_factors, "item_factors")?,
    );
    let ub = user_biases.as_ref().map(|b| slice1(b, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|b| slice1(b, "item_biases")).transpose()?;
    validate_factor_biases(n_users, n_items, ub, ib)?;
    let exc_ip = exclude_indptr
        .as_ref()
        .map(|a| slice1(a, "exclude_indptr"))
        .transpose()?;
    let exc_ix = exclude_indices
        .as_ref()
        .map(|a| slice1(a, "exclude_indices"))
        .transpose()?;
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
    let (ip, ix) = (slice1(&indptr, "indptr")?, slice1(&indices, "indices")?);
    let ones;
    let vals = match data.as_ref() {
        Some(d) => slice1(d, "data")?,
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
        mat2(py, m.user_factors, n_users, factors)?,
        mat2(py, m.item_factors, n_items, factors)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_items, regularization, diag_max = None, content_prior = None, delta = 0.0))]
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
    let m = py
        .detach(|| {
            let builder = Ease::new().regularization(regularization).diag_max(diag_max);
            match prior_slice {
                Some(prior) => builder.fit_with_prior(&view, prior, delta),
                None => builder.fit(&view),
            }
        })
        .into_py_result()?;
    mat2(py, m.weights, n_items, n_items)
}

#[pyfunction]
#[pyo3(signature = (weights, user_indptr, user_indices, user_data, user_id, n, exclude_indptr, exclude_indices, active_mask=None))]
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
    let (ip, ix, dt) = (
        slice1(&user_indptr, "user_indptr")?,
        slice1(&user_indices, "user_indices")?,
        slice1(&user_data, "user_data")?,
    );
    let (u_ix, u_d) = checked_csr_row(ip, ix, dt, user_id, n_items).into_py_result()?;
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
    if let Some(m) = mask
        && m.len() != n_items
    {
        return Err(PyValueError::new_err(format!(
            "active_mask len {} != n_items ({n_items})",
            m.len()
        )));
    }
    let (ids, scores) = py
        .detach(|| -> rusket::Result<(Vec<i32>, Vec<f32>)> {
            if n == 0 || n_items == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut scores = vec![0.0f32; n_items];
            for (&j_raw, &u_j) in u_ix.iter().zip(u_d.iter()) {
                let j = j_raw as usize;
                simd::axpy(u_j, &w[j * n_items..(j + 1) * n_items], &mut scores);
            }
            Ok(top_k_from_scores_masked(&scores, n, excl, mask))
        })
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, y, n_samples, n_features, factors, learning_rate, regularization, iterations, seed, verbose, data=None))]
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
    let (ip, ix) = (slice1(&indptr, "indptr")?, slice1(&indices, "indices")?);
    let ones;
    let d = match data.as_ref() {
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
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    w0: f32,
    w: R1F32<'py>,
    v: R2F32<'py>,
    factors: usize,
    n_samples: usize,
    data: Option<R1F32<'py>>,
) -> PyResult<Arr1F32<'py>> {
    let (ip, ix) = (slice1(&indptr, "indptr")?, slice1(&indices, "indices")?);
    let (ws, vs) = (slice1(&w, "w")?, slice2(&v, "v")?);
    let n_features = ws.len();
    let ones;
    let d = match data.as_ref() {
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
    Ok(py
        .detach(|| model.predict_proba(&view))
        .into_py_result()?
        .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (u_indptr, u_indices, i_indptr, i_indices, n_users, n_items, factors, k_layers, learning_rate, lambda_, ssl_ratio, ssl_temp, ssl_weight, iterations, seed, verbose))]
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
    let (ip, ix) = (slice1(&u_indptr, "u_indptr")?, slice1(&u_indices, "u_indices")?);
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
) -> PyResult<Arr2F32<'py>> {
    let n = texts.len();
    let mut dense = py
        .detach(|| tfidf_cosine_dense(&texts, max_features, ngram_min, ngram_max))
        .into_py_result()?;
    for i in 0..n {
        dense[i * n + i] = 0.0;
    }
    mat2(py, dense, n, n)
}
