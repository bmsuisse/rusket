//! PyO3 bindings for SOTA recommenders: `RP3Beta`, `ELSA`, `SANSA`, and `GFCF`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::{CsrMatrix, CsrView};
use rusket::recommend::{Elsa, ElsaModel, Gfcf, GfcfModel, Rp3Beta, Rp3BetaModel, Sansa, SansaModel};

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

fn csr_from_i64_i32(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    n_rows: usize,
    n_cols: usize,
) -> PyResult<CsrMatrix> {
    if indptr.len() != n_rows + 1 {
        return Err(PyValueError::new_err(format!(
            "indptr length ({}) must equal n_rows + 1 ({})",
            indptr.len(),
            n_rows + 1
        )));
    }
    let ip_i64 = indptr.to_vec();
    let idx_i32 = indices.to_vec();
    let d_f32 = data.to_vec();
    CsrMatrix::new(ip_i64, idx_i32, d_f32, n_rows, n_cols).into_py_result()
}

fn rp3beta_model_from_arrays(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
) -> PyResult<Rp3BetaModel> {
    if w_indptr.len() != n_items + 1 {
        return Err(PyValueError::new_err(format!(
            "w_indptr length ({}) must equal n_items + 1 ({})",
            w_indptr.len(),
            n_items + 1
        )));
    }
    let indptr: Vec<usize> = w_indptr
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("negative w_indptr entry")))
        .collect::<PyResult<_>>()?;
    let indices: Vec<usize> = w_indices
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("negative w_indices entry")))
        .collect::<PyResult<_>>()?;
    Ok(Rp3BetaModel {
        indptr,
        indices,
        data: w_data.to_vec(),
        n_items,
    })
}

fn pack_batch<'py>(
    py: Python<'py>,
    batch: Vec<(Vec<i32>, Vec<f32>)>,
    n: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let n_users = batch.len();
    let mut ids_flat = vec![-1i32; n_users * n];
    let mut scores_flat = vec![f32::NEG_INFINITY; n_users * n];
    for (u, (ids, scores)) in batch.into_iter().enumerate() {
        let len = ids.len().min(n);
        for k in 0..len {
            ids_flat[u * n + k] = ids[k];
            scores_flat[u * n + k] = scores[k];
        }
    }
    Ok((mat2_i32(py, ids_flat, n_users, n)?, mat2(py, scores_flat, n_users, n)?))
}

fn user_ids_to_usize(user_ids: &[i64]) -> PyResult<Vec<usize>> {
    user_ids
        .iter()
        .map(|&u| usize::try_from(u).map_err(|_| PyValueError::new_err("user_id must be non-negative")))
        .collect()
}

fn exclude_row<'a>(exc_indptr: &'a [i64], exc_indices: &'a [i32], user_id: usize) -> Option<&'a [i32]> {
    if user_id + 1 >= exc_indptr.len() {
        return None;
    }
    let start = usize::try_from(exc_indptr[user_id]).ok()?;
    let end = usize::try_from(exc_indptr[user_id + 1]).ok()?;
    if start >= end || end > exc_indices.len() {
        return None;
    }
    Some(&exc_indices[start..end])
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
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr, exc_indices, n_items))]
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
    exc_indptr: PyReadonlyArray1<'py, i64>,
    exc_indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = rp3beta_model_from_arrays(
        slice1(&w_indptr, "w_indptr")?,
        slice1(&w_indices, "w_indices")?,
        slice1(&w_data, "w_data")?,
        n_items,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let (u_idx, u_val) = fit_view.row(user_id).into_py_result()?;
    let exc = exclude_row(
        slice1(&exc_indptr, "exc_indptr")?,
        slice1(&exc_indices, "exc_indices")?,
        user_id,
    );
    let (ids, scores) = py
        .detach(|| model.recommend_items(u_idx, u_val, n, exc))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen, n_items))]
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
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let model = rp3beta_model_from_arrays(
        slice1(&w_indptr, "w_indptr")?,
        slice1(&w_indices, "w_indices")?,
        slice1(&w_data, "w_data")?,
        n_items,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let uids = user_ids_to_usize(slice1(&user_ids, "user_ids")?)?;
    let batch = py
        .detach(|| model.recommend_batch(&fit_view, &uids, n, exclude_seen))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (w_indptr, w_indices, w_data, item_id, n, n_items))]
pub fn rp3beta_similar_items<'py>(
    py: Python<'py>,
    w_indptr: PyReadonlyArray1<'py, i64>,
    w_indices: PyReadonlyArray1<'py, i32>,
    w_data: PyReadonlyArray1<'py, f32>,
    item_id: usize,
    n: usize,
    n_items: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = rp3beta_model_from_arrays(
        slice1(&w_indptr, "w_indptr")?,
        slice1(&w_indices, "w_indices")?,
        slice1(&w_data, "w_data")?,
        n_items,
    )?;
    let (ids, scores) = py.detach(|| model.similar_items(item_id, n)).into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

// ---------------------------------------------------------------------------
// ELSA
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, factors, iterations, learning_rate, batch_size, seed))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    iterations: usize,
    learning_rate: f32,
    batch_size: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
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
            Elsa::new()
                .factors(factors)
                .iterations(iterations)
                .learning_rate(learning_rate)
                .batch_size(batch_size)
                .seed(seed)
                .fit(&view)
        })
        .into_py_result()?;
    mat2(py, model.factors, model.n_items, model.n_factors)
}

#[pyfunction]
#[pyo3(signature = (item_weights, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr, exc_indices))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_items<'py>(
    py: Python<'py>,
    item_weights: PyReadonlyArray2<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exc_indptr: PyReadonlyArray1<'py, i64>,
    exc_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let model = ElsaModel {
        factors: slice2(&item_weights, "item_weights")?.to_vec(),
        n_items,
        n_factors,
    };
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let (u_idx, u_val) = fit_view.row(user_id).into_py_result()?;
    let exc = exclude_row(
        slice1(&exc_indptr, "exc_indptr")?,
        slice1(&exc_indices, "exc_indices")?,
        user_id,
    );
    let (ids, scores) = py
        .detach(|| model.recommend_items(u_idx, u_val, n, exc))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (item_weights, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen))]
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_batch<'py>(
    py: Python<'py>,
    item_weights: PyReadonlyArray2<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    exclude_seen: bool,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let model = ElsaModel {
        factors: slice2(&item_weights, "item_weights")?.to_vec(),
        n_items,
        n_factors,
    };
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;
    let uids = user_ids_to_usize(slice1(&user_ids, "user_ids")?)?;
    let batch = py
        .detach(|| model.recommend_batch(&fit_view, &uids, n, exclude_seen))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (item_weights, item_id, n))]
pub fn elsa_similar_items<'py>(
    py: Python<'py>,
    item_weights: PyReadonlyArray2<'py, f32>,
    item_id: usize,
    n: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (n_items, n_factors) = (item_weights.shape()[0], item_weights.shape()[1]);
    let model = ElsaModel {
        factors: slice2(&item_weights, "item_weights")?.to_vec(),
        n_items,
        n_factors,
    };
    let (ids, scores) = py.detach(|| model.similar_items(item_id, n)).into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

// ---------------------------------------------------------------------------
// SANSA
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n_users, n_items, l2, density, target_nnz_per_row, refinement_steps))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sansa_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    l2: f32,
    density: f32,
    target_nnz_per_row: usize,
    refinement_steps: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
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
            Sansa::new()
                .l2(l2)
                .density(density)
                .target_nnz_per_row(target_nnz_per_row)
                .refinement_steps(refinement_steps)
                .fit(&view)
        })
        .into_py_result()?;
    Ok((
        PyArray1::from_slice(py, model.w1.indptr()),
        PyArray1::from_slice(py, model.w1.indices()),
        PyArray1::from_slice(py, model.w1.data()),
        PyArray1::from_slice(py, model.w2.indptr()),
        PyArray1::from_slice(py, model.w2.indices()),
        PyArray1::from_slice(py, model.w2.data()),
        model.diag_inv.into_pyarray(py),
    ))
}

#[allow(clippy::too_many_arguments)]
fn sansa_model_from_arrays(
    w1_indptr: &[i64],
    w1_indices: &[i32],
    w1_data: &[f32],
    w2_indptr: &[i64],
    w2_indices: &[i32],
    w2_data: &[f32],
    diag_inv: &[f32],
) -> PyResult<SansaModel> {
    let n_items = diag_inv.len();
    let w1 = csr_from_i64_i32(w1_indptr, w1_indices, w1_data, n_items, n_items)?;
    let w2 = csr_from_i64_i32(w2_indptr, w2_indices, w2_data, n_items, n_items)?;
    Ok(SansaModel {
        w1,
        w2,
        diag_inv: diag_inv.to_vec(),
        n_items,
    })
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr, exc_indices))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_items<'py>(
    py: Python<'py>,
    w1_indptr: PyReadonlyArray1<'py, i64>,
    w1_indices: PyReadonlyArray1<'py, i32>,
    w1_data: PyReadonlyArray1<'py, f32>,
    w2_indptr: PyReadonlyArray1<'py, i64>,
    w2_indices: PyReadonlyArray1<'py, i32>,
    w2_data: PyReadonlyArray1<'py, f32>,
    diag_inv: PyReadonlyArray1<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_id: usize,
    n: usize,
    exc_indptr: PyReadonlyArray1<'py, i64>,
    exc_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = sansa_model_from_arrays(
        slice1(&w1_indptr, "w1_indptr")?,
        slice1(&w1_indices, "w1_indices")?,
        slice1(&w1_data, "w1_data")?,
        slice1(&w2_indptr, "w2_indptr")?,
        slice1(&w2_indices, "w2_indices")?,
        slice1(&w2_data, "w2_data")?,
        slice1(&diag_inv, "diag_inv")?,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        model.n_items,
    )
    .into_py_result()?;
    let (u_idx, u_val) = fit_view.row(user_id).into_py_result()?;
    let exc = exclude_row(
        slice1(&exc_indptr, "exc_indptr")?,
        slice1(&exc_indices, "exc_indices")?,
        user_id,
    );
    let (ids, scores) = py
        .detach(|| model.recommend_items(u_idx, u_val, n, exc))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_recommend_batch<'py>(
    py: Python<'py>,
    w1_indptr: PyReadonlyArray1<'py, i64>,
    w1_indices: PyReadonlyArray1<'py, i32>,
    w1_data: PyReadonlyArray1<'py, f32>,
    w2_indptr: PyReadonlyArray1<'py, i64>,
    w2_indices: PyReadonlyArray1<'py, i32>,
    w2_data: PyReadonlyArray1<'py, f32>,
    diag_inv: PyReadonlyArray1<'py, f32>,
    fit_indptr: PyReadonlyArray1<'py, i64>,
    fit_indices: PyReadonlyArray1<'py, i32>,
    fit_data: PyReadonlyArray1<'py, f32>,
    user_ids: PyReadonlyArray1<'py, i64>,
    n: usize,
    exclude_seen: bool,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let model = sansa_model_from_arrays(
        slice1(&w1_indptr, "w1_indptr")?,
        slice1(&w1_indices, "w1_indices")?,
        slice1(&w1_data, "w1_data")?,
        slice1(&w2_indptr, "w2_indptr")?,
        slice1(&w2_indices, "w2_indices")?,
        slice1(&w2_data, "w2_data")?,
        slice1(&diag_inv, "diag_inv")?,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        model.n_items,
    )
    .into_py_result()?;
    let uids = user_ids_to_usize(slice1(&user_ids, "user_ids")?)?;
    let batch = py
        .detach(|| model.recommend_batch(&fit_view, &uids, n, exclude_seen))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (w1_indptr, w1_indices, w1_data, w2_indptr, w2_indices, w2_data, diag_inv, item_id, n))]
#[allow(clippy::too_many_arguments)]
pub fn sansa_similar_items<'py>(
    py: Python<'py>,
    w1_indptr: PyReadonlyArray1<'py, i64>,
    w1_indices: PyReadonlyArray1<'py, i32>,
    w1_data: PyReadonlyArray1<'py, f32>,
    w2_indptr: PyReadonlyArray1<'py, i64>,
    w2_indices: PyReadonlyArray1<'py, i32>,
    w2_data: PyReadonlyArray1<'py, f32>,
    diag_inv: PyReadonlyArray1<'py, f32>,
    item_id: usize,
    n: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = sansa_model_from_arrays(
        slice1(&w1_indptr, "w1_indptr")?,
        slice1(&w1_indices, "w1_indices")?,
        slice1(&w1_data, "w1_data")?,
        slice1(&w2_indptr, "w2_indptr")?,
        slice1(&w2_indices, "w2_indices")?,
        slice1(&w2_data, "w2_data")?,
        slice1(&diag_inv, "diag_inv")?,
    )?;
    let (ids, scores) = py.detach(|| model.similar_items(item_id, n)).into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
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

#[allow(clippy::too_many_arguments)]
fn gfcf_model_from_arrays(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: PyReadonlyArray2<'_, f32>,
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
) -> PyResult<GfcfModel> {
    let n_users = user_norm.len();
    let n_items = item_norm.len();
    let n_factors = v_k.shape()[1];
    let a_norm = csr_from_i64_i32(a_norm_indptr, a_norm_indices, a_norm_data, n_users, n_items)?;
    let a_norm_t = csr_from_i64_i32(a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, n_items, n_users)?;
    Ok(GfcfModel {
        user_norm: user_norm.to_vec(),
        item_norm: item_norm.to_vec(),
        v_k: slice2(&v_k, "v_k")?.to_vec(),
        a_norm,
        a_norm_t,
        n_users,
        n_items,
        n_factors,
        alpha,
    })
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_id, n, exc_indptr, exc_indices))]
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
    exc_indptr: PyReadonlyArray1<'py, i64>,
    exc_indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = gfcf_model_from_arrays(
        slice1(&user_norm, "user_norm")?,
        slice1(&item_norm, "item_norm")?,
        v_k,
        slice1(&a_norm_indptr, "a_norm_indptr")?,
        slice1(&a_norm_indices, "a_norm_indices")?,
        slice1(&a_norm_data, "a_norm_data")?,
        slice1(&a_norm_t_indptr, "a_norm_t_indptr")?,
        slice1(&a_norm_t_indices, "a_norm_t_indices")?,
        slice1(&a_norm_t_data, "a_norm_t_data")?,
        alpha,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        model.n_items,
    )
    .into_py_result()?;
    let (u_idx, u_val) = fit_view.row(user_id).into_py_result()?;
    let exc = exclude_row(
        slice1(&exc_indptr, "exc_indptr")?,
        slice1(&exc_indices, "exc_indices")?,
        user_id,
    );
    let (ids, scores) = py
        .detach(|| model.recommend_items(u_idx, u_val, n, exc))
        .into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, fit_indptr, fit_indices, fit_data, user_ids, n, exclude_seen))]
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
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let model = gfcf_model_from_arrays(
        slice1(&user_norm, "user_norm")?,
        slice1(&item_norm, "item_norm")?,
        v_k,
        slice1(&a_norm_indptr, "a_norm_indptr")?,
        slice1(&a_norm_indices, "a_norm_indices")?,
        slice1(&a_norm_data, "a_norm_data")?,
        slice1(&a_norm_t_indptr, "a_norm_t_indptr")?,
        slice1(&a_norm_t_indices, "a_norm_t_indices")?,
        slice1(&a_norm_t_data, "a_norm_t_data")?,
        alpha,
    )?;
    let n_users = slice1(&fit_indptr, "fit_indptr")?.len().saturating_sub(1);
    let fit_view = CsrView::new(
        slice1(&fit_indptr, "fit_indptr")?,
        slice1(&fit_indices, "fit_indices")?,
        slice1(&fit_data, "fit_data")?,
        n_users,
        model.n_items,
    )
    .into_py_result()?;
    let uids = user_ids_to_usize(slice1(&user_ids, "user_ids")?)?;
    let batch = py
        .detach(|| model.recommend_batch(&fit_view, &uids, n, exclude_seen))
        .into_py_result()?;
    pack_batch(py, batch, n)
}

#[pyfunction]
#[pyo3(signature = (user_norm, item_norm, v_k, a_norm_indptr, a_norm_indices, a_norm_data, a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, alpha, item_id, n))]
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
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let model = gfcf_model_from_arrays(
        slice1(&user_norm, "user_norm")?,
        slice1(&item_norm, "item_norm")?,
        v_k,
        slice1(&a_norm_indptr, "a_norm_indptr")?,
        slice1(&a_norm_indices, "a_norm_indices")?,
        slice1(&a_norm_data, "a_norm_data")?,
        slice1(&a_norm_t_indptr, "a_norm_t_indptr")?,
        slice1(&a_norm_t_indices, "a_norm_t_indices")?,
        slice1(&a_norm_t_data, "a_norm_t_data")?,
        alpha,
    )?;
    let (ids, scores) = py.detach(|| model.similar_items(item_id, n)).into_py_result()?;
    Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
}
