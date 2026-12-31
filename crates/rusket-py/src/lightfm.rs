//! PyO3 bindings for `LightFM`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::recommend::{LightFm, LightFmLoss};

use crate::errors::{IntoPyResult, slice1};

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Fit a pure-Rust LightFM model (WARP / BPR / Logistic) with optional sparse side features.
///
/// Returns `(user_factors, item_factors, user_biases, item_biases,
///           user_feat_emb, item_feat_emb, user_feat_biases, item_feat_biases)`.
#[pyfunction]
#[pyo3(signature = (
    indptr,
    indices,
    data,
    n_users,
    n_items,
    factors = 32,
    loss = "warp",
    learning_rate = 0.05,
    user_alpha = 0.0,
    item_alpha = 0.0,
    max_sampled = 10,
    epochs = 20,
    seed = 42,
    uf_indptr = None,
    uf_indices = None,
    uf_data = None,
    n_user_features = 0,
    if_indptr = None,
    if_indices = None,
    if_data = None,
    n_item_features = 0,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn lightfm_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    loss: &str,
    learning_rate: f32,
    user_alpha: f32,
    item_alpha: f32,
    max_sampled: usize,
    epochs: usize,
    seed: u64,
    uf_indptr: Option<PyReadonlyArray1<'py, i64>>,
    uf_indices: Option<PyReadonlyArray1<'py, i32>>,
    uf_data: Option<PyReadonlyArray1<'py, f32>>,
    n_user_features: usize,
    if_indptr: Option<PyReadonlyArray1<'py, i64>>,
    if_indices: Option<PyReadonlyArray1<'py, i32>>,
    if_data: Option<PyReadonlyArray1<'py, f32>>,
    n_item_features: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let loss_kind = match loss {
        "warp" => LightFmLoss::Warp,
        "bpr" => LightFmLoss::Bpr,
        "logistic" => LightFmLoss::Logistic,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown LightFM loss '{other}', expected 'warp', 'bpr', or 'logistic'"
            )));
        }
    };
    let inter = CsrView::new(
        slice1(&indptr, "indptr")?,
        slice1(&indices, "indices")?,
        slice1(&data, "data")?,
        n_users,
        n_items,
    )
    .into_py_result()?;

    let uf_view = match (&uf_indptr, &uf_indices, &uf_data) {
        (Some(ip), Some(ix), Some(dt)) => Some(
            CsrView::new(
                slice1(ip, "uf_indptr")?,
                slice1(ix, "uf_indices")?,
                slice1(dt, "uf_data")?,
                n_users,
                n_user_features,
            )
            .into_py_result()?,
        ),
        (None, None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "uf_indptr, uf_indices, uf_data must all be set or all None",
            ));
        }
    };
    let if_view = match (&if_indptr, &if_indices, &if_data) {
        (Some(ip), Some(ix), Some(dt)) => Some(
            CsrView::new(
                slice1(ip, "if_indptr")?,
                slice1(ix, "if_indices")?,
                slice1(dt, "if_data")?,
                n_items,
                n_item_features,
            )
            .into_py_result()?,
        ),
        (None, None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "if_indptr, if_indices, if_data must all be set or all None",
            ));
        }
    };

    let model = py
        .detach(|| {
            LightFm::new()
                .factors(factors)
                .loss(loss_kind)
                .learning_rate(learning_rate)
                .user_alpha(user_alpha)
                .item_alpha(item_alpha)
                .max_sampled(max_sampled)
                .epochs(epochs)
                .seed(seed)
                .fit(&inter, uf_view.as_ref(), if_view.as_ref())
        })
        .into_py_result()?;

    Ok((
        mat2(py, model.user_factors, model.n_users, model.factors)?,
        mat2(py, model.item_factors, model.n_items, model.factors)?,
        model.user_biases.into_pyarray(py),
        model.item_biases.into_pyarray(py),
        mat2(py, model.user_feature_embeddings, model.n_user_features, model.factors)?,
        mat2(py, model.item_feature_embeddings, model.n_item_features, model.factors)?,
        model.user_feature_biases.into_pyarray(py),
        model.item_feature_biases.into_pyarray(py),
    ))
}
