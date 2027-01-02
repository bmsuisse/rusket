use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::recommend::{LightFm, LightFmLoss};

use crate::common::{Arr1F32, Arr2F32, R1F32, R1I32, R1I64, make_csr_view};
use crate::errors::{IntoPyResult, reshape2, slice1};

fn optional_feature_csr<'py>(
    indptr: &'py Option<R1I64<'py>>,
    indices: &'py Option<R1I32<'py>>,
    data: &'py Option<R1F32<'py>>,
    n_rows: usize,
    n_cols: usize,
    prefix: &str,
) -> PyResult<Option<CsrView<'py>>> {
    match (indptr, indices, data) {
        (Some(ip), Some(ix), Some(dt)) => Ok(Some(
            CsrView::new(
                slice1(ip, &format!("{prefix}_indptr"))?,
                slice1(ix, &format!("{prefix}_indices"))?,
                slice1(dt, &format!("{prefix}_data"))?,
                n_rows,
                n_cols,
            )
            .into_py_result()?,
        )),
        (None, None, None) => Ok(None),
        _ => Err(PyValueError::new_err(format!(
            "{prefix}_indptr, {prefix}_indices, {prefix}_data must all be provided or all be None"
        ))),
    }
}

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
    indptr: R1I64<'py>,
    indices: R1I32<'py>,
    data: R1F32<'py>,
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
    uf_indptr: Option<R1I64<'py>>,
    uf_indices: Option<R1I32<'py>>,
    uf_data: Option<R1F32<'py>>,
    n_user_features: usize,
    if_indptr: Option<R1I64<'py>>,
    if_indices: Option<R1I32<'py>>,
    if_data: Option<R1F32<'py>>,
    n_item_features: usize,
) -> PyResult<(
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr1F32<'py>,
    Arr1F32<'py>,
    Arr2F32<'py>,
    Arr2F32<'py>,
    Arr1F32<'py>,
    Arr1F32<'py>,
)> {
    let loss_fn = match loss {
        "warp" => LightFmLoss::Warp,
        "bpr" => LightFmLoss::Bpr,
        "logistic" => LightFmLoss::Logistic,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown LightFM loss '{other}', expected 'warp', 'bpr', or 'logistic'"
            )));
        }
    };
    let inter = make_csr_view(&indptr, &indices, &data, n_users, n_items)?;
    let uf = optional_feature_csr(&uf_indptr, &uf_indices, &uf_data, n_users, n_user_features, "uf")?;
    let itf = optional_feature_csr(&if_indptr, &if_indices, &if_data, n_items, n_item_features, "if")?;
    let m = py
        .detach(|| {
            LightFm::new()
                .factors(factors)
                .loss(loss_fn)
                .learning_rate(learning_rate)
                .user_alpha(user_alpha)
                .item_alpha(item_alpha)
                .max_sampled(max_sampled)
                .epochs(epochs)
                .seed(seed)
                .fit(&inter, uf.as_ref(), itf.as_ref())
        })
        .into_py_result()?;
    Ok((
        reshape2(py, m.user_factors, m.n_users, m.factors)?,
        reshape2(py, m.item_factors, m.n_items, m.factors)?,
        m.user_biases.into_pyarray(py),
        m.item_biases.into_pyarray(py),
        reshape2(py, m.user_feature_embeddings, m.n_user_features, m.factors)?,
        reshape2(py, m.item_feature_embeddings, m.n_item_features, m.factors)?,
        m.user_feature_biases.into_pyarray(py),
        m.item_feature_biases.into_pyarray(py),
    ))
}
