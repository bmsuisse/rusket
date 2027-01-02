use numpy::PyUntypedArrayMethods;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::onnx;

use crate::common::{R1F32, R2F32, external_data_filename, opt_slice1, write_onnx_files};
use crate::errors::{IntoPyResult, slice1, slice2};

#[pyfunction]
#[pyo3(signature = (
    path,
    model_type,
    user_factors,
    item_factors,
    global_bias = None,
    user_biases = None,
    item_biases = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn onnx_export_mf(
    py: Python<'_>,
    path: &str,
    model_type: &str,
    user_factors: R2F32<'_>,
    item_factors: R2F32<'_>,
    global_bias: Option<f32>,
    user_biases: Option<R1F32<'_>>,
    item_biases: Option<R1F32<'_>>,
) -> PyResult<()> {
    let (n_users, rank) = (user_factors.shape()[0], user_factors.shape()[1]);
    let n_items = item_factors.shape()[0];
    if item_factors.shape()[1] != rank {
        return Err(PyValueError::new_err("user_factors and item_factors rank mismatch"));
    }
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = opt_slice1(user_biases.as_ref(), "user_biases")?;
    let ib = opt_slice1(item_biases.as_ref(), "item_biases")?;
    let ext_name = external_data_filename(path);
    let (model, ext) = py
        .detach(|| {
            onnx::export_mf_onnx(
                model_type,
                uf,
                itf,
                n_users,
                n_items,
                rank,
                global_bias,
                ub,
                ib,
                Some(&ext_name),
            )
        })
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_linear(py: Python<'_>, path: &str, model_type: &str, weights: R2F32<'_>) -> PyResult<()> {
    let n_items = weights.shape()[0];
    if weights.shape()[1] != n_items {
        return Err(PyValueError::new_err(
            "weights must be a square (n_items, n_items) matrix",
        ));
    }
    let w = slice2(&weights, "weights")?;
    let ext_name = external_data_filename(path);
    let (model, ext) = py
        .detach(|| onnx::export_linear_onnx(model_type, w, n_items, Some(&ext_name)))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_elsa(py: Python<'_>, path: &str, factors: R2F32<'_>) -> PyResult<()> {
    let (n_items, rank) = (factors.shape()[0], factors.shape()[1]);
    let f = slice2(&factors, "factors")?;
    let (model, ext) = py
        .detach(|| onnx::export_elsa_onnx(f, n_items, rank))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_sansa(
    py: Python<'_>,
    path: &str,
    w1: R2F32<'_>,
    w2: R2F32<'_>,
    diag_inv: R1F32<'_>,
) -> PyResult<()> {
    let n_items = diag_inv.shape()[0];
    if w1.shape() != [n_items, n_items] {
        return Err(PyValueError::new_err("w1 must have shape (n_items, n_items)"));
    }
    if w2.shape() != [n_items, n_items] {
        return Err(PyValueError::new_err("w2 must have shape (n_items, n_items)"));
    }
    let w1_s = slice2(&w1, "w1")?;
    let w2_s = slice2(&w2, "w2")?;
    let d_s = slice1(&diag_inv, "diag_inv")?;
    let ext_name = external_data_filename(path);
    let (model, ext) = py
        .detach(|| onnx::export_sansa_onnx(w1_s, w2_s, d_s, n_items, Some(&ext_name)))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
#[pyo3(signature = (path, item_norm, alpha, a_norm_dense = None, v_k = None))]
pub fn onnx_export_gfcf(
    py: Python<'_>,
    path: &str,
    item_norm: R1F32<'_>,
    alpha: f32,
    a_norm_dense: Option<R2F32<'_>>,
    v_k: Option<R2F32<'_>>,
) -> PyResult<()> {
    let n_items = item_norm.shape()[0];
    let d_s = slice1(&item_norm, "item_norm")?;
    let (a_s, n_users) = match a_norm_dense.as_ref() {
        Some(a) => {
            if a.shape()[1] != n_items {
                return Err(PyValueError::new_err("a_norm_dense must have shape (n_users, n_items)"));
            }
            (Some(slice2(a, "a_norm_dense")?), a.shape()[0])
        }
        None => (None, 0),
    };
    let (vk_s, n_factors) = match v_k.as_ref() {
        Some(vk) => {
            if vk.shape()[0] != n_items {
                return Err(PyValueError::new_err("v_k must have shape (n_items, n_factors)"));
            }
            (Some(slice2(vk, "v_k")?), vk.shape()[1])
        }
        None => (None, 0),
    };
    let ext_name = external_data_filename(path);
    let (model, ext) = py
        .detach(|| onnx::export_gfcf_onnx(d_s, a_s, n_users, vk_s, n_factors, alpha, n_items, Some(&ext_name)))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_fm(py: Python<'_>, path: &str, w0: f32, w: R1F32<'_>, v: R2F32<'_>) -> PyResult<()> {
    let n_features = w.shape()[0];
    if v.shape()[0] != n_features {
        return Err(PyValueError::new_err("v must have shape (n_features, k)"));
    }
    let k = v.shape()[1];
    let w_s = slice1(&w, "w")?;
    let v_s = slice2(&v, "v")?;
    let (model, ext) = py
        .detach(|| onnx::export_fm_onnx(w0, w_s, v_s, n_features, k))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_fpmc(
    py: Python<'_>,
    path: &str,
    v_ui: R2F32<'_>,
    v_iu: R2F32<'_>,
    v_il: R2F32<'_>,
    v_li: R2F32<'_>,
) -> PyResult<()> {
    let (n_users, factors) = (v_ui.shape()[0], v_ui.shape()[1]);
    let n_items = v_iu.shape()[0];
    for (arr, name) in [(&v_iu, "v_iu"), (&v_il, "v_il"), (&v_li, "v_li")] {
        if arr.shape() != [n_items, factors] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_items, factors)"
            )));
        }
    }
    let vui_s = slice2(&v_ui, "v_ui")?;
    let viu_s = slice2(&v_iu, "v_iu")?;
    let vil_s = slice2(&v_il, "v_il")?;
    let vli_s = slice2(&v_li, "v_li")?;
    let (model, ext) = py
        .detach(|| onnx::export_fpmc_onnx(vui_s, viu_s, vil_s, vli_s, n_users, n_items, factors))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}

#[pyfunction]
pub fn onnx_export_pca(py: Python<'_>, path: &str, mean: R1F32<'_>, components: R2F32<'_>) -> PyResult<()> {
    let (n_components, n_features) = (components.shape()[0], components.shape()[1]);
    let m_s = slice1(&mean, "mean")?;
    let c_s = slice2(&components, "components")?;
    let (model, ext) = py
        .detach(|| onnx::export_pca_onnx(m_s, c_s, n_components, n_features))
        .into_py_result()?;
    write_onnx_files(path, &model, &ext)
}
