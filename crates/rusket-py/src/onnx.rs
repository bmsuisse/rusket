//! PyO3 bindings for the zero-dependency pure-Rust ONNX exporter (`rusket::onnx`).

use std::path::Path;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use rusket::onnx;

use crate::errors::{IntoPyResult, slice1, slice2};

fn write_onnx_and_external(path: &str, model_bytes: &[u8], ext_bytes: &[u8]) -> PyResult<()> {
    let model_path = Path::new(path);
    if let Some(parent) = model_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| PyIOError::new_err(e.to_string()))?;
    }
    std::fs::write(model_path, model_bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    if !ext_bytes.is_empty() {
        let data_path = format!("{path}.data");
        std::fs::write(&data_path, ext_bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    }
    Ok(())
}

fn external_name(path: &str) -> String {
    let file_name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.onnx");
    format!("{file_name}.data")
}

/// Export a matrix-factorization recommender (`ALS`, `BPR`, `SVD`, `NMF`, `LightGCN`, `LightFM`).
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
pub fn onnx_export_mf(
    py: Python<'_>,
    path: &str,
    model_type: &str,
    user_factors: PyReadonlyArray2<'_, f32>,
    item_factors: PyReadonlyArray2<'_, f32>,
    global_bias: Option<f32>,
    user_biases: Option<PyReadonlyArray1<'_, f32>>,
    item_biases: Option<PyReadonlyArray1<'_, f32>>,
) -> PyResult<()> {
    let n_users = user_factors.shape()[0];
    let factors = user_factors.shape()[1];
    let n_items = item_factors.shape()[0];
    if item_factors.shape()[1] != factors {
        return Err(PyValueError::new_err("user_factors and item_factors rank mismatch"));
    }
    let uf = slice2(&user_factors, "user_factors")?;
    let itf = slice2(&item_factors, "item_factors")?;
    let ub = user_biases.as_ref().map(|a| slice1(a, "user_biases")).transpose()?;
    let ib = item_biases.as_ref().map(|a| slice1(a, "item_biases")).transpose()?;
    let ext_loc = external_name(path);
    let (model, ext) = py
        .detach(|| {
            onnx::export_mf_onnx(
                model_type,
                uf,
                itf,
                n_users,
                n_items,
                factors,
                global_bias,
                ub,
                ib,
                Some(&ext_loc),
            )
        })
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a dense linear item-item recommender (`EASE`, `RP3Beta`, `ItemKNN`, `CoVisitation`).
#[pyfunction]
pub fn onnx_export_linear(
    py: Python<'_>,
    path: &str,
    model_type: &str,
    weights: PyReadonlyArray2<'_, f32>,
) -> PyResult<()> {
    let n_items = weights.shape()[0];
    if weights.shape()[1] != n_items {
        return Err(PyValueError::new_err(
            "weights must be a square (n_items, n_items) matrix",
        ));
    }
    let w = slice2(&weights, "weights")?;
    let ext_loc = external_name(path);
    let (model, ext) = py
        .detach(|| onnx::export_linear_onnx(model_type, w, n_items, Some(&ext_loc)))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a low-rank zero-diagonal **ELSA** model.
#[pyfunction]
pub fn onnx_export_elsa(py: Python<'_>, path: &str, factors: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
    let n_items = factors.shape()[0];
    let rank = factors.shape()[1];
    let f = slice2(&factors, "factors")?;
    let (model, ext) = py
        .detach(|| onnx::export_elsa_onnx(f, n_items, rank))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a dense-materialized **SANSA** model.
#[pyfunction]
pub fn onnx_export_sansa(
    py: Python<'_>,
    path: &str,
    w1: PyReadonlyArray2<'_, f32>,
    w2: PyReadonlyArray2<'_, f32>,
    diag_inv: PyReadonlyArray1<'_, f32>,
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
    let ext_loc = external_name(path);
    let (model, ext) = py
        .detach(|| onnx::export_sansa_onnx(w1_s, w2_s, d_s, n_items, Some(&ext_loc)))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a **GFCF** model.
#[pyfunction]
#[pyo3(signature = (path, item_norm, alpha, a_norm_dense = None, v_k = None))]
pub fn onnx_export_gfcf(
    py: Python<'_>,
    path: &str,
    item_norm: PyReadonlyArray1<'_, f32>,
    alpha: f32,
    a_norm_dense: Option<PyReadonlyArray2<'_, f32>>,
    v_k: Option<PyReadonlyArray2<'_, f32>>,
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
    let ext_loc = external_name(path);
    let (model, ext) = py
        .detach(|| onnx::export_gfcf_onnx(d_s, a_s, n_users, vk_s, n_factors, alpha, n_items, Some(&ext_loc)))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a **Factorization Machine (`FM`)** model.
#[pyfunction]
pub fn onnx_export_fm(
    py: Python<'_>,
    path: &str,
    w0: f32,
    w: PyReadonlyArray1<'_, f32>,
    v: PyReadonlyArray2<'_, f32>,
) -> PyResult<()> {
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
    write_onnx_and_external(path, &model, &ext)
}

/// Export an **FPMC** model.
#[pyfunction]
pub fn onnx_export_fpmc(
    py: Python<'_>,
    path: &str,
    v_ui: PyReadonlyArray2<'_, f32>,
    v_iu: PyReadonlyArray2<'_, f32>,
    v_il: PyReadonlyArray2<'_, f32>,
    v_li: PyReadonlyArray2<'_, f32>,
) -> PyResult<()> {
    let n_users = v_ui.shape()[0];
    let factors = v_ui.shape()[1];
    let n_items = v_iu.shape()[0];
    if v_iu.shape() != [n_items, factors] {
        return Err(PyValueError::new_err("v_iu must have shape (n_items, factors)"));
    }
    if v_il.shape() != [n_items, factors] {
        return Err(PyValueError::new_err("v_il must have shape (n_items, factors)"));
    }
    if v_li.shape() != [n_items, factors] {
        return Err(PyValueError::new_err("v_li must have shape (n_items, factors)"));
    }
    let vui_s = slice2(&v_ui, "v_ui")?;
    let viu_s = slice2(&v_iu, "v_iu")?;
    let vil_s = slice2(&v_il, "v_il")?;
    let vli_s = slice2(&v_li, "v_li")?;
    let (model, ext) = py
        .detach(|| onnx::export_fpmc_onnx(vui_s, viu_s, vil_s, vli_s, n_users, n_items, factors))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}

/// Export a **PCA / IncrementalPCA** transform.
#[pyfunction]
pub fn onnx_export_pca(
    py: Python<'_>,
    path: &str,
    mean: PyReadonlyArray1<'_, f32>,
    components: PyReadonlyArray2<'_, f32>,
) -> PyResult<()> {
    let n_components = components.shape()[0];
    let n_features = components.shape()[1];
    let m_s = slice1(&mean, "mean")?;
    let c_s = slice2(&components, "components")?;
    let (model, ext) = py
        .detach(|| onnx::export_pca_onnx(m_s, c_s, n_components, n_features))
        .into_py_result()?;
    write_onnx_and_external(path, &model, &ext)
}
