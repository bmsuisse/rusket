use std::path::Path;

use numpy::{Element, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::data::CsrView;

use crate::errors::{IntoPyResult, reshape2, slice1};

pub const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

pub type Arr1I32<'py> = Bound<'py, PyArray1<i32>>;
pub type Arr1F32<'py> = Bound<'py, PyArray1<f32>>;
pub type Arr2F32<'py> = Bound<'py, PyArray2<f32>>;
pub type Arr2I32<'py> = Bound<'py, PyArray2<i32>>;
pub type Arr2I64<'py> = Bound<'py, PyArray2<i64>>;
pub type RecTuple<'py> = PyResult<(Arr1I32<'py>, Arr1F32<'py>)>;
pub type RecAllTuple<'py> = PyResult<(Arr1I32<'py>, Arr1I32<'py>, Arr1F32<'py>)>;
pub type CsrTuple<'py> = PyResult<(Bound<'py, PyArray1<i64>>, Arr1I32<'py>, Arr1F32<'py>)>;
pub type R1I64<'py> = PyReadonlyArray1<'py, i64>;
pub type R1I32<'py> = PyReadonlyArray1<'py, i32>;
pub type R1F32<'py> = PyReadonlyArray1<'py, f32>;
pub type R1Bool<'py> = PyReadonlyArray1<'py, bool>;
pub type R2F32<'py> = PyReadonlyArray2<'py, f32>;

pub fn opt_slice1<'py, T: Element>(
    arr: Option<&'py PyReadonlyArray1<'py, T>>,
    name: &str,
) -> PyResult<Option<&'py [T]>> {
    arr.map(|a| slice1(a, name)).transpose()
}

pub fn make_csr_view<'py>(
    indptr: &'py R1I64<'py>,
    indices: &'py R1I32<'py>,
    data: &'py R1F32<'py>,
    n_rows: usize,
    n_cols: usize,
) -> PyResult<CsrView<'py>> {
    CsrView::new(
        slice1(indptr, "indptr")?,
        slice1(indices, "indices")?,
        slice1(data, "data")?,
        n_rows,
        n_cols,
    )
    .into_py_result()
}

pub fn exclude_row<'a>(
    exc_indptr: Option<&'a [i64]>,
    exc_indices: Option<&'a [i32]>,
    user_id: usize,
) -> PyResult<Option<&'a [i32]>> {
    match (exc_indptr, exc_indices) {
        (None, None) => Ok(None),
        (Some(ip), Some(ix)) => {
            if user_id.checked_add(1).is_none_or(|nxt| nxt >= ip.len()) {
                return Ok(None);
            }
            let lo = usize::try_from(ip[user_id])
                .map_err(|_| PyValueError::new_err(format!("negative exclude_indptr[{user_id}]")))?;
            let hi = usize::try_from(ip[user_id + 1])
                .map_err(|_| PyValueError::new_err(format!("negative exclude_indptr[{}]", user_id + 1)))?;
            if lo > hi || hi > ix.len() {
                return Err(PyValueError::new_err(format!(
                    "invalid exclude_indptr range [{lo}..{hi}] for indices length {}",
                    ix.len()
                )));
            }
            Ok((lo < hi).then_some(&ix[lo..hi]))
        }
        _ => Err(PyValueError::new_err(
            "exclude_indptr and exclude_indices must either both be set or both be None",
        )),
    }
}

pub fn nonneg_ids_to_usize(ids: &[i64], label: &str, upper_bound: Option<usize>) -> PyResult<Vec<usize>> {
    ids.iter()
        .map(|&raw| {
            let val = usize::try_from(raw)
                .map_err(|_| PyValueError::new_err(format!("{label} ({raw}) must be non-negative")))?;
            if let Some(limit) = upper_bound
                && val >= limit
            {
                return Err(PyValueError::new_err(format!(
                    "{label} ({val}) out of bounds for size {limit}"
                )));
            }
            Ok(val)
        })
        .collect()
}

pub fn pack_batch_i32<'py>(
    py: Python<'py>,
    rows: Vec<(Vec<i32>, Vec<f32>)>,
    k: usize,
) -> PyResult<(Arr2I32<'py>, Arr2F32<'py>)> {
    let n = rows.len();
    let total = n
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err("batch output dimensions overflow"))?;
    let mut ids = vec![-1i32; total];
    let mut scores = vec![f32::NEG_INFINITY; total];
    for (r, (r_ids, r_scores)) in rows.into_iter().enumerate() {
        let base = r * k;
        for (c, (id, sc)) in r_ids.into_iter().zip(r_scores).take(k).enumerate() {
            ids[base + c] = id;
            scores[base + c] = sc;
        }
    }
    Ok((reshape2(py, ids, n, k)?, reshape2(py, scores, n, k)?))
}

pub fn pack_batch_i64_shifted<'py>(
    py: Python<'py>,
    rows: Vec<(Vec<i32>, Vec<f32>)>,
    k: usize,
    id_shift: i64,
) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
    let n = rows.len();
    let total = n
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err(format!("output shape ({n}, {k}) overflows usize")))?;
    let mut ids = vec![-1i64; total];
    let mut scores = vec![f32::NEG_INFINITY; total];
    for (r, (r_ids, r_scores)) in rows.into_iter().enumerate() {
        let base = r * k;
        for (c, (id, sc)) in r_ids.into_iter().zip(r_scores).take(k).enumerate() {
            ids[base + c] = (id as i64) + id_shift;
            scores[base + c] = sc;
        }
    }
    Ok((reshape2(py, ids, n, k)?, reshape2(py, scores, n, k)?))
}

pub fn pack_batch_pairs_i64<'py>(
    py: Python<'py>,
    rows: Vec<Vec<(usize, f32)>>,
    k: usize,
) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
    let n = rows.len();
    let total = n
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err(format!("output shape ({n}, {k}) overflows usize")))?;
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    ids.try_reserve_exact(total)
        .map_err(|_| PyValueError::new_err(format!("cannot allocate output buffer of shape ({n}, {k})")))?;
    scores
        .try_reserve_exact(total)
        .map_err(|_| PyValueError::new_err(format!("cannot allocate output buffer of shape ({n}, {k})")))?;
    ids.resize(total, -1i64);
    scores.resize(total, f32::NEG_INFINITY);
    for (r, row) in rows.into_iter().enumerate() {
        let base = r * k;
        for (c, (id, sc)) in row.into_iter().take(k).enumerate() {
            ids[base + c] = id as i64;
            scores[base + c] = sc;
        }
    }
    Ok((reshape2(py, ids, n, k)?, reshape2(py, scores, n, k)?))
}

pub fn write_onnx_files(path: &str, model_bytes: &[u8], ext_bytes: &[u8]) -> PyResult<()> {
    let dst = Path::new(path);
    if let Some(dir) = dst.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir).map_err(|e| PyIOError::new_err(e.to_string()))?;
    }
    std::fs::write(dst, model_bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    let data_path = format!("{path}.data");
    if !ext_bytes.is_empty() {
        std::fs::write(&data_path, ext_bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    } else if Path::new(&data_path).exists() {
        let _ = std::fs::remove_file(&data_path);
    }
    Ok(())
}

pub fn external_data_filename(path: &str) -> String {
    let stem = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.onnx");
    format!("{stem}.data")
}

pub fn pickle_reduce<'py, T: pyo3::PyTypeInfo>(
    py: Python<'py>,
    state: Bound<'py, PyBytes>,
) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
    let loader = py.get_type::<T>().getattr("_from_bytes")?.unbind();
    Ok((loader, (state,)))
}

pub fn decode_err(label: &str, err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("failed to decode {label}: {err}"))
}

pub fn encode_err(label: &str, err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("failed to encode {label}: {err}"))
}

pub fn invalid_state_err(label: &str, err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("invalid {label} state: {err}"))
}
