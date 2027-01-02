use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::embed::{RqKMeans, RqKMeansModel, to_prefix_tokens as core_to_prefix_tokens};

use crate::common::{Arr2F32, Arr2I32, R2F32, decode_err, encode_err, pickle_reduce};
use crate::errors::{IntoPyResult, reshape2, slice2};

#[pyclass(name = "RqKMeansModel", module = "rusket._rusket")]
pub struct PyRqKMeansModel {
    inner: RqKMeansModel,
}

#[pymethods]
impl PyRqKMeansModel {
    pub fn encode<'py>(&self, py: Python<'py>, embeddings: R2F32<'py>) -> PyResult<Arr2I32<'py>> {
        let n = embeddings.shape()[0];
        let raw = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode(raw, n)).into_py_result()?;
        reshape2(py, codes, n, self.inner.n_levels())
    }

    pub fn encode_unique<'py>(&self, py: Python<'py>, embeddings: R2F32<'py>) -> PyResult<Arr2I32<'py>> {
        let n = embeddings.shape()[0];
        let raw = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode_unique(raw, n)).into_py_result()?;
        reshape2(py, codes, n, self.inner.n_levels() + 1)
    }

    pub fn assign_unique_codes<'py>(
        &mut self,
        py: Python<'py>,
        item_keys: Vec<String>,
        embeddings: R2F32<'py>,
    ) -> PyResult<Arr2I32<'py>> {
        let (n, dim) = (embeddings.shape()[0], embeddings.shape()[1]);
        if item_keys.len() != n {
            return Err(PyValueError::new_err(format!(
                "item_keys length ({}) != embeddings rows ({n})",
                item_keys.len()
            )));
        }
        if dim != self.inner.dim() {
            return Err(PyValueError::new_err(format!(
                "embeddings dim ({dim}) != model dim ({})",
                self.inner.dim()
            )));
        }
        let raw = slice2(&embeddings, "embeddings")?;
        let codes = py
            .detach(|| self.inner.assign_unique_codes(&item_keys, raw))
            .into_py_result()?;
        reshape2(py, codes, n, self.inner.n_levels() + 1)
    }

    pub fn assigned_count(&self) -> usize {
        self.inner.assigned_count()
    }

    pub fn get_assigned_code(&self, item_key: &str) -> Option<Vec<i32>> {
        self.inner.get_assigned_code(item_key).map(<[i32]>::to_vec)
    }

    pub fn decode<'py>(&self, py: Python<'py>, codes: PyReadonlyArray2<'py, i32>) -> PyResult<Arr2F32<'py>> {
        let (n, cols) = (codes.shape()[0], codes.shape()[1]);
        let levels = self.inner.n_levels();
        if cols != levels && cols != levels + 1 {
            return Err(PyValueError::new_err(format!(
                "expected codes with {levels} or {} columns, got {cols}",
                levels + 1
            )));
        }
        let raw = slice2(&codes, "codes")?;
        let out = py.detach(|| self.inner.decode(raw, n)).into_py_result()?;
        reshape2(py, out, n, self.inner.dim())
    }

    pub fn reconstruction_error(&self, py: Python<'_>, embeddings: R2F32<'_>) -> PyResult<f32> {
        let n = embeddings.shape()[0];
        let raw = slice2(&embeddings, "embeddings")?;
        py.detach(|| self.inner.reconstruction_error(raw, n)).into_py_result()
    }

    pub fn codebooks<'py>(&self, py: Python<'py>) -> PyResult<Vec<Arr2F32<'py>>> {
        let cb_size = self.inner.codebook_size();
        let dim = self.inner.dim();
        self.inner
            .codebooks()
            .iter()
            .map(|cb| reshape2(py, cb.clone(), cb_size, dim))
            .collect()
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| encode_err("RqKMeansModel", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner = serde_json::from_str(s).map_err(|e| decode_err("RqKMeansModel", e))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner).map_err(|e| encode_err("RqKMeansModel", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state).map_err(|e| decode_err("RqKMeansModel", e))?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner = serde_json::from_slice(state).map_err(|e| decode_err("RqKMeansModel", e))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

#[pyfunction]
#[pyo3(signature = (
    embeddings,
    n_levels = 3,
    codebook_size = 256,
    max_iter = 25,
    projected = true,
    deduplicate = false,
    seed = 42,
))]
#[allow(clippy::too_many_arguments)]
pub fn rq_kmeans_fit(
    py: Python<'_>,
    embeddings: R2F32<'_>,
    n_levels: usize,
    codebook_size: usize,
    max_iter: usize,
    projected: bool,
    deduplicate: bool,
    seed: u64,
) -> PyResult<PyRqKMeansModel> {
    let (n, dim) = (embeddings.shape()[0], embeddings.shape()[1]);
    let raw = slice2(&embeddings, "embeddings")?;
    let inner = py
        .detach(|| {
            RqKMeans::new()
                .n_levels(n_levels)
                .codebook_size(codebook_size)
                .max_iter(max_iter)
                .projected(projected)
                .deduplicate(deduplicate)
                .seed(seed)
                .fit(raw, n, dim)
        })
        .into_py_result()?;
    Ok(PyRqKMeansModel { inner })
}

#[pyfunction]
#[pyo3(signature = (codes, n_levels=None, prefix="sid", include_suffix=false))]
pub fn to_prefix_tokens(
    py: Python<'_>,
    codes: PyReadonlyArray2<'_, i32>,
    n_levels: Option<usize>,
    prefix: &str,
    include_suffix: bool,
) -> PyResult<Vec<Vec<String>>> {
    let (n_samples, stride) = (codes.shape()[0], codes.shape()[1]);
    let levels = match n_levels {
        Some(l) => l,
        None if include_suffix => stride
            .checked_sub(1)
            .ok_or_else(|| PyValueError::new_err("codes must have >= 2 columns when include_suffix=True"))?,
        None => stride,
    };
    let raw = slice2(&codes, "codes")?;
    py.detach(|| core_to_prefix_tokens(raw, n_samples, stride, levels, prefix, include_suffix))
        .into_py_result()
}
