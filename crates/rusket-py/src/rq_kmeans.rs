//! PyO3 bindings for `RQ-KMeans` / `PRQ-KMeans` Semantic ID tokenizer.

use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::embed::{RqKMeans, RqKMeansModel, to_prefix_tokens as core_to_prefix_tokens};

use crate::errors::{IntoPyResult, slice2};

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

/// Fitted pure-Rust RQ-KMeans / PRQ-KMeans Semantic ID tokenizer kept resident in Rust.
#[pyclass(name = "RqKMeansModel", module = "rusket._rusket")]
pub struct PyRqKMeansModel {
    inner: RqKMeansModel,
}

#[pymethods]
impl PyRqKMeansModel {
    /// Encode embeddings `(n_samples, dim)` into Semantic ID tuples `(n_samples, n_levels)`.
    pub fn encode<'py>(
        &self,
        py: Python<'py>,
        embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode(data, n)).into_py_result()?;
        mat2_i32(py, codes, n, self.inner.n_levels())
    }

    /// Encode embeddings into strictly collision-free Semantic ID tuples `(n_samples, n_levels + 1)`.
    pub fn encode_unique<'py>(
        &self,
        py: Python<'py>,
        embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        let codes = py.detach(|| self.inner.encode_unique(data, n)).into_py_result()?;
        mat2_i32(py, codes, n, self.inner.n_levels() + 1)
    }

    /// Assign persistent, strictly unique Semantic IDs `(len(item_keys), n_levels + 1)`.
    pub fn assign_unique_codes<'py>(
        &mut self,
        py: Python<'py>,
        item_keys: Vec<String>,
        embeddings: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let (n, dim) = (embeddings.shape()[0], embeddings.shape()[1]);
        if item_keys.len() != n {
            return Err(PyValueError::new_err(format!(
                "item_keys length ({}) must match embeddings rows ({n})",
                item_keys.len()
            )));
        }
        if dim != self.inner.dim() {
            return Err(PyValueError::new_err(format!(
                "embeddings dim ({dim}) must match model dim ({})",
                self.inner.dim()
            )));
        }
        let data = slice2(&embeddings, "embeddings")?;
        let codes = py
            .detach(|| self.inner.assign_unique_codes(&item_keys, data))
            .into_py_result()?;
        mat2_i32(py, codes, n, self.inner.n_levels() + 1)
    }

    /// Return the number of item keys stored in the persistent collision registry.
    pub fn assigned_count(&self) -> usize {
        self.inner.assigned_count()
    }

    /// Return the persistently assigned Semantic ID code (including suffix) for `item_key`.
    pub fn get_assigned_code(&self, item_key: &str) -> Option<Vec<i32>> {
        self.inner.get_assigned_code(item_key).map(|c| c.to_vec())
    }

    /// Decode Semantic ID tuples `(n_samples, n_levels)` or `(n_samples, n_levels + 1)`
    /// back to approximate vectors `(n_samples, dim)` (ignoring any trailing suffix).
    pub fn decode<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, i32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n, cols) = (codes.shape()[0], codes.shape()[1]);
        if cols != self.inner.n_levels() && cols != self.inner.n_levels() + 1 {
            return Err(PyValueError::new_err(format!(
                "expected codes with {} or {} columns, got {cols}",
                self.inner.n_levels(),
                self.inner.n_levels() + 1
            )));
        }
        let data = slice2(&codes, "codes")?;
        let recon = py.detach(|| self.inner.decode(data, n)).into_py_result()?;
        mat2(py, recon, n, self.inner.dim())
    }

    /// Compute mean squared reconstruction error on `embeddings`.
    pub fn reconstruction_error(&self, py: Python<'_>, embeddings: PyReadonlyArray2<'_, f32>) -> PyResult<f32> {
        let n = embeddings.shape()[0];
        let data = slice2(&embeddings, "embeddings")?;
        py.detach(|| self.inner.reconstruction_error(data, n)).into_py_result()
    }

    /// Return codebook arrays as a list of `(codebook_size, dim)` float32 arrays.
    pub fn codebooks<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
        let cb_size = self.inner.codebook_size();
        let dim = self.inner.dim();
        self.inner
            .codebooks()
            .iter()
            .map(|cb| mat2(py, cb.clone(), cb_size, dim))
            .collect()
    }

    /// Serialize model state to a UTF-8 JSON string.
    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize RqKMeansModel: {e}")))
    }

    /// Deserialize model state from a JSON string.
    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: RqKMeansModel = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle state getter.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("failed to serialize RqKMeansModel: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Pickle state setter.
    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
        Ok(())
    }

    /// Pickle reconstruction helper.
    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: RqKMeansModel = serde_json::from_slice(state)
            .map_err(|e| PyValueError::new_err(format!("failed to deserialize RqKMeansModel: {e}")))?;
        Ok(Self { inner })
    }

    /// Pickle reduction hook.
    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let loader = cls.getattr("_from_bytes")?.unbind();
        let state = self.__getstate__(py)?;
        Ok((loader, (state,)))
    }
}

/// Fit a pure-Rust RQ-KMeans / PRQ-KMeans Semantic ID tokenizer.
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
pub fn rq_kmeans_fit(
    py: Python<'_>,
    embeddings: PyReadonlyArray2<'_, f32>,
    n_levels: usize,
    codebook_size: usize,
    max_iter: usize,
    projected: bool,
    deduplicate: bool,
    seed: u64,
) -> PyResult<PyRqKMeansModel> {
    let n = embeddings.shape()[0];
    let dim = embeddings.shape()[1];
    let data = slice2(&embeddings, "embeddings")?;
    let inner = py
        .detach(|| {
            RqKMeans::new()
                .n_levels(n_levels)
                .codebook_size(codebook_size)
                .max_iter(max_iter)
                .projected(projected)
                .deduplicate(deduplicate)
                .seed(seed)
                .fit(data, n, dim)
        })
        .into_py_result()?;
    Ok(PyRqKMeansModel { inner })
}

/// Convert row-major Semantic ID `codes` `(n_samples, stride)` into hierarchical prefix tokens.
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
    let eff_n_levels = match n_levels {
        Some(levels) => levels,
        None if include_suffix => stride
            .checked_sub(1)
            .ok_or_else(|| PyValueError::new_err("codes must have at least 2 columns when include_suffix=True"))?,
        None => stride,
    };
    let data = slice2(&codes, "codes")?;
    py.detach(|| core_to_prefix_tokens(data, n_samples, stride, eff_n_levels, prefix, include_suffix))
        .into_py_result()
}
