//! Arrow PyCapsule interface (both directions) on `arrow-array`'s `ffi_stream`.
//!
//! Modeled directly on `bmsuisse/arrowbricks`'s zero-dependency Arrow bridge so
//! Pandas 3.0+, Polars, PyArrow, DuckDB, and PySpark `applyInArrow` all pass
//! tables zero-copy via `__arrow_c_stream__` without pulling in `pyo3-arrow`.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};
use rusket::data::CsrMatrix;

use crate::errors::IntoPyResult;

const STREAM_CAPSULE: &CStr = c"arrow_array_stream";

/// In-memory Arrow table exposed via `__arrow_c_stream__` and `__arrow_c_schema__`.
///
/// Works with Pandas 3.0+, Polars, PyArrow, DuckDB, and any Arrow PyCapsule consumer
/// with zero required Python dependencies.
#[pyclass(name = "Table", module = "rusket._rusket", frozen)]
pub struct PyTable {
    batches: Vec<RecordBatch>,
    schema: SchemaRef,
}

impl PyTable {
    /// Construct a validated [`PyTable`] verifying every batch matches `schema`.
    pub fn try_new(batches: Vec<RecordBatch>, schema: SchemaRef) -> PyResult<Self> {
        if batches.iter().any(|batch| {
            let fields = batch.schema_ref().fields();
            fields.len() != schema.fields().len()
                || fields
                    .iter()
                    .zip(schema.fields())
                    .any(|(actual, expected)| {
                        actual.name() != expected.name()
                            || !actual.data_type().equals_datatype(expected.data_type())
                    })
        }) {
            return Err(PyRuntimeError::new_err(
                "all batches must share the same schema",
            ));
        }
        Ok(Self { batches, schema })
    }
}

#[pymethods]
impl PyTable {
    #[getter]
    fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    #[getter]
    fn num_columns(&self) -> usize {
        self.schema.fields().len()
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    fn __len__(&self) -> usize {
        self.num_rows()
    }

    fn __repr__(&self) -> String {
        format!(
            "rusket.Table(num_rows={}, num_columns={})",
            self.num_rows(),
            self.num_columns()
        )
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let reader =
            RecordBatchIterator::new(self.batches.clone().into_iter().map(Ok), self.schema.clone());
        PyCapsule::new(
            py,
            FFI_ArrowArrayStream::new(Box::new(reader)),
            Some(CString::new("arrow_array_stream").map_err(|e| PyRuntimeError::new_err(e.to_string()))?),
        )
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let schema = FFI_ArrowSchema::try_from(self.schema.as_ref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        PyCapsule::new(
            py,
            schema,
            Some(CString::new("arrow_schema").map_err(|e| PyRuntimeError::new_err(e.to_string()))?),
        )
    }
}

/// Import any Python object implementing `__arrow_c_stream__` (Pandas 3+, Polars, PyArrow, DuckDB).
pub fn import_stream(obj: &Bound<'_, PyAny>) -> PyResult<ArrowArrayStreamReader> {
    let capsule = obj
        .call_method0("__arrow_c_stream__")?
        .cast_into::<PyCapsule>()?;
    let ptr = capsule
        .pointer_checked(Some(STREAM_CAPSULE))?
        .cast::<FFI_ArrowArrayStream>();
    // SAFETY: capsule name check guarantees `FFI_ArrowArrayStream`; `from_raw` moves it out
    // and marks the capsule's copy released to avoid double-free.
    unsafe { ArrowArrayStreamReader::from_raw(ptr.as_ptr()) }
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Extract an integer column element as `Option<i64>` (returning `None` for nulls).
pub fn read_int_column(col: &ArrayRef) -> PyResult<Vec<Option<i64>>> {
    let n = col.len();
    let mut out = Vec::with_capacity(n);
    match col.data_type() {
        DataType::Int64 => {
            let a = col.as_primitive::<Int64Type>();
            for i in 0..n {
                out.push(if a.is_null(i) { None } else { Some(a.value(i)) });
            }
        }
        DataType::Int32 => {
            let a = col.as_primitive::<Int32Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::Int16 => {
            let a = col.as_primitive::<Int16Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::Int8 => {
            let a = col.as_primitive::<Int8Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::UInt64 => {
            let a = col.as_primitive::<UInt64Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::UInt32 => {
            let a = col.as_primitive::<UInt32Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::UInt16 => {
            let a = col.as_primitive::<UInt16Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        DataType::UInt8 => {
            let a = col.as_primitive::<UInt8Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as i64)
                });
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported integer Arrow dtype: {other}"
            )));
        }
    }
    Ok(out)
}

fn read_float_column(col: &ArrayRef) -> PyResult<Vec<Option<f32>>> {
    let n = col.len();
    let mut out = Vec::with_capacity(n);
    match col.data_type() {
        DataType::Float32 => {
            let a = col.as_primitive::<Float32Type>();
            for i in 0..n {
                out.push(if a.is_null(i) { None } else { Some(a.value(i)) });
            }
        }
        DataType::Float64 => {
            let a = col.as_primitive::<Float64Type>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i) as f32)
                });
            }
        }
        _ => {
            for v in read_int_column(col)? {
                out.push(v.map(|x| x as f32));
            }
        }
    }
    Ok(out)
}

fn read_key_column(col: &ArrayRef) -> PyResult<Vec<Option<String>>> {
    let n = col.len();
    let mut out = Vec::with_capacity(n);
    match col.data_type() {
        DataType::Utf8 => {
            let a = col.as_string::<i32>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i).to_owned())
                });
            }
        }
        DataType::LargeUtf8 => {
            let a = col.as_string::<i64>();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i).to_owned())
                });
            }
        }
        DataType::Utf8View => {
            let a = col.as_string_view();
            for i in 0..n {
                out.push(if a.is_null(i) {
                    None
                } else {
                    Some(a.value(i).to_owned())
                });
            }
        }
        _ => {
            for v in read_int_column(col)? {
                out.push(v.map(|x| x.to_string()));
            }
        }
    }
    Ok(out)
}

/// Factorize any Arrow PyCapsule stream `(row_col, col_col, [val_col])` directly in Rust
/// into a canonical, deduplicated CSR matrix plus string label tables.
#[pyfunction]
#[pyo3(signature = (stream_obj, row_col, col_col, val_col=None))]
#[allow(clippy::type_complexity)]
pub fn arrow_to_csr<'py>(
    py: Python<'py>,
    stream_obj: &Bound<'py, PyAny>,
    row_col: &str,
    col_col: &str,
    val_col: Option<&str>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Vec<String>,
    Vec<String>,
)> {
    let reader = import_stream(stream_obj)?;
    let schema = reader.schema();
    let row_idx = schema
        .index_of(row_col)
        .map_err(|_| PyValueError::new_err(format!("column '{row_col}' not found in Arrow stream")))?;
    let col_idx = schema
        .index_of(col_col)
        .map_err(|_| PyValueError::new_err(format!("column '{col_col}' not found in Arrow stream")))?;
    let val_idx = match val_col {
        Some(name) => Some(
            schema
                .index_of(name)
                .map_err(|_| PyValueError::new_err(format!("column '{name}' not found in Arrow stream")))?,
        ),
        None => None,
    };

    let mut row_map: ahash::AHashMap<String, i32> = ahash::AHashMap::new();
    let mut col_map: ahash::AHashMap<String, i32> = ahash::AHashMap::new();
    let mut row_labels: Vec<String> = Vec::new();
    let mut col_labels: Vec<String> = Vec::new();
    let mut coo_rows: Vec<i32> = Vec::new();
    let mut coo_cols: Vec<i32> = Vec::new();
    let mut coo_vals: Vec<f32> = Vec::new();

    for batch_res in reader {
        let batch = batch_res.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let r_vals = read_key_column(batch.column(row_idx))?;
        let c_vals = read_key_column(batch.column(col_idx))?;
        let v_vals = match val_idx {
            Some(vi) => Some(read_float_column(batch.column(vi))?),
            None => None,
        };
        for i in 0..batch.num_rows() {
            let (Some(rk), Some(ck)) = (&r_vals[i], &c_vals[i]) else {
                continue;
            };
            let v = match &v_vals {
                Some(vv) => match vv[i] {
                    Some(x) => x,
                    None => continue,
                },
                None => 1.0f32,
            };
            let r_id = if let Some(&id) = row_map.get(rk) {
                id
            } else {
                let id = row_labels.len() as i32;
                row_map.insert(rk.clone(), id);
                row_labels.push(rk.clone());
                id
            };
            let c_id = if let Some(&id) = col_map.get(ck) {
                id
            } else {
                let id = col_labels.len() as i32;
                col_map.insert(ck.clone(), id);
                col_labels.push(ck.clone());
                id
            };
            coo_rows.push(r_id);
            coo_cols.push(c_id);
            coo_vals.push(v);
        }
    }

    let csr = CsrMatrix::from_coo(
        &coo_rows,
        &coo_cols,
        &coo_vals,
        row_labels.len(),
        col_labels.len(),
    )
    .into_py_result()?;
    let (indptr, indices, data) = csr.into_parts();
    Ok((
        indptr.into_pyarray(py),
        indices.into_pyarray(py),
        data.into_pyarray(py),
        row_labels,
        col_labels,
    ))
}

/// Build a [`PyTable`] from string label slices and float/int columns (helper for exporters).
#[pyfunction]
pub fn make_recommendations_table(
    user_ids: Vec<String>,
    item_ids: Vec<String>,
    scores: Vec<f32>,
) -> PyResult<PyTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Utf8, false),
        Field::new("item_id", DataType::Utf8, false),
        Field::new("score", DataType::Float32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(user_ids)),
            Arc::new(StringArray::from(item_ids)),
            Arc::new(arrow_array::Float32Array::from(scores)),
        ],
    )
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    PyTable::try_new(vec![batch], schema)
}
