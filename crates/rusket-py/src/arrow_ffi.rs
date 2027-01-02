use std::ffi::CStr;
use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::cast::AsArray;
use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::types::{
    ArrowPrimitiveType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};
use rusket::data::CsrMatrix;

use crate::errors::IntoPyResult;

const ARROW_STREAM_NAME: &CStr = c"arrow_array_stream";
const ARROW_SCHEMA_NAME: &CStr = c"arrow_schema";

fn schemas_match(actual: &Schema, expected: &Schema) -> bool {
    let lhs = actual.fields();
    let rhs = expected.fields();
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs.iter())
            .all(|(a, b)| a.name() == b.name() && a.data_type().equals_datatype(b.data_type()))
}

#[pyclass(name = "Table", module = "rusket._rusket", frozen)]
pub struct PyTable {
    batches: Vec<RecordBatch>,
    schema: SchemaRef,
}

impl PyTable {
    pub fn try_new(batches: Vec<RecordBatch>, schema: SchemaRef) -> PyResult<Self> {
        if batches.iter().any(|b| !schemas_match(b.schema_ref(), &schema)) {
            return Err(PyRuntimeError::new_err("all record batches must match table schema"));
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
        self.schema.fields().iter().map(|f| f.name().clone()).collect()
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
        let iter = RecordBatchIterator::new(self.batches.clone().into_iter().map(Ok), self.schema.clone());
        PyCapsule::new_with_value(py, FFI_ArrowArrayStream::new(Box::new(iter)), ARROW_STREAM_NAME)
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let ffi =
            FFI_ArrowSchema::try_from(self.schema.as_ref()).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        PyCapsule::new_with_value(py, ffi, ARROW_SCHEMA_NAME)
    }
}

pub fn import_stream(obj: &Bound<'_, PyAny>) -> PyResult<ArrowArrayStreamReader> {
    let cap = obj.call_method0("__arrow_c_stream__")?.cast_into::<PyCapsule>()?;
    let raw = cap
        .pointer_checked(Some(ARROW_STREAM_NAME))?
        .cast::<FFI_ArrowArrayStream>();
    // SAFETY: pointer_checked verified the capsule name; from_raw takes ownership and marks it released.
    unsafe { ArrowArrayStreamReader::from_raw(raw.as_ptr()) }.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn map_prim<P, O>(col: &ArrayRef, f: impl Fn(P::Native) -> PyResult<O>) -> PyResult<Vec<Option<O>>>
where
    P: ArrowPrimitiveType,
{
    let arr = col.as_primitive::<P>();
    let mut out = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        out.push(if arr.is_null(i) { None } else { Some(f(arr.value(i))?) });
    }
    Ok(out)
}

pub fn read_int_column(col: &ArrayRef) -> PyResult<Vec<Option<i64>>> {
    match col.data_type() {
        DataType::Int64 => map_prim::<Int64Type, _>(col, Ok),
        DataType::Int32 => map_prim::<Int32Type, _>(col, |v| Ok(i64::from(v))),
        DataType::Int16 => map_prim::<Int16Type, _>(col, |v| Ok(i64::from(v))),
        DataType::Int8 => map_prim::<Int8Type, _>(col, |v| Ok(i64::from(v))),
        DataType::UInt32 => map_prim::<UInt32Type, _>(col, |v| Ok(i64::from(v))),
        DataType::UInt16 => map_prim::<UInt16Type, _>(col, |v| Ok(i64::from(v))),
        DataType::UInt8 => map_prim::<UInt8Type, _>(col, |v| Ok(i64::from(v))),
        DataType::UInt64 => map_prim::<UInt64Type, _>(col, |v| {
            i64::try_from(v).map_err(|_| PyValueError::new_err(format!("UInt64 value {v} exceeds i64::MAX")))
        }),
        dt => Err(PyValueError::new_err(format!("unsupported integer Arrow dtype: {dt}"))),
    }
}

fn read_f32_column(col: &ArrayRef) -> PyResult<Vec<Option<f32>>> {
    match col.data_type() {
        DataType::Float32 => map_prim::<Float32Type, _>(col, Ok),
        DataType::Float64 => map_prim::<Float64Type, _>(col, |v| Ok(v as f32)),
        DataType::UInt64 => map_prim::<UInt64Type, _>(col, |v| Ok(v as f32)),
        _ => Ok(read_int_column(col)?.into_iter().map(|v| v.map(|x| x as f32)).collect()),
    }
}

fn read_str_key_column(col: &ArrayRef) -> PyResult<Vec<Option<String>>> {
    match col.data_type() {
        DataType::Utf8 => {
            let a = col.as_string::<i32>();
            Ok((0..a.len())
                .map(|i| (!a.is_null(i)).then(|| a.value(i).to_owned()))
                .collect())
        }
        DataType::LargeUtf8 => {
            let a = col.as_string::<i64>();
            Ok((0..a.len())
                .map(|i| (!a.is_null(i)).then(|| a.value(i).to_owned()))
                .collect())
        }
        DataType::Utf8View => {
            let a = col.as_string_view();
            Ok((0..a.len())
                .map(|i| (!a.is_null(i)).then(|| a.value(i).to_owned()))
                .collect())
        }
        DataType::UInt64 => map_prim::<UInt64Type, _>(col, |v| Ok(v.to_string())),
        _ => Ok(read_int_column(col)?
            .into_iter()
            .map(|v| v.map(|x| x.to_string()))
            .collect()),
    }
}

fn lookup_col(schema: &Schema, name: &str) -> PyResult<usize> {
    schema
        .index_of(name)
        .map_err(|_| PyValueError::new_err(format!("column '{name}' not found in Arrow stream")))
}

fn intern_label(key: &str, map: &mut AHashMap<String, i32>, labels: &mut Vec<String>) -> i32 {
    if let Some(&id) = map.get(key) {
        return id;
    }
    let id = labels.len() as i32;
    let owned = key.to_owned();
    map.insert(owned.clone(), id);
    labels.push(owned);
    id
}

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
    let r_idx = lookup_col(&schema, row_col)?;
    let c_idx = lookup_col(&schema, col_col)?;
    let v_idx = val_col.map(|n| lookup_col(&schema, n)).transpose()?;

    let mut row_map = AHashMap::new();
    let mut col_map = AHashMap::new();
    let mut row_labels = Vec::new();
    let mut col_labels = Vec::new();
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());

    for batch_res in reader {
        let batch = batch_res.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let r_keys = read_str_key_column(batch.column(r_idx))?;
        let c_keys = read_str_key_column(batch.column(c_idx))?;
        let weights = v_idx.map(|vi| read_f32_column(batch.column(vi))).transpose()?;

        for i in 0..batch.num_rows() {
            let (Some(rk), Some(ck)) = (&r_keys[i], &c_keys[i]) else {
                continue;
            };
            let w = match &weights {
                Some(ws) => match ws[i] {
                    Some(v) => v,
                    None => continue,
                },
                None => 1.0f32,
            };
            rows.push(intern_label(rk, &mut row_map, &mut row_labels));
            cols.push(intern_label(ck, &mut col_map, &mut col_labels));
            vals.push(w);
        }
    }

    let csr = CsrMatrix::from_coo(&rows, &cols, &vals, row_labels.len(), col_labels.len()).into_py_result()?;
    let (indptr, indices, data) = csr.into_parts();
    Ok((
        indptr.into_pyarray(py),
        indices.into_pyarray(py),
        data.into_pyarray(py),
        row_labels,
        col_labels,
    ))
}

#[pyfunction]
pub fn make_recommendations_table(user_ids: Vec<String>, item_ids: Vec<String>, scores: Vec<f32>) -> PyResult<PyTable> {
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
            Arc::new(Float32Array::from(scores)),
        ],
    )
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    PyTable::try_new(vec![batch], schema)
}
