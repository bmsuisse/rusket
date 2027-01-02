use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyArithmeticError, PyIndexError, PyMemoryError, PyOSError, PyValueError};
use pyo3::prelude::*;
use rusket::Error;

pub fn to_py_err(err: Error) -> PyErr {
    match err {
        Error::InvalidParameter(m)
        | Error::InvalidShape(m)
        | Error::InvalidSparseMatrix(m)
        | Error::InvalidModel(m) => PyValueError::new_err(m),
        Error::InvalidIndex(m) => PyIndexError::new_err(m),
        Error::NumericalFailure(m) => PyArithmeticError::new_err(m),
        Error::CapacityExceeded(m) => PyMemoryError::new_err(m),
        Error::Io(io_err) => PyOSError::new_err(io_err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub trait IntoPyResult<T> {
    fn into_py_result(self) -> PyResult<T>;
}

impl<T> IntoPyResult<T> for rusket::Result<T> {
    #[inline]
    fn into_py_result(self) -> PyResult<T> {
        self.map_err(to_py_err)
    }
}

pub fn slice1<'py, T: numpy::Element>(arr: &'py PyReadonlyArray1<'py, T>, name: &str) -> PyResult<&'py [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("'{name}' must be a C-contiguous 1-D array")))
}

pub fn slice2<'py, T: numpy::Element>(arr: &'py PyReadonlyArray2<'py, T>, name: &str) -> PyResult<&'py [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("'{name}' must be a C-contiguous 2-D array")))
}

pub(crate) fn reshape2<'py, T: numpy::Element>(
    py: Python<'py>,
    buf: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    buf.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
