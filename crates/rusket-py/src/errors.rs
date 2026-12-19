//! Central mapping from `rusket::Error` to Python exceptions.

use pyo3::PyErr;
use pyo3::exceptions::{PyArithmeticError, PyIndexError, PyMemoryError, PyOSError, PyValueError};
use rusket::Error;

/// Convert a native [`rusket::Error`] into the appropriate Python exception.
pub fn to_py_err(err: Error) -> PyErr {
    match err {
        Error::InvalidParameter(msg)
        | Error::InvalidShape(msg)
        | Error::InvalidSparseMatrix(msg)
        | Error::InvalidModel(msg) => PyValueError::new_err(msg),
        Error::InvalidIndex(msg) => PyIndexError::new_err(msg),
        Error::NumericalFailure(msg) => PyArithmeticError::new_err(msg),
        Error::CapacityExceeded(msg) => PyMemoryError::new_err(msg),
        Error::Io(e) => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

/// Extension trait for converting `rusket::Result<T>` to `PyResult<T>`.
pub trait IntoPyResult<T> {
    /// Map the error variant using [`to_py_err`].
    fn into_py_result(self) -> pyo3::PyResult<T>;
}

impl<T> IntoPyResult<T> for rusket::Result<T> {
    #[inline]
    fn into_py_result(self) -> pyo3::PyResult<T> {
        self.map_err(to_py_err)
    }
}

/// Helper to borrow a contiguous slice from a `PyReadonlyArray1`, returning a clean `PyValueError`
/// instead of panicking on non-contiguous / Fortran-order arrays.
pub fn slice1<'py, T: numpy::Element>(
    arr: &'py numpy::PyReadonlyArray1<'py, T>,
    name: &str,
) -> pyo3::PyResult<&'py [T]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "array '{name}' must be contiguous (C-order) in memory"
        ))
    })
}

/// Helper to borrow a contiguous slice from a `PyReadonlyArray2`, returning a clean `PyValueError`
/// instead of panicking on non-contiguous / Fortran-order arrays.
pub fn slice2<'py, T: numpy::Element>(
    arr: &'py numpy::PyReadonlyArray2<'py, T>,
    name: &str,
) -> pyo3::PyResult<&'py [T]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "array '{name}' must be contiguous (C-order) in memory"
        ))
    })
}
