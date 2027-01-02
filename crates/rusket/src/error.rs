//! Typed error and result definitions for `rusket`.

use thiserror::Error;

/// Error type returned by fallible `rusket` operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// An invalid hyperparameter or configuration value was supplied.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Input array or matrix dimensions do not match expectations.
    #[error("invalid shape: {0}")]
    InvalidShape(String),

    /// A user, item, sequence, or column index is out of bounds.
    #[error("invalid index: {0}")]
    InvalidIndex(String),

    /// A CSR/sparse matrix violates structural invariants.
    #[error("invalid sparse matrix: {0}")]
    InvalidSparseMatrix(String),

    /// A numerical operation failed (e.g., non-positive-definite matrix, SVD failure, NaN).
    #[error("numerical failure: {0}")]
    NumericalFailure(String),

    /// An allocation or index type would exceed supported capacity.
    #[error("capacity exceeded: {0}")]
    CapacityExceeded(String),

    /// A serialized model payload is invalid, corrupted, or uses an unsupported format.
    #[error("invalid model: {0}")]
    InvalidModel(String),

    /// An I/O error occurred while reading or writing data.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience `Result` alias using [`enum@Error`].
pub type Result<T> = std::result::Result<T, Error>;
