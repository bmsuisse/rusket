use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    #[error("invalid index: {0}")]
    InvalidIndex(String),
    #[error("invalid sparse matrix: {0}")]
    InvalidSparseMatrix(String),
    #[error("numerical failure: {0}")]
    NumericalFailure(String),
    #[error("capacity exceeded: {0}")]
    CapacityExceeded(String),
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
