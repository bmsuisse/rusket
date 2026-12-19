//! Validated data structures and borrowed views used across `rusket`.

pub mod csr;
pub mod dense;
pub mod sequences;
pub mod transactions;

pub use csr::{CsrMatrix, CsrView};
pub use dense::DenseView;
pub use sequences::Sequences;
pub use transactions::Transactions;
