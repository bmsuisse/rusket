//! Pure-Rust association rule mining, recommender systems, and embedding algorithms.
//!
//! `rusket` has zero Python/PyO3 dependencies and does not install a global allocator.
//! Feature flags let downstream Rust consumers pull in only the algorithm families they need.

#![warn(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

pub mod data;
pub mod error;
pub mod math;
pub mod progress;

#[cfg(feature = "mining")]
pub mod mining;

#[cfg(feature = "recommend")]
pub mod recommend;

#[cfg(feature = "sequential")]
pub mod sequential;

#[cfg(feature = "evaluation")]
pub mod evaluation;

#[cfg(feature = "embed")]
pub mod embed;

#[cfg(feature = "safetensors")]
pub mod io;

#[cfg(feature = "arrow")]
pub mod arrow;

#[cfg(feature = "onnx")]
pub mod onnx;

pub use data::{CsrMatrix, CsrView, DenseView, Sequences, Transactions};
pub use error::{Error, Result};
pub use progress::{NoopProgress, ProgressObserver};
