//! Biased Matrix Factorization (Funk SVD) and SVD++ with implicit feedback.

mod funk;
mod svdpp;

pub use funk::{FunkSvd, SvdModel};
pub use svdpp::{SvdPp, SvdPpModel};
