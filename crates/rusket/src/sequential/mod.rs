//! Sequential recommender algorithms (FPMC, SASRec, BERT4Rec).
//!
//! All implementations operate on validated [`crate::data::Sequences`] with
//! zero `unsafe` code, deterministic seeded training, and optional
//! [`crate::ProgressObserver`] callbacks.

pub mod bert4rec;
pub mod fpmc;
pub mod sasrec;

pub use bert4rec::{Bert4Rec, Bert4RecModel};
pub use fpmc::{Fpmc, FpmcModel};
pub use sasrec::{SasRec, SasRecModel};
