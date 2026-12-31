//! Sequential recommender algorithms (FPMC, SASRec, BERT4Rec, GRU4Rec, NextItemTransition).
//!
//! All implementations operate on validated [`crate::data::Sequences`] or raw sequences
//! with zero `unsafe` code, deterministic seeded training, and optional
//! [`crate::ProgressObserver`] callbacks.

pub mod bert4rec;
pub mod fpmc;
pub mod gru4rec;
pub mod sasrec;
pub mod transformer;
pub mod transition;

pub use bert4rec::{Bert4Rec, Bert4RecModel};
pub use fpmc::{Fpmc, FpmcModel};
pub use gru4rec::{
    BOS_TOKEN, ContextSlotMatch, Gru4Rec, Gru4RecInt8Weights, Gru4RecModel, Gru4RecWarmStart, PAD_TOKEN,
    QuantizedMatrixI8, SPECIAL_TOKENS, UNK_TOKEN,
};
pub use sasrec::{SasRec, SasRecModel};
pub use transformer::{Activation, AdamW, AdamWState, LayerNorm, TransformerBlock};
pub use transition::{BoostProfile, ColdStartTier, NextItemTransition, NextItemTransitionModel};
